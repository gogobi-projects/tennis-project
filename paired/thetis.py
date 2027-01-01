"""THETIS tennis skeleton acquisition, reference indexing, and baseline stroke classification.

Acquires the THETIS VIDEO_Skelet3D subset from THETIS-dataset/dataset, records
usage terms, verifies clip integrity and skeleton foreground coverage, builds a
labeled stroke reference index, and evaluates subject-grouped (55-fold LOSO)
baseline stroke classifiers.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
from typing import Any

import cv2
import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC

THETIS_REPO_URL = "https://github.com/THETIS-dataset/dataset.git"
DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "paired-data" / "thetis"
MAX_RAW_DOWNLOAD_BYTES = 5 * 1024 * 1024 * 1024  # 5 GiB hard cap

MIN_FRAME_FG_PIXELS = 50
MIN_VALID_FRAMES = 8
MIN_VALID_FRAME_RATIO = 0.25
AXIS_ACTIVE_THRESH = 25
AXIS_PERSISTENCE_RATIO = 0.85
AXIS_MIN_SPAN_PX = 150

TEMPORAL_BINS = 5
OCCUPANCY_GRID = 6
MOTION_GRID = 4
JOINT_GRID = 4

FILENAME_RE = re.compile(r"^p(\d+)_([a-z0-9]+)_skelet3D_s(\d+)\.avi$")

USAGE_TERMS: dict[str, Any] = {
    "dataset_name": "THETIS (Three dimEnsional TennIs Shots)",
    "source_repo": "https://github.com/THETIS-dataset/dataset",
    "official_mirror": "http://thetis.image.ece.ntua.gr/ (redirects to https://github.com/THETIS-dataset)",
    "oss_license": None,
    "license_file_present": False,
    "terms_statement": "The database is freely available for research purposes. (Gourgari et al., CVPRW 2013)",
    "research_only": True,
    "commercial_use_allowed": False,
    "redistribution_allowed": False,
    "usable_for_local_baseline_eval": True,
    "citations": [
        "Gourgari, S., Goudelis, G., Karpouzis, K., & Kollias, S. (2013). Thetis: Three-dimensional tennis shots a human action dataset. IEEE CVPR Workshops, pp. 676-681.",
        "Goudelis, G., Tsatiris, G., Karpouzis, K., & Kollias, S. (2017). 3D Cylindrical Trace Transform based feature extraction for effective human action classification. IEEE CIG, pp. 96-103.",
        "Varia, C., Tsatiris, G., Karpouzis, K., & Kollias, S. (2018). A refined 3d dataset for the analysis of player actions in exertion games. IEEE CIG, pp. 1-4.",
    ],
}


@dataclass(frozen=True)
class ThetisClassSpec:
    folder: str
    slug: str
    hand: str
    kind: str
    two_handed: bool
    coarse_group: str


CLASS_SPECS: tuple[ThetisClassSpec, ...] = (
    ThetisClassSpec("backhand", "backhand", "backhand", "ground", False, "backhand"),
    ThetisClassSpec("backhand2hands", "backhand2h", "backhand", "ground", True, "backhand"),
    ThetisClassSpec("backhand_slice", "bslice", "backhand", "slice", False, "backhand"),
    ThetisClassSpec("backhand_volley", "bvolley", "backhand", "volley", False, "volley"),
    ThetisClassSpec("flat_service", "serflat", "forehand", "serve", False, "serve"),
    ThetisClassSpec("forehand_flat", "foreflat", "forehand", "ground", False, "forehand"),
    ThetisClassSpec("forehand_openstands", "foreopen", "forehand", "ground", False, "forehand"),
    ThetisClassSpec("forehand_slice", "fslice", "forehand", "slice", False, "forehand"),
    ThetisClassSpec("forehand_volley", "fvolley", "forehand", "volley", False, "volley"),
    ThetisClassSpec("kick_service", "serkick", "forehand", "serve", False, "serve"),
    ThetisClassSpec("slice_service", "serslice", "forehand", "serve", False, "serve"),
    ThetisClassSpec("smash", "smash", "forehand", "overhead", False, "overhead"),
)

CLASS_BY_FOLDER: dict[str, ThetisClassSpec] = {spec.folder: spec for spec in CLASS_SPECS}
CLASS_LABELS: tuple[str, ...] = tuple(spec.folder for spec in CLASS_SPECS)
COARSE_GROUPS: tuple[str, ...] = ("forehand", "backhand", "volley", "serve", "overhead")


def git_blob_sha1(path: Path) -> str:
    """Compute the Git object SHA-1 digest for a file on disk."""
    data = path.read_bytes()
    header = f"blob {len(data)}\0".encode("ascii")
    return hashlib.sha1(header + data).hexdigest()


def _dir_size_bytes(root: Path) -> int:
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file())


def acquire(
    dataset_dir: Path = DEFAULT_DATA_DIR / "dataset",
    *,
    max_bytes: int = MAX_RAW_DOWNLOAD_BYTES,
    repo_url: str = THETIS_REPO_URL,
) -> dict[str, Any]:
    """Acquire THETIS VIDEO_Skelet3D, README.md, and papers via sparse git checkout."""
    if max_bytes <= 0 or max_bytes > MAX_RAW_DOWNLOAD_BYTES:
        raise ValueError(f"max_bytes must be in (0, {MAX_RAW_DOWNLOAD_BYTES}], got {max_bytes}")

    dataset_dir = Path(dataset_dir)
    dataset_dir.parent.mkdir(parents=True, exist_ok=True)

    if not (dataset_dir / ".git").is_dir():
        subprocess.run(
            ["git", "clone", "--filter=blob:none", "--no-checkout", "--depth=1", repo_url, str(dataset_dir)],
            check=True,
        )
        subprocess.run(["git", "-C", str(dataset_dir), "sparse-checkout", "init", "--cone"], check=True)
        subprocess.run(
            ["git", "-C", str(dataset_dir), "sparse-checkout", "set", "VIDEO_Skelet3D", "papers"],
            check=True,
        )
        subprocess.run(["git", "-C", str(dataset_dir), "checkout"], check=True)
    else:
        subprocess.run(
            ["git", "-C", str(dataset_dir), "sparse-checkout", "set", "VIDEO_Skelet3D", "papers"],
            check=True,
        )
        subprocess.run(["git", "-C", str(dataset_dir), "checkout"], check=True)

    total_bytes = _dir_size_bytes(dataset_dir)
    work_bytes = sum(
        p.stat().st_size for p in dataset_dir.rglob("*") if p.is_file() and ".git" not in p.parts
    )
    if total_bytes > max_bytes:
        raise RuntimeError(f"Downloaded size {total_bytes} exceeds cap {max_bytes}")

    commit_sha = subprocess.check_output(
        ["git", "-C", str(dataset_dir), "rev-parse", "HEAD"], text=True
    ).strip()

    return {
        "dataset_dir": str(dataset_dir),
        "commit_sha": commit_sha,
        "work_bytes": work_bytes,
        "total_bytes": total_bytes,
        "within_limit": total_bytes <= max_bytes,
    }


def _load_git_tree_shas(dataset_dir: Path) -> tuple[str, dict[str, str]]:
    if not (dataset_dir / ".git").is_dir():
        return "", {}
    commit_sha = subprocess.check_output(
        ["git", "-C", str(dataset_dir), "rev-parse", "HEAD"], text=True
    ).strip()
    raw = subprocess.check_output(
        ["git", "-C", str(dataset_dir), "ls-tree", "-r", "HEAD", "VIDEO_Skelet3D"], text=True
    )
    shas: dict[str, str] = {}
    for line in raw.splitlines():
        meta, rel_path = line.split("\t", 1)
        parts = meta.split()
        if len(parts) >= 3 and parts[1] == "blob":
            shas[rel_path.replace("\\", "/")] = parts[2]
    return commit_sha, shas


def _extract_foreground_masks(frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Remove static 3D coordinate axes from Skelet3D BGR frames using uint16 accumulation."""
    n_frames = frames.shape[0]
    active = frames.max(axis=-1) > AXIS_ACTIVE_THRESH
    # Use uint16 counts instead of float64 mean across frames to avoid large allocations.
    counts_yx = active.sum(axis=0, dtype=np.uint16)
    static_cand = (counts_yx >= int(math.ceil(AXIS_PERSISTENCE_RATIO * n_frames))).astype(np.uint8)
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(static_cand, connectivity=8)
    axis_mask = np.zeros_like(static_cand, dtype=bool)
    for lbl in range(1, n_labels):
        w = int(stats[lbl, cv2.CC_STAT_WIDTH])
        h = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        if max(w, h) >= AXIS_MIN_SPAN_PX:
            axis_mask |= labels == lbl

    fg = active & (~axis_mask[None, ...])
    return fg, axis_mask


def _grid_hist(u: np.ndarray, v: np.ndarray, bins: int) -> np.ndarray:
    """2D normalized histogram over [-1.15, 1.15]^2."""
    if u.size == 0:
        return np.zeros(bins * bins, dtype=np.float32)
    hist, _, _ = np.histogram2d(
        v,
        u,
        bins=bins,
        range=[[-1.15, 1.15], [-1.15, 1.15]],
    )
    total = float(hist.sum())
    if total > 0.0:
        hist = hist / total
    return hist.ravel().astype(np.float32)


def extract_clip_analysis(video_path: Path) -> tuple[dict[str, Any], np.ndarray | None]:
    """Decode one Skelet3D AVI, verify foreground skeleton signal, and compute feature vector."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {"verified": False, "error": "unreadable_video"}, None

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        width = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0))
        height = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0))
        frames: list[np.ndarray] = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        cap.release()

    n_frames = len(frames)
    if n_frames == 0 or width <= 0 or height <= 0 or not math.isfinite(fps) or fps <= 0.0:
        return {
            "verified": False,
            "error": "invalid_video_stream",
            "width": width,
            "height": height,
            "fps": fps,
            "frameCount": n_frames,
        }, None

    arr = np.stack(frames, axis=0)
    fg, _ = _extract_foreground_masks(arr)
    fg_counts = fg.sum(axis=(1, 2))
    valid_mask = fg_counts >= MIN_FRAME_FG_PIXELS
    valid_idx = np.flatnonzero(valid_mask)
    valid_count = int(valid_idx.size)
    valid_ratio = float(valid_count / n_frames)

    if valid_count < MIN_VALID_FRAMES or valid_ratio < MIN_VALID_FRAME_RATIO:
        return {
            "verified": False,
            "error": "insufficient_skeleton_foreground",
            "width": width,
            "height": height,
            "fps": fps,
            "frameCount": n_frames,
            "durationSec": round(n_frames / fps, 4),
            "fgFrames": valid_count,
            "fgValidRatio": round(valid_ratio, 4),
            "meanFgPixels": round(float(fg_counts.mean()), 2),
        }, None

    # Trim leading/trailing calibration dropouts and crop to the active skeleton ROI.
    first_v, last_v = int(valid_idx[0]), int(valid_idx[-1])
    fg_trim_full = fg[first_v : last_v + 1]
    trim_valid = valid_mask[first_v : last_v + 1]

    ys_all, xs_all = np.where(fg_trim_full[trim_valid].any(axis=0))
    if xs_all.size == 0 or ys_all.size == 0:
        return {"verified": False, "error": "empty_trimmed_bbox"}, None

    x0, x1 = int(xs_all.min()), int(xs_all.max()) + 1
    y0, y1 = int(ys_all.min()), int(ys_all.max()) + 1
    fg_trim = fg_trim_full[:, y0:y1, x0:x1]
    arr_roi = arr[first_v : last_v + 1, y0:y1, x0:x1]
    red_trim = (
        fg_trim
        & (arr_roi[..., 2] > 120)
        & (arr_roi[..., 1] < 85)
        & (arr_roi[..., 0] < 85)
    )

    # Robust clip-level center and scale from valid frames in ROI coordinates.
    fg_valid = fg_trim[trim_valid]
    _, all_y_rel, all_x_rel = np.where(fg_valid)
    all_x = all_x_rel + x0
    all_y = all_y_rel + y0
    cx_clip = float(np.median(all_x))
    cy_clip = float(np.median(all_y))
    span_x = float(np.percentile(all_x, 96) - np.percentile(all_x, 4))
    span_y = float(np.percentile(all_y, 96) - np.percentile(all_y, 4))
    scale = max(span_x, span_y, 20.0)
    half_scale = 0.5 * scale

    t_trim = fg_trim.shape[0]
    if t_trim >= 2:
        motion_trim = fg_trim[1:] ^ fg_trim[:-1]
    else:
        motion_trim = np.zeros_like(fg_trim, dtype=bool)

    occ_blocks: list[np.ndarray] = []
    mot_blocks: list[np.ndarray] = []
    joint_blocks: list[np.ndarray] = []
    kin_blocks: list[np.ndarray] = []
    phase_centroids: list[tuple[float, float]] = []
    phase_energies: list[float] = []

    frame_indices = np.array_split(np.arange(t_trim), TEMPORAL_BINS)
    for f_idxs in frame_indices:
        sub_fg = fg_trim[f_idxs]
        _, py, px = np.where(sub_fg)
        u = ((px + x0).astype(np.float32) - cx_clip) / half_scale
        v = ((py + y0).astype(np.float32) - cy_clip) / half_scale
        occ_blocks.append(_grid_hist(u, v, OCCUPANCY_GRID))

        sub_red = red_trim[f_idxs]
        _, ry, rx = np.where(sub_red)
        ru = ((rx + x0).astype(np.float32) - cx_clip) / half_scale
        rv = ((ry + y0).astype(np.float32) - cy_clip) / half_scale
        joint_blocks.append(_grid_hist(ru, rv, JOINT_GRID))

        mot_idxs = f_idxs[f_idxs < motion_trim.shape[0]]
        if mot_idxs.size > 0:
            sub_mot = motion_trim[mot_idxs]
            _, my, mx = np.where(sub_mot)
            mu = ((mx + x0).astype(np.float32) - cx_clip) / half_scale
            mv = ((my + y0).astype(np.float32) - cy_clip) / half_scale
            mot_blocks.append(_grid_hist(mu, mv, MOTION_GRID))
            mean_mot = float(sub_mot.sum()) / max(1.0, float(sub_fg.sum()))
        else:
            mot_blocks.append(np.zeros(MOTION_GRID * MOTION_GRID, dtype=np.float32))
            mean_mot = 0.0

        if u.size > 0:
            mean_u = float(u.mean())
            mean_v = float(v.mean())
            std_u = float(u.std())
            std_v = float(v.std())
            p10_u, p90_u = float(np.percentile(u, 10)), float(np.percentile(u, 90))
            p10_v, p90_v = float(np.percentile(v, 10)), float(np.percentile(v, 90))
        else:
            mean_u = mean_v = std_u = std_v = p10_u = p90_u = p10_v = p90_v = 0.0

        phase_centroids.append((mean_u, mean_v))
        phase_energies.append(mean_mot)
        kin_blocks.append(
            np.array(
                [mean_u, mean_v, std_u, std_v, p10_u, p90_u, p10_v, p90_v, mean_mot],
                dtype=np.float32,
            )
        )

    vel_blocks: list[float] = []
    for i in range(TEMPORAL_BINS - 1):
        vel_blocks.append(phase_centroids[i + 1][0] - phase_centroids[i][0])
        vel_blocks.append(phase_centroids[i + 1][1] - phase_centroids[i][1])

    u_all = (all_x.astype(np.float32) - cx_clip) / half_scale
    v_all = (all_y.astype(np.float32) - cy_clip) / half_scale
    _, _, mx_all = np.where(motion_trim)
    mu_all = ((mx_all + x0).astype(np.float32) - cx_clip) / half_scale
    right_mot = float((mu_all > 0.0).mean()) if mu_all.size > 0 else 0.5
    left_mot = float((mu_all < 0.0).mean()) if mu_all.size > 0 else 0.5

    global_feats = np.array(
        [
            float(t_trim / fps),
            valid_ratio,
            span_x / max(span_y, 1.0),
            phase_centroids[-1][0] - phase_centroids[0][0],
            phase_centroids[-1][1] - phase_centroids[0][1],
            float(np.argmax(phase_energies)) / max(1, TEMPORAL_BINS - 1),
            float((v_all < 0.0).mean()),
            float((u_all > 0.0).mean()),
            right_mot - left_mot,
        ],
        dtype=np.float32,
    )

    feat_vec = np.concatenate(
        occ_blocks + mot_blocks + joint_blocks + kin_blocks + [np.asarray(vel_blocks, dtype=np.float32), global_feats]
    )
    if not np.all(np.isfinite(feat_vec)):
        return {"verified": False, "error": "non_finite_features"}, None

    stats_dict = {
        "verified": True,
        "width": width,
        "height": height,
        "fps": round(fps, 3),
        "frameCount": n_frames,
        "validStartFrame": first_v,
        "validEndFrame": last_v,
        "durationSec": round(n_frames / fps, 4),
        "fgFrames": valid_count,
        "fgValidRatio": round(valid_ratio, 4),
        "meanFgPixels": round(float(fg_counts[valid_idx].mean()), 2),
        "bbox": [int(xs_all.min()), int(ys_all.min()), int(xs_all.max()), int(ys_all.max())],
    }
    return stats_dict, feat_vec.astype(np.float32)


def _process_one_clip(
    task: tuple[Path, str, str, int, int, str, str | None, bool],
) -> tuple[str, int, dict[str, Any] | None, np.ndarray | None, dict[str, Any] | None]:
    avi_path, rel_path, folder, actor_num, seq_num, slug, expected_sha, verify_blob_sha = task
    file_bytes = int(avi_path.stat().st_size)
    actual_sha = git_blob_sha1(avi_path) if verify_blob_sha else ""
    if verify_blob_sha and expected_sha and actual_sha != expected_sha:
        return rel_path, file_bytes, None, None, {"rel_path": rel_path, "reason": "sha_mismatch"}

    spec = CLASS_BY_FOLDER[folder]
    stats_dict, feat_vec = extract_clip_analysis(avi_path)
    actor = f"p{actor_num}"
    skill = "beginner" if actor_num <= 31 else "expert"
    rec_id = f"thetis-{actor}-{spec.slug}-s{seq_num}"

    record = {
        "id": rec_id,
        "rel_path": rel_path,
        "git_blob_sha": actual_sha or expected_sha or "",
        "bytes": file_bytes,
        "actor": actor,
        "actor_num": actor_num,
        "skill": skill,
        "sequence": seq_num,
        "label": spec.folder,
        "slug": spec.slug,
        "hand": spec.hand,
        "kind": spec.kind,
        "twoHanded": spec.two_handed,
        "coarseGroup": spec.coarse_group,
        **stats_dict,
    }
    if not stats_dict.get("verified") or feat_vec is None:
        return rel_path, file_bytes, record, None, {"rel_path": rel_path, "reason": stats_dict.get("error", "unverified")}
    return rel_path, file_bytes, record, feat_vec, None


def build_index(
    dataset_dir: Path = DEFAULT_DATA_DIR / "dataset",
    out_dir: Path = DEFAULT_DATA_DIR,
    *,
    verify_blob_sha: bool = True,
    workers: int | None = None,
) -> dict[str, Any]:
    """Scan VIDEO_Skelet3D, verify filenames/SHA/video decoding, and write index + features."""
    dataset_dir = Path(dataset_dir)
    out_dir = Path(out_dir)
    skelet3d_dir = dataset_dir / "VIDEO_Skelet3D"
    if not skelet3d_dir.is_dir():
        raise FileNotFoundError(f"Missing VIDEO_Skelet3D directory: {skelet3d_dir}")

    commit_sha, tree_shas = _load_git_tree_shas(dataset_dir)
    avi_paths = sorted(skelet3d_dir.rglob("*.avi"))
    if not avi_paths:
        raise ValueError(f"No .avi files found under {skelet3d_dir}")

    tasks: list[tuple[Path, str, str, int, int, str, str | None, bool]] = []
    rejected: list[dict[str, Any]] = []
    raw_avi_bytes = 0

    for avi_path in avi_paths:
        rel_path = avi_path.relative_to(dataset_dir).as_posix()
        folder = avi_path.parent.name
        spec = CLASS_BY_FOLDER.get(folder)
        match = FILENAME_RE.match(avi_path.name)
        if spec is None or match is None or match.group(2) != spec.slug:
            raw_avi_bytes += int(avi_path.stat().st_size)
            rejected.append({"rel_path": rel_path, "reason": "filename_or_folder_mismatch"})
            continue

        actor_num = int(match.group(1))
        seq_num = int(match.group(3))
        if actor_num < 1 or actor_num > 55:
            raw_avi_bytes += int(avi_path.stat().st_size)
            rejected.append({"rel_path": rel_path, "reason": f"actor_out_of_range:{actor_num}"})
            continue

        tasks.append((avi_path, rel_path, folder, actor_num, seq_num, spec.slug, tree_shas.get(rel_path), verify_blob_sha))

    n_workers = workers if workers is not None else min(8, os.cpu_count() or 1)
    if n_workers > 1 and len(tasks) >= 16:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            processed = list(pool.map(_process_one_clip, tasks, chunksize=16))
    else:
        processed = [_process_one_clip(t) for t in tasks]

    records: list[dict[str, Any]] = []
    feat_rows: list[np.ndarray] = []
    feat_ids: list[str] = []
    feat_labels: list[str] = []
    feat_actors: list[str] = []
    feat_coarse: list[str] = []
    feat_skills: list[str] = []

    for _, file_bytes, record, feat_vec, rej in processed:
        raw_avi_bytes += file_bytes
        if record is not None:
            records.append(record)
        if rej is not None:
            rejected.append(rej)
        if record is not None and feat_vec is not None:
            feat_rows.append(feat_vec)
            feat_ids.append(record["id"])
            feat_labels.append(record["label"])
            feat_actors.append(record["actor"])
            feat_coarse.append(record["coarseGroup"])
            feat_skills.append(record["skill"])

    verified_records = [r for r in records if r["verified"]]
    class_counts = dict(sorted(Counter(r["label"] for r in verified_records).items()))
    coarse_counts = dict(sorted(Counter(r["coarseGroup"] for r in verified_records).items()))
    skill_counts = dict(sorted(Counter(r["skill"] for r in verified_records).items()))
    actor_count = len({r["actor"] for r in verified_records})

    index_payload = {
        "version": 1,
        "dataset": "THETIS",
        "modality": "VIDEO_Skelet3D",
        "commit_sha": commit_sha,
        "terms": USAGE_TERMS,
        "summary": {
            "total_avi_files": len(avi_paths),
            "verified_clips": len(verified_records),
            "rejected_clips": len(rejected),
            "raw_avi_bytes": raw_avi_bytes,
            "dataset_dir_bytes": _dir_size_bytes(dataset_dir),
            "unique_actors": actor_count,
            "feature_dim": int(feat_rows[0].shape[0]) if feat_rows else 0,
            "class_counts": class_counts,
            "coarse_counts": coarse_counts,
            "skill_counts": skill_counts,
        },
        "rejected": rejected,
        "records": records,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    index_path = out_dir / "index.json"
    index_path.write_text(json.dumps(index_payload, indent=2), encoding="utf-8")

    if feat_rows:
        features_path = out_dir / "features.npz"
        np.savez_compressed(
            features_path,
            X=np.vstack(feat_rows).astype(np.float32),
            ids=np.asarray(feat_ids),
            labels=np.asarray(feat_labels),
            actors=np.asarray(feat_actors),
            coarse_groups=np.asarray(feat_coarse),
            skills=np.asarray(feat_skills),
        )

    return index_payload


def _top_k_accuracy(proba: np.ndarray, class_names: np.ndarray, y_true: np.ndarray, k: int = 3) -> float:
    top_idx = np.argsort(proba, axis=1)[:, -k:]
    hits = [y_true[i] in class_names[top_idx[i]] for i in range(len(y_true))]
    return float(np.mean(hits))


def _evaluate_classifier_loso(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    make_estimator: Any,
    *,
    label_order: tuple[str, ...],
) -> dict[str, Any]:
    """Run strict leave-one-group-out cross-validation with zero cross-group leakage."""
    unique_groups = sorted(set(groups.tolist()))
    if len(unique_groups) < 2:
        raise ValueError(f"At least 2 groups required for LOSO evaluation, got {len(unique_groups)}")

    y_pred_all = np.empty_like(y, dtype=object)
    top3_hits: list[bool] = []
    per_group_acc: list[float] = []

    for held_out in unique_groups:
        test_mask = groups == held_out
        train_mask = ~test_mask
        est = make_estimator()
        est.fit(X[train_mask], y[train_mask])
        preds = est.predict(X[test_mask])
        y_pred_all[test_mask] = preds
        per_group_acc.append(float(np.mean(preds == y[test_mask])))

        if hasattr(est, "predict_proba"):
            proba = est.predict_proba(X[test_mask])
            classes = est.classes_
            k = min(3, len(classes))
            top_idx = np.argsort(proba, axis=1)[:, -k:]
            for idx_row, truth in zip(top_idx, y[test_mask]):
                top3_hits.append(bool(truth in classes[idx_row]))
        elif hasattr(est, "decision_function"):
            scores = est.decision_function(X[test_mask])
            classes = est.classes_
            if scores.ndim == 2:
                k = min(3, len(classes))
                top_idx = np.argsort(scores, axis=1)[:, -k:]
                for idx_row, truth in zip(top_idx, y[test_mask]):
                    top3_hits.append(bool(truth in classes[idx_row]))

    labels_present = [lbl for lbl in label_order if lbl in set(y.tolist())]
    cm = confusion_matrix(y, y_pred_all, labels=labels_present)
    per_class: dict[str, dict[str, Any]] = {}
    for i, lbl in enumerate(labels_present):
        support = int(cm[i].sum())
        correct = int(cm[i, i])
        pred_total = int(cm[:, i].sum())
        rec = correct / support if support > 0 else 0.0
        prec = correct / pred_total if pred_total > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[lbl] = {
            "support": support,
            "accuracy": round(rec, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }

    # Find top confusion pairs (off-diagonal).
    confusions = []
    for i, true_lbl in enumerate(labels_present):
        for j, pred_lbl in enumerate(labels_present):
            if i != j and cm[i, j] > 0:
                confusions.append((int(cm[i, j]), true_lbl, pred_lbl))
    confusions.sort(reverse=True)

    return {
        "n_samples": int(len(y)),
        "n_groups": len(unique_groups),
        "accuracy": round(float(accuracy_score(y, y_pred_all)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y, y_pred_all)), 4),
        "macro_f1": round(float(f1_score(y, y_pred_all, average="macro", zero_division=0)), 4),
        "group_mean_accuracy": round(float(np.mean(per_group_acc)), 4),
        "top3_accuracy": round(float(np.mean(top3_hits)), 4) if top3_hits else None,
        "per_class": per_class,
        "top_confusions": [
            {"count": c, "true": t, "pred": p} for c, t, p in confusions[:8]
        ],
        "y_pred": y_pred_all,
    }


def _majority_loso(y: np.ndarray, groups: np.ndarray) -> dict[str, Any]:
    unique_groups = sorted(set(groups.tolist()))
    preds = np.empty_like(y, dtype=object)
    for held_out in unique_groups:
        test_mask = groups == held_out
        train_labels = y[~test_mask]
        mode_lbl = Counter(train_labels.tolist()).most_common(1)[0][0]
        preds[test_mask] = mode_lbl
    return {
        "accuracy": round(float(accuracy_score(y, preds)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y, preds)), 4),
        "macro_f1": round(float(f1_score(y, preds, average="macro", zero_division=0)), 4),
    }


def evaluate_and_train(
    index_path: Path = DEFAULT_DATA_DIR / "index.json",
    features_path: Path = DEFAULT_DATA_DIR / "features.npz",
    *,
    model_out: Path = DEFAULT_DATA_DIR / "baseline_model.joblib",
    report_out: Path = DEFAULT_DATA_DIR / "evaluation.json",
) -> dict[str, Any]:
    """Evaluate baseline stroke classifiers under subject-grouped LOSO CV and save best model."""
    index_payload = json.loads(Path(index_path).read_text(encoding="utf-8"))
    verified_ids = {r["id"] for r in index_payload.get("records", []) if r.get("verified")}
    if not verified_ids:
        raise ValueError("No verified records found in index")

    npz = np.load(features_path, allow_pickle=False)
    ids = npz["ids"]
    keep_mask = np.asarray([str(cid) in verified_ids for cid in ids], dtype=bool)
    X = npz["X"][keep_mask].astype(np.float64)
    y = npz["labels"][keep_mask]
    actors = npz["actors"][keep_mask]
    coarse = npz["coarse_groups"][keep_mask]
    skills = npz["skills"][keep_mask]

    if X.shape[0] == 0 or not np.all(np.isfinite(X)):
        raise ValueError("Feature matrix is empty or contains non-finite values")

    majority = _majority_loso(y, actors)

    candidates = {
        "logreg_l2": lambda: make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, random_state=42),
        ),
        "linear_svm": lambda: make_pipeline(
            StandardScaler(),
            LinearSVC(C=0.05, max_iter=5000, random_state=42),
        ),
        "pca_rbf_svm": lambda: make_pipeline(
            StandardScaler(),
            PCA(n_components=min(80, X.shape[1], max(2, X.shape[0] - 20)), random_state=42),
            SVC(C=3.0, kernel="rbf", random_state=42),
        ),
    }

    results: dict[str, dict[str, Any]] = {}
    best_name = ""
    best_acc = -1.0
    best_preds: np.ndarray | None = None

    for name, factory in candidates.items():
        res = _evaluate_classifier_loso(X, y, actors, factory, label_order=CLASS_LABELS)
        preds = res.pop("y_pred")
        coarse_pred = np.asarray([CLASS_BY_FOLDER[lbl].coarse_group for lbl in preds])
        res["derived_coarse_5class_accuracy"] = round(float(accuracy_score(coarse, coarse_pred)), 4)

        beg_mask = skills == "beginner"
        exp_mask = skills == "expert"
        res["skill_breakdown"] = {
            "beginner_accuracy": round(float(accuracy_score(y[beg_mask], preds[beg_mask])), 4) if beg_mask.any() else None,
            "expert_accuracy": round(float(accuracy_score(y[exp_mask], preds[exp_mask])), 4) if exp_mask.any() else None,
        }
        results[name] = res
        if res["accuracy"] > best_acc:
            best_acc = res["accuracy"]
            best_name = name
            best_preds = preds

    assert best_preds is not None
    coarse_direct = _evaluate_classifier_loso(
        X, coarse, actors, candidates[best_name], label_order=COARSE_GROUPS
    )
    coarse_direct.pop("y_pred")

    final_model = candidates[best_name]()
    final_model.fit(X, y)

    model_out = Path(model_out)
    model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "version": 1,
            "dataset": "THETIS-VIDEO_Skelet3D",
            "terms": USAGE_TERMS,
            "model_name": best_name,
            "classes": CLASS_LABELS,
            "feature_dim": int(X.shape[1]),
            "pipeline": final_model,
        },
        model_out,
    )

    report = {
        "version": 1,
        "evaluation": "leave_one_subject_out_55fold",
        "n_clips": int(X.shape[0]),
        "n_subjects": len(set(actors.tolist())),
        "feature_dim": int(X.shape[1]),
        "terms": USAGE_TERMS,
        "majority_baseline": majority,
        "selected_model": best_name,
        "models": results,
        "coarse_5class_direct": coarse_direct,
        "model_path": str(model_out),
    }

    report_out = Path(report_out)
    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def predict_clip(model_path: Path, video_path: Path) -> dict[str, Any]:
    """Predict THETIS stroke class and mapped tennis-pov attributes for a Skelet3D clip."""
    bundle = joblib.load(model_path)
    stats_dict, feat_vec = extract_clip_analysis(Path(video_path))
    if not stats_dict.get("verified") or feat_vec is None:
        raise ValueError(f"Unusable clip {video_path}: {stats_dict.get('error')}")
    pipeline = bundle["pipeline"]
    X_in = feat_vec.reshape(1, -1).astype(np.float64)
    pred = str(pipeline.predict(X_in)[0])
    spec = CLASS_BY_FOLDER[pred]
    out: dict[str, Any] = {
        "label": pred,
        "hand": spec.hand,
        "kind": spec.kind,
        "twoHanded": spec.two_handed,
        "coarseGroup": spec.coarse_group,
        "stats": stats_dict,
    }
    if hasattr(pipeline, "predict_proba"):
        probs = pipeline.predict_proba(X_in)[0]
        top3 = np.argsort(probs)[::-1][:3]
        out["top3"] = [
            {"label": str(pipeline.classes_[i]), "prob": round(float(probs[i]), 4)} for i in top3
        ]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_acq = sub.add_parser("acquire")
    p_acq.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)

    p_idx = sub.add_parser("index")
    p_idx.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p_idx.add_argument("--skip-sha", action="store_true")

    p_trn = sub.add_parser("train")
    p_trn.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)

    p_run = sub.add_parser("run")
    p_run.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)

    p_pred = sub.add_parser("predict")
    p_pred.add_argument("model", type=Path)
    p_pred.add_argument("video", type=Path)

    args = parser.parse_args()
    if args.cmd == "acquire":
        res = acquire(args.data_dir / "dataset")
        print(json.dumps(res, indent=2))
    elif args.cmd == "index":
        res = build_index(args.data_dir / "dataset", args.data_dir, verify_blob_sha=not args.skip_sha)
        print(json.dumps(res["summary"], indent=2))
    elif args.cmd == "train":
        res = evaluate_and_train(
            args.data_dir / "index.json",
            args.data_dir / "features.npz",
            model_out=args.data_dir / "baseline_model.joblib",
            report_out=args.data_dir / "evaluation.json",
        )
        print(json.dumps({k: v for k, v in res.items() if k != "terms"}, indent=2))
    elif args.cmd == "run":
        acq = acquire(args.data_dir / "dataset")
        idx = build_index(args.data_dir / "dataset", args.data_dir)
        ev = evaluate_and_train(
            args.data_dir / "index.json",
            args.data_dir / "features.npz",
            model_out=args.data_dir / "baseline_model.joblib",
            report_out=args.data_dir / "evaluation.json",
        )
        print(json.dumps({"acquire": acq, "summary": idx["summary"], "selected_model": ev["selected_model"], "models": ev["models"], "coarse_5class_direct": ev["coarse_5class_direct"]}, indent=2))
    else:
        print(json.dumps(predict_clip(args.model, args.video), indent=2))


if __name__ == "__main__":
    main()
