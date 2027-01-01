"""Extract quality-controlled shoulder, elbow, and wrist poses from external elevated clips.

Reads references/catalog.js, excludes held-out ao-* (Melbourne) and low-confidence
entries, tracks the hitting player by court side while rejecting stationary officials
and ball kids via motion + court priors, estimates metric scale and ground height
from body proportions and head/feet geometry, resolves L/R flips, rejects outliers,
and writes references/poses.json.

Usage:
  uv run --with opencv-python --with scipy --with ultralytics python analysis/reference_poses.py
"""

import argparse
import json
import math
import os
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.signal import savgol_filter
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parents[1]
CATALOG_PATH = REPO_ROOT / "references" / "catalog.js"
DEFAULT_OUT_PATH = REPO_ROOT / "references" / "poses.json"

# COCO indices 5..10: left_shoulder, right_shoulder, left_elbow, right_elbow, left_wrist, right_wrist
JOINTS = ("ls", "rs", "le", "re", "lw", "rw")
COCO_SLICE = slice(5, 11)
SWAP_LR = (1, 0, 3, 2, 5, 4)
SIDE_RIGHT_SIGN = {"near": 1.0, "far": -1.0}
OUT_ORDER = (("rw", 5), ("lw", 4), ("re", 3), ("le", 2), ("rs", 1), ("ls", 0))

# Anthropometric & QC thresholds (metres)
NOMINAL_EYE_TO_ANKLE_M = 1.53
NOMINAL_TORSO_M = 0.50
NOMINAL_LEG_M = 0.81
NOMINAL_UPPER_ARM_M = 0.295
NOMINAL_FOREARM_M = 0.265
NOMINAL_ANKLE_ABOVE_COURT_M = 0.07
NOMINAL_SHOULDER_H_M = 1.33
NOMINAL_HIP_H_M = 0.92

SPIKE_ERR_THRESH = (0.18, 0.18, 0.26, 0.26, 0.36, 0.36)
SPIKE_STEP_THRESH = (0.13, 0.13, 0.20, 0.20, 0.28, 0.28)
MAX_UPPER_ARM_M = 0.46
MAX_FOREARM_M = 0.44
MAX_ARM_REACH_M = 0.80
MAX_GAP_FILL_S = 0.13
MIN_JOINT_CONF = 0.20

# Side-aware discovery tile definitions in normalized frame coordinates (rx0, ry0, rx1, ry1)
DISCOVERY_TILES = {
    "far": [
        (0.14, 0.02, 0.52, 0.46),
        (0.32, 0.02, 0.68, 0.46),
        (0.48, 0.02, 0.86, 0.46),
    ],
    "near": [
        (0.00, 0.20, 0.62, 1.00),
        (0.38, 0.20, 1.00, 1.00),
    ],
}


def resolve_model_path() -> str:
    """Locate cached yolo11s-pose.pt weights from env or repo."""
    env_val = os.environ.get("YOLO_POSE_MODEL")
    if env_val:
        if not os.path.exists(env_val):
            raise FileNotFoundError(f"YOLO_POSE_MODEL not found: {env_val}")
        return env_val
    repo_cand = REPO_ROOT / "analysis" / "yolo11s-pose.pt"
    if repo_cand.is_file():
        return str(repo_cand)
    raise FileNotFoundError("Missing yolo11s-pose.pt weights")


def load_catalog(catalog_path: Path = CATALOG_PATH) -> tuple[list[dict], list[dict]]:
    """Parse references/catalog.js and split included external elevated clips from exclusions."""
    raw = catalog_path.read_text(encoding="utf-8")
    prefix = "window.STROKES = "
    if prefix not in raw:
        raise ValueError(f"Unexpected catalog format in {catalog_path}")
    payload = raw.split(prefix, 1)[1].strip().rstrip(";")
    entries = json.loads(payload)

    selected, excluded = [], []
    for item in entries:
        cid = item["id"]
        if cid.startswith("ao-"):
            excluded.append({"id": cid, "reason": "melbourne_held_out"})
            continue
        if item.get("confidence") == "low":
            excluded.append({"id": cid, "reason": "low_confidence"})
            continue
        if item.get("angle", "elevated-baseline") != "elevated-baseline":
            excluded.append({"id": cid, "reason": f"non_elevated_angle:{item.get('angle')}"})
            continue
        selected.append(item)
    return selected, excluded


def resolve_two_handed(item: dict) -> bool:
    """Resolve twoHanded boolean from catalog metadata, matching src/armPose.js conventions."""
    if isinstance(item.get("twoHanded"), bool):
        return item["twoHanded"]
    hand = item.get("hand", "forehand")
    kind = item.get("kind", "ground")
    notes = (item.get("notes") or "").lower()
    if hand != "backhand":
        return False
    if "one-handed" in notes:
        return False
    if kind in ("ground", "lob"):
        return True
    return False


def load_clip_window(clip_path: Path, contact_s: float) -> tuple[int, int, float, list[dict]]:
    """Read frames spanning [-0.5, +0.5] relative to contact plus small context margin."""
    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open clip: {clip_path}")
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    margin_s = 0.08
    f_start = max(0, int(math.floor((contact_s - 0.5 - margin_s) * fps)))
    f_end = min(n_total - 1, int(math.ceil((contact_s + 0.5 + margin_s) * fps)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f_start)

    frames = []
    for f in range(f_start, f_end + 1):
        ok, bgr = cap.read()
        if not ok:
            break
        t_rel = f / fps - contact_s
        frames.append({
            "f": f,
            "t": t_rel,
            "in_window": (-0.5005 <= t_rel <= 0.5005),
            "bgr": bgr,
        })
    cap.release()
    if not frames:
        raise RuntimeError(f"No frames read in window for {clip_path}")
    return w, h, fps, frames


def compute_motion_maps(frames: list[dict]) -> tuple[list[np.ndarray], list[tuple[float, float]], tuple[int, int]]:
    """Compute camera-stabilized foreground motion maps against clip temporal median."""
    mw, mh = 320, 180
    mid_bgr = frames[len(frames) // 2]["bgr"]
    g_mid = cv2.resize(cv2.cvtColor(mid_bgr, cv2.COLOR_BGR2GRAY), (mw, mh)).astype(np.float32)

    aligned = []
    shifts = []
    for item in frames:
        g = cv2.resize(cv2.cvtColor(item["bgr"], cv2.COLOR_BGR2GRAY), (mw, mh)).astype(np.float32)
        (dx, dy), _ = cv2.phaseCorrelate(g_mid, g)
        if math.hypot(dx, dy) > 0.75:
            mat = np.float32([[1.0, 0.0, -dx], [0.0, 1.0, -dy]])
            ga = cv2.warpAffine(g, mat, (mw, mh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        else:
            ga = g
            dx, dy = 0.0, 0.0
        aligned.append(ga)
        shifts.append((dx, dy))

    bg = np.median(np.stack(aligned, axis=0), axis=0)
    diffs = [np.abs(ga - bg) for ga in aligned]
    return diffs, shifts, (mw, mh)


def box_iou(a: np.ndarray, b: np.ndarray) -> float:
    x0 = max(float(a[0]), float(b[0]))
    y0 = max(float(a[1]), float(b[1]))
    x1 = min(float(a[2]), float(b[2]))
    y1 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, float(a[2] - a[0]) * float(a[3] - a[1]))
    area_b = max(1e-6, float(b[2] - b[0]) * float(b[3] - b[1]))
    return inter / (area_a + area_b - inter)


def nms_detections(dets: list[dict], iou_thresh: float = 0.45) -> list[dict]:
    """Deduplicate overlapping tile detections by score, preferring unclipped boxes."""
    ordered = sorted(dets, key=lambda d: d["conf"] * (0.5 if d["edge_clipped"] else 1.0), reverse=True)
    kept = []
    for d in ordered:
        if any(box_iou(d["box"], k["box"]) >= iou_thresh for k in kept):
            continue
        kept.append(d)
    return kept


def motion_in_box(
    diff: np.ndarray, shift: tuple[float, float], mw: int, mh: int, w: int, h: int, box: np.ndarray
) -> float:
    bx0 = max(0, min(mw - 1, int(box[0] / w * mw + shift[0])))
    bx1 = max(bx0 + 1, min(mw, int(box[2] / w * mw + shift[0])))
    by0 = max(0, min(mh - 1, int(box[1] / h * mh + shift[1])))
    by1 = max(by0 + 1, min(mh, int(box[3] / h * mh + shift[1])))
    patch = diff[by0:by1, bx0:bx1]
    return float(np.mean(patch > 14.0)) if patch.size else 0.0


def run_discovery_on_frame(
    model: YOLO,
    fr: np.ndarray,
    side: str,
    diff: np.ndarray,
    shift: tuple[float, float],
    mw: int,
    mh: int,
) -> list[dict]:
    """Run upscaled side-aware tile crops on one discovery frame."""
    h, w = fr.shape[:2]
    tiles = DISCOVERY_TILES[side]
    crops, meta = [], []
    for rx0, ry0, rx1, ry1 in tiles:
        x0, y0 = int(round(rx0 * w)), int(round(ry0 * h))
        x1, y1 = int(round(rx1 * w)), int(round(ry1 * h))
        tile_h = max(1, y1 - y0)
        sc = float(np.clip(580.0 / tile_h, 1.5, 4.0)) if side == "far" else float(np.clip(640.0 / tile_h, 1.2, 2.2))
        up = cv2.resize(fr[y0:y1, x0:x1], (0, 0), fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC)
        crops.append(up)
        meta.append((x0, y0, x1, y1, sc))

    results = model(crops, imgsz=640, conf=0.06, verbose=False)
    dets = []
    for res, (x0, y0, x1, y1, sc) in zip(results, meta):
        if res.boxes is None or res.keypoints is None or len(res.boxes) == 0:
            continue
        boxes = res.boxes.xyxy.cpu().numpy() / sc + np.array([x0, y0, x0, y0])
        confs = res.boxes.conf.cpu().numpy()
        kpts = res.keypoints.xy.cpu().numpy() / sc + np.array([x0, y0])
        kconfs = res.keypoints.conf.cpu().numpy()
        for b, c, kp, kc in zip(boxes, confs, kpts, kconfs):
            bh = float(b[3] - b[1])
            if bh < 0.04 * h:
                continue
            # Flag boxes touching internal crop boundary (likely a near-side player poking into far crop)
            edge_clipped = (side == "far" and b[3] >= y1 - 4.0) or (side == "near" and b[1] <= y0 + 4.0)
            mot = motion_in_box(diff, shift, mw, mh, w, h, b)
            dets.append({
                "box": b,
                "conf": float(c),
                "kpts": kp,
                "kconfs": kc,
                "mot": mot,
                "edge_clipped": bool(edge_clipped),
            })
    return nms_detections(dets)


def build_and_score_tracks(
    disc_indices: list[int],
    disc_dets: list[list[dict]],
    side: str,
    w: int,
    h: int,
) -> list[dict] | None:
    """Link discovery detections into tracks, reject static officials, and pick the side player."""
    tracks: list[list[tuple[int, dict]]] = []
    for step_i, dets in enumerate(disc_dets):
        used_tracks = set()
        # Sort by motion * conf so moving players link cleanly first
        ordered = sorted(dets, key=lambda d: (d["mot"] + 0.02) * d["conf"], reverse=True)
        for d in ordered:
            cx, cy = 0.5 * (d["box"][0] + d["box"][2]), 0.5 * (d["box"][1] + d["box"][3])
            bh = float(d["box"][3] - d["box"][1])
            best_ti, best_cost = None, 1e9
            for ti, tr in enumerate(tracks):
                if ti in used_tracks:
                    continue
                last_step, last_d = tr[-1]
                if step_i - last_step > 3:
                    continue
                lcx = 0.5 * (last_d["box"][0] + last_d["box"][2])
                lcy = 0.5 * (last_d["box"][1] + last_d["box"][3])
                lbh = float(last_d["box"][3] - last_d["box"][1])
                if max(bh, lbh) / max(1e-3, min(bh, lbh)) > 1.8:
                    continue
                dist = math.hypot(cx - lcx, cy - lcy) / max(bh, lbh, 20.0)
                iou = box_iou(d["box"], last_d["box"])
                if iou > 0.12 or dist < 1.35 * max(1, step_i - last_step):
                    cost = dist - 0.5 * iou
                    if cost < best_cost:
                        best_cost = cost
                        best_ti = ti
            if best_ti is not None:
                tracks[best_ti].append((step_i, d))
                used_tracks.add(best_ti)
            else:
                tracks.append([(step_i, d)])

    best_track, best_score = None, -1e9
    n_disc = len(disc_indices)

    for tr in tracks:
        if len(tr) < 2 and n_disc >= 3:
            continue
        boxes = np.array([d["box"] for _, d in tr])
        confs = np.array([d["conf"] for _, d in tr])
        mots = np.array([d["mot"] for _, d in tr])
        clipped_frac = float(np.mean([d["edge_clipped"] for _, d in tr]))

        cxs = 0.5 * (boxes[:, 0] + boxes[:, 2]) / w
        cys = 0.5 * (boxes[:, 1] + boxes[:, 3]) / h
        y_bots = boxes[:, 3] / h
        bhs = (boxes[:, 3] - boxes[:, 1]) / h

        med_cx = float(np.median(cxs))
        med_yb = float(np.median(y_bots))
        med_bh = float(np.median(bhs))

        # Side geometry filters
        if side == "far":
            if med_yb > 0.455 or med_bh > 0.25 or med_bh < 0.045:
                continue
            if clipped_frac > 0.55 and med_yb > 0.40:
                continue
            if med_cx < 0.15 or med_cx > 0.85:
                continue
        else:
            if med_yb < 0.42 or med_bh < 0.065 or med_bh > 0.52:
                continue
            if clipped_frac > 0.65 and med_yb < 0.50:
                continue

        # Compute body + wrist motion to reject static officials / umpires / ball kids
        center_travel = float(math.hypot(np.ptp(cxs) * w, np.ptp(cys) * h) / max(med_bh * h, 15.0))
        wrist_rels = []
        for _, d in tr:
            kp, kc = d["kpts"], d["kconfs"]
            sh = [kp[k] for k in (5, 6) if kc[k] > 0.2]
            if not sh:
                continue
            sh_m = np.mean(sh, axis=0)
            for wk in (9, 10):
                if kc[wk] > 0.2:
                    wrist_rels.append((wk, (kp[wk] - sh_m) / max(med_bh * h, 15.0)))
        wrist_travel = 0.0
        for wk in (9, 10):
            pts = np.array([v for k, v in wrist_rels if k == wk])
            if len(pts) >= 2:
                wrist_travel = max(wrist_travel, float(math.hypot(np.ptp(pts[:, 0]), np.ptp(pts[:, 1]))))

        mean_mot = float(np.mean(mots))
        # Static person guard: chair umpires, line judges, seated ball kids barely move
        if mean_mot < 0.045 and center_travel < 0.10 and wrist_travel < 0.18:
            continue

        # Spatial court prior (discourages sideline officials & far back-wall judges unless clearly active)
        prior = 1.0
        if side == "far":
            if med_yb < 0.09:
                prior *= 0.45
            if med_cx < 0.22 or med_cx > 0.78:
                prior *= 0.45
            if clipped_frac > 0.0:
                prior *= max(0.25, 1.0 - clipped_frac)
        else:
            if (med_cx < 0.16 or med_cx > 0.84) and float(np.median(cys)) < 0.56:
                prior *= 0.25  # chair umpire / net ball-kid zone
            if med_yb < 0.46:
                prior *= 0.65

        cov = len(tr) / max(1, n_disc)
        motion_score = 2.6 * mean_mot + 0.9 * min(wrist_travel, 1.6) + 0.7 * min(center_travel, 1.6)
        score = motion_score * (0.45 + 0.55 * cov) * prior * (0.5 + 0.5 * float(np.mean(confs)))
        if score > best_score:
            best_score = score
            best_track = tr

    if best_track is None:
        return None
    return [{"idx": disc_indices[step_i], "det": d} for step_i, d in best_track]


def interpolate_anchors(n_frames: int, track: list[dict]) -> list[tuple[float, float, float, float]]:
    """Interpolate (cx, cy, bw, bh) anchor boxes across all frames in window."""
    idxs = np.array([item["idx"] for item in track], dtype=np.float64)
    boxes = np.array([item["det"]["box"] for item in track], dtype=np.float64)
    cxs = 0.5 * (boxes[:, 0] + boxes[:, 2])
    cys = 0.5 * (boxes[:, 1] + boxes[:, 3])
    bws = boxes[:, 2] - boxes[:, 0]
    bhs = boxes[:, 3] - boxes[:, 1]

    all_i = np.arange(n_frames, dtype=np.float64)
    icx = np.interp(all_i, idxs, cxs)
    icy = np.interp(all_i, idxs, cys)
    ibw = np.interp(all_i, idxs, bws)
    ibh = np.interp(all_i, idxs, bhs)
    return [(float(icx[i]), float(icy[i]), float(ibw[i]), float(ibh[i])) for i in range(n_frames)]


def select_crop_candidate(
    res,
    x0: int,
    y0: int,
    scale: float,
    pred_cx: float,
    pred_cy: float,
    pred_bh: float,
    diff: np.ndarray,
    shift: tuple[float, float],
    mw: int,
    mh: int,
    w: int,
    h: int,
) -> dict | None:
    """Select detection inside tight crop matching predicted player size, center, and motion."""
    if res.boxes is None or res.keypoints is None or len(res.boxes) == 0:
        return None
    boxes = res.boxes.xyxy.cpu().numpy() / scale + np.array([x0, y0, x0, y0])
    confs = res.boxes.conf.cpu().numpy()
    kpts = res.keypoints.xy.cpu().numpy() / scale + np.array([x0, y0])
    kconfs = res.keypoints.conf.cpu().numpy()

    best_i, best_score = None, -1e9
    for i, b in enumerate(boxes):
        bh = float(b[3] - b[1])
        if not (0.45 * pred_bh <= bh <= 1.95 * pred_bh):
            continue
        bcx = 0.5 * (b[0] + b[2])
        bcy = 0.5 * (b[1] + b[3])
        dist = math.hypot(bcx - pred_cx, bcy - pred_cy) / max(pred_bh, 20.0)
        if dist > 0.90:
            continue
        mot = motion_in_box(diff, shift, mw, mh, w, h, b)
        # Heavily penalize stationary bystanders/officials inside the crop
        mot_penalty = -1.8 if mot < 0.035 else 0.0
        score = float(confs[i]) + 1.4 * mot + mot_penalty - 1.25 * dist - 0.45 * abs(bh - pred_bh) / max(pred_bh, 20.0)
        if score > best_score:
            best_score = score
            best_i = i

    if best_i is None:
        return None
    return {
        "box": boxes[best_i],
        "conf": float(confs[best_i]),
        "kpts": kpts[best_i],
        "kconfs": kconfs[best_i],
        "mot": motion_in_box(diff, shift, mw, mh, w, h, boxes[best_i]),
    }


def track_dense_poses(
    model: YOLO,
    frames: list[dict],
    side: str,
    diffs: list[np.ndarray],
    shifts: list[tuple[float, float]],
    mw: int,
    mh: int,
    w: int,
    h: int,
) -> tuple[list[dict | None], str | None]:
    """Run two-stage discovery + tight upscaled crop tracking across all frames in window."""
    n = len(frames)
    disc_indices = np.linspace(0, n - 1, min(7, n), dtype=int).tolist()
    disc_dets = [
        run_discovery_on_frame(model, frames[i]["bgr"], side, diffs[i], shifts[i], mw, mh)
        for i in disc_indices
    ]
    track = build_and_score_tracks(disc_indices, disc_dets, side, w, h)
    if track is None:
        return [None] * n, "no_active_player_track"

    anchors = interpolate_anchors(n, track)
    raw_dets: list[dict | None] = [None] * n

    # Pass 1: batched tight crops around interpolated anchor
    crops, meta = [], []
    for i, fr_item in enumerate(frames):
        cx, cy, bw, bh = anchors[i]
        pad_x = max(45.0, 1.15 * bh)
        pad_top = max(25.0, 0.55 * bh)
        pad_bot = max(25.0, 0.35 * bh)
        x0 = max(0, int(round(cx - 0.5 * bw - pad_x)))
        x1 = min(w, int(round(cx + 0.5 * bw + pad_x)))
        y0 = max(0, int(round(cy - 0.5 * bh - pad_top)))
        y1 = min(h, int(round(cy + 0.5 * bh + pad_bot)))
        sc = float(np.clip(240.0 / max(bh, 20.0), 1.5, 6.0))
        up = cv2.resize(fr_item["bgr"][y0:y1, x0:x1], (0, 0), fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC)
        crops.append(up)
        meta.append((i, x0, y0, sc, cx, cy, bh))
        if len(crops) == 32 or i == n - 1:
            results = model(crops, imgsz=384, conf=0.05, verbose=False)
            for res, (ii, cx0, cy0, sc_, pcx, pcy, pbh) in zip(results, meta):
                raw_dets[ii] = select_crop_candidate(
                    res, cx0, cy0, sc_, pcx, pcy, pbh, diffs[ii], shifts[ii], mw, mh, w, h
                )
            crops, meta = [], []

    # Reject pass-1 jumps onto background officials/judges by temporal box continuity
    hit_indices = [i for i, d in enumerate(raw_dets) if d is not None]
    if len(hit_indices) >= 5:
        cys = np.array([0.5 * (raw_dets[i]["box"][1] + raw_dets[i]["box"][3]) for i in hit_indices])
        cxs = np.array([0.5 * (raw_dets[i]["box"][0] + raw_dets[i]["box"][2]) for i in hit_indices])
        bhs = np.array([raw_dets[i]["box"][3] - raw_dets[i]["box"][1] for i in hit_indices])
        med_bh = float(np.median(bhs))
        win_r = max(2, len(hit_indices) // 6)
        for k, i in enumerate(hit_indices):
            lo, hi = max(0, k - win_r), min(len(hit_indices), k + win_r + 1)
            loc_cx = float(np.median(cxs[lo:hi]))
            loc_cy = float(np.median(cys[lo:hi]))
            if math.hypot(cxs[k] - loc_cx, cys[k] - loc_cy) > 0.55 * med_bh or (
                raw_dets[i]["mot"] < 0.03 and abs(cys[k] - loc_cy) > 0.25 * med_bh
            ):
                raw_dets[i] = None

    # Update anchors with clean pass-1 hits for second-pass rescue on missed frames
    hit_anchors = [
        {
            "idx": i,
            "det": {"box": d["box"]},
        }
        for i, d in enumerate(raw_dets)
        if d is not None
    ]
    if hit_anchors:
        anchors = interpolate_anchors(n, hit_anchors)

    missed = [i for i, d in enumerate(raw_dets) if d is None]
    for i in missed:
        cx, cy, bw, bh = anchors[i]
        for px_m, pt_m, imgsz, cth in ((1.45, 0.65, 256, 0.02), (1.30, 0.55, 448, 0.015)):
            pad_x = max(55.0, px_m * bh)
            pad_top = max(30.0, pt_m * bh)
            pad_bot = max(30.0, 0.40 * bh)
            x0 = max(0, int(round(cx - 0.5 * bw - pad_x)))
            x1 = min(w, int(round(cx + 0.5 * bw + pad_x)))
            y0 = max(0, int(round(cy - 0.5 * bh - pad_top)))
            y1 = min(h, int(round(cy + 0.5 * bh + pad_bot)))
            sc = float(np.clip(240.0 / max(bh, 20.0), 1.5, 6.0))
            up = cv2.resize(frames[i]["bgr"][y0:y1, x0:x1], (0, 0), fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC)
            res = model(up, imgsz=imgsz, conf=cth, verbose=False)[0]
            det = select_crop_candidate(res, x0, y0, sc, cx, cy, bh, diffs[i], shifts[i], mw, mh, w, h)
            if det is not None and (det["mot"] >= 0.03 or math.hypot(0.5*(det["box"][0]+det["box"][2])-cx, 0.5*(det["box"][1]+det["box"][3])-cy) < 0.30*bh):
                raw_dets[i] = det
                break

    return raw_dets, None


def estimate_eye_x_series(raw_dets: list[dict | None]) -> np.ndarray:
    """Estimate smooth image eye X per frame from head keypoints with shoulder-midpoint fallback."""
    n = len(raw_dets)
    eye_x = np.full(n, np.nan, dtype=np.float64)
    offsets = []

    for i, d in enumerate(raw_dets):
        if d is None:
            continue
        kp, kc = d["kpts"], d["kconfs"]
        sh_pts = [kp[k, 0] for k in (5, 6) if kc[k] >= 0.25]
        sh_x = float(np.mean(sh_pts)) if sh_pts else None

        # Prefer eyes + nose; fall back to ears (common when near player faces away)
        primary = [(kp[k, 0], kc[k]) for k in (0, 1, 2) if kc[k] >= 0.25]
        if not primary:
            primary = [(kp[k, 0], kc[k]) for k in (3, 4) if kc[k] >= 0.25]
        if primary:
            wsum = sum(c for _, c in primary)
            ex = sum(x * c for x, c in primary) / wsum
            eye_x[i] = ex
            if sh_x is not None:
                offsets.append(ex - sh_x)

    med_off = float(np.median(offsets)) if offsets else 0.0
    for i, d in enumerate(raw_dets):
        if np.isnan(eye_x[i]) and d is not None:
            kp, kc = d["kpts"], d["kconfs"]
            sh_pts = [kp[k, 0] for k in (5, 6) if kc[k] >= 0.25]
            if sh_pts:
                eye_x[i] = float(np.mean(sh_pts)) + med_off
            else:
                eye_x[i] = 0.5 * (d["box"][0] + d["box"][2])

    valid_idx = np.where(~np.isnan(eye_x))[0]
    if len(valid_idx) == 0:
        return np.zeros(n, dtype=np.float64)
    filled = np.interp(np.arange(n), valid_idx, eye_x[valid_idx])
    if n >= 5:
        win = min(n if n % 2 == 1 else n - 1, 7)
        if win >= 5:
            filled = savgol_filter(filled, win, 2)
    return filled


def estimate_scale_and_ground(
    raw_dets: list[dict | None], fps: float, h: int, kind: str
) -> tuple[float | None, np.ndarray | None, dict]:
    """Estimate metres-per-pixel scale and per-frame court floor Y from body and head/feet."""
    n = len(raw_dets)
    ea_samples, torso_samples, leg_samples, uarm_samples, farm_samples = [], [], [], [], []
    raw_ground = np.full(n, np.nan, dtype=np.float64)
    ank_ys = np.full(n, np.nan, dtype=np.float64)
    sh_ys = np.full(n, np.nan, dtype=np.float64)
    hip_ys = np.full(n, np.nan, dtype=np.float64)
    eye_ys = np.full(n, np.nan, dtype=np.float64)

    for i, d in enumerate(raw_dets):
        if d is None:
            continue
        kp, kc = d["kpts"], d["kconfs"]
        head_pts = [kp[k, 1] for k in (0, 1, 2, 3, 4) if kc[k] >= 0.25]
        sh_pts = [kp[k] for k in (5, 6) if kc[k] >= 0.25]
        hip_pts = [kp[k] for k in (11, 12) if kc[k] >= 0.25]
        ank_pts = [kp[k, 1] for k in (15, 16) if kc[k] >= 0.25]

        if head_pts:
            eye_ys[i] = float(np.mean(head_pts))
        if sh_pts:
            sh_mid = np.mean(sh_pts, axis=0)
            sh_ys[i] = float(sh_mid[1])
        if hip_pts:
            hip_mid = np.mean(hip_pts, axis=0)
            hip_ys[i] = float(hip_mid[1])
        if sh_pts and hip_pts:
            torso_samples.append(float(np.linalg.norm(hip_mid - sh_mid)))

        # Unclipped ankles: require ankle comfortably inside bottom edge of frame
        unclipped_ank = [y for y in ank_pts if y < h - 6.0]
        if unclipped_ank:
            ay = float(max(unclipped_ank))
            ank_ys[i] = ay
            if not np.isnan(eye_ys[i]) and ay > eye_ys[i] + 10.0:
                ea_samples.append(ay - eye_ys[i])

        for h_k, kn_k, a_k in ((11, 13, 15), (12, 14, 16)):
            if kc[h_k] >= 0.30 and kc[kn_k] >= 0.30 and kc[a_k] >= 0.30 and kp[a_k, 1] < h - 6.0:
                l_px = float(np.linalg.norm(kp[kn_k] - kp[h_k]) + np.linalg.norm(kp[a_k] - kp[kn_k]))
                leg_samples.append(l_px)

        for s_k, e_k, w_k in ((5, 7, 9), (6, 8, 10)):
            if kc[s_k] >= 0.35 and kc[e_k] >= 0.35:
                uarm_samples.append(float(np.linalg.norm(kp[e_k] - kp[s_k])))
            if kc[e_k] >= 0.35 and kc[w_k] >= 0.35:
                farm_samples.append(float(np.linalg.norm(kp[w_k] - kp[e_k])))

    cues = []
    if len(ea_samples) >= 3:
        # 80th percentile captures upright athletic stance without noise inflation
        ea_px = float(np.percentile(ea_samples, 80))
        cues.append(("ea80", NOMINAL_EYE_TO_ANKLE_M / max(ea_px, 12.0), 2.0))
    if len(torso_samples) >= 3:
        t_px = float(np.percentile(torso_samples, 65))
        cues.append(("torso65", NOMINAL_TORSO_M / max(t_px, 6.0), 1.5))
    if len(leg_samples) >= 3:
        l_px = float(np.percentile(leg_samples, 75))
        cues.append(("leg75", NOMINAL_LEG_M / max(l_px, 8.0), 1.3))
    if len(uarm_samples) >= 3:
        u_px = float(np.percentile(uarm_samples, 75))
        cues.append(("uarm75", NOMINAL_UPPER_ARM_M / max(u_px, 4.0), 1.0))
    if len(farm_samples) >= 3:
        f_px = float(np.percentile(farm_samples, 75))
        cues.append(("farm75", NOMINAL_FOREARM_M / max(f_px, 4.0), 0.8))

    if not cues:
        return None, None, {"cues": []}

    vals = np.array([v for _, v, _ in cues], dtype=np.float64)
    wts = np.array([wt for _, _, wt in cues], dtype=np.float64)
    med0 = float(np.median(vals))
    inliers = np.abs(vals - med0) <= 0.35 * med0
    if np.any(inliers):
        m_per_px = float(np.sum(vals[inliers] * wts[inliers]) / np.sum(wts[inliers]))
    else:
        m_per_px = med0
    m_per_px = float(np.clip(m_per_px, 0.003, 0.045))

    # Build ground-plane Y(t): use unclipped ankles when available, else hip/shoulder fallback
    ank_idx = np.where(~np.isnan(ank_ys))[0]
    if len(ank_idx) >= 3:
        raw_ank_g = ank_ys + NOMINAL_ANKLE_ABOVE_COURT_M / m_per_px
        # Guard against jumps (serve, overhead, leaping drive): floor stays at local lower envelope
        half_w = max(3, int(round(0.32 * fps)))
        env = np.full(n, np.nan, dtype=np.float64)
        for i in range(n):
            lo, hi = max(0, i - half_w), min(n, i + half_w + 1)
            seg = raw_ank_g[lo:hi]
            seg_v = seg[~np.isnan(seg)]
            if len(seg_v) > 0:
                pct = 90 if kind in ("serve", "overhead") else 75
                env[i] = float(np.percentile(seg_v, pct))
        # Blend grounded segments directly and bridge aerial dips smoothly
        is_grounded = np.zeros(n, dtype=bool)
        jump_tol_px = 0.14 / m_per_px
        for i in ank_idx:
            if env[i] - raw_ank_g[i] <= jump_tol_px:
                is_grounded[i] = True
                raw_ground[i] = raw_ank_g[i]
        grd_idx = np.where(is_grounded)[0]
        if len(grd_idx) >= 2:
            y_ground = np.interp(np.arange(n), grd_idx, raw_ground[grd_idx])
        else:
            y_ground = np.interp(np.arange(n), ank_idx, raw_ank_g[ank_idx])
    else:
        # Clipped-feet fallback: anchor court floor from hip or shoulder height
        fb = np.full(n, np.nan, dtype=np.float64)
        for i in range(n):
            if not np.isnan(hip_ys[i]):
                fb[i] = hip_ys[i] + NOMINAL_HIP_H_M / m_per_px
            elif not np.isnan(sh_ys[i]):
                fb[i] = sh_ys[i] + NOMINAL_SHOULDER_H_M / m_per_px
        fb_idx = np.where(~np.isnan(fb))[0]
        if len(fb_idx) == 0:
            return None, None, {"cues": [(k, round(v, 5)) for k, v, _ in cues]}
        y_ground = np.interp(np.arange(n), fb_idx, fb[fb_idx])

    if n >= 5:
        win = min(n if n % 2 == 1 else n - 1, max(5, int(round(0.24 * fps)) | 1))
        if win >= 5:
            y_ground = savgol_filter(y_ground, win, 2)

    meta = {
        "m_per_px": round(m_per_px, 5),
        "cues": [(k, round(v, 5)) for k, v, _ in cues],
        "ankle_frames": int(len(ank_idx)),
    }
    return m_per_px, y_ground, meta


def solve_flip_dp(ts: np.ndarray, arr: np.ndarray) -> tuple[np.ndarray, int]:
    """Resolve isolated whole-body L/R flips via Viterbi DP while respecting rotated swing poses."""
    n = len(ts)
    if n == 0:
        return arr, 0

    def pose(k: int, state: int) -> np.ndarray:
        return arr[k, SWAP_LR] if state == 1 else arr[k]

    def unary(k: int, state: int) -> float:
        # Trust YOLO's visual L/R labeling unless temporal continuity strongly favors swapping;
        # only softly penalize extreme anti-polarity so coiled serves/backhands do not flip.
        p = pose(k, state)
        cost = 0.12 if state == 1 else 0.0
        if min(p[0, 2], p[1, 2]) >= 0.30:
            sd = p[1, 0] - p[0, 0]
            cost += max(0.0, -sd - 0.18) * 0.45
        return cost

    joint_weights = np.array([1.5, 1.5, 1.0, 1.0, 0.6, 0.6])

    def trans(k0: int, s0: int, k1: int, s1: int) -> float:
        p0, p1 = pose(k0, s0), pose(k1, s1)
        dt_frames = max(1.0, (ts[k1] - ts[k0]) * 30.0)
        cost, wsum = 0.0, 0.0
        for j in range(6):
            w = joint_weights[j] * min(p0[j, 2], p1[j, 2])
            if w < 0.15:
                continue
            d = math.hypot(p1[j, 0] - p0[j, 0], p1[j, 1] - p0[j, 1])
            cost += w * min(d, 0.65)
            wsum += w
        return (cost / max(wsum, 1e-6)) / math.sqrt(dt_frames)

    dp = np.zeros((n, 2), dtype=np.float64)
    bt = np.zeros((n, 2), dtype=np.int32)
    dp[0, 0], dp[0, 1] = unary(0, 0), unary(0, 1)

    for k in range(1, n):
        for s1 in (0, 1):
            u = unary(k, s1)
            c0 = dp[k - 1, 0] + trans(k - 1, 0, k, s1) + u
            c1 = dp[k - 1, 1] + trans(k - 1, 1, k, s1) + u
            if c0 <= c1:
                dp[k, s1], bt[k, s1] = c0, 0
            else:
                dp[k, s1], bt[k, s1] = c1, 1

    states = np.zeros(n, dtype=np.int32)
    states[-1] = int(np.argmin(dp[-1]))
    for k in range(n - 2, -1, -1):
        states[k] = bt[k + 1, states[k + 1]]

    fixed = np.array([pose(k, int(states[k])) for k in range(n)], dtype=np.float64)
    return fixed, int(states.sum())


def reject_spikes_worst_first(grid: np.ndarray, valid: np.ndarray, j: int, max_gap_idx: int) -> int:
    """Iteratively reject isolated trajectory spikes without discarding real fast swing peaks."""
    dropped = 0
    th_hi = SPIKE_ERR_THRESH[j]
    step_min = SPIKE_STEP_THRESH[j]
    while True:
        idxs = np.where(valid[:, j])[0]
        cands = []
        for pk in range(1, len(idxs) - 1):
            i0, i1, i2 = int(idxs[pk - 1]), int(idxs[pk]), int(idxs[pk + 1])
            if i2 - i0 > max_gap_idx:
                continue
            alpha = (i1 - i0) / (i2 - i0)
            pred = grid[i0, j, :2] * (1.0 - alpha) + grid[i2, j, :2] * alpha
            err = math.hypot(grid[i1, j, 0] - pred[0], grid[i1, j, 1] - pred[1])
            d0 = math.hypot(grid[i1, j, 0] - grid[i0, j, 0], grid[i1, j, 1] - grid[i0, j, 1])
            d2 = math.hypot(grid[i1, j, 0] - grid[i2, j, 0], grid[i1, j, 1] - grid[i2, j, 1])
            th = th_hi if grid[i1, j, 2] >= 0.50 else th_hi * 0.82
            if err > th and min(d0, d2) > step_min:
                cands.append((err, i1))
        if not cands:
            break
        cands.sort(reverse=True)
        used = []
        any_dropped = False
        for _, i1 in cands:
            if any(abs(i1 - u) <= 1 for u in used):
                continue
            valid[i1, j] = False
            used.append(i1)
            dropped += 1
            any_dropped = True
        if not any_dropped:
            break
    return dropped


def smooth_preserve_swings(vals: np.ndarray, valid_mask: np.ndarray, confs: np.ndarray, win: int) -> np.ndarray:
    """Smooth jitter with cubic Savitzky-Golay while preserving high-curvature swing peaks."""
    out = vals.copy()
    n = len(valid_mask)
    i = 0
    while i < n:
        if not valid_mask[i]:
            i += 1
            continue
        e = i
        while e < n and valid_mask[e]:
            e += 1
        seg = vals[i:e]
        seg_len = e - i
        if seg_len >= win:
            sg = savgol_filter(seg, win, 3, axis=0)
            dev = np.zeros(seg_len, dtype=np.float64)
            for k in range(1, seg_len - 1):
                mid = 0.5 * (seg[k - 1] + seg[k + 1])
                dev[k] = math.hypot(seg[k, 0] - mid[0], seg[k, 1] - mid[1])
            c_seg = confs[i:e]
            peak_w = np.clip((dev - 0.05) / 0.11, 0.0, 0.85) * np.clip((c_seg - 0.35) / 0.45, 0.0, 1.0)
            out[i:e] = sg * (1.0 - peak_w[:, None]) + seg * peak_w[:, None]
        i = e
    return out


def clean_and_project_clip(
    frames: list[dict],
    raw_dets: list[dict | None],
    side: str,
    kind: str,
    fps: float,
    h: int,
) -> tuple[list[dict], dict]:
    """Project 2D keypoints to player-right metres & court height, QC, fill short gaps, and smooth."""
    n_all = len(frames)
    sign = SIDE_RIGHT_SIGN[side]

    eye_x = estimate_eye_x_series(raw_dets)
    m_per_px, y_ground, scale_meta = estimate_scale_and_ground(raw_dets, fps, h, kind)
    if m_per_px is None or y_ground is None:
        return [], {"status": "scale_failed", **scale_meta}

    det_idxs, ts_list, rows = [], [], []
    for i, d in enumerate(raw_dets):
        if d is None:
            continue
        pts = np.zeros((6, 3), dtype=np.float64)
        for j in range(6):
            uv = d["kpts"][5 + j]
            c = float(d["kconfs"][5 + j])
            r_m = (float(uv[0]) - float(eye_x[i])) * m_per_px * sign
            h_m = (float(y_ground[i]) - float(uv[1])) * m_per_px
            pts[j] = [r_m, h_m, c]
        det_idxs.append(i)
        ts_list.append(frames[i]["t"])
        rows.append(pts)

    if not rows:
        return [], {"status": "no_detections", **scale_meta}

    fixed, n_swapped = solve_flip_dp(np.array(ts_list), np.array(rows))

    max_h_bound = 2.85 if kind in ("serve", "overhead") else 2.25
    grid = np.zeros((n_all, 6, 3), dtype=np.float64)
    valid = np.zeros((n_all, 6), dtype=bool)
    for k, gi in enumerate(det_idxs):
        for j in range(6):
            r, h_m, c = fixed[k, j]
            if c >= MIN_JOINT_CONF and abs(r) <= 1.70 and 0.05 <= h_m <= max_h_bound:
                grid[gi, j] = [r, h_m, c]
                valid[gi, j] = True

    max_gap_idx = max(4, int(round(0.16 * fps)))
    spikes = {JOINTS[j]: reject_spikes_worst_first(grid, valid, j, max_gap_idx) for j in range(6)}

    # Reject 2-4 frame swap plateaus (e.g. brief L/R arm cross) against short-span chords
    plateau_drops = 0
    max_span_s = 0.16
    for j in range(2, 6):
        th_err = 0.38 if j < 4 else 0.44
        th_step = 0.28 if j < 4 else 0.34
        idxs = np.where(valid[:, j])[0]
        n_idx = len(idxs)
        for a in range(n_idx - 2):
            i0 = int(idxs[a])
            if not valid[i0, j]:
                continue
            for b in range(a + 2, min(n_idx, a + 8)):
                i2 = int(idxs[b])
                dt_span = frames[i2]["t"] - frames[i0]["t"]
                if dt_span > max_span_s or dt_span <= 1e-4:
                    break
                # Check if interior points form an excursion block away from the chord i0..i2
                interior = [int(idxs[m]) for m in range(a + 1, b) if valid[int(idxs[m]), j]]
                if not interior:
                    continue
                errs = []
                for im in interior:
                    alpha = (frames[im]["t"] - frames[i0]["t"]) / dt_span
                    pred = grid[i0, j, :2] * (1.0 - alpha) + grid[i2, j, :2] * alpha
                    errs.append(math.hypot(grid[im, j, 0] - pred[0], grid[im, j, 1] - pred[1]))
                d_in = math.hypot(grid[interior[0], j, 0] - grid[i0, j, 0], grid[interior[0], j, 1] - grid[i0, j, 1])
                d_out = math.hypot(grid[i2, j, 0] - grid[interior[-1], j, 0], grid[i2, j, 1] - grid[interior[-1], j, 1])
                if min(errs) > th_err and min(d_in, d_out) > th_step:
                    for im in interior:
                        valid[im, j] = False
                        plateau_drops += 1
                    break

    limb_drops = 0
    for sh, el, wr in ((0, 2, 4), (1, 3, 5)):
        for i in range(n_all):
            if not valid[i, sh]:
                # Drop distal joints when both shoulders are missing (e.g. judge jump or occlusion)
                if not (valid[i, 0] or valid[i, 1]):
                    valid[i, el] = False
                    valid[i, wr] = False
                continue
            if valid[i, el]:
                if math.hypot(grid[i, el, 0] - grid[i, sh, 0], grid[i, el, 1] - grid[i, sh, 1]) > MAX_UPPER_ARM_M:
                    valid[i, el] = False
                    limb_drops += 1
            if valid[i, el] and valid[i, wr]:
                if math.hypot(grid[i, wr, 0] - grid[i, el, 0], grid[i, wr, 1] - grid[i, el, 1]) > MAX_FOREARM_M:
                    valid[i, wr] = False
                    limb_drops += 1
            elif valid[i, wr]:
                if math.hypot(grid[i, wr, 0] - grid[i, sh, 0], grid[i, wr, 1] - grid[i, sh, 1]) > MAX_ARM_REACH_M:
                    valid[i, wr] = False
                    limb_drops += 1

    max_fill_frames = max(2, int(round(MAX_GAP_FILL_S * fps)))
    sg_win = max(5, int(round(0.17 * fps)) | 1)
    if sg_win % 2 == 0:
        sg_win += 1

    filled_valid = valid.copy()
    smoothed_xy = np.zeros((n_all, 6, 2), dtype=np.float64)
    confs_out = grid[:, :, 2].copy()

    for j in range(6):
        idxs = np.where(valid[:, j])[0]
        vals = grid[:, j, :2].copy()
        for k in range(len(idxs) - 1):
            gap = int(idxs[k + 1] - idxs[k] - 1)
            if 1 <= gap <= max_fill_frames:
                for q in range(1, gap + 1):
                    ii = int(idxs[k]) + q
                    alpha = q / (gap + 1)
                    vals[ii] = vals[idxs[k]] * (1.0 - alpha) + vals[idxs[k + 1]] * alpha
                    confs_out[ii, j] = min(confs_out[idxs[k], j], confs_out[idxs[k + 1], j]) * 0.5
                    filled_valid[ii, j] = True
        smoothed_xy[:, j, :] = smooth_preserve_swings(vals, filled_valid[:, j], confs_out[:, j], win=sg_win)

    out_frames = []
    win_indices = [i for i, fr in enumerate(frames) if fr["in_window"]]
    cov_counts = {j: 0 for j in range(6)}
    contact_valid = 0
    contact_total = 0
    contact_shoulder_hs = []

    for i in win_indices:
        t_rel = round(float(frames[i]["t"]), 3)
        if t_rel < -0.5 or t_rel > 0.5:
            t_rel = float(np.clip(t_rel, -0.5, 0.5))
        rec = {"t": t_rel}
        has_both_wrists = filled_valid[i, 4] and filled_valid[i, 5]
        for name, j in OUT_ORDER:
            if filled_valid[i, j]:
                r = round(float(smoothed_xy[i, j, 0]), 3)
                h_m = round(float(np.clip(smoothed_xy[i, j, 1], 0.05, max_h_bound)), 3)
                c = round(float(np.clip(confs_out[i, j], 0.05, 1.0)), 3)
                rec[name] = [r, h_m, c]
                cov_counts[j] += 1
            else:
                rec[name] = [0, 0, 0]
        if abs(t_rel) <= 0.16:
            contact_total += 1
            if has_both_wrists:
                contact_valid += 1
            if filled_valid[i, 0] and filled_valid[i, 1]:
                contact_shoulder_hs.append(0.5 * (rec["rs"][1] + rec["ls"][1]))
        out_frames.append(rec)

    n_win = max(1, len(out_frames))
    joint_cov = {JOINTS[j]: cov_counts[j] / n_win for j in range(6)}
    mean_arm_cov = sum(joint_cov.values()) / 6.0
    contact_wrist_cov = contact_valid / max(1, contact_total)
    contact_sh_h = float(np.median(contact_shoulder_hs)) if contact_shoulder_hs else 0.0
    stats = {
        "status": "ok",
        "n_win": len(out_frames),
        "swapped": n_swapped,
        "limb_drops": limb_drops,
        "plateau_drops": plateau_drops,
        "spikes": spikes,
        "joint_cov": {k: round(v, 3) for k, v in joint_cov.items()},
        "mean_arm_cov": round(mean_arm_cov, 3),
        "contact_wrist_cov": round(contact_wrist_cov, 3),
        "contact_sh_h": round(contact_sh_h, 3),
        **scale_meta,
    }
    return out_frames, stats


def render_qc_overlay(
    frames: list[dict],
    raw_dets: list[dict | None],
    out_frames: list[dict],
    item: dict,
    out_path: Path,
) -> None:
    """Save a 5-panel contact-window overlay strip (t=-0.4,-0.2,0,+0.2,+0.4) for visual QC."""
    targets = [-0.4, -0.2, 0.0, 0.2, 0.4]
    panels = []
    for tgt in targets:
        best_i = min(range(len(frames)), key=lambda i: abs(frames[i]["t"] - tgt))
        img = frames[best_i]["bgr"].copy()
        d = raw_dets[best_i]
        h, w = img.shape[:2]
        if d is not None:
            b = d["box"].astype(int)
            cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), (0, 255, 0), 2)
            for j in range(5, 11):
                if d["kconfs"][j] >= MIN_JOINT_CONF:
                    pt = (int(round(d["kpts"][j, 0])), int(round(d["kpts"][j, 1])))
                    color = (0, 255, 255) if j in (9, 10) else (255, 180, 0)
                    cv2.circle(img, pt, 4, color, -1)
        pose_rec = min(out_frames, key=lambda r: abs(r["t"] - frames[best_i]["t"])) if out_frames else None
        lbl = f"{item['id']} t={frames[best_i]['t']:+.2f}"
        if pose_rec and pose_rec["rw"][2] > 0:
            lbl += f" rw=({pose_rec['rw'][0]:+.2f},{pose_rec['rw'][1]:.2f})"
        cv2.putText(img, lbl, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        panels.append(cv2.resize(img, (480, 270)))
    strip = np.hstack(panels)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), strip)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    parser.add_argument("--limit", type=int, default=0, help="Optional clip limit for quick test runs")
    parser.add_argument("--qc-dir", type=Path, default=None, help="Optional dir to save visual QC strips")
    parser.add_argument("--min-cov", type=float, default=0.70, help="Minimum mean arm coverage to accept clip")
    parser.add_argument("--min-contact-cov", type=float, default=0.65, help="Minimum both-wrist coverage near contact")
    args = parser.parse_args()

    model_path = resolve_model_path()
    selected, catalog_excluded = load_catalog()
    if args.limit > 0:
        selected = selected[: args.limit]

    print(f"Loaded YOLO pose: {model_path}")
    print(f"Catalog selected: {len(selected)} clips (catalog excluded: {len(catalog_excluded)})")

    model = YOLO(model_path)
    poses_out = []
    unreliable = []
    t0 = time.monotonic()

    for idx, item in enumerate(selected, 1):
        cid = item["id"]
        clip_path = REPO_ROOT / "references" / item["clip"]
        w, h, fps, frames = load_clip_window(clip_path, float(item["contact"]))
        diffs, shifts, (mw, mh) = compute_motion_maps(frames)
        raw_dets, track_err = track_dense_poses(model, frames, item["side"], diffs, shifts, mw, mh, w, h)

        if track_err is not None:
            unreliable.append({"id": cid, "reason": track_err})
            print(f"[{idx:02d}/{len(selected)}] EXCLUDE {cid:36s} {track_err}")
            continue

        out_frames, stats = clean_and_project_clip(frames, raw_dets, item["side"], item["kind"], fps, h)
        qc_fail = None
        if stats["status"] != "ok":
            qc_fail = stats["status"]
        elif stats["mean_arm_cov"] < args.min_cov:
            qc_fail = f"low_arm_cov({stats['mean_arm_cov']:.2f})"
        elif stats["contact_wrist_cov"] < args.min_contact_cov:
            qc_fail = f"contact_occlusion(contact_w_cov={stats['contact_wrist_cov']:.2f})"
        elif item["kind"] != "volley" and stats["contact_sh_h"] < 0.72:
            qc_fail = f"implausible_contact_shoulder_h({stats['contact_sh_h']:.2f}m)"

        if qc_fail is not None:
            unreliable.append({"id": cid, "reason": qc_fail, "stats": stats})
            print(f"[{idx:02d}/{len(selected)}] EXCLUDE {cid:36s} {qc_fail}")
            if args.qc_dir:
                render_qc_overlay(frames, raw_dets, out_frames, item, args.qc_dir / f"excluded_{cid}.jpg")
            continue

        record = {
            "id": cid,
            "source": item["source"],
            "side": item["side"],
            "kind": item["kind"],
            "hand": item["hand"],
            "twoHanded": resolve_two_handed(item),
            "frames": out_frames,
        }
        poses_out.append(record)

        if args.qc_dir and (idx <= 8 or item["side"] == "far" or stats["mean_arm_cov"] < 0.75):
            render_qc_overlay(frames, raw_dets, out_frames, item, args.qc_dir / f"ok_{cid}.jpg")

        print(
            f"[{idx:02d}/{len(selected)}] OK      {cid:36s} {item['side']:4s} {item['kind']:8s} "
            f"n={stats['n_win']:2d} cov={stats['mean_arm_cov']*100:5.1f}% "
            f"(rw={stats['joint_cov']['rw']*100:4.0f}% lw={stats['joint_cov']['lw']*100:4.0f}%) "
            f"scale={stats['m_per_px']:.4f} flip={stats['swapped']}"
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(poses_out, separators=(",", ":")), encoding="utf-8")

    elapsed = time.monotonic() - t0
    print(f"\nDone in {elapsed:.1f}s -> {args.out} ({args.out.stat().st_size} bytes)")
    print(f"Accepted: {len(poses_out)}/{len(selected)} | Excluded/Unreliable: {len(unreliable)}")
    if unreliable:
        print("Unreliable details:")
        for u in unreliable:
            print(f"  - {u['id']}: {u['reason']}")


if __name__ == "__main__":
    main()
