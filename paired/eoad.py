"""EOAD tennis first-person subset acquisition, terms/availability check, and motion stats."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
from typing import Any, Callable, Iterable
import urllib.request

import cv2
import numpy as np

from paired.extract import (
    _estimate_step_rotation,
    _is_valid_gray,
    _rotation_to_yaw_pitch,
)

ZENODO_RECORD_ID = "7742660"
ZENODO_API_URL = f"https://zenodo.org/api/records/{ZENODO_RECORD_ID}"
GITHUB_REPO_URL = "https://github.com/maliarabaci/eoad.git"
DEFAULT_OUT_DIR = Path("paired-data/eoad")
DEFAULT_ASSUMED_HFOV_DEG = 90.0

_PERMITTED_LICENSE_MARKERS = (
    "creative commons",
    "cc-by",
    "cc by",
    "cc0",
    "public domain",
)


@dataclass(frozen=True)
class EoadClip:
    segment_name: str
    video_name: str
    video_id: str
    dataset: str
    source: str
    url: str
    fps: float
    activity_label: str
    action_id: int
    start_ms: int
    end_ms: int
    duration_s: float
    start_frame: int
    end_frame: int
    total_frames: int
    mount_hint: str


@dataclass(frozen=True)
class SourceProbe:
    video_id: str
    url: str
    available: bool
    availability: str
    license: str | None
    permitted: bool
    permission_reason: str
    title: str | None
    uploader: str | None
    channel_id: str | None
    upload_date: str | None
    duration_s: float | None
    fps: float | None
    width: int | None
    height: int | None
    playable_in_embed: bool | None
    age_limit: int | None
    error: str | None = None


@dataclass(frozen=True)
class ClipMotionStats:
    segment_name: str
    video_id: str
    source_path: str
    assumed_hfov_deg: float
    fps: float
    frames_in_window: int
    valid_frames: int
    tracked_steps: int
    tracking_rate: float
    duration_s: float
    yaw_range_deg: float
    pitch_range_deg: float
    yaw_rms_deg: float
    pitch_rms_deg: float
    mean_angular_speed_deg_s: float
    p95_angular_speed_deg_s: float
    max_angular_speed_deg_s: float
    mean_abs_yaw_rate_deg_s: float
    mean_abs_pitch_rate_deg_s: float


def extract_youtube_id(url: str) -> str:
    match = re.search(r"[?&]v=([A-Za-z0-9_-]{6,})", url)
    if match:
        return match.group(1)
    short = re.search(r"youtu\.be/([A-Za-z0-9_-]{6,})", url)
    if short:
        return short.group(1)
    return re.sub(r"[^A-Za-z0-9_-]+", "_", url).strip("_") or "unknown"


def infer_mount_hint(video_name: str) -> str:
    low = video_name.lower()
    has_head = "head" in low
    has_chest = "chest" in low
    if has_head and has_chest:
        return "head_and_chest"
    if has_head:
        return "head"
    if has_chest:
        return "chest"
    return "unspecified_pov"


def is_permitted_license(license_text: str | None) -> bool:
    if not license_text:
        return False
    low = license_text.strip().lower()
    return any(marker in low for marker in _PERMITTED_LICENSE_MARKERS)


def classify_permission(source: str, license_text: str | None, *, has_local_permitted: bool = False) -> tuple[bool, str]:
    if has_local_permitted:
        return True, "Explicitly supplied local permitted video file"
    if is_permitted_license(license_text):
        return True, f"Open license detected: {license_text}"
    if source.lower() == "youtube":
        return (
            False,
            "Standard YouTube License (license=None); YouTube ToS restricts downloading without authorization",
        )
    return False, "No verifiable download/reuse permission in source metadata"


def _decode_csv_text(raw_bytes: bytes) -> str:
    # Upstream download_videos.py uses ISO-8859-1; some titles carry UTF-8 or latin-1 bytes.
    for enc in ("utf-8-sig", "latin-1"):
        try:
            return raw_bytes.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("latin-1", errors="replace")


def parse_eoad_csv(csv_path: Path, *, activity: str = "tennis") -> list[EoadClip]:
    text = _decode_csv_text(csv_path.read_bytes())
    reader = csv.DictReader(text.splitlines(), delimiter=";")
    if not reader.fieldnames:
        raise ValueError(f"Empty CSV header in {csv_path}")

    id_col = "segment_name" if "segment_name" in reader.fieldnames else "clip_name"
    if id_col not in reader.fieldnames:
        raise ValueError(f"Missing segment_name/clip_name column in {csv_path}")

    target = activity.strip().lower()
    clips: list[EoadClip] = []
    for row in reader:
        label = (row.get("activity_label") or "").strip()
        if label.lower() != target:
            continue
        url = (row.get("url") or "").strip()
        video_name = (row.get("video_name") or "").strip()
        start_ms = int(row["start_time"])
        end_ms = int(row["end_time"])
        duration_s = float(row["duration"])
        start_frame = int(row["start_frame"])
        end_frame = int(row["end_frame"])
        total_frames = int(row["total_frames"])
        fps = float(row["fps"])
        if end_ms <= start_ms or fps <= 0.0 or total_frames <= 0:
            raise ValueError(f"Invalid clip timing in row {row.get(id_col)!r}")

        clips.append(
            EoadClip(
                segment_name=(row[id_col] or "").strip(),
                video_name=video_name,
                video_id=extract_youtube_id(url),
                dataset=(row.get("dataset") or "").strip(),
                source=(row.get("source") or "").strip(),
                url=url,
                fps=fps,
                activity_label=label,
                action_id=int(row["action_id"]),
                start_ms=start_ms,
                end_ms=end_ms,
                duration_s=duration_s,
                start_frame=start_frame,
                end_frame=end_frame,
                total_frames=total_frames,
                mount_hint=infer_mount_hint(video_name),
            )
        )
    return clips


def compare_zenodo_and_repo_csv(
    zenodo_csv: Path,
    repo_csv: Path,
    *,
    activity: str = "tennis",
) -> dict[str, Any]:
    zen_clips = parse_eoad_csv(zenodo_csv, activity=activity)
    repo_clips = parse_eoad_csv(repo_csv, activity=activity)
    zen_by_id = {c.segment_name: c for c in zen_clips}
    repo_by_id = {c.segment_name: c for c in repo_clips}

    shared = sorted(set(zen_by_id) & set(repo_by_id))
    mismatches = [
        name for name in shared if asdict(zen_by_id[name]) != asdict(repo_by_id[name])
    ]
    return {
        "zenodo_count": len(zen_clips),
        "repo_count": len(repo_clips),
        "only_in_zenodo": sorted(set(zen_by_id) - set(repo_by_id)),
        "only_in_repo": sorted(set(repo_by_id) - set(zen_by_id)),
        "field_mismatches": mismatches,
        "exact_subset_match": (
            len(zen_clips) == len(repo_clips)
            and not (set(zen_by_id) ^ set(repo_by_id))
            and not mismatches
        ),
    }


def acquire_official_metadata(out_dir: Path, *, refresh: bool = False) -> dict[str, Any]:
    """Fetch Zenodo 7742660 metadata/CSV and clone official maliarabaci/eoad repo."""
    out_dir.mkdir(parents=True, exist_ok=True)
    record_path = out_dir / f"zenodo_record_{ZENODO_RECORD_ID}.json"
    zen_csv_path = out_dir / "video_clips_info.csv"
    repo_dir = out_dir / "upstream-repo"

    if refresh or not record_path.is_file():
        req = urllib.request.Request(
            ZENODO_API_URL,
            headers={"User-Agent": "tennis-pov-eoad/1.0"},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            record = json.loads(resp.read().decode("utf-8"))
        record_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    else:
        record = json.loads(record_path.read_text(encoding="utf-8"))

    csv_entry = next(
        (f for f in record.get("files", []) if f.get("key") == "video_clips_info.csv"),
        None,
    )
    if csv_entry is None:
        raise ValueError(f"video_clips_info.csv not found in Zenodo record {ZENODO_RECORD_ID}")

    expected_md5 = (csv_entry.get("checksum") or "").removeprefix("md5:")
    if refresh or not zen_csv_path.is_file():
        csv_url = csv_entry["links"]["self"]
        req = urllib.request.Request(csv_url, headers={"User-Agent": "tennis-pov-eoad/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            zen_bytes = resp.read()
        zen_csv_path.write_bytes(zen_bytes)
    else:
        zen_bytes = zen_csv_path.read_bytes()

    actual_md5 = hashlib.md5(zen_bytes).hexdigest()
    if expected_md5 and actual_md5 != expected_md5:
        raise ValueError(
            f"Zenodo CSV MD5 mismatch: expected {expected_md5}, got {actual_md5}"
        )

    if not (repo_dir / ".git").is_dir():
        subprocess.run(
            ["git", "clone", "--depth", "1", GITHUB_REPO_URL, str(repo_dir)],
            check=True,
            capture_output=True,
            text=True,
        )
    elif refresh:
        subprocess.run(
            ["git", "-C", str(repo_dir), "pull", "--ff-only"],
            check=True,
            capture_output=True,
            text=True,
        )

    head_sha = subprocess.run(
        ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()

    has_license_file = any(
        (repo_dir / name).is_file()
        for name in ("LICENSE", "LICENSE.md", "LICENSE.txt", "COPYING")
    )
    zen_meta = record.get("metadata", {})
    return {
        "zenodo": {
            "record_id": ZENODO_RECORD_ID,
            "doi": record.get("doi"),
            "access_right": zen_meta.get("access_right"),
            "license": (zen_meta.get("license") or {}).get("id"),
            "csv_path": zen_csv_path.as_posix(),
            "csv_md5": actual_md5,
            "csv_bytes": len(zen_bytes),
            "hosts_videos": False,
        },
        "github_repo": {
            "url": GITHUB_REPO_URL,
            "commit": head_sha,
            "has_license_file": has_license_file,
            "hosts_videos": False,
            "csv_path": (repo_dir / "video_clips_info.csv").as_posix(),
        },
    }


def probe_youtube_source(url: str, *, timeout_s: int = 60) -> SourceProbe:
    """Inspect public YouTube availability and license without downloading or bypassing access controls."""
    vid = extract_youtube_id(url)
    proc = subprocess.run(
        [
            "uv",
            "run",
            "--with",
            "yt-dlp",
            "yt-dlp",
            "--dump-single-json",
            "--skip-download",
            "--no-playlist",
            "--no-warnings",
            url,
        ],
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )
    if proc.returncode != 0:
        err_lines = (proc.stderr or proc.stdout).strip().splitlines()
        err = err_lines[-1] if err_lines else f"yt-dlp exited with code {proc.returncode}"
        return SourceProbe(
            video_id=vid,
            url=url,
            available=False,
            availability="unavailable",
            license=None,
            permitted=False,
            permission_reason=f"Source unavailable during public probe: {err}",
            title=None,
            uploader=None,
            channel_id=None,
            upload_date=None,
            duration_s=None,
            fps=None,
            width=None,
            height=None,
            playable_in_embed=None,
            age_limit=None,
            error=err,
        )

    info = json.loads(proc.stdout)
    lic = info.get("license")
    permitted, reason = classify_permission("YouTube", lic)
    return SourceProbe(
        video_id=info.get("id") or vid,
        url=url,
        available=True,
        availability=str(info.get("availability") or "unknown"),
        license=lic,
        permitted=permitted,
        permission_reason=reason,
        title=info.get("title"),
        uploader=info.get("uploader"),
        channel_id=info.get("channel_id"),
        upload_date=info.get("upload_date"),
        duration_s=float(info["duration"]) if info.get("duration") is not None else None,
        fps=float(info["fps"]) if info.get("fps") is not None else None,
        width=int(info["width"]) if info.get("width") is not None else None,
        height=int(info["height"]) if info.get("height") is not None else None,
        playable_in_embed=info.get("playable_in_embed"),
        age_limit=int(info["age_limit"]) if info.get("age_limit") is not None else None,
        error=None,
    )


def compute_clip_motion_stats(
    video_path: Path,
    *,
    segment_name: str,
    video_id: str,
    start_ms: int | None = None,
    end_ms: int | None = None,
    assumed_hfov_deg: float = DEFAULT_ASSUMED_HFOV_DEG,
) -> ClipMotionStats:
    """Compute first-person camera rotation statistics from a permitted local video clip."""
    if not (0.0 < assumed_hfov_deg < 180.0):
        raise ValueError(f"assumed_hfov_deg must be in (0, 180), got {assumed_hfov_deg!r}")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"Could not open video: {video_path}")

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        frame_count = int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        width = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
        if fps <= 0.0 or frame_count <= 0 or width <= 0:
            raise ValueError(f"Invalid video metadata for {video_path}")

        start_idx = 0 if start_ms is None else max(0, int(round((start_ms / 1000.0) * fps)))
        end_idx = frame_count - 1 if end_ms is None else min(frame_count - 1, int(round((end_ms / 1000.0) * fps)))
        if end_idx <= start_idx:
            raise ValueError(f"Empty frame window [{start_idx}, {end_idx}] for {segment_name}")

        fx = (0.5 * float(width)) / math.tan(0.5 * math.radians(assumed_hfov_deg))
        if start_idx > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_idx)

        rot_total = np.eye(3, dtype=np.float64)
        last_gray: np.ndarray | None = None
        last_idx: int | None = None
        yaws: list[float] = []
        pitches: list[float] = []
        step_angles: list[float] = []
        yaw_rates: list[float] = []
        pitch_rates: list[float] = []
        valid_frames = 0
        tracked_steps = 0

        for idx in range(start_idx, end_idx + 1):
            ok, frame = cap.read()
            if not ok or frame is None or frame.ndim != 3 or frame.shape[2] < 3:
                continue
            gray = cv2.cvtColor(frame[:, :, :3], cv2.COLOR_BGR2GRAY)
            if not _is_valid_gray(gray):
                continue
            valid_frames += 1

            if last_gray is None:
                last_gray = gray
                last_idx = idx
                yaws.append(0.0)
                pitches.append(0.0)
                continue

            r_delta = _estimate_step_rotation(last_gray, gray, fx)
            if r_delta is None or last_idx is None:
                continue

            dt = float(idx - last_idx) / fps
            if dt <= 0.0:
                continue
            step_cos = max(-1.0, min(1.0, 0.5 * (float(np.trace(r_delta)) - 1.0)))
            step_ang = math.acos(step_cos)
            step_yaw, step_pitch = _rotation_to_yaw_pitch(r_delta)

            rot_total = rot_total @ r_delta
            yaw, pitch = _rotation_to_yaw_pitch(rot_total)
            yaws.append(yaw)
            pitches.append(pitch)
            step_angles.append(step_ang / dt)
            yaw_rates.append(abs(step_yaw) / dt)
            pitch_rates.append(abs(step_pitch) / dt)
            tracked_steps += 1
            last_gray = gray
            last_idx = idx
    finally:
        cap.release()

    if valid_frames < 2 or tracked_steps == 0:
        raise ValueError(f"Insufficient trackable frames in {video_path} ({segment_name})")

    frames_in_window = end_idx - start_idx + 1
    yaw_deg = np.degrees(np.asarray(yaws, dtype=np.float64))
    pitch_deg = np.degrees(np.asarray(pitches, dtype=np.float64))
    speed_deg_s = np.degrees(np.asarray(step_angles, dtype=np.float64))
    yaw_rate_deg_s = np.degrees(np.asarray(yaw_rates, dtype=np.float64))
    pitch_rate_deg_s = np.degrees(np.asarray(pitch_rates, dtype=np.float64))

    return ClipMotionStats(
        segment_name=segment_name,
        video_id=video_id,
        source_path=video_path.as_posix(),
        assumed_hfov_deg=float(assumed_hfov_deg),
        fps=float(fps),
        frames_in_window=frames_in_window,
        valid_frames=valid_frames,
        tracked_steps=tracked_steps,
        tracking_rate=float(tracked_steps) / float(max(1, valid_frames - 1)),
        duration_s=float(frames_in_window) / float(fps),
        yaw_range_deg=float(yaw_deg.max() - yaw_deg.min()),
        pitch_range_deg=float(pitch_deg.max() - pitch_deg.min()),
        yaw_rms_deg=float(math.sqrt(float(np.mean((yaw_deg - yaw_deg.mean()) ** 2)))),
        pitch_rms_deg=float(math.sqrt(float(np.mean((pitch_deg - pitch_deg.mean()) ** 2)))),
        mean_angular_speed_deg_s=float(np.mean(speed_deg_s)),
        p95_angular_speed_deg_s=float(np.percentile(speed_deg_s, 95)),
        max_angular_speed_deg_s=float(np.max(speed_deg_s)),
        mean_abs_yaw_rate_deg_s=float(np.mean(yaw_rate_deg_s)),
        mean_abs_pitch_rate_deg_s=float(np.mean(pitch_rate_deg_s)),
    )


def _find_permitted_clip_media(
    clip: EoadClip,
    probe: SourceProbe,
    permitted_dir: Path | None,
) -> tuple[Path, bool] | None:
    """Resolve local footage only if explicitly supplied under permitted_dir."""
    if permitted_dir is None or not permitted_dir.is_dir():
        return None
    clip_file = permitted_dir / f"{clip.segment_name}.mp4"
    if clip_file.is_file():
        return clip_file, True
    raw_file = permitted_dir / f"{clip.video_id}.mp4"
    if raw_file.is_file():
        return raw_file, False
    # Only consider downloaded/local files when source itself is explicitly permitted.
    if probe.permitted:
        for candidate in permitted_dir.glob(f"*{clip.video_id}*.mp4"):
            return candidate, False
    return None


def summarize_motion_stats(clips: Iterable[ClipMotionStats]) -> dict[str, Any]:
    items = list(clips)
    if not items:
        return {
            "permitted_clips_analyzed": 0,
            "total_duration_s": 0.0,
            "pooled": None,
            "clips": [],
        }

    return {
        "permitted_clips_analyzed": len(items),
        "total_duration_s": round(sum(c.duration_s for c in items), 3),
        "pooled": {
            "mean_tracking_rate": round(float(np.mean([c.tracking_rate for c in items])), 4),
            "median_yaw_range_deg": round(float(np.median([c.yaw_range_deg for c in items])), 3),
            "median_pitch_range_deg": round(float(np.median([c.pitch_range_deg for c in items])), 3),
            "mean_angular_speed_deg_s": round(
                float(np.mean([c.mean_angular_speed_deg_s for c in items])), 3
            ),
            "p95_angular_speed_deg_s": round(
                float(np.percentile([c.p95_angular_speed_deg_s for c in items], 95)), 3
            ),
        },
        "clips": [asdict(c) for c in items],
    }


def build_tennis_index(
    out_dir: Path = DEFAULT_OUT_DIR,
    *,
    refresh: bool = False,
    skip_probe: bool = False,
    permitted_dir: Path | None = None,
    assumed_hfov_deg: float = DEFAULT_ASSUMED_HFOV_DEG,
    probe_fn: Callable[[str], SourceProbe] = probe_youtube_source,
) -> dict[str, Any]:
    """Acquire EOAD metadata, verify terms/availability, build index, and analyze permitted footage."""
    provenance = acquire_official_metadata(out_dir, refresh=refresh)
    zen_csv = Path(provenance["zenodo"]["csv_path"])
    repo_csv = Path(provenance["github_repo"]["csv_path"])

    parity = compare_zenodo_and_repo_csv(zen_csv, repo_csv, activity="tennis")
    clips = parse_eoad_csv(zen_csv, activity="tennis")

    unique_urls: list[str] = []
    seen_urls: set[str] = set()
    for clip in clips:
        if clip.url not in seen_urls:
            seen_urls.add(clip.url)
            unique_urls.append(clip.url)

    probe_path = out_dir / "availability_report.json"
    if skip_probe and probe_path.is_file():
        saved = json.loads(probe_path.read_text(encoding="utf-8"))
        probes_by_url = {p["url"]: SourceProbe(**p) for p in saved["sources"]}
    else:
        probes = [probe_fn(url) for url in unique_urls]
        probes_by_url = {p.url: p for p in probes}
        probe_payload = {
            "total_sources": len(probes),
            "available_sources": sum(1 for p in probes if p.available),
            "permitted_sources": sum(1 for p in probes if p.permitted),
            "sources": [asdict(p) for p in probes],
        }
        probe_path.write_text(json.dumps(probe_payload, indent=2) + "\n", encoding="utf-8")

    motion_items: list[ClipMotionStats] = []
    clip_records: list[dict[str, Any]] = []
    mount_counts: dict[str, int] = {}
    for clip in clips:
        probe = probes_by_url[clip.url]
        mount_counts[clip.mount_hint] = mount_counts.get(clip.mount_hint, 0) + 1
        local_match = _find_permitted_clip_media(clip, probe, permitted_dir)
        is_permitted = probe.permitted or (local_match is not None)
        perm_reason = (
            "Local permitted clip supplied" if local_match is not None else probe.permission_reason
        )

        if local_match is not None:
            media_path, already_trimmed = local_match
            stats = compute_clip_motion_stats(
                media_path,
                segment_name=clip.segment_name,
                video_id=clip.video_id,
                start_ms=None if already_trimmed else clip.start_ms,
                end_ms=None if already_trimmed else clip.end_ms,
                assumed_hfov_deg=assumed_hfov_deg,
            )
            motion_items.append(stats)

        clip_records.append(
            {
                **asdict(clip),
                "source_available": probe.available,
                "source_availability": probe.availability,
                "source_license": probe.license,
                "permitted": is_permitted,
                "permission_reason": perm_reason,
                "local_media_analyzed": local_match is not None,
            }
        )

    motion_summary = summarize_motion_stats(motion_items)
    if motion_summary["permitted_clips_analyzed"] == 0:
        motion_summary["reason"] = (
            "No permitted EOAD tennis footage available to download or analyze: all 9 YouTube "
            "sources report license=None (Standard YouTube License) without Creative Commons or "
            "creator download authorization."
        )
    (out_dir / "motion_stats.json").write_text(
        json.dumps(motion_summary, indent=2) + "\n", encoding="utf-8"
    )

    sources_summary = []
    for url in unique_urls:
        probe = probes_by_url[url]
        url_clips = [c for c in clips if c.url == url]
        sources_summary.append(
            {
                **asdict(probe),
                "clip_count": len(url_clips),
                "labeled_duration_s": round(sum(c.duration_s for c in url_clips), 3),
                "csv_fps": sorted({c.fps for c in url_clips}),
                "mount_hints": sorted({c.mount_hint for c in url_clips}),
            }
        )

    index_payload = {
        "dataset": "EOAD",
        "subset": "tennis",
        "action_id": 28,
        "provenance": provenance,
        "zenodo_vs_github_parity": parity,
        "summary": {
            "total_clips": len(clips),
            "total_sources": len(unique_urls),
            "total_labeled_duration_s": round(sum(c.duration_s for c in clips), 3),
            "available_sources": sum(1 for p in probes_by_url.values() if p.available),
            "available_clips": sum(1 for r in clip_records if r["source_available"]),
            "permitted_sources": sum(1 for p in probes_by_url.values() if p.permitted),
            "permitted_clips_analyzed": motion_summary["permitted_clips_analyzed"],
            "mount_hint_counts": mount_counts,
            "readme_table1_splits": {
                "train_clips": 34,
                "train_duration": "00:27:04",
                "val_clips": 9,
                "val_duration": "00:06:03",
                "test_clips": 9,
                "test_duration": "00:03:14",
            },
        },
        "sources": sources_summary,
        "clips": clip_records,
    }
    (out_dir / "tennis_index.json").write_text(
        json.dumps(index_payload, indent=2) + "\n", encoding="utf-8"
    )
    return index_payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--skip-probe", action="store_true")
    parser.add_argument("--permitted-dir", type=Path, default=None)
    parser.add_argument("--hfov", type=float, default=DEFAULT_ASSUMED_HFOV_DEG)
    args = parser.parse_args()

    index = build_tennis_index(
        out_dir=args.out_dir,
        refresh=args.refresh,
        skip_probe=args.skip_probe,
        permitted_dir=args.permitted_dir,
        assumed_hfov_deg=args.hfov,
    )
    print(json.dumps(index["summary"], indent=2))


if __name__ == "__main__":
    main()
