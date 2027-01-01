"""Private Tennis-MoCap BVH verification and stroke trajectory reference extraction.

Supports loading `jdpulgarin/Tennis-MoCap` from a private directory under
`paired-data/mocap/`, verifying its CC BY-SA 3.0 Unported license and citation
terms, running vectorized BVH forward kinematics, detecting and quality-gating
individual stroke windows, projecting trajectories into tennis-pov's shoulder-
centered `[right, height]` / `[right, height, forward]` coordinates, and
validating biomechanical invariants and alignment against `stroke-model.json`.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MOCAP_DIR = REPO_ROOT / "paired-data" / "mocap"
DEFAULT_STROKE_MODEL_PATH = REPO_ROOT / "stroke-model.json"

LICENSE_INFO: dict[str, Any] = {
    "dataset": "jdpulgarin/Tennis-MoCap",
    "license_name": "Creative Commons Attribution-ShareAlike 3.0 Unported",
    "spdx_id": "CC-BY-SA-3.0",
    "license_url": "https://creativecommons.org/licenses/by-sa/3.0/",
    "citation": (
        "Pulgarin-Giraldo J.D., Alvarez-Meza A.M., Melo-Betancourt L.G., "
        "Ramos-Bermudez S., Castellanos-Dominguez G. A Similarity Indicator for "
        "Differentiating Kinematic Performance Between Qualified Tennis Players. "
        "LNCS 10125, pp. 309-317, 2017."
    ),
    "doi": "10.1007/978-3-319-52277-7_38",
    "permits_extraction": True,
    "requires_attribution": True,
    "share_alike": True,
    "keep_private_unvendored": True,
}

# BVH label code -> (bvh_label, kind, hand, alignment_mode, min_peak_speed_mps)
STROKE_TAXONOMY: dict[int, tuple[str, str, str, str, float]] = {
    0: ("serve", "serve", "forehand", "apex", 3.0),
    1: ("smash", "overhead", "forehand", "apex", 3.0),
    2: ("forehand_groundstroke", "ground", "forehand", "forward_reach", 2.5),
    3: ("forehand_volley", "volley", "forehand", "forward_reach", 2.0),
    4: ("backhand_groundstroke", "ground", "backhand", "forward_reach", 2.4),
    5: ("backhand_volley", "volley", "backhand", "forward_reach", 2.0),
}

# Output joint mapping matching references/poses.json and analysis/train_strokes.py.
POV_JOINT_MAP: tuple[tuple[str, str], ...] = (
    ("rw", "RightWrist"),
    ("lw", "LeftWrist"),
    ("re", "RightElbow"),
    ("le", "LeftElbow"),
    ("rs", "RightShoulder"),
    ("ls", "LeftShoulder"),
)

CANONICAL_TIME_GRID = np.round(np.linspace(-0.5, 0.5, 21), 4)

# Quality-control thresholds (SI units: meters, seconds, m/s).
MIN_WINDOW_MARGIN_S = 0.55
REFRACTORY_S = 0.95
MAX_WRIST_STEP_SPEED_MPS = 22.0
MAX_HIP_STEP_SPEED_MPS = 4.5
MAX_WRIST_MIDPOINT_DEV_M = 0.08
MAX_HIP_MIDPOINT_DEV_M = 0.04
MIN_SHOULDER_WIDTH_M = 0.20
MAX_SHOULDER_WIDTH_M = 0.65
MAX_FOREARM_STD_M = 0.01
TWO_HANDED_WRIST_DIST_M = 0.23
TWO_HANDED_SPEED_RATIO = 0.65


@dataclass(frozen=True)
class MocapRecording:
    filename: str
    bvh_path: Path
    player: str
    high_performance: bool
    performance_tier: int
    male: bool
    stroke_code: int
    bvh_label: str
    kind: str
    hand: str
    alignment_mode: str
    min_peak_speed_mps: float


def verify_license(mocap_dir: str | Path = DEFAULT_MOCAP_DIR) -> dict[str, Any]:
    """Verify Copyright.md and README.md match the expected CC BY-SA 3.0 terms."""
    root = Path(mocap_dir)
    copyright_path = root / "Copyright.md"
    readme_path = root / "README.md"
    if not copyright_path.is_file():
        raise FileNotFoundError(f"Missing license file: {copyright_path}")
    if not readme_path.is_file():
        raise FileNotFoundError(f"Missing README file: {readme_path}")

    c_text = copyright_path.read_text(encoding="utf-8", errors="replace")
    r_text = readme_path.read_text(encoding="utf-8", errors="replace")
    expected_phrase = "Creative Commons Attribution-ShareAlike 3.0 Unported"
    if expected_phrase not in c_text or expected_phrase not in r_text:
        raise ValueError(
            f"Unexpected license text in {copyright_path} or {readme_path}; "
            f"expected {expected_phrase!r}"
        )
    if "10.1007/978-3-319-52277-7_38" not in c_text:
        raise ValueError(f"Expected citation DOI missing in {copyright_path}")

    return {
        **LICENSE_INFO,
        "verified": True,
        "copyright_path": str(copyright_path),
        "readme_path": str(readme_path),
    }


def load_catalog(
    mocap_dir: str | Path = DEFAULT_MOCAP_DIR,
) -> tuple[list[MocapRecording], list[str], list[str]]:
    """Load labels.csv and match entries case-insensitively against data/*.bvh."""
    root = Path(mocap_dir)
    labels_path = root / "labels.csv"
    data_dir = root / "data"
    if not labels_path.is_file():
        raise FileNotFoundError(f"Missing labels.csv: {labels_path}")
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Missing data directory: {data_dir}")

    bvh_by_lower = {p.name.lower(): p for p in sorted(data_dir.glob("*.bvh"))}
    recordings: list[MocapRecording] = []
    missing_from_data: list[str] = []
    seen_lower: set[str] = set()

    with labels_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle, delimiter=";")
        try:
            next(reader)
        except StopIteration as exc:
            raise ValueError(f"Empty labels.csv: {labels_path}") from exc

        for row_idx, row in enumerate(reader, start=2):
            if not row or not any(cell.strip() for cell in row):
                continue
            if len(row) < 5:
                raise ValueError(f"Malformed labels.csv row {row_idx}: {row!r}")
            fname = row[0].strip()
            stroke_code = int(row[4].strip())
            if stroke_code not in STROKE_TAXONOMY:
                raise ValueError(f"Unknown stroke code {stroke_code} at row {row_idx}")

            key = fname.lower()
            seen_lower.add(key)
            bvh_path = bvh_by_lower.get(key)
            if bvh_path is None:
                missing_from_data.append(fname)
                continue

            bvh_label, kind, hand, align_mode, min_spd = STROKE_TAXONOMY[stroke_code]
            player = bvh_path.stem.split("_")[0].strip()
            recordings.append(
                MocapRecording(
                    filename=bvh_path.name,
                    bvh_path=bvh_path,
                    player=player,
                    high_performance=bool(int(row[1].strip())),
                    performance_tier=int(row[2].strip()),
                    male=bool(int(row[3].strip())),
                    stroke_code=stroke_code,
                    bvh_label=bvh_label,
                    kind=kind,
                    hand=hand,
                    alignment_mode=align_mode,
                    min_peak_speed_mps=min_spd,
                )
            )

    unlabeled_files = sorted(
        p.name for lower, p in bvh_by_lower.items() if lower not in seen_lower
    )
    return recordings, missing_from_data, unlabeled_files


def parse_bvh(path: str | Path) -> tuple[list[dict[str, Any]], float, np.ndarray]:
    """Parse a BVH hierarchy and motion table into (nodes, frame_time_s, channels)."""
    bvh_path = Path(path)
    lines = bvh_path.read_text(encoding="utf-8", errors="replace").splitlines()
    try:
        motion_idx = lines.index("MOTION")
    except ValueError as exc:
        raise ValueError(f"Missing MOTION section in {bvh_path}") from exc

    stack: list[int] = []
    nodes: list[dict[str, Any]] = []
    pending_idx: int | None = None
    ch_offset = 0

    for line in lines[:motion_idx]:
        tok = line.strip().split()
        if not tok:
            continue
        head = tok[0]
        if head in ("ROOT", "JOINT"):
            nodes.append(
                {
                    "name": tok[1],
                    "parent": stack[-1] if stack else -1,
                    "offset": None,
                    "channels": [],
                    "ch_start": ch_offset,
                }
            )
            pending_idx = len(nodes) - 1
        elif head == "End":
            if not stack:
                raise ValueError(f"Unexpected End Site outside hierarchy in {bvh_path}")
            nodes.append(
                {
                    "name": f"{nodes[stack[-1]]['name']}_End",
                    "parent": stack[-1],
                    "offset": None,
                    "channels": [],
                    "ch_start": ch_offset,
                }
            )
            pending_idx = len(nodes) - 1
        elif head == "{":
            if pending_idx is None:
                raise ValueError(f"Unexpected '{{' in {bvh_path}")
            stack.append(pending_idx)
            pending_idx = None
        elif head == "}":
            if not stack:
                raise ValueError(f"Unmatched '}}' in {bvh_path}")
            stack.pop()
        elif head == "OFFSET":
            if not stack or len(tok) < 4:
                raise ValueError(f"Malformed OFFSET in {bvh_path}: {line!r}")
            nodes[stack[-1]]["offset"] = np.array(
                [float(tok[1]), float(tok[2]), float(tok[3])], dtype=np.float64
            )
        elif head == "CHANNELS":
            if not stack:
                raise ValueError(f"Malformed CHANNELS in {bvh_path}: {line!r}")
            n_ch = int(tok[1])
            channels = tok[2 : 2 + n_ch]
            if len(channels) != n_ch:
                raise ValueError(f"Channel count mismatch in {bvh_path}: {line!r}")
            nodes[stack[-1]]["channels"] = channels
            ch_offset += n_ch

    if stack or not nodes:
        raise ValueError(f"Incomplete BVH hierarchy in {bvh_path}")
    for node in nodes:
        if node["offset"] is None:
            raise ValueError(f"Missing OFFSET for node {node['name']} in {bvh_path}")

    if motion_idx + 2 >= len(lines):
        raise ValueError(f"Truncated MOTION header in {bvh_path}")
    frames_line = lines[motion_idx + 1].strip()
    ft_line = lines[motion_idx + 2].strip()
    if not frames_line.startswith("Frames:") or not ft_line.startswith("Frame Time:"):
        raise ValueError(f"Malformed MOTION header in {bvh_path}")
    declared_frames = int(frames_line.split(":", 1)[1].strip())
    frame_time = float(ft_line.split(":", 1)[1].strip())
    if declared_frames <= 0 or not math.isfinite(frame_time) or frame_time <= 0.0:
        raise ValueError(f"Invalid frame count or frame time in {bvh_path}")

    raw_rows = [ln.strip() for ln in lines[motion_idx + 3 :] if ln.strip()]
    if len(raw_rows) < declared_frames:
        raise ValueError(
            f"Expected at least {declared_frames} motion frames in {bvh_path}, got {len(raw_rows)}"
        )
    raw_rows = raw_rows[:declared_frames]

    parsed = [[float(v) for v in row.split()] for row in raw_rows]
    if any(len(row) != ch_offset for row in parsed):
        raise ValueError(f"Channel width mismatch in motion data of {bvh_path}")
    motion = np.asarray(parsed, dtype=np.float64)
    if not np.all(np.isfinite(motion)):
        raise ValueError(f"Non-finite values in motion data of {bvh_path}")
    return nodes, frame_time, motion


def forward_kinematics(
    nodes: list[dict[str, Any]],
    motion: np.ndarray,
    *,
    scale_to_meters: float = 0.01,
) -> tuple[np.ndarray, dict[str, int]]:
    """Compute world joint positions (T, N, 3) in meters via vectorized BVH FK."""
    if motion.ndim != 2:
        raise ValueError(f"motion must be 2D, got shape {motion.shape}")
    n_frames = motion.shape[0]
    n_nodes = len(nodes)
    pos = np.zeros((n_frames, n_nodes, 3), dtype=np.float64)
    rot = np.zeros((n_frames, n_nodes, 3, 3), dtype=np.float64)
    joint_index: dict[str, int] = {}

    for idx, node in enumerate(nodes):
        joint_index[node["name"]] = idx
        parent = node["parent"]
        ch_start = node["ch_start"]
        loc_t = np.broadcast_to(node["offset"], (n_frames, 3)).copy()
        loc_r = np.broadcast_to(np.eye(3, dtype=np.float64), (n_frames, 3, 3)).copy()

        for offset_k, ch_name in enumerate(node["channels"]):
            vals = motion[:, ch_start + offset_k]
            if ch_name == "Xposition":
                loc_t[:, 0] += vals
            elif ch_name == "Yposition":
                loc_t[:, 1] += vals
            elif ch_name == "Zposition":
                loc_t[:, 2] += vals
            elif ch_name in ("Xrotation", "Yrotation", "Zrotation"):
                ang = np.radians(vals)
                c = np.cos(ang)
                s = np.sin(ang)
                step_r = np.zeros((n_frames, 3, 3), dtype=np.float64)
                if ch_name == "Xrotation":
                    step_r[:, 0, 0] = 1.0
                    step_r[:, 1, 1] = c
                    step_r[:, 1, 2] = -s
                    step_r[:, 2, 1] = s
                    step_r[:, 2, 2] = c
                elif ch_name == "Yrotation":
                    step_r[:, 0, 0] = c
                    step_r[:, 0, 2] = s
                    step_r[:, 1, 1] = 1.0
                    step_r[:, 2, 0] = -s
                    step_r[:, 2, 2] = c
                else:
                    step_r[:, 0, 0] = c
                    step_r[:, 0, 1] = -s
                    step_r[:, 1, 0] = s
                    step_r[:, 1, 1] = c
                    step_r[:, 2, 2] = 1.0
                loc_r = loc_r @ step_r
            else:
                raise ValueError(f"Unsupported BVH channel {ch_name!r}")

        if parent < 0:
            pos[:, idx] = loc_t
            rot[:, idx] = loc_r
        else:
            pos[:, idx] = pos[:, parent] + np.einsum("tij,tj->ti", rot[:, parent], loc_t)
            rot[:, idx] = rot[:, parent] @ loc_r

    return pos * scale_to_meters, joint_index


def _smooth_positions(pos: np.ndarray, window: int = 5) -> np.ndarray:
    if window <= 1 or pos.shape[0] < window:
        return pos.copy()
    pad = window // 2
    padded = np.pad(pos, ((pad, pad), (0, 0)), mode="edge")
    kernel = np.ones(window, dtype=np.float64) / float(window)
    return np.column_stack([np.convolve(padded[:, c], kernel, mode="valid") for c in range(pos.shape[1])])


def _detect_speed_peaks(
    speed: np.ndarray,
    *,
    min_speed: float,
    min_idx: int,
    max_idx: int,
    min_distance_frames: int,
) -> list[int]:
    peaks: list[int] = []
    lo = max(1, min_idx)
    hi = min(len(speed) - 1, max_idx)
    for idx in range(lo, hi):
        val = speed[idx]
        if val >= min_speed and val >= speed[idx - 1] and val >= speed[idx + 1]:
            if not peaks or idx - peaks[-1] >= min_distance_frames:
                peaks.append(idx)
            elif val > speed[peaks[-1]]:
                peaks[-1] = idx
    return peaks


def _window_passes_qc(
    lo: int,
    hi: int,
    raw_rw_spd: np.ndarray,
    raw_lw_spd: np.ndarray,
    raw_hip_spd: np.ndarray,
    mid_rw: np.ndarray,
    mid_lw: np.ndarray,
    mid_hip: np.ndarray,
    sh_widths: np.ndarray,
    right_xz_norms: np.ndarray,
) -> str | None:
    """Return rejection reason if window contains tracking glitches or invalid geometry."""
    s_lo = max(0, lo)
    s_hi = min(len(raw_rw_spd), hi)
    if s_hi <= s_lo:
        return "empty_window"
    if float(raw_rw_spd[s_lo:s_hi].max()) > MAX_WRIST_STEP_SPEED_MPS or float(
        raw_lw_spd[s_lo:s_hi].max()
    ) > MAX_WRIST_STEP_SPEED_MPS:
        return "wrist_step_spike"
    if float(raw_hip_spd[s_lo:s_hi].max()) > MAX_HIP_STEP_SPEED_MPS:
        return "hip_step_spike"

    m_lo = max(0, lo - 1)
    m_hi = min(len(mid_rw), hi - 1)
    if m_hi > m_lo:
        if float(mid_rw[m_lo:m_hi].max()) > MAX_WRIST_MIDPOINT_DEV_M or float(
            mid_lw[m_lo:m_hi].max()
        ) > MAX_WRIST_MIDPOINT_DEV_M:
            return "wrist_midpoint_glitch"
        if float(mid_hip[m_lo:m_hi].max()) > MAX_HIP_MIDPOINT_DEV_M:
            return "hip_midpoint_glitch"

    w_slice = sh_widths[lo : hi + 1]
    if float(w_slice.min()) < MIN_SHOULDER_WIDTH_M or float(w_slice.max()) > MAX_SHOULDER_WIDTH_M:
        return "invalid_shoulder_width"
    if float(right_xz_norms[lo : hi + 1].min()) < 0.08:
        return "degenerate_shoulder_yaw"
    return None


def _compute_local_basis(
    rs: np.ndarray,
    ls: np.ndarray,
    lo: int,
    hi: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute player-local (right_xz, forward_xz, yaw_std_deg) from shoulders."""
    lr_xz = (rs - ls)[lo : hi + 1, [0, 2]]
    norms = np.maximum(np.linalg.norm(lr_xz, axis=1, keepdims=True), 1e-8)
    unit_xz = lr_xz / norms
    med = np.median(unit_xz, axis=0)
    med_norm = float(np.linalg.norm(med))
    if med_norm < 1e-8:
        r_vec = np.array([-1.0, 0.0], dtype=np.float64)
    else:
        r_vec = med / med_norm
    # BVH T-pose: right = (-1, 0), forward = (0, +1) -> forward = (r_z, -r_x)
    f_vec = np.array([r_vec[1], -r_vec[0]], dtype=np.float64)
    dots = np.clip(unit_xz @ r_vec, -1.0, 1.0)
    yaw_std_deg = float(np.std(np.degrees(np.arccos(dots))))
    return r_vec, f_vec, yaw_std_deg


def _refine_contact_frame(
    alignment_mode: str,
    peak_f: int,
    frame_time: float,
    rw: np.ndarray,
    sh_mid: np.ndarray,
    rs: np.ndarray,
    ls: np.ndarray,
) -> int:
    n_frames = rw.shape[0]
    if alignment_mode == "apex":
        lo = max(0, peak_f - int(round(0.20 / frame_time)))
        hi = min(n_frames - 1, peak_f + int(round(0.10 / frame_time)))
        rel_h = rw[lo : hi + 1, 1] - sh_mid[lo : hi + 1, 1]
        return lo + int(np.argmax(rel_h))

    # Groundstrokes and volleys: align to maximum forward wrist extension around peak speed.
    b_lo = max(0, peak_f - int(round(0.50 / frame_time)))
    b_hi = min(n_frames - 1, peak_f + int(round(0.50 / frame_time)))
    _, f_vec, _ = _compute_local_basis(rs, ls, b_lo, b_hi)
    lo = max(0, peak_f - int(round(0.05 / frame_time)))
    hi = min(n_frames - 1, peak_f + int(round(0.20 / frame_time)))
    rel_xz = rw[lo : hi + 1, [0, 2]] - sh_mid[lo : hi + 1, [0, 2]]
    return lo + int(np.argmax(rel_xz @ f_vec))


def extract_recording_trajectories(
    recording: MocapRecording,
    *,
    sample_rate_hz: float = 25.0,
    window_half_s: float = 0.52,
    include_3d: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Extract QC-filtered stroke trajectory clips from one BVH recording."""
    if sample_rate_hz <= 0.0 or window_half_s <= 0.0:
        raise ValueError("sample_rate_hz and window_half_s must be positive")

    nodes, frame_time, motion = parse_bvh(recording.bvh_path)
    pos_m, idx = forward_kinematics(nodes, motion)

    required = ("Hips", "RightWrist", "LeftWrist", "RightElbow", "LeftElbow", "RightShoulder", "LeftShoulder")
    for name in required:
        if name not in idx:
            raise ValueError(f"BVH missing required joint {name!r}: {recording.bvh_path}")

    n_frames = pos_m.shape[0]
    rw = pos_m[:, idx["RightWrist"]]
    lw = pos_m[:, idx["LeftWrist"]]
    re = pos_m[:, idx["RightElbow"]]
    rs = pos_m[:, idx["RightShoulder"]]
    ls = pos_m[:, idx["LeftShoulder"]]
    hips = pos_m[:, idx["Hips"]]
    sh_mid = 0.5 * (rs + ls)

    forearm_len = np.linalg.norm(rw - re, axis=1)
    forearm_std_m = float(np.std(forearm_len))

    rw_s = _smooth_positions(rw, 5)
    lw_s = _smooth_positions(lw, 5)
    spd_rw = np.linalg.norm(np.diff(rw_s, axis=0), axis=1) / frame_time
    spd_lw = np.linalg.norm(np.diff(lw_s, axis=0), axis=1) / frame_time
    detect_spd = np.maximum(spd_rw, spd_lw) if recording.hand == "backhand" else spd_rw

    raw_rw_spd = np.linalg.norm(np.diff(rw, axis=0), axis=1) / frame_time
    raw_lw_spd = np.linalg.norm(np.diff(lw, axis=0), axis=1) / frame_time
    raw_hip_spd = np.linalg.norm(np.diff(hips, axis=0), axis=1) / frame_time

    mid_rw = np.linalg.norm(rw[1:-1] - 0.5 * (rw[:-2] + rw[2:]), axis=1)
    mid_lw = np.linalg.norm(lw[1:-1] - 0.5 * (lw[:-2] + lw[2:]), axis=1)
    mid_hip = np.linalg.norm(hips[1:-1] - 0.5 * (hips[:-2] + hips[2:]), axis=1)

    sh_widths = np.linalg.norm(rs - ls, axis=1)
    right_xz_norms = np.linalg.norm((rs - ls)[:, [0, 2]], axis=1)

    margin_frames = int(round(MIN_WINDOW_MARGIN_S / frame_time))
    min_dist_frames = int(round(REFRACTORY_S / frame_time))
    raw_peaks = _detect_speed_peaks(
        detect_spd,
        min_speed=recording.min_peak_speed_mps,
        min_idx=margin_frames,
        max_idx=n_frames - 1 - margin_frames,
        min_distance_frames=min_dist_frames,
    )

    dt_step = 1.0 / sample_rate_hz
    half_steps = int(round(window_half_s / dt_step))
    rel_times = [round(k * dt_step, 4) for k in range(-half_steps, half_steps + 1)]
    half_win_frames = int(round(window_half_s / frame_time))

    rejection_counts: Counter[str] = Counter()
    clips: list[dict[str, Any]] = []
    last_contact_f = -min_dist_frames

    for peak_f in raw_peaks:
        contact_f = _refine_contact_frame(
            recording.alignment_mode, peak_f, frame_time, rw, sh_mid, rs, ls
        )
        lo = contact_f - half_win_frames
        hi = contact_f + half_win_frames
        if lo < 0 or hi >= n_frames:
            rejection_counts["boundary_clip"] += 1
            continue
        if contact_f - last_contact_f < min_dist_frames:
            rejection_counts["duplicate_contact"] += 1
            continue

        reason = _window_passes_qc(
            lo,
            hi,
            raw_rw_spd,
            raw_lw_spd,
            raw_hip_spd,
            mid_rw,
            mid_lw,
            mid_hip,
            sh_widths,
            right_xz_norms,
        )
        if reason is not None:
            rejection_counts[reason] += 1
            continue
        if forearm_std_m > MAX_FOREARM_STD_M:
            rejection_counts["bone_length_drift"] += 1
            continue

        r_vec, f_vec, yaw_std_deg = _compute_local_basis(rs, ls, lo, hi)
        nb_lo = max(0, contact_f - int(round(0.15 / frame_time)))
        nb_hi = min(n_frames - 1, contact_f + int(round(0.15 / frame_time)))
        min_wrist_dist = float(np.min(np.linalg.norm(rw[nb_lo : nb_hi + 1] - lw[nb_lo : nb_hi + 1], axis=1)))
        rw_local_max = float(np.max(spd_rw[max(0, peak_f - 10) : min(len(spd_rw), peak_f + 11)]))
        lw_local_max = float(np.max(spd_lw[max(0, peak_f - 10) : min(len(spd_lw), peak_f + 11)]))
        lw_rw_ratio = lw_local_max / max(rw_local_max, 1e-6)

        two_handed = False
        if recording.kind == "ground" and recording.hand == "backhand":
            two_handed = (
                min_wrist_dist <= TWO_HANDED_WRIST_DIST_M and lw_rw_ratio >= TWO_HANDED_SPEED_RATIO
            )

        frames_2d: list[dict[str, Any]] = []
        frames_3d: list[dict[str, Any]] = []
        for dt_val in rel_times:
            f_exact = contact_f + dt_val / frame_time
            f0 = int(math.floor(f_exact))
            f1 = min(n_frames - 1, f0 + 1)
            alpha = f_exact - f0
            sm = (1.0 - alpha) * sh_mid[f0] + alpha * sh_mid[f1]

            rec_2d: dict[str, Any] = {"t": dt_val}
            rec_3d: dict[str, Any] = {"t": dt_val}
            for out_key, bvh_joint in POV_JOINT_MAP:
                j_idx = idx[bvh_joint]
                p3 = (1.0 - alpha) * pos_m[f0, j_idx] + alpha * pos_m[f1, j_idx]
                rel = p3 - sm
                right_m = float(rel[0] * r_vec[0] + rel[2] * r_vec[1])
                height_m = float(rel[1])
                fwd_m = float(rel[0] * f_vec[0] + rel[2] * f_vec[1])
                rec_2d[out_key] = [round(right_m, 4), round(height_m, 4), 1.0]
                if include_3d:
                    rec_3d[out_key] = [round(right_m, 4), round(height_m, 4), round(fwd_m, 4)]
            frames_2d.append(rec_2d)
            if include_3d:
                frames_3d.append(rec_3d)

        stroke_idx = len(clips) + 1
        clip: dict[str, Any] = {
            "id": f"mocap-{Path(recording.filename).stem}-{stroke_idx:02d}",
            "source": f"Tennis-MoCap/{recording.filename}",
            "side": "near",
            "kind": recording.kind,
            "hand": recording.hand,
            "twoHanded": two_handed,
            "player": recording.player,
            "highPerformance": recording.high_performance,
            "performanceTier": recording.performance_tier,
            "male": recording.male,
            "bvhLabel": recording.bvh_label,
            "contactSec": round(contact_f * frame_time, 3),
            "peakSpeedMps": round(float(detect_spd[peak_f]), 3),
            "minWristDistM": round(min_wrist_dist, 4),
            "lwRwSpeedRatio": round(lw_rw_ratio, 3),
            "shoulderYawStdDeg": round(yaw_std_deg, 2),
            "frames": frames_2d,
        }
        if include_3d:
            clip["frames3d"] = frames_3d
        clips.append(clip)
        last_contact_f = contact_f

    stats = {
        "file": recording.filename,
        "frames": n_frames,
        "duration_s": round(n_frames * frame_time, 3),
        "forearm_std_m": forearm_std_m,
        "raw_peaks": len(raw_peaks),
        "accepted": len(clips),
        "rejected": dict(rejection_counts),
    }
    return clips, stats


def _resample_clip_to_canonical(clip: dict[str, Any]) -> np.ndarray:
    """Linearly interpolate a clip's 2D `[right, height]` joints onto CANONICAL_TIME_GRID."""
    frames = clip["frames"]
    ts = np.array([f["t"] for f in frames], dtype=np.float64)
    out = np.zeros((len(CANONICAL_TIME_GRID), len(POV_JOINT_MAP) * 2), dtype=np.float64)
    for j, (jname, _) in enumerate(POV_JOINT_MAP):
        vr = np.array([f[jname][0] for f in frames], dtype=np.float64)
        vh = np.array([f[jname][1] for f in frames], dtype=np.float64)
        out[:, 2 * j] = np.interp(CANONICAL_TIME_GRID, ts, vr)
        out[:, 2 * j + 1] = np.interp(CANONICAL_TIME_GRID, ts, vh)
    return out


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float | None:
    sa = float(np.std(a))
    sb = float(np.std(b))
    if sa <= 1e-12 or sb <= 1e-12:
        return None
    ca = a - float(np.mean(a))
    cb = b - float(np.mean(b))
    return round(float(np.mean(ca * cb) / (sa * sb)), 3)


def validate_trajectories(
    clips: list[dict[str, Any]],
    *,
    stroke_model_path: str | Path | None = DEFAULT_STROKE_MODEL_PATH,
) -> dict[str, Any]:
    """Validate extracted clips for finiteness, smoothness, reach, and stroke-model fit."""
    if not clips:
        raise ValueError("Cannot validate an empty clip list")

    by_category: dict[str, list[np.ndarray]] = {}
    max_step_m = 0.0
    max_reach_m = 0.0
    non_finite_count = 0

    for clip in clips:
        frames = clip.get("frames")
        if not isinstance(frames, list) or len(frames) < 5:
            raise ValueError(f"Clip {clip.get('id')} has invalid frame list")
        mat = _resample_clip_to_canonical(clip)
        if not np.all(np.isfinite(mat)):
            non_finite_count += 1
            continue

        # Check consecutive sample step size and wrist-to-shoulder-midpoint reach.
        pts = np.array(
            [[[f[j][0], f[j][1]] for j, _ in POV_JOINT_MAP] for f in frames], dtype=np.float64
        )
        if not np.all(np.isfinite(pts)):
            non_finite_count += 1
            continue
        dt = float(frames[1]["t"] - frames[0]["t"])
        if dt > 0.0:
            step_dists = np.linalg.norm(np.diff(pts[:, :2, :], axis=0), axis=2)
            max_step_m = max(max_step_m, float(np.max(step_dists)))
        reach = np.linalg.norm(pts[:, :2, :], axis=2)
        max_reach_m = max(max_reach_m, float(np.max(reach)))

        cat_key = f"{clip['kind']}|{clip['hand']}|{1 if clip['twoHanded'] else 0}"
        by_category.setdefault(cat_key, []).append(mat)
        coarse_key = f"{clip['kind']}|{clip['hand']}"
        if coarse_key != cat_key:
            by_category.setdefault(coarse_key, []).append(mat)

    category_summary = {
        key: {
            "count": len(mats),
            "mean": np.round(np.mean(mats, axis=0), 5).tolist(),
            "std_cm": round(float(np.mean(np.std(mats, axis=0))) * 100.0, 2),
        }
        for key, mats in sorted(by_category.items())
    }

    vs_stroke_model: dict[str, Any] = {}
    if stroke_model_path is not None:
        model_path = Path(stroke_model_path)
        if model_path.is_file():
            model = json.loads(model_path.read_text(encoding="utf-8"))
            priors = model.get("priors", {})
            for key, summary in category_summary.items():
                if key not in priors:
                    continue
                mocap_mean = np.asarray(summary["mean"], dtype=np.float64)
                model_mean = np.asarray(priors[key]["mean"], dtype=np.float64)
                if mocap_mean.shape != model_mean.shape:
                    continue
                rmse_all_cm = math.sqrt(float(np.mean((mocap_mean - model_mean) ** 2))) * 100.0
                rmse_rw_cm = math.sqrt(float(np.mean((mocap_mean[:, :2] - model_mean[:, :2]) ** 2))) * 100.0
                corr_r = _safe_corr(mocap_mean[:, 0], model_mean[:, 0])
                corr_h = _safe_corr(mocap_mean[:, 1], model_mean[:, 1])
                vs_stroke_model[key] = {
                    "mocap_count": summary["count"],
                    "model_count": int(priors[key].get("count", 0)),
                    "rmse_all_cm": round(rmse_all_cm, 2),
                    "rmse_rw_cm": round(rmse_rw_cm, 2),
                    "corr_rw_right": corr_r,
                    "corr_rw_height": corr_h,
                }

    return {
        "total_clips": len(clips),
        "non_finite_clips": non_finite_count,
        "max_sample_step_m": round(max_step_m, 4),
        "max_wrist_reach_m": round(max_reach_m, 4),
        "category_counts": {k: v["count"] for k, v in category_summary.items()},
        "category_spread_cm": {k: v["std_cm"] for k, v in category_summary.items()},
        "vs_stroke_model": vs_stroke_model,
    }


def extract_dataset(
    mocap_dir: str | Path = DEFAULT_MOCAP_DIR,
    *,
    output_path: str | Path | None = None,
    stroke_model_path: str | Path | None = DEFAULT_STROKE_MODEL_PATH,
    sample_rate_hz: float = 25.0,
    include_3d: bool = True,
) -> dict[str, Any]:
    """Verify license, extract all clean stroke trajectories, and validate real data."""
    license_meta = verify_license(mocap_dir)
    recordings, missing_files, unlabeled_files = load_catalog(mocap_dir)

    all_clips: list[dict[str, Any]] = []
    file_stats: list[dict[str, Any]] = []
    rejected_totals: Counter[str] = Counter()
    max_forearm_std_m = 0.0

    for rec in recordings:
        clips, stats = extract_recording_trajectories(
            rec, sample_rate_hz=sample_rate_hz, include_3d=include_3d
        )
        all_clips.extend(clips)
        file_stats.append(stats)
        rejected_totals.update(stats["rejected"])
        max_forearm_std_m = max(max_forearm_std_m, float(stats["forearm_std_m"]))

    validation = validate_trajectories(all_clips, stroke_model_path=stroke_model_path)
    metrics = {
        "recordings_in_csv": len(recordings) + len(missing_files),
        "recordings_matched": len(recordings),
        "missing_from_data": missing_files,
        "unlabeled_in_data": unlabeled_files,
        "players_count": len({r.player for r in recordings}),
        "raw_peaks_detected": sum(s["raw_peaks"] for s in file_stats),
        "clips_accepted": len(all_clips),
        "clips_rejected": sum(rejected_totals.values()),
        "rejection_reasons": dict(rejected_totals),
        "files_with_zero_accepted": [s["file"] for s in file_stats if s["accepted"] == 0],
        "max_forearm_length_std_m": round(max_forearm_std_m, 7),
        **validation,
    }

    payload = {
        "license": license_meta,
        "metrics": metrics,
        "clips": all_clips,
    }
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    for name in ("audit", "extract"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--mocap-dir", type=Path, default=DEFAULT_MOCAP_DIR)
        cmd.add_argument("--stroke-model", type=Path, default=DEFAULT_STROKE_MODEL_PATH)
        if name == "extract":
            cmd.add_argument(
                "-o",
                "--output",
                type=Path,
                default=DEFAULT_MOCAP_DIR / "extracted_trajectories.json",
            )
            cmd.add_argument("--sample-rate", type=float, default=25.0)
            cmd.add_argument("--no-3d", action="store_true")

    args = parser.parse_args(argv)
    stroke_model = args.stroke_model if args.stroke_model.is_file() else None
    if args.cmd == "audit":
        payload = extract_dataset(args.mocap_dir, output_path=None, stroke_model_path=stroke_model)
        print(json.dumps({"license": payload["license"], "metrics": payload["metrics"]}, indent=2))
    else:
        payload = extract_dataset(
            args.mocap_dir,
            output_path=args.output,
            stroke_model_path=stroke_model,
            sample_rate_hz=args.sample_rate,
            include_3d=not args.no_3d,
        )
        print(json.dumps({"output": str(args.output), "metrics": payload["metrics"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
