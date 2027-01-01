"""Synchronized paired tennis video feature extraction.

Extracts spatial broadcast features (x) and relative POV camera rotation
([yaw, pitch] in radians) from a manifest describing paired broadcast and
first-person videos.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ALLOWED_SIDES = ("near", "far")
ALLOWED_SOURCES = ("real", "synthetic")

CANONICAL_W = 160
CANONICAL_H = 90

# Optical flow and rotation quality thresholds.
MIN_FRAME_STD = 3.0
MIN_FRAME_RANGE = 10.0
MIN_FRAME_MEAN = 2.0
MAX_FRAME_MEAN = 253.0

TILE_COLS = 4
TILE_ROWS = 3
MAX_CORNERS_PER_TILE = 25
MIN_DETECTED_FEATURES = 12
MIN_TRACKED_FEATURES = 10
FB_ERR_THRESH_PX = 1.5
RANSAC_PAIRS = 120
MIN_INLIERS = 8
MIN_INLIER_RATIO = 0.30
MAX_STEP_ANGLE_RAD = 0.65
MAX_POV_BRIDGE_SEC = 1.0


@dataclass(frozen=True)
class Manifest:
    session: str
    side: str
    source: str
    broadcast_path: Path
    pov_path: Path
    hfov_deg: float
    b_anchors: np.ndarray
    p_anchors: np.ndarray


@dataclass(frozen=True)
class VideoMeta:
    fps: float
    frame_count: int
    width: int
    height: int


def _validate_side(side: Any) -> str:
    if not isinstance(side, str) or side not in ALLOWED_SIDES:
        raise ValueError(f"side must be one of {ALLOWED_SIDES}, got {side!r}")
    return side


def _parse_manifest(manifest_path: str | Path) -> Manifest:
    path = Path(manifest_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Manifest not found: {path}")

    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Manifest JSON root must be an object")

    session = raw.get("session")
    if not isinstance(session, str) or not session.strip():
        raise ValueError(f"Manifest session must be a non-empty string, got {session!r}")

    side = _validate_side(raw.get("side"))
    source = raw.get("source")
    if not isinstance(source, str) or source not in ALLOWED_SOURCES:
        raise ValueError(f"source must be one of {ALLOWED_SOURCES}, got {source!r}")

    hfov_raw = raw.get("hfov")
    if isinstance(hfov_raw, bool) or not isinstance(hfov_raw, (int, float)):
        raise ValueError(f"hfov must be a number in (0, 180), got {hfov_raw!r}")
    hfov_deg = float(hfov_raw)
    if not math.isfinite(hfov_deg) or hfov_deg <= 0.0 or hfov_deg >= 180.0:
        raise ValueError(f"hfov must be finite and in (0, 180), got {hfov_deg!r}")

    for key in ("broadcast", "pov"):
        val = raw.get(key)
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"Manifest {key!r} must be a non-empty relative path string")

    base_dir = path.parent
    broadcast_path = (base_dir / raw["broadcast"]).resolve()
    pov_path = (base_dir / raw["pov"]).resolve()
    if not broadcast_path.is_file():
        raise FileNotFoundError(f"Broadcast video not found: {broadcast_path}")
    if not pov_path.is_file():
        raise FileNotFoundError(f"POV video not found: {pov_path}")

    anchors_raw = raw.get("anchors")
    if not isinstance(anchors_raw, list) or len(anchors_raw) < 2:
        raise ValueError("Manifest anchors must be a list of at least 2 [broadcast, pov] pairs")

    pairs: list[tuple[float, float]] = []
    for item in anchors_raw:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError(f"Each anchor must be [broadcastSeconds, povSeconds], got {item!r}")
        b_raw, p_raw = item
        if (
            isinstance(b_raw, bool)
            or isinstance(p_raw, bool)
            or not isinstance(b_raw, (int, float))
            or not isinstance(p_raw, (int, float))
        ):
            raise ValueError(f"Anchor values must be numeric, got {item!r}")
        b_val, p_val = float(b_raw), float(p_raw)
        if not (math.isfinite(b_val) and math.isfinite(p_val)):
            raise ValueError(f"Anchor values must be finite, got {item!r}")
        pairs.append((b_val, p_val))

    pairs.sort(key=lambda pair: pair[0])
    b_anchors = np.array([p[0] for p in pairs], dtype=np.float64)
    p_anchors = np.array([p[1] for p in pairs], dtype=np.float64)

    if np.any(np.diff(b_anchors) <= 0.0):
        raise ValueError("Manifest broadcast anchor timestamps must be strictly increasing")
    if np.any(np.diff(p_anchors) <= 0.0):
        raise ValueError("Manifest POV anchor timestamps must be strictly increasing")

    return Manifest(
        session=session,
        side=side,
        source=source,
        broadcast_path=broadcast_path,
        pov_path=pov_path,
        hfov_deg=hfov_deg,
        b_anchors=b_anchors,
        p_anchors=p_anchors,
    )


def _open_video(path: Path) -> tuple[cv2.VideoCapture, VideoMeta]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"Could not open video: {path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    frame_count = int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    width = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
    height = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    if not math.isfinite(fps) or fps <= 0.0 or frame_count <= 0 or width <= 0 or height <= 0:
        cap.release()
        raise ValueError(
            f"Invalid video metadata for {path}: fps={fps}, frames={frame_count}, size={width}x{height}"
        )
    return cap, VideoMeta(fps=fps, frame_count=frame_count, width=width, height=height)


def _is_valid_gray(gray: np.ndarray) -> bool:
    if gray.size == 0 or not np.all(np.isfinite(gray)):
        return False
    g_min = float(gray.min())
    g_max = float(gray.max())
    if g_max - g_min < MIN_FRAME_RANGE:
        return False
    mean = float(gray.mean())
    if mean < MIN_FRAME_MEAN or mean > MAX_FRAME_MEAN:
        return False
    if float(gray.std()) < MIN_FRAME_STD:
        return False
    return True


def _normalize_bgr_frame(frame: Any) -> np.ndarray | None:
    if not isinstance(frame, np.ndarray):
        raise ValueError("frame must be a numpy.ndarray")
    if frame.ndim != 3 or frame.shape[2] not in (3, 4):
        raise ValueError(f"frame must have shape (H, W, 3) or (H, W, 4), got {frame.shape}")
    if frame.shape[0] < 16 or frame.shape[1] < 16:
        return None
    bgr = frame[:, :, :3]
    if not np.all(np.isfinite(bgr)):
        return None
    if bgr.dtype != np.uint8:
        bgr = np.clip(np.rint(bgr), 0, 255).astype(np.uint8)
    return bgr


def _detect_court_roi(lab: np.ndarray) -> tuple[int, int, int, int, float]:
    """Locate the dominant court surface bounding box in canonical 160x90 space."""
    h, w, _ = lab.shape
    patch = lab[int(0.30 * h) : int(0.80 * h), int(0.25 * w) : int(0.75 * w)]
    court_lab = np.median(patch.reshape(-1, 3), axis=0)

    diff = lab - court_lab
    dist = np.linalg.norm(diff, axis=2)
    chroma_dist = np.linalg.norm(diff[:, :, 1:3], axis=2)
    mask = ((chroma_dist < 18.0) & (dist < 28.0)).astype(np.uint8)
    # Bridge thin court lines and net tape so the playing area forms one component.
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    n_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    best_area = 0
    best_box: tuple[int, int, int, int] | None = None
    min_area = int(0.10 * h * w)
    for label_idx in range(1, n_labels):
        x, y, bw, bh, area = (int(v) for v in stats[label_idx])
        if area >= min_area and bw >= 32 and bh >= 20 and area > best_area:
            best_area = area
            best_box = (x, y, bw, bh)

    if best_box is None:
        return (16, 12, w - 16, h - 10, 0.0)

    x, y, bw, bh = best_box
    pad_x = 1
    pad_y = 1
    rx0 = max(0, x - pad_x)
    ry0 = max(0, y - pad_y)
    rx1 = min(w, x + bw + pad_x)
    ry1 = min(h, y + bh + pad_y)
    if rx1 - rx0 < 16 or ry1 - ry0 < 16:
        return (16, 12, w - 16, h - 10, 0.0)
    return (rx0, ry0, rx1, ry1, float(best_area) / float(h * w))


def _zone_stats(
    weights: np.ndarray,
    xs_ego: np.ndarray,
    depths: np.ndarray,
) -> tuple[float, float, float, float]:
    """Compute (ego_x_centroid, depth_centroid, mean_density, ego_x_spread) for a half-court."""
    if weights.size == 0:
        return (0.0, 0.5, 0.0, 0.0)
    total = float(weights.sum())
    area = float(weights.size)
    density = total / area
    if total <= 1e-6:
        return (0.0, 0.5, 0.0, 0.0)
    cx = float((weights * xs_ego).sum() / total)
    cy = float((weights * depths).sum() / total)
    var_x = float((weights * (xs_ego - cx) ** 2).sum() / total)
    spread_x = math.sqrt(max(0.0, var_x))
    return (cx, cy, density, spread_x)


def broadcast_features(frame: np.ndarray, side: str) -> list[float] | None:
    """Compute a deterministic 32-element ego-aligned spatial feature vector.

    Args:
        frame: Broadcast BGR image as a numpy.ndarray of shape (H, W, 3).
        side: Player perspective ('near' or 'far').

    Returns:
        A 32-element list of finite floats usable at inference, or None when
        the frame fails visual quality checks (blank, uniform, tiny, non-finite).
    """
    side_norm = _validate_side(side)
    bgr = _normalize_bgr_frame(frame)
    if bgr is None:
        return None

    interp = (
        cv2.INTER_AREA
        if bgr.shape[1] >= CANONICAL_W and bgr.shape[0] >= CANONICAL_H
        else cv2.INTER_LINEAR
    )
    small = cv2.resize(bgr, (CANONICAL_W, CANONICAL_H), interpolation=interp)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    if not _is_valid_gray(gray):
        return None

    lab_u8 = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    lab = lab_u8.astype(np.float32)
    rx0, ry0, rx1, ry1, court_cov = _detect_court_roi(lab)

    # Suppress thin 1-2px court lines and highlight compact player/ball foreground blobs.
    bg_lab = cv2.medianBlur(lab_u8, 21).astype(np.float32)
    local_diff = np.linalg.norm(lab - bg_lab, axis=2)
    fg_raw = np.clip((local_diff - 14.0) / 36.0, 0.0, 1.0)
    fg_blob = cv2.morphologyEx(fg_raw, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge_mag = np.clip(np.hypot(gx, gy) / 180.0, 0.0, 1.0)

    saliency = fg_blob if float(fg_blob[ry0:ry1, rx0:rx1].sum()) >= 1.0 else edge_mag
    bright = np.clip((lab[:, :, 0] - 185.0) / 70.0, 0.0, 1.0)

    roi_w = float(rx1 - rx0)
    roi_h = float(ry1 - ry0)
    court_cx = 0.5 * (rx0 + rx1)
    court_cy = 0.5 * (ry0 + ry1)
    mid_y = int(round(court_cy))
    mid_y = max(ry0 + 1, min(ry1 - 1, mid_y))

    ego_x_sign = 1.0 if side_norm == "near" else -1.0
    xs = (np.arange(rx0, rx1, dtype=np.float32) + 0.5 - court_cx) / (0.5 * roi_w)
    xs_ego = xs * ego_x_sign

    near_ys = np.arange(mid_y, ry1, dtype=np.float32) + 0.5
    far_ys = np.arange(ry0, mid_y, dtype=np.float32) + 0.5
    near_depths_from_net = (near_ys - mid_y) / max(1.0, float(ry1 - mid_y))
    far_depths_from_net = (mid_y - far_ys) / max(1.0, float(mid_y - ry0))

    if side_norm == "near":
        self_y_slice = slice(mid_y, ry1)
        opp_y_slice = slice(ry0, mid_y)
        self_depths = near_depths_from_net[:, None]
        opp_depths = far_depths_from_net[:, None]
    else:
        self_y_slice = slice(ry0, mid_y)
        opp_y_slice = slice(mid_y, ry1)
        self_depths = far_depths_from_net[:, None]
        opp_depths = near_depths_from_net[:, None]

    xs_grid = xs_ego[None, :]
    self_fg = saliency[self_y_slice, rx0:rx1]
    opp_fg = saliency[opp_y_slice, rx0:rx1]

    self_x, self_y, self_mass, self_spread = _zone_stats(self_fg, xs_grid, self_depths)
    opp_x, opp_y, opp_mass, opp_spread = _zone_stats(opp_fg, xs_grid, opp_depths)

    rel_opp_x = opp_x - self_x
    rel_depth = self_y + opp_y

    # 2 x 4 ego-aligned grid of foreground saliency: row 0 = self, row 1 = opponent;
    # columns ordered from ego-left (-1) to ego-right (+1).
    grid_vals: list[float] = []
    col_edges = np.linspace(rx0, rx1, 5, dtype=np.int32)
    col_indices = range(4) if ego_x_sign > 0 else range(3, -1, -1)
    for half_slice in (self_y_slice, opp_y_slice):
        for c_idx in col_indices:
            c0, c1 = int(col_edges[c_idx]), int(col_edges[c_idx + 1])
            patch_sal = saliency[half_slice, c0:c1]
            grid_vals.append(float(patch_sal.mean()) if patch_sal.size > 0 else 0.0)

    # 2 x 2 ego-aligned edge energy and bright-line density.
    mid_x = int(round(court_cx))
    left_slice = slice(rx0, mid_x) if ego_x_sign > 0 else slice(mid_x, rx1)
    right_slice = slice(mid_x, rx1) if ego_x_sign > 0 else slice(rx0, mid_x)

    edge_quads = [
        float(edge_mag[self_y_slice, left_slice].mean()),
        float(edge_mag[self_y_slice, right_slice].mean()),
        float(edge_mag[opp_y_slice, left_slice].mean()),
        float(edge_mag[opp_y_slice, right_slice].mean()),
    ]
    bright_quads = [
        float(bright[self_y_slice, left_slice].mean()),
        float(bright[self_y_slice, right_slice].mean()),
        float(bright[opp_y_slice, left_slice].mean()),
        float(bright[opp_y_slice, right_slice].mean()),
    ]

    # Framing features in ego coordinates.
    court_cx_ego = ((court_cx - 0.5 * CANONICAL_W) / (0.5 * CANONICAL_W)) * ego_x_sign
    court_cy_norm = (court_cy - 0.5 * CANONICAL_H) / (0.5 * CANONICAL_H)
    court_w_norm = roi_w / float(CANONICAL_W)
    court_h_norm = roi_h / float(CANONICAL_H)

    features = [
        court_cx_ego,
        court_cy_norm,
        court_w_norm,
        court_h_norm,
        court_cov,
        ego_x_sign,
        self_x,
        self_y,
        self_mass,
        self_spread,
        opp_x,
        opp_y,
        opp_mass,
        opp_spread,
        rel_opp_x,
        rel_depth,
        *grid_vals,
        *edge_quads,
        *bright_quads,
    ]
    return [float(v) for v in features]


def _detect_stratified_corners(gray: np.ndarray) -> np.ndarray | None:
    h, w = gray.shape
    xs = np.linspace(0, w, TILE_COLS + 1, dtype=np.int32)
    ys = np.linspace(0, h, TILE_ROWS + 1, dtype=np.int32)
    pts: list[np.ndarray] = []

    for r in range(TILE_ROWS):
        for c in range(TILE_COLS):
            x0, x1 = int(xs[c]), int(xs[c + 1])
            y0, y1 = int(ys[r]), int(ys[r + 1])
            tile = gray[y0:y1, x0:x1]
            if tile.shape[0] < 8 or tile.shape[1] < 8:
                continue
            corners = cv2.goodFeaturesToTrack(
                tile,
                maxCorners=MAX_CORNERS_PER_TILE,
                qualityLevel=0.01,
                minDistance=max(4.0, min(w, h) * 0.015),
                blockSize=5,
            )
            if corners is not None and len(corners) > 0:
                c_xy = corners.reshape(-1, 2).astype(np.float32)
                c_xy[:, 0] += float(x0)
                c_xy[:, 1] += float(y0)
                pts.append(c_xy)

    if not pts:
        return None
    all_pts = np.vstack(pts)
    if len(all_pts) < MIN_DETECTED_FEATURES:
        return None
    return all_pts.reshape(-1, 1, 2)


def _pixels_to_unit_rays(pts: np.ndarray, fx: float, cx: float, cy: float) -> np.ndarray:
    rays = np.empty((len(pts), 3), dtype=np.float64)
    rays[:, 0] = (pts[:, 0] - cx) / fx
    rays[:, 1] = (pts[:, 1] - cy) / fx
    rays[:, 2] = 1.0
    norms = np.linalg.norm(rays, axis=1, keepdims=True)
    return rays / norms


def _kabsch_rotation(r0: np.ndarray, r1: np.ndarray) -> np.ndarray:
    """Solve R in SO(3) minimizing sum ||r0_i - R @ r1_i||^2."""
    cov = r0.T @ r1
    u, _, vt = np.linalg.svd(cov)
    d = np.linalg.det(u @ vt)
    diag = np.diag([1.0, 1.0, 1.0 if d >= 0.0 else -1.0])
    return u @ diag @ vt


def _triad_rotation(u1: np.ndarray, u2: np.ndarray, v1: np.ndarray, v2: np.ndarray) -> np.ndarray | None:
    """Closed-form SO(3) rotation mapping triad (v1, v2) to (u1, u2)."""
    uc = np.cross(u1, u2)
    vc = np.cross(v1, v2)
    nu = float(np.linalg.norm(uc))
    nv = float(np.linalg.norm(vc))
    if nu < 0.05 or nv < 0.05:
        return None
    e2 = uc / nu
    f2 = vc / nv
    e3 = np.cross(u1, e2)
    f3 = np.cross(v1, f2)
    e_mat = np.column_stack((u1, e2, e3))
    f_mat = np.column_stack((v1, f2, f3))
    return e_mat @ f_mat.T


def _estimate_step_rotation(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    fx: float,
) -> np.ndarray | None:
    """Estimate relative camera rotation R_delta in SO(3) from prev_gray to curr_gray.

    Columns of R_delta express the new camera frame axes in the previous camera frame,
    so rays satisfy r_prev = R_delta @ r_curr.
    """
    h, w = prev_gray.shape
    p0 = _detect_stratified_corners(prev_gray)
    if p0 is None:
        return None

    lk_criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
    p1, st_f, _ = cv2.calcOpticalFlowPyrLK(
        prev_gray, curr_gray, p0, None, winSize=(21, 21), maxLevel=3, criteria=lk_criteria
    )
    if p1 is None or st_f is None:
        return None

    p0_back, st_b, _ = cv2.calcOpticalFlowPyrLK(
        curr_gray, prev_gray, p1, None, winSize=(21, 21), maxLevel=3, criteria=lk_criteria
    )
    if p0_back is None or st_b is None:
        return None

    p0_2d = p0.reshape(-1, 2)
    p1_2d = p1.reshape(-1, 2)
    p0b_2d = p0_back.reshape(-1, 2)
    fb_err = np.linalg.norm(p0b_2d - p0_2d, axis=1)

    in_bounds = (
        (p1_2d[:, 0] >= 0.0)
        & (p1_2d[:, 0] <= float(w - 1))
        & (p1_2d[:, 1] >= 0.0)
        & (p1_2d[:, 1] <= float(h - 1))
    )
    valid = (
        (st_f.reshape(-1) == 1)
        & (st_b.reshape(-1) == 1)
        & np.all(np.isfinite(p1_2d), axis=1)
        & np.all(np.isfinite(p0b_2d), axis=1)
        & in_bounds
        & (fb_err <= FB_ERR_THRESH_PX)
    )
    n_tracked = int(valid.sum())
    if n_tracked < MIN_TRACKED_FEATURES:
        return None

    cx = 0.5 * float(w)
    cy = 0.5 * float(h)
    r0 = _pixels_to_unit_rays(p0_2d[valid], fx, cx, cy)
    r1 = _pixels_to_unit_rays(p1_2d[valid], fx, cx, cy)

    px_thresh = max(2.0, 0.003 * float(w))
    ang_thresh = px_thresh / fx

    rng = np.random.default_rng(0)
    best_inliers: np.ndarray | None = None
    best_count = -1
    best_err = float("inf")

    for _ in range(RANSAC_PAIRS):
        idx_a, idx_b = rng.choice(n_tracked, size=2, replace=False)
        r_cand = _triad_rotation(r0[idx_a], r0[idx_b], r1[idx_a], r1[idx_b])
        if r_cand is None:
            continue
        dots = np.clip((r0 * (r1 @ r_cand.T)).sum(axis=1), -1.0, 1.0)
        errs = np.arccos(dots)
        inliers = errs <= ang_thresh
        count = int(inliers.sum())
        if count == 0:
            continue
        mean_err = float(errs[inliers].mean())
        if count > best_count or (count == best_count and mean_err < best_err):
            best_count = count
            best_err = mean_err
            best_inliers = inliers

    if best_inliers is None or best_count < 3:
        r_ref = _kabsch_rotation(r0, r1)
        dots = np.clip((r0 * (r1 @ r_ref.T)).sum(axis=1), -1.0, 1.0)
        best_inliers = np.arccos(dots) <= ang_thresh
        if int(best_inliers.sum()) < MIN_INLIERS:
            return None

    r_est = _kabsch_rotation(r0[best_inliers], r1[best_inliers])
    for tighten in (1.0, 0.85):
        dots = np.clip((r0 * (r1 @ r_est.T)).sum(axis=1), -1.0, 1.0)
        errs = np.arccos(dots)
        inliers = errs <= (ang_thresh * tighten)
        if int(inliers.sum()) < MIN_INLIERS:
            break
        best_inliers = inliers
        r_est = _kabsch_rotation(r0[best_inliers], r1[best_inliers])

    dots = np.clip((r0 * (r1 @ r_est.T)).sum(axis=1), -1.0, 1.0)
    final_errs = np.arccos(dots)
    final_inliers = final_errs <= ang_thresh
    n_inliers = int(final_inliers.sum())
    if n_inliers < MIN_INLIERS or (float(n_inliers) / float(n_tracked)) < MIN_INLIER_RATIO:
        return None

    inlier_errs_px = final_errs[final_inliers] * fx
    max_med_px = max(2.5, 0.004 * float(w))
    max_rms_px = max(4.0, 0.006 * float(w))
    med_px = float(np.median(inlier_errs_px))
    rms_px = float(math.sqrt(float(np.mean(inlier_errs_px ** 2))))
    if med_px > max_med_px or rms_px > max_rms_px:
        return None

    step_cos = max(-1.0, min(1.0, 0.5 * (float(np.trace(r_est)) - 1.0)))
    step_angle = math.acos(step_cos)
    if not math.isfinite(step_angle) or step_angle > MAX_STEP_ANGLE_RAD:
        return None

    return r_est


def _rotation_to_yaw_pitch(rot: np.ndarray) -> tuple[float, float]:
    """Extract [yaw, pitch] radians from R_total (positive yaw right, pitch up)."""
    look = rot[:, 2]
    dx, dy, dz = float(look[0]), float(look[1]), float(look[2])
    yaw = math.atan2(dx, dz)
    pitch = math.atan2(-dy, math.hypot(dx, dz))
    return (yaw, pitch)


def _compute_sync_schedule(
    manifest: Manifest,
    b_meta: VideoMeta,
    p_meta: VideoMeta,
) -> list[tuple[int, float, int]]:
    """Build deterministic list of (broadcast_idx, t_broadcast_s, pov_idx)."""
    b_start = float(manifest.b_anchors[0])
    b_end = float(manifest.b_anchors[-1])
    eps = 1e-9

    schedule: list[tuple[int, float, int]] = []
    for b_idx in range(b_meta.frame_count):
        t_b = float(b_idx) / b_meta.fps
        if t_b < b_start - eps or t_b > b_end + eps:
            continue
        t_p = float(np.interp(t_b, manifest.b_anchors, manifest.p_anchors))
        pov_idx = int(round(t_p * p_meta.fps))
        if pov_idx < 0 or pov_idx >= p_meta.frame_count:
            continue
        schedule.append((b_idx, t_b, pov_idx))
    return schedule


def _read_broadcast_features(
    cap: cv2.VideoCapture,
    needed_indices: set[int],
    side: str,
) -> dict[int, list[float]]:
    if not needed_indices:
        return {}
    max_idx = max(needed_indices)
    out: dict[int, list[float]] = {}
    for idx in range(max_idx + 1):
        if idx not in needed_indices:
            if not cap.grab():
                break
            continue
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        feats = broadcast_features(frame, side)
        if feats is not None and all(math.isfinite(v) for v in feats):
            out[idx] = feats
    return out


def _track_pov_rotations(
    cap: cv2.VideoCapture,
    needed_pov_indices: set[int],
    p_meta: VideoMeta,
    hfov_deg: float,
) -> dict[int, np.ndarray]:
    """Compute cumulative SO(3) camera orientations at valid POV frames."""
    if not needed_pov_indices:
        return {}

    min_idx = min(needed_pov_indices)
    max_idx = max(needed_pov_indices)
    fx = (0.5 * float(p_meta.width)) / math.tan(0.5 * math.radians(hfov_deg))
    max_gap_frames = max(1, int(round(MAX_POV_BRIDGE_SEC * p_meta.fps)))

    rot_total = np.eye(3, dtype=np.float64)
    last_valid_gray: np.ndarray | None = None
    last_valid_idx: int | None = None
    out: dict[int, np.ndarray] = {}

    for idx in range(max_idx + 1):
        if idx < min_idx:
            if not cap.grab():
                break
            continue
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        if frame.ndim != 3 or frame.shape[2] < 3:
            continue
        gray = cv2.cvtColor(frame[:, :, :3], cv2.COLOR_BGR2GRAY)
        if not _is_valid_gray(gray):
            continue

        if last_valid_gray is None:
            if idx not in needed_pov_indices:
                continue
            last_valid_gray = gray
            last_valid_idx = idx
            out[idx] = rot_total.copy()
            continue

        if last_valid_idx is not None and (idx - last_valid_idx) > max_gap_frames:
            continue

        r_delta = _estimate_step_rotation(last_valid_gray, gray, fx)
        if r_delta is None:
            continue

        rot_total = rot_total @ r_delta
        last_valid_gray = gray
        last_valid_idx = idx
        if idx in needed_pov_indices:
            out[idx] = rot_total.copy()

    return out


def extract(manifest_path: str | Path, output_path: str | Path) -> dict[str, Any]:
    """Extract synchronized broadcast features and relative POV rotations.

    Args:
        manifest_path: Path to manifest JSON file.
        output_path: Destination path for the extracted JSON payload.

    Returns:
        The extracted payload dictionary written to output_path.
    """
    manifest = _parse_manifest(manifest_path)

    b_cap, b_meta = _open_video(manifest.broadcast_path)
    try:
        p_cap, p_meta = _open_video(manifest.pov_path)
        try:
            schedule = _compute_sync_schedule(manifest, b_meta, p_meta)
            needed_b = {b_idx for b_idx, _, _ in schedule}
            needed_p = {p_idx for _, _, p_idx in schedule}

            b_feats = _read_broadcast_features(b_cap, needed_b, manifest.side)
            p_rots = _track_pov_rotations(p_cap, needed_p, p_meta, manifest.hfov_deg)
        finally:
            p_cap.release()
    finally:
        b_cap.release()

    rows: list[dict[str, Any]] = []
    origin_inv: np.ndarray | None = None
    for b_idx, t_b, p_idx in schedule:
        x_vec = b_feats.get(b_idx)
        rot_i = p_rots.get(p_idx)
        if x_vec is None or rot_i is None:
            continue
        if origin_inv is None:
            origin_inv = rot_i.T

        yaw_i, pitch_i = _rotation_to_yaw_pitch(origin_inv @ rot_i)
        if not (math.isfinite(yaw_i) and math.isfinite(pitch_i)):
            continue

        rows.append(
            {
                "t": round(float(t_b), 6) + 0.0,
                "x": [round(float(v), 6) + 0.0 for v in x_vec],
                "y": [round(float(yaw_i), 6) + 0.0, round(float(pitch_i), 6) + 0.0],
            }
        )

    payload: dict[str, Any] = {
        "session": manifest.session,
        "side": manifest.side,
        "source": manifest.source,
        "rows": rows,
    }

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="Path to manifest JSON")
    parser.add_argument("output", type=Path, help="Path to output JSON")
    args = parser.parse_args()
    extract(args.manifest, args.output)


if __name__ == "__main__":
    main()
