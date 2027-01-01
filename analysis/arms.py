"""Extract 3D-projected arm keypoints (shoulders, elbows, wrists) for both players.

Uses cropped YOLO11s-pose anchored to court_corners.json and player-data.json
across 5.00-58.44s (frames 125..1461 at 25 fps). Handles L/R anatomical flips
via Viterbi sequence decoding, rejects frame/limb/spike outliers, fills short
dropouts (<= 4 frames), and smooths without flattening fast swing peaks.

Writes arms.json at repository root:
  {
    "near": [{"t": float, "rw": [r, h, c], "lw": ..., "re": ..., "le": ..., "rs": ..., "ls": ...}, ...],
    "far":  [...]
  }
"""

import json
import math
import os
import time
import cv2
import numpy as np
from scipy.signal import savgol_filter
from ultralytics import YOLO

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W_IMG, H_IMG = 640.0, 360.0
ASPECT = W_IMG / H_IMG
FPS = 25.0
START_F = 125   # 5.00s
END_F = 1461    # 58.44s
NOMINAL_EYE_H = 1.64

CORNERS_WORLD = np.array(
    [[-5.485, -11.885], [5.485, -11.885], [5.485, 11.885], [-5.485, 11.885]],
    dtype=np.float64,
)

# COCO indices 5..10: left_shoulder, right_shoulder, left_elbow, right_elbow, left_wrist, right_wrist
JOINTS = ("ls", "rs", "le", "re", "lw", "rw")
COCO_SLICE = slice(5, 11)
SWAP_LR = (1, 0, 3, 2, 5, 4)
SIDE_RIGHT_SIGN = {"near": 1.0, "far": -1.0}

# Per-joint outlier & anthropometric limits (metres)
SPIKE_ERR_THRESH = (0.16, 0.16, 0.24, 0.24, 0.34, 0.34)
SPIKE_STEP_THRESH = (0.12, 0.12, 0.18, 0.18, 0.26, 0.26)
MAX_UPPER_ARM_M = 0.44
MAX_FOREARM_M = 0.42
MAX_ARM_REACH_M = 0.75
MAX_GAP_FILL_FRAMES = 4
MIN_JOINT_CONF = 0.20


def _pick_first(env_var, repo_candidates):
    """Resolve an input asset from env var or repo candidates."""
    env_val = os.environ.get(env_var)
    if env_val:
        if not os.path.exists(env_val):
            raise FileNotFoundError(f"{env_var} not found: {env_val}")
        return env_val
    for cand in repo_candidates:
        if os.path.exists(cand):
            return cand
    raise FileNotFoundError(f"Set {env_var} or provide a local project file")


def resolve_paths():
    """Resolve video, calibration, player-data, model weights, and output paths."""
    video_path = _pick_first(
        "TENNIS_CLIP",
        [os.path.join(REPO_ROOT, "videoplayback.mp4")],
    )
    corners_path = _pick_first(
        "COURT_CORNERS_JSON",
        [
            os.path.join(REPO_ROOT, "analysis", "court_corners.json"),
            os.path.join(REPO_ROOT, "court_corners.json"),
        ],
    )
    player_path = _pick_first(
        "PLAYER_DATA_JSON",
        [
            os.path.join(REPO_ROOT, "player-data.json"),
            os.path.join(REPO_ROOT, "corrected.json"),
        ],
    )
    model_path = _pick_first(
        "YOLO_POSE_MODEL",
        [os.path.join(REPO_ROOT, "analysis", "yolo11s-pose.pt")],
    )
    out_path = os.environ.get("ARMS_OUT_JSON") or os.path.join(REPO_ROOT, "arms.json")
    return video_path, corners_path, player_path, model_path, out_path


def solve_camera(corners_px):
    """Recover focal length, rotation columns, translation, and camera center."""
    rows, rhs = [], []
    for i in range(4):
        x, z = CORNERS_WORLD[i]
        u, v = corners_px[i][0] / W_IMG, corners_px[i][1] / H_IMG
        uc, vc = (u - 0.5) * ASPECT, v - 0.5
        rows.append([x, z, 1.0, 0.0, 0.0, 0.0, -uc * x, -uc * z])
        rhs.append(uc)
        rows.append([0.0, 0.0, 0.0, x, z, 1.0, -vc * x, -vc * z])
        rhs.append(vc)
    m = np.linalg.solve(np.array(rows, dtype=np.float64), np.array(rhs, dtype=np.float64))
    m00, m01, m02, m10, m11, m12, m20, m21 = m
    a1, b1 = m20 * m21, -(m00 * m01 + m10 * m11)
    a2, b2 = m20 * m20 - m21 * m21, -(m00 * m00 + m10 * m10 - m01 * m01 - m11 * m11)
    f = math.sqrt((a1 * b1 + a2 * b2) / (a1 * a1 + a2 * a2))
    v1 = np.array([m00 / f, m10 / f, m20])
    v3 = np.array([m01 / f, m11 / f, m21])
    vt = np.array([m02 / f, m12 / f, 1.0])
    s = (np.linalg.norm(v1) + np.linalg.norm(v3)) / 2.0
    r1 = v1 / np.linalg.norm(v1)
    v3_orth = v3 - np.dot(v3, r1) * r1
    r3 = v3_orth / np.linalg.norm(v3_orth)
    r2 = np.cross(r3, r1)
    r2 /= np.linalg.norm(r2)
    t = vt / s
    cam_c = np.array([-np.dot(r1, t), -np.dot(r2, t), -np.dot(r3, t)])
    return f, r1, r2, r3, t, cam_c


def project_px(cam, xyz):
    """Project world [x, y_up, z] into image [u, v] pixels."""
    f, r1, r2, r3, t, _ = cam
    pc = r1 * xyz[0] + r2 * xyz[1] + r3 * xyz[2] + t
    if pc[2] <= 0.2:
        return np.array([-9999.0, -9999.0])
    return np.array([
        ((f * pc[0] / pc[2]) / ASPECT + 0.5) * W_IMG,
        (f * pc[1] / pc[2] + 0.5) * H_IMG,
    ])


def unproject_at_z(cam, u, v, zf):
    """Intersect pixel ray (u, v) with vertical plane Z = zf -> (x_world, y_world)."""
    f, r1, r2, r3, _, cam_c = cam
    d_cam = np.array([((u / W_IMG - 0.5) * ASPECT) / f, (v / H_IMG - 0.5) / f, 1.0])
    dw = np.array([np.dot(r1, d_cam), np.dot(r2, d_cam), np.dot(r3, d_cam)])
    if abs(dw[2]) < 1e-6:
        return None
    lam = (zf - cam_c[2]) / dw[2]
    if lam <= 0:
        return None
    return float(cam_c[0] + lam * dw[0]), float(cam_c[1] + lam * dw[1])


def crop_bounds(pf, ph, hp, pad_x_mul, pad_top_mul, pad_bot_mul):
    """Compute integer image crop [x0, y0, x1, y1] and upscaling factor."""
    px = max(24.0, hp * pad_x_mul)
    pt = max(12.0, hp * pad_top_mul)
    pb = max(12.0, hp * pad_bot_mul)
    x0 = max(0, int(round(min(pf[0], ph[0]) - px)))
    x1 = min(int(W_IMG), int(round(max(pf[0], ph[0]) + px)))
    y0 = max(0, int(round(ph[1] - pt)))
    y1 = min(int(H_IMG), int(round(pf[1] + pb)))
    scale = float(np.clip(200.0 / hp, 3.5, 8.0))
    return x0, y0, x1, y1, scale


def select_candidate(res, x0, y0, scale, pf, ph, hp):
    """Select the YOLO pose detection matching the tracked player's (head, feet) geometry."""
    if res.keypoints is None or len(res.keypoints) == 0:
        return None
    boxes = res.boxes.xyxy.cpu().numpy() / scale + np.array([x0, y0, x0, y0])
    confs = res.boxes.conf.cpu().numpy()
    kpts_all = res.keypoints.xy.cpu().numpy() / scale + np.array([x0, y0])
    kconf_all = res.keypoints.conf.cpu().numpy()

    exp_cx = 0.5 * (pf[0] + ph[0])
    exp_sh_y = ph[1] + 0.17 * hp
    best_i, best_score = None, -1e9

    for i, b in enumerate(boxes):
        bh = b[3] - b[1]
        if not (0.45 * hp <= bh <= 1.85 * hp):
            continue
        if pf[1] < 350.0 and abs(b[3] - pf[1]) > 0.50 * hp:
            continue
        if b[1] > ph[1] + 0.55 * hp:
            continue
        bcx = 0.5 * (b[0] + b[2])
        dx_c = abs(bcx - exp_cx) / hp
        if dx_c > 0.75:
            continue

        kc = kconf_all[i]
        kp = kpts_all[i]
        sh_pts = [kp[k] for k in (5, 6) if kc[k] > 0.2]
        if sh_pts:
            sh_my = float(np.mean([p[1] for p in sh_pts]))
            if sh_my < ph[1] - 0.28 * hp or sh_my > ph[1] + 0.60 * hp:
                continue
            sh_err = float(np.hypot(np.mean([p[0] for p in sh_pts]) - ph[0], sh_my - exp_sh_y) / hp)
        else:
            sh_err = float(dx_c)
        if sh_err > 0.70:
            continue

        ank_pts = [kp[k] for k in (15, 16) if kc[k] > 0.2]
        ank_err = (
            float(abs(np.mean([p[1] for p in ank_pts]) - pf[1]) / hp)
            if ank_pts
            else float(abs(b[3] - pf[1]) / hp)
        )
        if pf[1] < 350.0 and ank_err > 0.50:
            continue

        score = float(confs[i]) - 1.2 * sh_err - 0.8 * ank_err
        if score > best_score:
            best_score = score
            best_i = i

    if best_i is None:
        return None
    return {
        "kpts": kpts_all[best_i][COCO_SLICE].tolist(),
        "kconf": kconf_all[best_i][COCO_SLICE].tolist(),
        "box_conf": float(confs[best_i]),
    }


def extract_raw_poses(video_path, model_path, cams, pmap, hmap):
    """Run batched cropped YOLO11s-pose + second-pass rescue across START_F..END_F."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, START_F)
    frames = {}
    for f in range(START_F, END_F + 1):
        ok, fr = cap.read()
        if not ok:
            break
        frames[f] = fr
    cap.release()
    if len(frames) != (END_F - START_F + 1):
        raise RuntimeError(f"Expected {END_F - START_F + 1} frames, read {len(frames)}")

    model = YOLO(model_path)
    raw = {"near": {}, "far": {}}
    t0 = time.time()

    for side in ("near", "far"):
        crops, meta = [], []
        for f in range(START_F, END_F + 1):
            cam = cams[f]
            _, px, pz, _ = pmap[side][f]
            _, dx, dy, _ = hmap[side][f]
            pf = project_px(cam, [px, 0.0, pz])
            ph = project_px(cam, [px + dx, NOMINAL_EYE_H + dy, pz])
            hp = max(20.0, float(pf[1] - ph[1]))
            x0, y0, x1, y1, sc = crop_bounds(pf, ph, hp, 1.15, 0.42, 0.28)
            up = cv2.resize(frames[f][y0:y1, x0:x1], (0, 0), fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC)
            crops.append(up)
            meta.append((f, x0, y0, sc, pf, ph, hp))
            if len(crops) == 32 or f == END_F:
                results = model(crops, imgsz=384, conf=0.05, verbose=False)
                for res, (ff, cx0, cy0, sc_, pf_, ph_, hp_) in zip(results, meta):
                    det = select_candidate(res, cx0, cy0, sc_, pf_, ph_, hp_)
                    if det is not None:
                        raw[side][ff] = det
                crops, meta = [], []

        # Rescue missed frames with alternate crop padding and resolution
        missed = [f for f in range(START_F, END_F + 1) if f not in raw[side]]
        rescued = 0
        for f in missed:
            cam = cams[f]
            _, px, pz, _ = pmap[side][f]
            _, dx, dy, _ = hmap[side][f]
            pf = project_px(cam, [px, 0.0, pz])
            ph = project_px(cam, [px + dx, NOMINAL_EYE_H + dy, pz])
            hp = max(20.0, float(pf[1] - ph[1]))
            for px_m, pt_m, imgsz, cth in ((1.35, 0.45, 256, 0.015), (1.05, 0.35, 384, 0.015)):
                x0, y0, x1, y1, sc = crop_bounds(pf, ph, hp, px_m, pt_m, 0.28)
                up = cv2.resize(frames[f][y0:y1, x0:x1], (0, 0), fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC)
                res = model(up, imgsz=imgsz, conf=cth, verbose=False)[0]
                det = select_candidate(res, x0, y0, sc, pf, ph, hp)
                if det is not None:
                    raw[side][f] = det
                    rescued += 1
                    break

        print(
            f"{side} raw pose: pass1={len(frames) - len(missed)}/{len(frames)}, "
            f"rescued={rescued}, total={len(raw[side])}/{len(frames)} ({time.time() - t0:.1f}s)"
        )
    return raw


def solve_flip_dp(fs, arr):
    """Resolve whole-body L/R flips via Viterbi DP using shoulder polarity + temporal continuity."""
    n = len(fs)
    if n == 0:
        return arr, 0

    def pose(k, state):
        return arr[k, SWAP_LR] if state == 1 else arr[k]

    def unary(k, state):
        p = pose(k, state)
        if min(p[0, 2], p[1, 2]) < 0.25:
            return 0.0
        sd = p[1, 0] - p[0, 0]
        return max(0.0, -sd - 0.02) * 3.0

    joint_weights = np.array([1.5, 1.5, 1.0, 1.0, 0.6, 0.6])

    def trans(k0, s0, k1, s1):
        p0, p1 = pose(k0, s0), pose(k1, s1)
        dt = max(1, int(fs[k1] - fs[k0]))
        cost, wsum = 0.0, 0.0
        for j in range(6):
            w = joint_weights[j] * min(p0[j, 2], p1[j, 2])
            if w < 0.15:
                continue
            d = math.hypot(p1[j, 0] - p0[j, 0], p1[j, 1] - p0[j, 1])
            cost += w * min(d, 0.6)
            wsum += w
        return (cost / max(wsum, 1e-6)) / math.sqrt(dt)

    dp = np.zeros((n, 2), dtype=np.float64)
    bt = np.zeros((n, 2), dtype=np.int32)
    dp[0, 0] = unary(0, 0)
    dp[0, 1] = unary(0, 1)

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


def reject_spikes_worst_first(grid, valid, j):
    """Iteratively reject isolated trajectory spikes without discarding real fast swing peaks."""
    dropped = 0
    th_hi = SPIKE_ERR_THRESH[j]
    step_min = SPIKE_STEP_THRESH[j]
    while True:
        idxs = np.where(valid[:, j])[0]
        cands = []
        for pk in range(1, len(idxs) - 1):
            i0, i1, i2 = int(idxs[pk - 1]), int(idxs[pk]), int(idxs[pk + 1])
            if i2 - i0 > 4:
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


def smooth_preserve_swings(vals, valid_mask, confs, win=5):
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
            peak_w = np.clip((dev - 0.06) / 0.12, 0.0, 0.85) * np.clip((c_seg - 0.35) / 0.45, 0.0, 1.0)
            out[i:e] = sg * (1.0 - peak_w[:, None]) + seg * peak_w[:, None]
        i = e
    return out


def clean_and_smooth_side(raw_side, cams, pmap_side, hmap_side, side):
    """Unproject, fix flips, reject outliers, fill short gaps, smooth, and format contract records."""
    sign = SIDE_RIGHT_SIGN[side]
    n_all = END_F - START_F + 1

    fs_list, rows = [], []
    bad_frame_sh = 0
    for f in range(START_F, END_F + 1):
        rec = raw_side.get(f)
        if rec is None:
            continue
        _, px, pz, _ = pmap_side[f]
        _, hdx, hdy, _ = hmap_side[f]
        eye_x = px + hdx
        eye_h = NOMINAL_EYE_H + hdy
        pts = np.zeros((6, 3), dtype=np.float64)
        valid_ray = True
        for j in range(6):
            uv = rec["kpts"][j]
            xy = unproject_at_z(cams[f], uv[0], uv[1], pz)
            if xy is None:
                valid_ray = False
                break
            pts[j] = [(xy[0] - eye_x) * sign, xy[1], rec["kconf"][j]]
        if not valid_ray:
            continue
        sh_ys = [pts[j, 1] for j in (0, 1) if pts[j, 2] >= MIN_JOINT_CONF]
        if sh_ys:
            mean_sh_y = float(np.mean(sh_ys))
            if mean_sh_y < eye_h - 0.65 or mean_sh_y > eye_h + 0.15:
                bad_frame_sh += 1
                continue
        fs_list.append(f)
        rows.append(pts)

    fs = np.array(fs_list, dtype=np.int32)
    arr = np.array(rows, dtype=np.float64)
    fixed, n_swapped = solve_flip_dp(fs, arr)

    grid = np.zeros((n_all, 6, 3), dtype=np.float64)
    valid = np.zeros((n_all, 6), dtype=bool)
    for k, f in enumerate(fs):
        gi = int(f - START_F)
        for j in range(6):
            r, h, c = fixed[k, j]
            if c >= MIN_JOINT_CONF and abs(r) <= 1.5 and 0.15 <= h <= 2.55:
                grid[gi, j] = [r, h, c]
                valid[gi, j] = True

    # Reject temporal spikes proximal-to-distal first so shoulder spikes don't blame elbows
    spikes = {JOINTS[j]: reject_spikes_worst_first(grid, valid, j) for j in range(6)}

    # Reject remaining anthropometric limb-length violations
    limb_drops = 0
    for sh, el, wr in ((0, 2, 4), (1, 3, 5)):
        for i in range(n_all):
            if valid[i, sh] and valid[i, el]:
                if math.hypot(grid[i, el, 0] - grid[i, sh, 0], grid[i, el, 1] - grid[i, sh, 1]) > MAX_UPPER_ARM_M:
                    valid[i, el] = False
                    limb_drops += 1
            if valid[i, el] and valid[i, wr]:
                if math.hypot(grid[i, wr, 0] - grid[i, el, 0], grid[i, wr, 1] - grid[i, el, 1]) > MAX_FOREARM_M:
                    valid[i, wr] = False
                    limb_drops += 1
            elif valid[i, sh] and valid[i, wr]:
                if math.hypot(grid[i, wr, 0] - grid[i, sh, 0], grid[i, wr, 1] - grid[i, sh, 1]) > MAX_ARM_REACH_M:
                    valid[i, wr] = False
                    limb_drops += 1

    # Fill short gaps (<= MAX_GAP_FILL_FRAMES) and smooth
    raw_cov = {JOINTS[j]: int(valid[:, j].sum()) for j in range(6)}
    filled_valid = valid.copy()
    smoothed_xy = np.zeros((n_all, 6, 2), dtype=np.float64)
    confs_out = grid[:, :, 2].copy()

    for j in range(6):
        idxs = np.where(valid[:, j])[0]
        vals = grid[:, j, :2].copy()
        for k in range(len(idxs) - 1):
            gap = int(idxs[k + 1] - idxs[k] - 1)
            if 1 <= gap <= MAX_GAP_FILL_FRAMES:
                for q in range(1, gap + 1):
                    ii = int(idxs[k]) + q
                    alpha = q / (gap + 1)
                    vals[ii] = vals[idxs[k]] * (1.0 - alpha) + vals[idxs[k + 1]] * alpha
                    confs_out[ii, j] = min(confs_out[idxs[k], j], confs_out[idxs[k + 1], j]) * 0.5
                    filled_valid[ii, j] = True
        smoothed_xy[:, j, :] = smooth_preserve_swings(vals, filled_valid[:, j], confs_out[:, j])

    final_cov = {JOINTS[j]: int(filled_valid[:, j].sum()) for j in range(6)}
    # Contract order: t, rw, lw, re, le, rs, ls
    out_order = (("rw", 5), ("lw", 4), ("re", 3), ("le", 2), ("rs", 1), ("ls", 0))
    records = []
    for i in range(n_all):
        f = START_F + i
        rec = {"t": round(float(f) / FPS, 3)}
        for name, j in out_order:
            if filled_valid[i, j]:
                r = round(float(smoothed_xy[i, j, 0]), 3)
                h = round(float(np.clip(smoothed_xy[i, j, 1], 0.05, 2.70)), 3)
                c = round(float(np.clip(confs_out[i, j], 0.05, 1.0)), 3)
                rec[name] = [r, h, c]
            else:
                rec[name] = [0, 0, 0]
        records.append(rec)

    stats = {
        "total_frames": n_all,
        "swapped_frames": n_swapped,
        "bad_shoulder_frames": bad_frame_sh,
        "limb_drops": limb_drops,
        "spikes_removed": spikes,
        "raw_cov": raw_cov,
        "final_cov": final_cov,
    }
    return records, stats


def main():
    video_path, corners_path, player_path, model_path, out_path = resolve_paths()
    with open(corners_path) as fp:
        corners_data = json.load(fp)
    with open(player_path) as fp:
        player_data = json.load(fp)

    cams = {f: solve_camera(corners_data[str(f)]["corners"]) for f in range(START_F, END_F + 1)}
    pmap = {s: {int(round(p[0] * FPS)): p for p in player_data[s]} for s in ("near", "far")}
    hmap = {s: {int(round(p[0] * FPS)): p for p in player_data[f"{s}Head"]} for s in ("near", "far")}

    raw = extract_raw_poses(video_path, model_path, cams, pmap, hmap)

    arms = {}
    for side in ("near", "far"):
        records, stats = clean_and_smooth_side(raw[side], cams, pmap[side], hmap[side], side)
        arms[side] = records
        n = stats["total_frames"]
        cov_str = ", ".join(
            f"{j}:{stats['raw_cov'][j]}/{n}->{stats['final_cov'][j]}/{n} ({100*stats['final_cov'][j]/n:.1f}%)"
            for j in JOINTS
        )
        print(
            f"{side} cleaned: flipped={stats['swapped_frames']}, bad_sh={stats['bad_shoulder_frames']}, "
            f"limb_drops={stats['limb_drops']}, spikes={stats['spikes_removed']}"
        )
        print(f"  coverage: {cov_str}")

    with open(out_path, "w") as fp:
        json.dump(arms, fp, separators=(",", ":"))
    print(f"Wrote {out_path} ({os.path.getsize(out_path)} bytes)")


if __name__ == "__main__":
    main()
