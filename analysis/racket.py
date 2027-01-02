"""Extract per-frame 25fps racket shaft direction evidence from broadcast video.

Reads court geometry, tracked player positions, head offsets, and wrist/elbow/shoulder
anchors, then detects thin dark/specular shaft + hollow oval hoop features around the
hitting wrist(s) against a homography-aligned court background and local temporal
motion contrast. Outputs unit 3D direction components (right, up) in player
coordinates with confidence, omitting occluded or ambiguous frames.
"""

from collections import deque
import json
import math
import os
import sys
import cv2
import numpy as np


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W_IMG, H_IMG = 640.0, 360.0
ASPECT = W_IMG / H_IMG
FPS = 25.0
START_F = 125
END_F = 1461
NOMINAL_EYE_H = 1.64
SIDE_RIGHT_SIGN = {"near": 1.0, "far": -1.0}

CORNERS_WORLD = np.array(
    [[-5.485, -11.885], [5.485, -11.885], [5.485, 11.885], [-5.485, 11.885]],
    dtype=np.float64,
)

# Racket geometry in meters matching src/scene.js and src/armPose.js:
# grip ~0.075m from butt, hoop center at 0.495m => grip-to-hoop-center = 0.42m, tip = 0.592m.
L_HOOP_C = 0.42
L_TIP = 0.592

# Bottom-left broadcast scoreboard box in 640x360 coordinates.
SCOREBOARD_Y0 = 292
SCOREBOARD_X1 = 198

DEFAULT_CLIP_REL = "test-clip.mp4"


def _pick_first(candidates):
    for p in candidates:
        if not p:
            continue
        expanded = os.path.expanduser(p)
        if os.path.isfile(expanded):
            return os.path.abspath(expanded)
    return None


def resolve_paths():
    """Resolve input and output file paths portably via env vars or repo defaults."""
    clip = _pick_first([
        os.environ.get("TENNIS_CLIP"),
        os.path.join(REPO_ROOT, DEFAULT_CLIP_REL),
    ])
    corners_p = _pick_first([
        os.environ.get("COURT_CORNERS_JSON"),
        os.path.join(REPO_ROOT, "analysis", "court_corners.json"),
    ])
    pdata_p = _pick_first([
        os.environ.get("PLAYER_DATA_JSON"),
        os.path.join(REPO_ROOT, "player-data.json"),
    ])
    arms_p = _pick_first([
        os.environ.get("ARMS_JSON"),
        os.path.join(REPO_ROOT, "arms.json"),
    ])
    out_p = os.environ.get("RACKET_OUT_JSON") or os.path.join(REPO_ROOT, "racket.json")

    missing = [
        name for name, val in [
            ("TENNIS_CLIP", clip),
            ("court_corners.json", corners_p),
            ("player-data.json", pdata_p),
            ("arms.json", arms_p),
        ]
        if val is None
    ]
    if missing:
        raise FileNotFoundError(f"Missing required input(s): {', '.join(missing)}")
    return clip, corners_p, pdata_p, arms_p, os.path.abspath(out_p)


def solve_cam(corners_px):
    """Recover camera intrinsics (focal length f) and extrinsics from 4 court corners."""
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
    f2_num = m20 * m21 * (-(m00 * m01 + m10 * m11)) + (m20 * m20 - m21 * m21) * (
        -(m00 * m00 + m10 * m10 - m01 * m01 - m11 * m11)
    )
    f2_den = (m20 * m21) ** 2 + (m20 * m20 - m21 * m21) ** 2
    f = math.sqrt(max(1e-6, f2_num / f2_den))
    v1 = np.array([m00 / f, m10 / f, m20], dtype=np.float64)
    v3 = np.array([m01 / f, m11 / f, m21], dtype=np.float64)
    vt = np.array([m02 / f, m12 / f, 1.0], dtype=np.float64)
    scale = 0.5 * (np.linalg.norm(v1) + np.linalg.norm(v3))
    r1 = v1 / np.linalg.norm(v1)
    v3o = v3 - np.dot(v3, r1) * r1
    r3 = v3o / np.linalg.norm(v3o)
    r2 = np.cross(r3, r1)
    r2 /= np.linalg.norm(r2)
    t = vt / scale
    return f, r1, r2, r3, t


def project_px(cam, xyz):
    f, r1, r2, r3, t = cam
    pc = r1 * xyz[0] + r2 * xyz[1] + r3 * xyz[2] + t
    u = ((f * pc[0] / pc[2]) / ASPECT + 0.5) * W_IMG
    v = (f * pc[1] / pc[2] + 0.5) * H_IMG
    return np.array([u, v], dtype=np.float64), float(pc[2])


def jacobian_uv(cam, xyz):
    """Exact numerical 2x3 image-plane Jacobian d(u, v) / d(X, Y, Z) at world xyz."""
    eps = 1e-3
    uv0, _ = project_px(cam, xyz)
    jac = np.zeros((2, 3), dtype=np.float64)
    for k in range(3):
        d = np.zeros(3, dtype=np.float64)
        d[k] = eps
        uv1, _ = project_px(cam, xyz + d)
        jac[:, k] = (uv1 - uv0) / eps
    return jac


def build_court_background(cap, corner_pts):
    """Build median court background aligned into frame 556 reference geometry."""
    ref_f = 556 if 556 in corner_pts else sorted(corner_pts.keys())[len(corner_pts) // 2]
    ref_c = corner_pts[ref_f]
    warped = []
    for f in range(START_F + 5, END_F, 30):
        if f not in corner_pts:
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, frame = cap.read()
        if not ok:
            continue
        h_mat = cv2.getPerspectiveTransform(corner_pts[f], ref_c)
        warped.append(
            cv2.warpPerspective(
                frame, h_mat, (int(W_IMG), int(H_IMG)),
                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
            )
        )
    if not warped:
        raise RuntimeError("Failed to sample background reference frames from video")
    return ref_c, np.median(np.stack(warped, axis=0), axis=0).astype(np.uint8)


def sample_map(arr, xs, ys):
    h, w = arr.shape
    xi = np.clip(np.round(xs).astype(np.int32), 0, w - 1)
    yi = np.clip(np.round(ys).astype(np.int32), 0, h - 1)
    return arr[yi, xi]


def draw_seg_mask(mask, p0, p1, radius_px, trim_end_px=0.0):
    v = p1 - p0
    length = float(np.linalg.norm(v))
    if length < 1.0:
        return
    if trim_end_px > 0.0:
        if length <= trim_end_px:
            return
        p1 = p0 + v * ((length - trim_end_px) / length)
    cv2.line(
        mask,
        (int(round(p0[0])), int(round(p0[1]))),
        (int(round(p1[0])), int(round(p1[1]))),
        1.0,
        max(2, int(round(2.0 * radius_px))),
    )


def build_evidence_maps(frame_win, corner_pts, bg_ref, ref_c, f, side, cam, player_pos, head_off, arm):
    """Construct upsampled racket evidence map, motion map, body mask, and crop metadata."""
    sign = SIDE_RIGHT_SIGN[side]
    rw_r, rw_h, rw_c = arm["rw"]
    lw_r, lw_h, lw_c = arm["lw"]
    re_r, re_h, re_c = arm["re"]
    le_r, le_h, le_c = arm["le"]
    rs_r, rs_h, rs_c = arm["rs"]
    ls_r, ls_h, ls_c = arm["ls"]
    if rw_c < 0.20 and lw_c < 0.20:
        return None

    _, px, pz, _ = player_pos
    _, dx, dy, _ = head_off
    eye_x = px + dx

    pf, _ = project_px(cam, [px, 0.0, pz])
    ph, _ = project_px(cam, [eye_x, NOMINAL_EYE_H + dy, pz])
    hp = max(18.0, float(pf[1] - ph[1]))

    rw_xyz = np.array([eye_x + rw_r * sign, rw_h, pz], dtype=np.float64)
    rw_uv, pc_z = project_px(cam, rw_xyz)
    lw_uv, _ = project_px(cam, [eye_x + lw_r * sign, lw_h, pz])
    re_uv, _ = project_px(cam, [eye_x + re_r * sign, re_h, pz])
    le_uv, _ = project_px(cam, [eye_x + le_r * sign, le_h, pz])
    rs_uv, _ = project_px(cam, [eye_x + rs_r * sign, rs_h, pz])
    ls_uv, _ = project_px(cam, [eye_x + ls_r * sign, ls_h, pz])

    s_px = float(cam[0] * H_IMG / pc_z)
    up_scale = 2 if side == "near" else 3
    cx, cy = 0.5 * (pf[0] + ph[0]), 0.5 * (pf[1] + ph[1])
    half = int(round(hp * 1.30))
    x0, x1 = max(0, int(cx - half)), min(int(W_IMG), int(cx + half))
    y0, y1 = max(0, int(cy - half)), min(int(H_IMG), int(cy + half))
    cw, ch = x1 - x0, y1 - y0
    if cw < 16 or ch < 16:
        return None

    cc_c = corner_pts[f]
    t_shift = np.array([[1.0, 0.0, -x0], [0.0, 1.0, -y0], [0.0, 0.0, 1.0]], dtype=np.float64)
    h_bg = cv2.getPerspectiveTransform(ref_c, cc_c)
    bg_crop = cv2.warpPerspective(
        bg_ref, t_shift @ h_bg, (cw, ch),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
    ).astype(np.float32)
    fc_crop = frame_win[f][y0:y1, x0:x1].astype(np.float32)
    fc_l = fc_crop.mean(axis=2)

    # 1px-tolerant background match on court (2px above far baseline for homography parallax)
    far_wall_y = 0.5 * (cc_c[0, 1] + cc_c[1, 1]) - y0
    bg_pad = np.pad(bg_crop, ((2, 2), (2, 2), (0, 0)), mode="edge")
    min_bg1 = np.full((ch, cw), 1e9, dtype=np.float32)
    min_bg2 = np.full((ch, cw), 1e9, dtype=np.float32)
    min_bg_l = np.zeros((ch, cw), dtype=np.float32)
    best_dl = np.full((ch, cw), 1e9, dtype=np.float32)
    for dy_p in range(-2, 3):
        for dx_p in range(-2, 3):
            sub = bg_pad[2 + dy_p : ch + 2 + dy_p, 2 + dx_p : cw + 2 + dx_p]
            d = np.linalg.norm(fc_crop - sub, axis=2)
            min_bg2 = np.minimum(min_bg2, d)
            if abs(dy_p) <= 1 and abs(dx_p) <= 1:
                min_bg1 = np.minimum(min_bg1, d)
                sub_l = sub.mean(axis=2)
                dl = np.abs(fc_l - sub_l)
                better = dl < best_dl
                best_dl = np.where(better, dl, best_dl)
                min_bg_l = np.where(better, sub_l, min_bg_l)
    yy_grid = np.arange(ch, dtype=np.float32)[:, None]
    min_bg = np.where(yy_grid < far_wall_y + 2.0, min_bg2, min_bg1)

    if side == "far":
        loc_warped = []
        for df_l in (-12, -8, 8, 12):
            fn = f + df_l
            if fn in frame_win and fn in corner_pts:
                hw = cv2.getPerspectiveTransform(corner_pts[fn], cc_c)
                loc_warped.append(
                    cv2.warpPerspective(
                        frame_win[fn], t_shift @ hw, (cw, ch),
                        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
                    ).astype(np.float32)
                )
        if len(loc_warped) >= 2:
            loc_bg = np.median(np.stack(loc_warped, axis=0), axis=0)
            lpad = np.pad(loc_bg, ((2, 2), (2, 2), (0, 0)), mode="edge")
            loc_min = np.full((ch, cw), 1e9, dtype=np.float32)
            for dy_p in range(-2, 3):
                for dx_p in range(-2, 3):
                    sub = lpad[2 + dy_p : ch + 2 + dy_p, 2 + dx_p : cw + 2 + dx_p]
                    loc_min = np.minimum(loc_min, np.linalg.norm(fc_crop - sub, axis=2))
            min_bg = np.where(yy_grid < far_wall_y + 4.0, np.minimum(min_bg, loc_min), min_bg)

    sb_y0 = max(0, SCOREBOARD_Y0 - y0)
    sb_x1 = max(0, SCOREBOARD_X1 - x0)
    if sb_y0 < ch and sb_x1 > 0:
        min_bg[sb_y0:ch, 0:sb_x1] = 0.0
        min_bg2[sb_y0:ch, 0:sb_x1] = 0.0

    # Symmetric min motion across f+-1 and f+-2 suppresses trailing/leading ghosting
    mot_diffs, mot_l_diffs = {}, {}
    for df in (-2, -1, 1, 2):
        fn = f + df
        if fn in frame_win and fn in corner_pts:
            hw = cv2.getPerspectiveTransform(corner_pts[fn], cc_c)
            fw = cv2.warpPerspective(
                frame_win[fn], t_shift @ hw, (cw, ch),
                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
            ).astype(np.float32)
            mot_diffs[df] = np.linalg.norm(fc_crop - fw, axis=2)
            mot_l_diffs[df] = fw.mean(axis=2) - fc_l
    m1 = np.minimum(mot_diffs[-1], mot_diffs[1]) if (-1 in mot_diffs and 1 in mot_diffs) else np.zeros((ch, cw), dtype=np.float32)
    m2 = np.minimum(mot_diffs[-2], mot_diffs[2]) if (-2 in mot_diffs and 2 in mot_diffs) else np.zeros((ch, cw), dtype=np.float32)
    mot = np.maximum(m1, 0.85 * m2)

    md1 = np.minimum(np.clip(mot_l_diffs[-1], 0.0, 80.0), np.clip(mot_l_diffs[1], 0.0, 80.0)) if (-1 in mot_l_diffs and 1 in mot_l_diffs) else np.zeros((ch, cw), dtype=np.float32)
    md2 = np.minimum(np.clip(mot_l_diffs[-2], 0.0, 80.0), np.clip(mot_l_diffs[2], 0.0, 80.0)) if (-2 in mot_l_diffs and 2 in mot_l_diffs) else np.zeros((ch, cw), dtype=np.float32)
    mot_dark = np.maximum(md1, 0.85 * md2)

    if sb_y0 < ch and sb_x1 > 0:
        mot[sb_y0:ch, 0:sb_x1] = 0.0
        mot_dark[sb_y0:ch, 0:sb_x1] = 0.0

    # Suppress 1.5px homography jitter on static white court lines and painted logos (MELBOURNE/KIA)
    # without attenuating thin dark racket rims over blue court.
    bg_l = bg_crop.mean(axis=2)
    bg_max_l2 = cv2.dilate(bg_l, np.ones((5, 5), np.float32))
    static_white_jitter = (bg_max_l2 > 148.0) & (fc_l > 118.0) & (mot < 20.0)
    static_court_match = (min_bg2 < 16.0) & (mot < 16.0) & (fc_l >= min_bg_l - 6.0)
    min_bg = np.where((yy_grid >= far_wall_y + 2.0) & static_court_match, min_bg2, min_bg)

    fc_rb = fc_crop[:, :, 2] - fc_crop[:, :, 0]
    not_warm_skin = (fc_rb <= 7.0).astype(np.float32)
    eff_bg_l = np.minimum(min_bg_l, 128.0)
    bg_not_white = np.where(((min_bg_l > 160.0) & (fc_l > 88.0)) | static_white_jitter, 0.10, 1.0).astype(np.float32)
    dark_vs_bg = np.clip(eff_bg_l - fc_l, 0.0, 75.0) * (min_bg > 10.0) * not_warm_skin * bg_not_white

    is_dark_bg = (min_bg_l < 95.0).astype(np.float32)
    not_bright_warm = np.where((is_dark_bg < 0.5) & ((fc_l > min_bg_l + 15.0) | (fc_rb > 8.0)), 0.10, 1.0).astype(np.float32)

    min_bg_c = np.clip(min_bg, 0.0, 85.0)
    mot_c = np.clip(mot, 0.0, 85.0)
    fg_raw = np.maximum(min_bg_c, 1.15 * mot_c)
    fg_raw = np.where(static_white_jitter, fg_raw * 0.20, fg_raw)

    up_sz = (cw * up_scale, ch * up_scale)
    fg_up = cv2.resize(fg_raw, up_sz, interpolation=cv2.INTER_CUBIC)
    mot_up = cv2.resize(mot_c, up_sz, interpolation=cv2.INTER_CUBIC)
    dark_up = cv2.resize(dark_vs_bg, up_sz, interpolation=cv2.INTER_CUBIC)
    mdark_up = cv2.resize(mot_dark * not_warm_skin * bg_not_white, up_sz, interpolation=cv2.INTER_CUBIC)
    nbw_up = cv2.resize(not_bright_warm, up_sz, interpolation=cv2.INTER_LINEAR)
    bnw_up = cv2.resize(bg_not_white, up_sz, interpolation=cv2.INTER_LINEAR)
    dbg_up = cv2.resize(is_dark_bg, up_sz, interpolation=cv2.INTER_LINEAR)
    fc_l_up = cv2.resize(fc_l, up_sz, interpolation=cv2.INTER_LINEAR)
    bg_l_up = cv2.resize(min_bg_l, up_sz, interpolation=cv2.INTER_LINEAR)
    warm_up = cv2.resize(fc_rb, up_sz, interpolation=cv2.INTER_LINEAR)

    s_up = s_px * up_scale
    k_open = max(5, int(round(0.13 * s_up)) | 1)
    ker_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open, k_open))
    fg_thin = np.clip(fg_up - cv2.morphologyEx(fg_up, cv2.MORPH_OPEN, ker_open), 0.0, 85.0)
    mot_thin = np.clip(mot_up - cv2.morphologyEx(mot_up, cv2.MORPH_OPEN, ker_open), 0.0, 85.0)

    # Larger (~15cm) bright/warm morphological body mask avoids swallowing thin white racket hoops;
    # seal 1px outer silhouette halos on near without encroaching on extended far rackets.
    bright_warm_fg = ((fg_up > 18.0) & ((fc_l_up > bg_l_up - 4.0) | (warm_up > 7.0))).astype(np.float32)
    k_body = max(5, int(round(0.15 * s_up)) | 1)
    body_up = cv2.morphologyEx(bright_warm_fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_body, k_body)))
    if side == "near":
        body_halo = ((fg_up > 12.0) & ((fc_l_up > bg_l_up - 2.0) | (warm_up > 5.0))).astype(np.float32)
        body_up = np.maximum(body_up, cv2.dilate(body_up, np.ones((3, 3), np.float32)) * body_halo)

    sh_mid = (0.5 * (rs_uv + ls_uv) - np.array([x0, y0])) * up_scale
    hip_mid = np.array([sh_mid[0], (0.42 * pf[1] + 0.58 * ph[1] - y0) * up_scale], dtype=np.float64)
    head_eye = (ph - np.array([x0, y0])) * up_scale
    head_cap = head_eye + np.array([0.0, -0.06 * s_up])
    head_chin = head_eye + np.array([0.0, 0.07 * s_up])
    pf_c = (pf - np.array([x0, y0])) * up_scale

    rw_c_xy = (rw_uv - np.array([x0, y0])) * up_scale
    lw_c_xy = (lw_uv - np.array([x0, y0])) * up_scale
    re_c_xy = (re_uv - np.array([x0, y0])) * up_scale
    le_c_xy = (le_uv - np.array([x0, y0])) * up_scale
    rs_c_xy = (rs_uv - np.array([x0, y0])) * up_scale
    ls_c_xy = (ls_uv - np.array([x0, y0])) * up_scale

    cv2.circle(body_up, (int(round(head_cap[0])), int(round(head_cap[1]))), max(2, int(round(0.17 * s_up))), 1.0, -1)
    cv2.circle(body_up, (int(round(head_chin[0])), int(round(head_chin[1]))), max(2, int(round(0.14 * s_up))), 1.0, -1)
    head_halo_mask = np.zeros_like(body_up)
    cv2.circle(head_halo_mask, (int(round(head_eye[0])), int(round(head_eye[1] - 0.04 * s_up))), max(3, int(round(0.28 * s_up))), 1.0, -1)
    head_fg = ((fg_up > 12.0) & ((fc_l_up > bg_l_up + 3.0) | (warm_up > 4.0) | (bg_l_up > 120.0))).astype(np.float32)
    body_up = np.maximum(body_up, head_halo_mask * head_fg)

    draw_seg_mask(body_up, sh_mid, hip_mid, 0.20 * s_up)
    if rs_c >= 0.25 and ls_c >= 0.25:
        draw_seg_mask(body_up, rs_c_xy, ls_c_xy, 0.13 * s_up)

    leg_top_y = hip_mid[1] - 0.04 * s_up
    pts_legs = np.array([
        [sh_mid[0] - 0.48 * s_up, leg_top_y],
        [sh_mid[0] + 0.48 * s_up, leg_top_y],
        [pf_c[0] + 0.62 * s_up, pf_c[1] + 0.10 * s_up],
        [pf_c[0] - 0.62 * s_up, pf_c[1] + 0.10 * s_up],
    ], dtype=np.int32)
    leg_poly = np.zeros_like(body_up)
    cv2.fillPoly(leg_poly, [pts_legs], 1.0)
    pts_lunge = np.array([
        [sh_mid[0] - 0.56 * s_up, leg_top_y],
        [sh_mid[0] + 0.56 * s_up, leg_top_y],
        [pf_c[0] + 0.90 * s_up, pf_c[1] + 0.15 * s_up],
        [pf_c[0] - 0.90 * s_up, pf_c[1] + 0.15 * s_up],
    ], dtype=np.int32)
    lunge_poly = np.zeros_like(body_up)
    cv2.fillPoly(lunge_poly, [pts_lunge], 1.0)
    leg_fg = ((fg_up > 11.0) & ((fc_l_up > bg_l_up - 6.0) | (warm_up > 4.0))).astype(np.float32)
    shoe_fg = ((fg_up > 11.0) & ((fc_l_up > bg_l_up + 4.0) | (warm_up > 5.0))).astype(np.float32)
    body_up = np.maximum(body_up, np.maximum(leg_poly * leg_fg, lunge_poly * shoe_fg))

    arm_bright_mask = np.zeros_like(body_up)
    if rs_c >= 0.25 and re_c >= 0.25:
        draw_seg_mask(body_up, rs_c_xy, re_c_xy, 0.075 * s_up)
    if re_c >= 0.25 and rw_c >= 0.25:
        draw_seg_mask(body_up, re_c_xy, rw_c_xy, 0.070 * s_up, trim_end_px=0.06 * s_up)
        draw_seg_mask(arm_bright_mask, re_c_xy, rw_c_xy, 0.105 * s_up, trim_end_px=0.06 * s_up)
    if ls_c >= 0.25 and le_c >= 0.25:
        draw_seg_mask(body_up, ls_c_xy, le_c_xy, 0.075 * s_up)
    if le_c >= 0.25 and lw_c >= 0.25:
        draw_seg_mask(body_up, le_c_xy, lw_c_xy, 0.070 * s_up, trim_end_px=0.06 * s_up)
        draw_seg_mask(arm_bright_mask, le_c_xy, lw_c_xy, 0.105 * s_up, trim_end_px=0.06 * s_up)
    arm_bright_fg = ((fc_l_up > bg_l_up + 10.0) | (warm_up > 5.0)).astype(np.float32)
    body_up = np.maximum(body_up, arm_bright_mask * arm_bright_fg)

    fist_mask = np.zeros_like(body_up)
    cv2.circle(fist_mask, (int(round(rw_c_xy[0])), int(round(rw_c_xy[1]))), max(2, int(round(0.08 * s_up))), 1.0, -1)
    if lw_c >= 0.30:
        cv2.circle(fist_mask, (int(round(lw_c_xy[0])), int(round(lw_c_xy[1]))), max(2, int(round(0.08 * s_up))), 1.0, -1)

    body_up = np.clip(body_up, 0.0, 1.0)

    if side == "near":
        court_ev = np.maximum(dark_up, 1.25 * mdark_up) + (0.45 * fg_thin + 0.40 * mot_thin) * nbw_up * bnw_up
        wall_ev = 0.85 * fg_thin + 0.70 * mot_thin
        raw_ev = court_ev * (1.0 - dbg_up) + wall_ev * dbg_up
    else:
        not_shorts_warm = np.where(warm_up > 14.0, 0.15, 1.0).astype(np.float32)
        not_wall_logo = np.where((is_dark_bg > 0.5) & (fc_l > 155.0) & (mot < 12.0), 0.10, 1.0).astype(np.float32)
        nwl_up = cv2.resize(not_wall_logo, up_sz, interpolation=cv2.INTER_LINEAR)
        raw_ev = (np.maximum(dark_up, 1.15 * mdark_up) + 0.75 * fg_thin + 0.55 * mot_thin) * not_shorts_warm * bnw_up * nwl_up

    # Suppress static leg/shoe edges inside leg_poly without re-injecting bright/dark leg blobs
    static_suppress = np.where(leg_poly > 0.5, 0.08, 1.0).astype(np.float32)
    racket_map = raw_ev * static_suppress * (1.0 - 0.94 * body_up) * (1.0 - 0.92 * fist_mask)
    if sb_y0 < ch and sb_x1 > 0:
        sb_y0_u = max(0, sb_y0 * up_scale)
        sb_x1_u = min(cw * up_scale, sb_x1 * up_scale)
        racket_map[sb_y0_u:, :sb_x1_u] = 0.0
        mot_thin[sb_y0_u:, :sb_x1_u] = 0.0
    racket_map = cv2.GaussianBlur(racket_map, (3, 3), 0.7)
    rim_map = 0.5 * racket_map + 0.5 * cv2.dilate(racket_map, np.ones((3, 3), np.float32))

    return {
        "racket_map": racket_map,
        "rim_map": rim_map,
        "mot_thin": mot_thin,
        "body_up": body_up,
        "leg_poly": leg_poly,
        "sh_mid": sh_mid,
        "hip_mid": hip_mid,
        "pf_c": pf_c,
        "rw_xyz": rw_xyz,
        "rw_c_xy": rw_c_xy,
        "lw_c_xy": lw_c_xy,
        "re_c_xy": re_c_xy,
        "s_px": s_px,
        "s_up": s_up,
        "rw_c": rw_c,
        "lw_c": lw_c,
        "re_c": re_c,
        "rw_r": rw_r,
        "rw_h": rw_h,
        "lw_r": lw_r,
        "lw_h": lw_h,
    }


def _sample_hoop_interior(racket_map, hcx, hcy, ct, st, s_up):
    """Sample inner core of the oval hoop to distinguish hollow rings from solid blobs."""
    d_ax = 0.045 * s_up
    dx = np.stack([np.zeros_like(ct), ct * d_ax, -ct * d_ax, -st * d_ax, st * d_ax], axis=-1)
    dy = np.stack([np.zeros_like(st), st * d_ax, -st * d_ax, ct * d_ax, -ct * d_ax], axis=-1)
    xs = np.asarray(hcx)[..., None] + dx
    ys = np.asarray(hcy)[..., None] + dy
    return sample_map(racket_map, xs, ys).mean(axis=-1)


def score_angle_grid(
    racket_map, rim_map, mot_thin, body_up, ax, ay, anch_pen, thetas, rhos, b_widths, s_up,
    fa_unit=None, grip_unit=None,
):
    """Evaluate shaft + hollow oval hoop score across (thetas, rhos, b_widths) at anchor (ax, ay)."""
    cos_t = np.cos(thetas)
    sin_t = np.sin(thetas)
    phis = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
    cos_p, sin_p = np.cos(phis), np.sin(phis)
    sa = sin_p > 0.25
    sb = sin_p < -0.25
    fa = cos_p > 0.20
    ra = cos_p < -0.20

    # Soft directional alignment with visible forearm / 2HBH grip axis
    dir_bias = np.zeros(len(thetas), dtype=np.float64)
    if fa_unit is not None:
        dot_fa = cos_t * fa_unit[0] + sin_t * fa_unit[1]
        # Penalize shafts folding >140deg directly back along forearm into body/arm
        dir_bias -= 4.5 * np.maximum(0.0, -dot_fa - 0.76)
    if grip_unit is not None:
        dot_grip = cos_t * grip_unit[0] + sin_t * grip_unit[1]
        dir_bias += 2.0 * np.maximum(0.0, dot_grip)

    best_sc = -1e9
    best_th = 0.0
    best_rho = rhos[0]
    angle_max = np.full(len(thetas), -1e9, dtype=np.float64)

    for rho in rhos:
        rs_m = np.array([0.14, 0.19, 0.24, 0.29]) * rho * s_up
        ro_m = np.array([0.66, 0.76, 0.86]) * rho * s_up

        sx = ax + cos_t[:, None] * rs_m[None, :]
        sy = ay + sin_t[:, None] * rs_m[None, :]
        s_center = sample_map(racket_map, sx, sy).mean(axis=1)

        flank_off = 0.10 * s_up
        s_fp = sample_map(racket_map, sx - sin_t[:, None] * flank_off, sy + cos_t[:, None] * flank_off).mean(axis=1)
        s_fn = sample_map(racket_map, sx + sin_t[:, None] * flank_off, sy - cos_t[:, None] * flank_off).mean(axis=1)
        s_shaft = s_center - 0.75 * 0.5 * (s_fp + s_fn)

        ox = ax + cos_t[:, None] * ro_m[None, :]
        oy = ay + sin_t[:, None] * ro_m[None, :]
        s_beyond = sample_map(racket_map, ox, oy).mean(axis=1)

        hcx = ax + cos_t * (L_HOOP_C * rho * s_up)
        hcy = ay + sin_t * (L_HOOP_C * rho * s_up)
        hc_body = sample_map(body_up, hcx, hcy)
        s_interior = _sample_hoop_interior(racket_map, hcx, hcy, cos_t, sin_t, s_up)

        for bm in b_widths:
            a_px = 0.165 * rho * s_up
            b_px = bm * s_up
            along = L_HOOP_C * rho * s_up + a_px * cos_p[None, :]
            perp = b_px * sin_p[None, :]
            hx = ax + cos_t[:, None] * along - sin_t[:, None] * perp
            hy = ay + sin_t[:, None] * along + cos_t[:, None] * perp
            rim_vals = sample_map(rim_map, hx, hy)
            s_rim_mean = rim_vals.mean(axis=1)
            s_rim_two = np.minimum(rim_vals[:, sa].mean(axis=1), rim_vals[:, sb].mean(axis=1))
            s_rim_front = rim_vals[:, fa].mean(axis=1)
            s_rim_rear = rim_vals[:, ra].mean(axis=1)
            s_rim = (
                0.35 * s_rim_mean
                + 0.25 * s_rim_two
                + 0.20 * s_rim_front
                + 0.20 * np.minimum(s_rim_front, s_rim_rear)
            )
            s_rim_mot = sample_map(mot_thin, hx, hy).mean(axis=1)

            ext_off = (bm + 0.09) * s_up
            s_hext = 0.5 * (
                sample_map(racket_map, hcx - sin_t * ext_off, hcy + cos_t * ext_off)
                + sample_map(racket_map, hcx + sin_t * ext_off, hcy - cos_t * ext_off)
            )
            eff_shaft = np.minimum(s_shaft, 1.35 * np.maximum(s_rim, 0.0) + 5.0)
            total = (
                0.45 * eff_shaft
                + 1.75 * (s_rim - 0.70 * s_hext)
                + 0.30 * s_rim_mot
                - 0.45 * s_interior
                - 0.65 * s_beyond
                - 45.0 * hc_body
                - 3.0 * anch_pen
                + dir_bias
            )
            angle_max = np.maximum(angle_max, total)
            idx = int(np.argmax(total))
            if float(total[idx]) > best_sc:
                best_sc = float(total[idx])
                best_th = float(thetas[idx])
                best_rho = float(rho)
    return best_sc, best_th, best_rho, angle_max


def estimate_rho_from_profile(racket_map, ax, ay, theta, s_up, fallback_rho):
    """Estimate foreshortening rho in [0.45, 1.0] from distal hoop profile along theta."""
    ct, st = math.cos(theta), math.sin(theta)
    nx, ny = -st, ct
    r_grid = np.linspace(0.14, 0.72, 24)
    perp_offs = np.array([-0.11, -0.055, 0.0, 0.055, 0.11]) * s_up
    xs = ax + ct * (r_grid[:, None] * s_up) + nx * perp_offs[None, :]
    ys = ay + st * (r_grid[:, None] * s_up) + ny * perp_offs[None, :]
    prof = sample_map(racket_map, xs, ys).max(axis=1)
    flank1 = sample_map(racket_map, ax + ct * (r_grid * s_up) + nx * (0.22 * s_up), ay + st * (r_grid * s_up) + ny * (0.22 * s_up))
    flank2 = sample_map(racket_map, ax + ct * (r_grid * s_up) - nx * (0.22 * s_up), ay + st * (r_grid * s_up) - ny * (0.22 * s_up))
    prof_net = np.clip(prof - 0.5 * 0.5 * (flank1 + flank2), 0.0, 100.0)
    peak_distal = float(np.max(prof_net[4:19]))
    if peak_distal < 6.0:
        return fallback_rho
    thresh = max(4.5, 0.25 * peak_distal)
    last_active = -1
    gap = 0
    for k in range(4, 20):
        if prof_net[k] >= thresh:
            last_active = k
            gap = 0
        elif last_active >= 0:
            gap += 1
            if gap >= 3:
                break
    if last_active < 0:
        return fallback_rho
    rho_est = float(np.clip(float(r_grid[last_active]) / L_TIP, 0.45, 1.0))
    return max(fallback_rho, rho_est) if abs(rho_est - fallback_rho) < 0.45 else fallback_rho


def eval_hoop_metrics(racket_map, rim_map, body_up, leg_poly, ax, ay, theta, rho, s_up):
    ct, st = math.cos(theta), math.sin(theta)
    phis = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
    cos_p, sin_p = np.cos(phis), np.sin(phis)
    sa = sin_p > 0.25
    sb = sin_p < -0.25
    fa = cos_p > 0.20
    ra = cos_p < -0.20
    ra = cos_p < -0.20

    rs_m = np.array([0.14, 0.19, 0.24, 0.29]) * rho * s_up
    sx = ax + ct * rs_m
    sy = ay + st * rs_m
    s_c = sample_map(racket_map, sx, sy).mean()
    flank = 0.10 * s_up
    fp = sample_map(racket_map, sx - st * flank, sy + ct * flank).mean()
    fn = sample_map(racket_map, sx + st * flank, sy - ct * flank).mean()
    s_shaft = float(s_c - 0.75 * 0.5 * (fp + fn))

    ro_m = np.array([0.66, 0.76, 0.86]) * rho * s_up
    s_beyond = float(sample_map(racket_map, ax + ct * ro_m, ay + st * ro_m).mean())
    hcx = ax + ct * (L_HOOP_C * rho * s_up)
    hcy = ay + st * (L_HOOP_C * rho * s_up)
    hc_body = float(sample_map(body_up, np.array([hcx]), np.array([hcy]))[0])
    hc_leg = float(sample_map(leg_poly, np.array([hcx]), np.array([hcy]))[0])
    s_interior = float(_sample_hoop_interior(racket_map, hcx, hcy, ct, st, s_up))

    best_m = None
    for bm in (0.050, 0.085, 0.120):
        a_px = 0.165 * rho * s_up
        b_px = bm * s_up
        along = L_HOOP_C * rho * s_up + a_px * cos_p
        perp = b_px * sin_p
        hx = ax + ct * along - st * perp
        hy = ay + st * along + ct * perp
        rv = sample_map(rim_map, hx, hy)
        s_rim_mean = float(rv.mean())
        s_rim_two = float(min(rv[sa].mean(), rv[sb].mean()))
        s_rim_front = float(rv[fa].mean())
        s_rim_rear = float(rv[ra].mean())
        s_rim = 0.45 * s_rim_mean + 0.30 * s_rim_two + 0.25 * s_rim_front
        rim_cov = float((rv > 5.0).mean())
        ext = (bm + 0.09) * s_up
        s_hext = 0.5 * float(
            sample_map(racket_map, np.array([hcx - st * ext]), np.array([hcy + ct * ext]))[0]
            + sample_map(racket_map, np.array([hcx + st * ext]), np.array([hcy - ct * ext]))[0]
        )
        key = s_rim - 0.70 * s_hext
        if best_m is None or key > best_m["key"]:
            best_m = {
                "key": key, "s_shaft": s_shaft, "s_rim": s_rim,
                "s_rim_two": s_rim_two, "s_rim_front": s_rim_front,
                "s_rim_rear": s_rim_rear, "s_interior": s_interior,
                "rim_cov": rim_cov, "s_beyond": s_beyond,
                "hcx": hcx, "hcy": hcy,
                "hc_body": hc_body, "hc_leg": hc_leg,
            }
    return best_m


def detect_racket(frame_win, corner_pts, bg_ref, ref_c, f, side, cam, player_pos, head_off, arm):
    """Detect racket shaft direction and calibrated confidence for one player-frame."""
    ev = build_evidence_maps(frame_win, corner_pts, bg_ref, ref_c, f, side, cam, player_pos, head_off, arm)
    if ev is None:
        return None

    rw_c, lw_c, re_c = ev["rw_c"], ev["lw_c"], ev["re_c"]
    s_up = ev["s_up"]
    anchors = [(ev["rw_c_xy"], 0.0, rw_c)] if rw_c >= 0.20 else []
    wrist_dist_m = math.hypot(ev["rw_r"] - ev["lw_r"], ev["rw_h"] - ev["lw_h"])
    if rw_c >= 0.20 and lw_c >= 0.35 and wrist_dist_m < 0.26:
        anchors.append((0.5 * (ev["rw_c_xy"] + ev["lw_c_xy"]), 0.24, min(rw_c, lw_c)))
        if lw_c >= 0.45 and ev["lw_h"] >= ev["rw_h"] - 0.08:
            anchors.append((ev["lw_c_xy"], 0.38, lw_c))
    elif rw_c < 0.40 and lw_c >= 0.40 and wrist_dist_m < 0.36:
        anchors.append((ev["lw_c_xy"], 0.6, lw_c))
    if not anchors:
        return None

    fa_unit = None
    if rw_c >= 0.25 and re_c >= 0.30:
        fv = ev["rw_c_xy"] - ev["re_c_xy"]
        fl = float(np.linalg.norm(fv))
        if fl >= 0.10 * s_up:
            fa_unit = fv / fl

    grip_unit = None
    if rw_c >= 0.30 and lw_c >= 0.35 and 0.06 <= wrist_dist_m <= 0.26 and ev["lw_h"] >= ev["rw_h"] - 0.08:
        gv = ev["lw_c_xy"] - ev["rw_c_xy"]
        gl = float(np.linalg.norm(gv))
        if gl >= 0.04 * s_up:
            grip_unit = gv / gl

    cand_anchors = []
    for base_xy, base_pen, base_conf in anchors:
        off_steps = (-0.04, 0.0, 0.04) if base_conf >= 0.55 else (-0.08, -0.04, 0.0, 0.04, 0.08)
        max_d = 0.06 if base_conf >= 0.55 else 0.10
        for ox in off_steps:
            for oy in off_steps:
                d_m = math.hypot(ox, oy)
                if d_m > max_d:
                    continue
                cand_anchors.append((base_xy + np.array([ox * s_up, oy * s_up]), base_pen + d_m / 0.10))

    coarse_thetas = np.linspace(0.0, 2.0 * np.pi, 36, endpoint=False)
    rhos = (0.48, 0.60, 0.72, 0.85, 0.98)
    b_widths = (0.050, 0.085, 0.120)

    coarse_best = None
    coarse_angle_scores = None
    for anch_xy, anch_pen in cand_anchors:
        sc, th, rho, ang_sc = score_angle_grid(
            ev["racket_map"], ev["rim_map"], ev["mot_thin"], ev["body_up"],
            anch_xy[0], anch_xy[1], anch_pen, coarse_thetas, rhos, b_widths, s_up,
            fa_unit=fa_unit, grip_unit=grip_unit,
        )
        if coarse_best is None or sc > coarse_best[0]:
            coarse_best = (sc, th, rho, anch_xy[0], anch_xy[1], anch_pen)
            coarse_angle_scores = ang_sc

    _, th0, _, ax, ay, anch_pen = coarse_best
    ang_diff = np.abs(np.arctan2(np.sin(coarse_thetas - th0), np.cos(coarse_thetas - th0)))
    far_mask = ang_diff > np.deg2rad(45.0)
    second_score = float(np.max(coarse_angle_scores[far_mask]))

    fine_thetas = th0 + np.deg2rad(np.linspace(-10.0, 10.0, 11))
    best_sc, best_th, best_rho, _ = score_angle_grid(
        ev["racket_map"], ev["rim_map"], ev["mot_thin"], ev["body_up"],
        ax, ay, anch_pen, fine_thetas, rhos, b_widths, s_up,
        fa_unit=fa_unit, grip_unit=grip_unit,
    )
    ratio = second_score / max(best_sc, 1e-6)

    thr = 14.0 if side == "near" else 9.0
    min_rim = 7.5 if side == "near" else 5.5
    min_two = 4.5 if side == "near" else 3.5
    min_front = 4.5 if side == "near" else 3.5
    min_cov = 0.42 if side == "near" else 0.35

    rho_est = estimate_rho_from_profile(ev["racket_map"], ax, ay, best_th, s_up, best_rho)
    m_raw = eval_hoop_metrics(ev["racket_map"], ev["rim_map"], ev["body_up"], ev["leg_poly"], ax, ay, best_th, best_rho, s_up)
    m_est = eval_hoop_metrics(ev["racket_map"], ev["rim_map"], ev["body_up"], ev["leg_poly"], ax, ay, best_th, rho_est, s_up)
    use_est = (
        m_est["s_rim_front"] >= min_front
        and m_est["s_interior"] <= 0.85 * m_est["s_rim"]
        and (m_est["s_rim_front"] >= m_raw["s_rim_front"] or m_est["s_rim"] >= m_raw["s_rim"])
    )
    rho_true = rho_est if use_est else best_rho
    m = m_est if use_est else m_raw

    solid_blob = (m["s_interior"] > 0.78 * m["s_rim"] and m["s_shaft"] < 5.5) or (m["s_interior"] > 1.75 * m["s_rim"])
    normal_ok = (
        m["s_shaft"] >= 2.0
        and m["s_rim"] >= min_rim
        and m["s_rim_two"] >= min_two
        and m["s_rim_front"] >= min_front
        and m["rim_cov"] >= min_cov
        and (m["s_interior"] <= 1.05 * m["s_rim"] or (m["s_shaft"] >= 7.5 and m["s_rim_two"] >= 1.4 * min_two))
    )
    crisp_hoop_ok = (
        m["s_rim"] >= 2.4 * min_rim
        and m["s_rim_two"] >= 2.1 * min_two
        and m["s_rim_front"] >= 2.0 * min_front
        and m["s_rim_rear"] >= 0.75 * min_front
        and m["rim_cov"] >= 0.67
        and m["s_interior"] <= 0.60 * m["s_rim"]
        and m["s_shaft"] >= -5.5
        and not (math.sin(best_th) > 0.45 and ev["rw_h"] > 0.70)
    )
    blur_hoop_ok = (
        m["s_rim"] >= 2.2 * min_rim
        and m["s_rim_two"] >= 2.0 * min_two
        and m["s_rim_front"] >= 2.5 * min_front
        and m["rim_cov"] >= 0.55
        and m["s_interior"] <= 1.25 * m["s_rim"]
        and m["s_shaft"] >= 1.5
    )
    in_leg_zone = m["hc_leg"] >= 0.5 or (
        m["hcy"] > ev["hip_mid"][1] and abs(m["hcx"] - ev["pf_c"][0]) < 0.75 * s_up
    )
    down_leg_shoe = (
        in_leg_zone
        and math.sin(best_th) > 0.42
        and ev["rw_h"] > 0.70
        and not (m["s_shaft"] >= 4.5 and m["s_interior"] < 0.65 * m["s_rim"] and m["hc_body"] < 0.25)
    )
    down_into_body = (
        math.sin(best_th) > 0.65
        and ev["rw_h"] > 0.95
        and abs(m["hcx"] - ev["sh_mid"][0]) < 0.50 * s_up
        and m["hcy"] > ev["sh_mid"][1]
        and not (rho_true >= 0.68 and m["s_shaft"] >= 6.0 and m["s_interior"] < 0.50 * m["s_rim"])
    )
    not_on_body = m["hc_body"] < 0.45 and not down_leg_shoe and not down_into_body and not solid_blob
    passed = (
        best_sc > thr
        and ratio < 0.78
        and not_on_body
        and (normal_ok or crisp_hoop_ok or blur_hoop_ok)
    )
    if not passed:
        return None

    # Calibrated confidence in [0.30, 0.98]
    margin_f = min(1.0, max(0.0, (best_sc - thr) / (3.0 * thr)))
    uniq_f = min(1.0, max(0.0, (0.78 - ratio) / 0.55))
    rim_f = min(1.0, m["rim_cov"]) * min(1.0, min(m["s_rim"] / (3.0 * min_rim), m["s_rim_two"] / (3.0 * min_two)))
    anchor_f = min(1.0, 0.4 + 0.6 * rw_c) * (1.0 if m["s_shaft"] >= 3.0 else 0.85)
    conf = 0.30 + 0.68 * (0.30 * margin_f + 0.25 * uniq_f + 0.30 * rim_f + 0.15 * anchor_f)
    conf = float(max(0.01, min(0.99, conf)))
    if conf < 0.30:
        return None

    # Lift 2D pixel offset to unit 3D direction via perspective Jacobian
    sign = SIDE_RIGHT_SIGN[side]
    du_px = math.cos(best_th) * (L_HOOP_C * rho_true * ev["s_px"])
    dv_px = math.sin(best_th) * (L_HOOP_C * rho_true * ev["s_px"])
    jac = jacobian_uv(cam, ev["rw_xyz"])
    dp_m = np.array([du_px, dv_px], dtype=np.float64) / L_HOOP_C
    d_w, _, _, _ = np.linalg.lstsq(jac, dp_m, rcond=None)
    norm_dw = float(np.linalg.norm(d_w))
    if not math.isfinite(norm_dw):
        return None
    if norm_dw > 1.0:
        d_w = d_w / norm_dw

    right = float(d_w[0] * sign)
    up = float(d_w[1])
    mag = math.hypot(right, up)
    if mag > 1.0:
        scale = 0.9999 / mag
        right *= scale
        up *= scale

    return {
        "t": round(f / FPS, 3),
        "right": round(right, 4),
        "up": round(up, 4),
        "confidence": round(conf, 3),
    }


def filter_temporal_outliers(records):
    """Omit uncorroborated single-frame glitches and 1-frame flip spikes without inventing values."""
    by_f = {int(round(r["t"] * FPS)): r for r in records}
    pass1 = {}
    for f, r in sorted(by_f.items()):
        has_near_nb = any((f + df) in by_f for df in (-2, -1, 1, 2))
        if not has_near_nb and r["confidence"] < 0.78:
            continue

        prev_r = by_f.get(f - 1)
        next_r = by_f.get(f + 1)
        if prev_r is not None and next_r is not None:
            d_pn = prev_r["right"] * next_r["right"] + prev_r["up"] * next_r["up"]
            d_fp = r["right"] * prev_r["right"] + r["up"] * prev_r["up"]
            d_fn = r["right"] * next_r["right"] + r["up"] * next_r["up"]
            if d_pn > 0.25 and d_fp < -0.35 and d_fn < -0.35:
                continue
        pass1[f] = r

    kept = []
    for f, r in sorted(pass1.items()):
        prev_r = pass1.get(f - 1)
        next_r = pass1.get(f + 1)
        mag = math.hypot(r["right"], r["up"])
        flip_reject = False
        for nb_f, nb in ((f - 1, prev_r), (f + 1, next_r)):
            if nb is None:
                continue
            nb_mag = math.hypot(nb["right"], nb["up"])
            dot = r["right"] * nb["right"] + r["up"] * nb["up"]
            if mag > 0.35 and nb_mag > 0.35 and dot < -0.45:
                other_f = f + (f - nb_f)
                other = pass1.get(other_f)
                other_agrees = (
                    other is not None
                    and (r["right"] * other["right"] + r["up"] * other["up"]) > 0.20
                )
                if not other_agrees and r["confidence"] <= nb["confidence"] + 0.05:
                    flip_reject = True
                    break
        if flip_reject:
            continue

        kept.append(r)
    return kept


def validate_output(out):
    """Enforce output schema and physical invariants at boundary."""
    assert set(out.keys()) == {"near", "far"}, f"Unexpected keys: {list(out.keys())}"
    for side in ("near", "far"):
        prev_t = -1.0
        for row in out[side]:
            t, r, u, c = row["t"], row["right"], row["up"], row["confidence"]
            assert all(math.isfinite(v) for v in (t, r, u, c)), f"Non-finite entry in {side}: {row}"
            assert t > prev_t, f"Non-monotonic t in {side}: {t} <= {prev_t}"
            assert math.hypot(r, u) <= 1.0 + 1e-6, f"Unit disk violated in {side}: {row}"
            assert 0.0 < c <= 1.0, f"Invalid confidence in {side}: {row}"
            prev_t = t


def extract_all():
    clip_p, corners_p, pdata_p, arms_p, out_p = resolve_paths()
    with open(corners_p, "r", encoding="utf-8") as fh:
        corners_raw = json.load(fh)
    with open(pdata_p, "r", encoding="utf-8") as fh:
        pdata = json.load(fh)
    with open(arms_p, "r", encoding="utf-8") as fh:
        arms_data = json.load(fh)

    corner_pts = {
        int(k): np.array(v["corners"], dtype=np.float32)
        for k, v in corners_raw.items()
    }
    cams = {f: solve_cam(corner_pts[f]) for f in corner_pts if START_F <= f <= END_F}
    pmap = {s: {int(round(p[0] * FPS)): p for p in pdata[s]} for s in ("near", "far")}
    hmap = {s: {int(round(p[0] * FPS)): p for p in pdata[f"{s}Head"]} for s in ("near", "far")}
    amap = {s: {int(round(a["t"] * FPS)): a for a in arms_data[s]} for s in ("near", "far")}

    cap = cv2.VideoCapture(clip_p)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {clip_p}")

    ref_c, bg_ref = build_court_background(cap, corner_pts)

    buf_lo = max(0, START_F - 12)
    buf_hi = END_F + 12
    cap.set(cv2.CAP_PROP_POS_FRAMES, buf_lo)
    frame_win = {}
    next_read = buf_lo

    def _fill_up_to(target_hi):
        nonlocal next_read
        while next_read <= target_hi:
            ok, fr = cap.read()
            if not ok:
                break
            frame_win[next_read] = fr
            next_read += 1

    out = {"near": [], "far": []}
    for f in range(START_F, END_F + 1):
        _fill_up_to(min(buf_hi, f + 12))
        for old_f in [k for k in frame_win if k < f - 12]:
            del frame_win[old_f]
        if f not in frame_win or f not in cams:
            continue
        cam = cams[f]
        for side in ("near", "far"):
            if f not in pmap[side] or f not in hmap[side] or f not in amap[side]:
                continue
            rec = detect_racket(
                frame_win, corner_pts, bg_ref, ref_c, f, side, cam,
                pmap[side][f], hmap[side][f], amap[side][f],
            )
            if rec is not None:
                # Clamp tiny rounding overshoot cleanly within unit disk
                mag = math.hypot(rec["right"], rec["up"])
                if mag > 1.0:
                    rec["right"] = round(rec["right"] / (mag * 1.0002), 4)
                    rec["up"] = round(rec["up"] / (mag * 1.0002), 4)
                out[side].append(rec)

    cap.release()
    for side in ("near", "far"):
        out[side] = filter_temporal_outliers(out[side])
    validate_output(out)
    with open(out_p, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    return out_p, out


if __name__ == "__main__":
    out_path, result = extract_all()
    total = END_F - START_F + 1
    for side in ("near", "far"):
        n = len(result[side])
        mean_c = sum(r["confidence"] for r in result[side]) / max(1, n)
        print(f"{side}: {n}/{total} ({100.0 * n / total:.1f}%), mean_conf={mean_c:.3f}")
    print(f"Wrote {out_path}")
