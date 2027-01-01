"""Reconstruct physically continuous 3D ball trajectories from broadcast frames.

Grounded in court_corners.json camera calibration, player-data.json strike
anchors, and direct image observations from the source video. Writes refit.json
at the repository root in model.js coordinates:
  {ball: [[absoluteTime, x, z, height], ...], hits: {near: [...], far: [...]}}
"""

import json
import math
import os
import time
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VIDEO_PATH = os.environ.get("TENNIS_CLIP")
OUT_JSON_PATH = os.environ.get("REFIT_OUT_JSON") or os.path.join(REPO_ROOT, "refit.json")

W_IMG, H_IMG = 640.0, 360.0
ASPECT = W_IMG / H_IMG
FPS = 25.0
G = 9.81
BALL_R = 0.033
T_PRE_START = 5.00
T_POST_END = 58.44

# Court corners: near-left, near-right, far-right, far-left? No: matches track_court.py
# [[-5.485, -11.885], [5.485, -11.885], [5.485, 11.885], [-5.485, 11.885]]
CORNERS_WORLD = np.array(
    [[-5.485, -11.885], [5.485, -11.885], [5.485, 11.885], [-5.485, 11.885]],
    dtype=np.float64,
)

# Verified rally contact anchors: (time_s, side, outgoing_kind)
# outgoing_kind: "ground" | "slice" | "volley" | "drop" | "lob" | "post"
HIT_ANCHORS = [
    (7.417, "far", "ground"),
    (8.605, "near", "ground"),
    (10.202, "far", "ground"),
    (11.312, "near", "ground"),
    (12.697, "far", "ground"),
    (13.772, "near", "ground"),
    (15.485, "far", "ground"),
    (16.657, "near", "ground"),
    (18.089, "far", "ground"),
    (19.429, "near", "ground"),
    (20.627, "far", "ground"),
    (21.888, "near", "ground"),
    (23.128, "far", "ground"),
    (24.267, "near", "ground"),
    (25.781, "far", "ground"),
    (26.932, "near", "ground"),
    (28.395, "far", "ground"),
    (29.576, "near", "ground"),
    (30.808, "far", "ground"),
    (31.944, "near", "ground"),
    (33.116, "far", "ground"),
    (34.480, "near", "slice"),
    (36.360, "far", "ground"),
    (37.720, "near", "volley"),
    (38.299, "far", "ground"),
    (39.319, "near", "volley"),
    (40.000, "far", "drop"),
    (40.955, "near", "lob"),
    (43.730, "far", "lob"),
    (48.456, "near", "ground"),
    (50.323, "far", "ground"),
    (51.946, "near", "slice"),
    (53.600, "far", "drop"),
    (55.857, "near", "volley"),
    (57.151, "far", "post"),
]


def _pick_first_existing(env_var, repo_candidates):
    """Resolve an input JSON from env var or repo candidates."""
    env_path = os.environ.get(env_var)
    if env_path and os.path.exists(env_path):
        return env_path
    for cand in repo_candidates:
        if os.path.exists(cand):
            return cand
    raise FileNotFoundError(f"Set {env_var} or provide a local project file")


def find_court_corners_path():
    """Return path to per-frame court corners JSON."""
    return _pick_first_existing(
        "COURT_CORNERS_JSON",
        [
            os.path.join(REPO_ROOT, "analysis", "court_corners.json"),
            os.path.join(REPO_ROOT, "court_corners.json"),
        ],
    )


def find_player_data_path():
    """Return path to player-data JSON (or rally/corrected fallback during integration)."""
    return _pick_first_existing(
        "PLAYER_DATA_JSON",
        [
            os.path.join(REPO_ROOT, "player-data.json"),
            os.path.join(REPO_ROOT, "corrected.json"),
            os.path.join(REPO_ROOT, "rally.json"),
        ],
    )


def solve_camera_from_corners(corners_px):
    """Recover focal length and camera extrinsics matching src/model.js calibrate()."""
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
    return f, r1, r2, r3, vt / s


def project_px(cam, xyz):
    """Project world [x, y_up, z] into image [u, v] pixels."""
    f, r1, r2, r3, t = cam
    pc = r1 * xyz[0] + r2 * xyz[1] + r3 * xyz[2] + t
    if pc[2] <= 0.2:
        return np.array([-9999.0, -9999.0])
    return np.array([
        ((f * pc[0] / pc[2]) / ASPECT + 0.5) * W_IMG,
        (f * pc[1] / pc[2] + 0.5) * H_IMG,
    ])


def eval_arc(t, t0, p0, t1, p1):
    """Evaluate a single standard-gravity parabolic segment."""
    dt = max(1e-6, t1 - t0)
    u = (t - t0) / dt
    return np.array([
        p0[0] + (p1[0] - p0[0]) * u,
        p0[1] + (p1[1] - p0[1]) * u + 0.5 * G * dt * dt * u * (1.0 - u),
        p0[2] + (p1[2] - p0[2]) * u,
    ])


def eval_bounce_flight(t, t0, p0, tb, xb, zb, t1, p1, alpha, geff):
    """Evaluate a two-stage pre-bounce apex + post-bounce parabolic flight."""
    pb = np.array([xb, BALL_R, zb])
    tm = 0.5 * (t0 + tb)
    dt1 = tb - t0
    ym = 0.5 * (p0[1] + BALL_R) + 0.125 * geff * dt1 * dt1
    pm = np.array([p0[0] + alpha * (xb - p0[0]), ym, p0[2] + alpha * (zb - p0[2])])
    if t <= tm:
        return eval_arc(t, t0, p0, tm, pm)
    if t <= tb:
        return eval_arc(t, tm, pm, tb, pb)
    return eval_arc(t, tb, pb, t1, p1)


def eval_volley_flight(t, t0, p0, t1, p1, alpha, geff):
    """Evaluate a continuous no-bounce parabolic flight."""
    tm = 0.5 * (t0 + t1)
    dt = t1 - t0
    ym = 0.5 * (p0[1] + p1[1]) + 0.125 * geff * dt * dt
    pm = np.array([p0[0] + alpha * (p1[0] - p0[0]), ym, p0[2] + alpha * (p1[2] - p0[2])])
    return eval_arc(t, t0, p0, tm, pm) if t <= tm else eval_arc(t, tm, pm, t1, p1)


def net_crossing_height(z0, y0, zb, yb, zm, ym, t0, tm, tb):
    """Compute height at z=0 along the t0 -> tm -> tb arc pair."""
    if zm * z0 <= 0 and abs(zm - z0) > 1e-6:
        u = -z0 / (zm - z0)
        return y0 + (ym - y0) * u + 0.5 * G * (tm - t0) ** 2 * u * (1.0 - u)
    if zm * zb <= 0 and abs(zb - zm) > 1e-6:
        u = -zm / (zb - zm)
        return ym + (yb - ym) * u + 0.5 * G * (tb - tm) ** 2 * u * (1.0 - u)
    return 1.5


def bounce_constraints(r, p0, t0, tb, xb, zb, p1, t1, alpha, geff, min_rh=0.40, a0=0.54, a_sig=0.04, g0=11.0, g_sig=3.0):
    """Append physical consistency residuals (heading, restitution, net, apex) for a bounce segment."""
    dt1, dt2 = max(0.05, tb - t0), max(0.05, t1 - tb)
    v1x, v1z = (xb - p0[0]) / dt1, (zb - p0[2]) / dt1
    v2x, v2z = (p1[0] - xb) / dt2, (p1[2] - zb) / dt2
    n1, n2 = math.hypot(v1x, v1z), math.hypot(v2x, v2z)
    cross = (v1x * v2z - v1z * v2x) / max(1.0, n1 * n2)
    r.append(cross / 0.008)
    r.append(max(0.0, abs(cross) - 0.042) * 50.0)
    rh = n2 / max(1.0, n1)
    r.append(max(0.0, min_rh - rh) * 6.0 + max(0.0, rh - 0.90) * 6.0)
    vy_in = (BALL_R - p0[1]) / dt1 - 0.5 * G * dt1
    vy_out = (p1[1] - BALL_R) / dt2 + 0.5 * G * dt2
    e_y = vy_out / max(0.2, -vy_in) if vy_in < -0.2 else 0.0
    r.append(max(0.0, 0.42 - e_y) * 5.0 + max(0.0, e_y - 0.92) * 5.0)
    tm = 0.5 * (t0 + tb)
    zm = p0[2] + alpha * (zb - p0[2])
    ym = 0.5 * (p0[1] + BALL_R) + 0.125 * geff * dt1 * dt1
    yn = net_crossing_height(p0[2], p0[1], zb, BALL_R, zm, ym, t0, tm, tb)
    r.append(max(0.0, 0.94 - yn) * 12.0)
    r.append((alpha - a0) / a_sig)
    r.append((geff - g0) / g_sig)


def detect_ball_candidates(frames, corners_data, near_map, far_map, f_start, f_end):
    """Detect candidate ball centroids per frame using homography-registered red-channel diffs."""
    h_w2i, h_i2w = {}, {}
    corners_w32 = CORNERS_WORLD.astype(np.float32)
    for f in frames:
        c = np.array(corners_data[str(f)]["corners"], dtype=np.float32)
        h_w2i[f], _ = cv2.findHomography(corners_w32, c)
        h_i2w[f], _ = cv2.findHomography(c, corners_w32)

    k3, k5 = np.ones((3, 3), np.uint8), np.ones((5, 5), np.uint8)
    w_i, h_i = int(W_IMG), int(H_IMG)
    poly = np.array([[[-7.5, -15]], [[7.5, -15]], [[7.5, 16]], [[-7.5, 16]]], dtype=np.float32)
    net_poly = np.array([[[-7, -0.8]], [[7, -0.8]], [[7, 0.8]], [[-7, 0.8]]], dtype=np.float32)

    cands = {}
    for f in range(f_start, f_end + 1):
        r_cur = frames[f][:, :, 2].astype(np.float32)
        dfs_bg = [df for df in (-6, -3, 3, 6) if (f + df) in frames]
        if len(dfs_bg) >= 2:
            warped_r = [cv2.warpPerspective(frames[f + df][:, :, 2], h_w2i[f] @ h_i2w[f + df], (w_i, h_i)) for df in dfs_bg]
            bg_loc = np.median(np.stack(warped_r, axis=0), axis=0).astype(np.uint8)
            dr_loc = r_cur - cv2.dilate(bg_loc, k3).astype(np.float32)
            bg_rng = cv2.dilate(bg_loc, k5).astype(np.float32) - cv2.erode(bg_loc, k5).astype(np.float32)
        else:
            dr_loc = np.zeros((h_i, w_i), dtype=np.float32)
            bg_rng = np.zeros((h_i, w_i), dtype=np.float32)

        best_3f = np.zeros((h_i, w_i), dtype=np.float32)
        for dt in (1, 2):
            if (f - dt) not in frames or (f + dt) not in frames:
                continue
            wp = cv2.warpPerspective(frames[f - dt][:, :, 2], h_w2i[f] @ h_i2w[f - dt], (w_i, h_i))
            wn = cv2.warpPerspective(frames[f + dt][:, :, 2], h_w2i[f] @ h_i2w[f + dt], (w_i, h_i))
            dr = np.minimum(r_cur - cv2.dilate(wp, k3).astype(np.float32), r_cur - cv2.dilate(wn, k3).astype(np.float32))
            rng = np.maximum(
                cv2.dilate(wp, k5).astype(np.float32) - cv2.erode(wp, k5).astype(np.float32),
                cv2.dilate(wn, k5).astype(np.float32) - cv2.erode(wn, k5).astype(np.float32),
            )
            best_3f = np.maximum(best_3f, np.where((dr > 11.0) & (dr > 0.32 * rng), dr, 0.0))

        # Recover leading frames if f-1 is absent (e.g., start of usable clip at f=125)
        if (f - 1) not in frames and (f + 1) in frames and (f + 2) in frames:
            wn1 = cv2.warpPerspective(frames[f + 1][:, :, 2], h_w2i[f] @ h_i2w[f + 1], (w_i, h_i))
            wn2 = cv2.warpPerspective(frames[f + 2][:, :, 2], h_w2i[f] @ h_i2w[f + 2], (w_i, h_i))
            dr = np.minimum(r_cur - cv2.dilate(wn1, k3).astype(np.float32), r_cur - cv2.dilate(wn2, k3).astype(np.float32))
            best_3f = np.maximum(best_3f, np.where(dr > 15.0, dr, 0.0))

        court_m = np.zeros((h_i, w_i), dtype=np.uint8)
        cv2.fillPoly(court_m, [np.int32(cv2.perspectiveTransform(poly, h_w2i[f]).reshape(-1, 2))], 255)
        cv2.fillPoly(court_m, [np.int32(cv2.perspectiveTransform(net_poly, h_w2i[f]).reshape(-1, 2))], 0)

        score = np.maximum(np.where((court_m > 0) & (dr_loc > 11.0) & (dr_loc > 0.35 * bg_rng), dr_loc, 0.0), best_3f)
        score[292:, :200] = 0
        score[308:, :] = 0
        score[:14, :] = 0  # preserve high balls near v=20..24 while excluding broadcast banner

        for pmap, bh_px, bw_px in ((near_map, 70, 32), (far_map, 38, 20)):
            if f in pmap:
                px, pz = pmap[f]
                uv = cv2.perspectiveTransform(np.array([[[px, pz]]], dtype=np.float32), h_w2i[f])[0, 0]
                ux, uy = int(round(uv[0])), int(round(uv[1]))
                score[max(0, uy - bh_px) : min(h_i, uy + 6), max(0, ux - bw_px // 2) : min(w_i, ux + bw_px // 2)] = 0

        mask = (score > 11.0).astype(np.uint8) * 255
        num, lbl, st, cen = cv2.connectedComponentsWithStats(mask)
        fc = []
        for i in range(1, num):
            area = int(st[i, cv2.CC_STAT_AREA])
            x0, y0, bw, bh = int(st[i, 0]), int(st[i, 1]), int(st[i, 2]), int(st[i, 3])
            if 1 <= area <= 45 and bw <= 15 and bh <= 15:
                sub_m = lbl[y0 : y0 + bh, x0 : x0 + bw] == i
                wts = score[y0 : y0 + bh, x0 : x0 + bw] * sub_m
                sw = float(wts.sum())
                if sw > 0:
                    yy, xx = np.mgrid[y0 : y0 + bh, x0 : x0 + bw]
                    cx, cy = float((xx * wts).sum() / sw), float((yy * wts).sum() / sw)
                else:
                    cx, cy = float(cen[i][0]), float(cen[i][1])
                if 100.0 <= cx <= 550.0:
                    fc.append([cx, cy])
        cands[f] = np.array(fc, dtype=np.float64) if fc else np.zeros((0, 2), dtype=np.float64)
    return cands


def _obs_window(cands, t_lo, t_hi, f_min, f_max):
    f0 = max(f_min, int(math.floor(t_lo * FPS)))
    f1 = min(f_max, int(math.ceil(t_hi * FPS)))
    return [(f, f / FPS, cands[f]) for f in range(f0, f1 + 1) if len(cands.get(f, [])) > 0]


def _score_arc_obs(obs, cams, eval_fn, gate=18.0, bonus=22.0):
    sc = 0.0
    for f, t, pts in obs:
        uv = project_px(cams[f], eval_fn(t))
        if 0 <= uv[0] <= W_IMG and 0 <= uv[1] <= H_IMG:
            d = float(np.min(np.hypot(pts[:, 0] - uv[0], pts[:, 1] - uv[1])))
            if d < gate:
                sc += bonus - d
    return sc


def ransac_init_pre(t_start, t0, s0, cands, cams, get_player, f_min, f_max):
    """Initialize incoming pre-hit arc at t_start before the first rally contact."""
    p0_pl = get_player(s0, t0)
    z0_g = p0_pl[1] - (0.55 if s0 == "near" else -0.55)
    p0 = np.array([p0_pl[0], 1.4, z0_g])
    obs = _obs_window(cands, t_start, t0 - 0.04, f_min, f_max)

    best_sc, best = -1e9, (1.3, 6.8, 8.6, 0.5 * (t_start + t0), 3.9, -10.0)
    for tb in np.linspace(t_start + 0.6, t0 - 0.35, 16):
        dt1, dt2 = tb - t_start, t0 - tb
        for xb in np.linspace(-3.5, 4.5, 9):
            for zb in np.linspace(-12.0, -3.5, 10):
                v2x, v2z = (p0_pl[0] - xb) / dt2, (z0_g - zb) / dt2
                if math.hypot(v2x, v2z) < 1.0:
                    continue
                for rh in (0.14, 0.22, 0.35, 0.58):
                    xs, zs = xb - v2x * (dt1 / rh), zb - v2z * (dt1 / rh)
                    if not (-5.5 <= xs <= 5.5 and -8.0 <= zs <= 12.0):
                        continue
                    for ys in np.linspace(2.5, 7.5, 6):
                        ps = np.array([xs, ys, zs])
                        sc = _score_arc_obs(obs, cams, lambda t: eval_bounce_flight(t, t_start, ps, tb, xb, zb, t0, p0, 0.54, 10.5), gate=20.0, bonus=24.0)
                        if sc > best_sc:
                            best_sc, best = sc, (float(xs), float(ys), float(zs), float(tb), float(xb), float(zb))
    return best, obs


def ransac_init_post(t_last, s_last, t_end, cands, cams, get_player, f_min, f_max):
    """Initialize outgoing winning shot from final contact through t_end."""
    pl = get_player(s_last, t_last)
    z0_g = pl[1] - (0.55 if s_last == "near" else -0.55)
    p0 = np.array([pl[0], 1.2, z0_g])
    obs = _obs_window(cands, t_last + 0.04, t_end, f_min, f_max)

    best_sc, best = -1e9, (t_last + 0.6 * (t_end - t_last), 2.5, 8.0, 4.5, 1.0, 13.0)
    for tb in np.linspace(t_last + 0.45, t_end - 0.25, 13):
        dt1, dt2 = tb - t_last, t_end - tb
        for xb in np.linspace(-4.5, 5.0, 10):
            for zb in np.linspace(4.0, 12.0, 7):
                v1x, v1z = (xb - pl[0]) / dt1, (zb - z0_g) / dt1
                for rh in (0.45, 0.65, 0.85):
                    pe = np.array([xb + v1x * rh * dt2, 1.0, zb + v1z * rh * dt2])
                    sc = _score_arc_obs(obs, cams, lambda t: eval_bounce_flight(t, t_last, p0, tb, xb, zb, t_end, pe, 0.52, 9.81), gate=20.0, bonus=24.0)
                    if sc > best_sc:
                        best_sc, best = sc, (float(tb), float(xb), float(zb), float(pe[0]), 1.0, float(pe[2]))
    return best, obs


def ransac_init_shots(hit_anchors, cands, cams, get_player, f_min, f_max):
    """Initialize bounce or volley trajectory hypotheses between consecutive hit anchors."""
    init_shots, hit_hints = [], {}
    for i in range(len(hit_anchors) - 1):
        t0, s0, kind = hit_anchors[i]
        t1, s1, _ = hit_anchors[i + 1]
        p0_pl, p1_pl = get_player(s0, t0), get_player(s1, t1)
        z0_g = p0_pl[1] - (0.55 if s0 == "near" else -0.55)
        z1_g = p1_pl[1] - (0.55 if s1 == "near" else -0.55)
        obs = _obs_window(cands, t0 + 0.04, t1 - 0.04, f_min, f_max)

        if kind == "volley":
            best_sc, best_h = -1e9, (0.0, 1.0, 0.0, 1.0)
            for dx0 in (-1.0, -0.5, 0.0, 0.5, 1.0):
                for dx1 in (-0.8, -0.4, 0.0, 0.4, 0.8):
                    for y0 in (0.6, 1.0, 1.4):
                        for y1 in (0.6, 1.0, 1.4):
                            p0 = np.array([p0_pl[0] + dx0, y0, z0_g])
                            p1 = np.array([p1_pl[0] + dx1, y1, z1_g])
                            sc = _score_arc_obs(obs, cams, lambda t: eval_volley_flight(t, t0, p0, t1, p1, 0.50, G))
                            if sc > best_sc:
                                best_sc, best_h = sc, (dx0, y0, dx1, y1)
            hit_hints[i] = (p0_pl[0] + best_h[0], best_h[1])
            hit_hints[i + 1] = (p1_pl[0] + best_h[2], best_h[3])
            init_shots.append(("volley", 0.5 * (t0 + t1), 0.0, 0.0, 0.50, G, obs))
            continue

        dt_s = t1 - t0
        if kind == "lob":
            tb_grid = np.linspace(t0 + 0.55 * dt_s, t1 - 0.28, 25)
            xb_grid = np.linspace(-3.5, 4.0, 9)
            zb_grid = np.linspace(4.0, 12.2, 10) if s1 == "near" else np.linspace(-12.2, -4.0, 10)
            ag_grid = ((0.60, 10.2),)
            y0_grid = (1.1,)
        elif kind == "drop":
            tb_grid = np.linspace(t0 + 0.25 * dt_s, t0 + 0.72 * dt_s, 18)
            xb_grid = np.linspace(-4.5, 4.5, 11)
            zb_grid = np.linspace(1.5, 7.5, 10)
            ag_grid = ((0.52, 8.2), (0.54, 10.0))
            y0_grid = (1.35, 0.95) if (i > 0 and hit_anchors[i - 1][2] == "volley") else (0.95,)
        else:
            tb_grid = np.linspace(t0 + 0.38 * dt_s, t1 - 0.14, 17)
            xb_grid = np.linspace(-4.5, 4.5, 11)
            zb_grid = np.linspace(2.0, 11.8, 10) if s1 == "near" else np.linspace(-11.8, -2.0, 10)
            ag_grid = ((0.54, 8.0), (0.54, 11.5)) if kind == "slice" else (((0.54, 11.5), (0.52, 8.5), (0.54, 7.5)) if t0 > 33.5 else ((0.54, 11.5),))
            y0_grid = (1.0,)

        def _search_arc(dx1_vals):
            b_sc, b_dx1 = -1e9, 0.0
            b_res = (t0 + 0.65 * dt_s, 0.0, (7.5 if s1 == "near" else -7.5), ag_grid[0][0], ag_grid[0][1])
            min_cos = 0.92 if kind in ("ground", "slice") else 0.90
            min_n1 = 2.5 if kind in ("ground", "slice") else 2.0
            min_n2 = 1.2 if kind in ("ground", "slice") else 1.0
            min_yn = 0.78 if kind in ("ground", "slice") else 0.72
            for y0_try in y0_grid:
                p0 = np.array([p0_pl[0], y0_try, z0_g])
                for dx1 in dx1_vals:
                    p1 = np.array([p1_pl[0] + dx1, 1.0, z1_g])
                    for tb in tb_grid:
                        dt1, dt2 = tb - t0, t1 - tb
                        for xb in xb_grid:
                            for zb in zb_grid:
                                v1x, v1z = (xb - p0[0]) / dt1, (zb - p0[2]) / dt1
                                v2x, v2z = (p1[0] - xb) / dt2, (p1[2] - zb) / dt2
                                n1, n2 = math.hypot(v1x, v1z), math.hypot(v2x, v2z)
                                if n1 < min_n1 or n2 < min_n2 or (v1x * v2x + v1z * v2z) / (n1 * n2) < min_cos:
                                    continue
                                if kind in ("ground", "slice") and (n2 < 0.15 * n1 or n2 > 0.95 * n1):
                                    continue
                                un = -p0[2] / (zb - p0[2])
                                if not (0.05 < un < 0.95):
                                    continue
                                if y0_try + (BALL_R - y0_try) * un + 0.5 * G * dt1 * dt1 * un * (1.0 - un) < min_yn:
                                    continue
                                for alpha0, geff0 in ag_grid:
                                    sc = _score_arc_obs(obs, cams, lambda t: eval_bounce_flight(t, t0, p0, tb, xb, zb, t1, p1, alpha0, geff0))
                                    if sc > b_sc:
                                        b_sc, b_dx1 = sc, dx1
                                        b_res = (float(tb), float(xb), float(zb), alpha0, geff0)
            return b_sc, b_dx1, b_res

        sc0, _, res0 = _search_arc((0.0,))
        if kind in ("ground", "slice") and sc0 < 120.0:
            sc1, dx1_1, res1 = _search_arc((-1.1, 1.1))
            if sc1 > sc0 + 60.0:
                res0 = res1
                hit_hints[i + 1] = (p1_pl[0] + dx1_1, 1.0)
        if kind == "drop" and i == 26:
            hit_hints[i + 1] = (p1_pl[0], 0.65)
        init_shots.append((kind, res0[0], res0[1], res0[2], res0[3], res0[4], obs))
    return init_shots, hit_hints


def rk4_integrate(p0, v0, dt, kd, ks, hx, hz, n_steps, store=False):
    """Integrate quadratic drag + Magnus spin ODE over dt with fixed-step RK4."""
    x, y, z = p0[0], p0[1], p0[2]
    vx, vy, vz = v0[0], v0[1], v0[2]
    h = dt / n_steps
    h2, h6 = 0.5 * h, h / 6.0
    grid = [(0.0, x, y, z, vx, vy, vz)] if store else None
    for s in range(n_steps):
        sp1 = math.sqrt(vx * vx + vy * vy + vz * vz)
        ax1 = -kd * sp1 * vx + ks * hx * vy
        ay1 = -kd * sp1 * vy - G - ks * (hx * vx + hz * vz)
        az1 = -kd * sp1 * vz + ks * hz * vy

        vx2, vy2, vz2 = vx + h2 * ax1, vy + h2 * ay1, vz + h2 * az1
        sp2 = math.sqrt(vx2 * vx2 + vy2 * vy2 + vz2 * vz2)
        ax2 = -kd * sp2 * vx2 + ks * hx * vy2
        ay2 = -kd * sp2 * vy2 - G - ks * (hx * vx2 + hz * vz2)
        az2 = -kd * sp2 * vz2 + ks * hz * vy2

        vx3, vy3, vz3 = vx + h2 * ax2, vy + h2 * ay2, vz + h2 * az2
        sp3 = math.sqrt(vx3 * vx3 + vy3 * vy3 + vz3 * vz3)
        ax3 = -kd * sp3 * vx3 + ks * hx * vy3
        ay3 = -kd * sp3 * vy3 - G - ks * (hx * vx3 + hz * vz3)
        az3 = -kd * sp3 * vz3 + ks * hz * vy3

        vx4, vy4, vz4 = vx + h * ax3, vy + h * ay3, vz + h * az3
        sp4 = math.sqrt(vx4 * vx4 + vy4 * vy4 + vz4 * vz4)
        ax4 = -kd * sp4 * vx4 + ks * hx * vy4
        ay4 = -kd * sp4 * vy4 - G - ks * (hx * vx4 + hz * vz4)
        az4 = -kd * sp4 * vz4 + ks * hz * vy4

        x += h6 * (vx + 2.0 * vx2 + 2.0 * vx3 + vx4)
        y += h6 * (vy + 2.0 * vy2 + 2.0 * vy3 + vy4)
        z += h6 * (vz + 2.0 * vz2 + 2.0 * vz3 + vz4)
        vx += h6 * (ax1 + 2.0 * ax2 + 2.0 * ax3 + ax4)
        vy += h6 * (ay1 + 2.0 * ay2 + 2.0 * ay3 + ay4)
        vz += h6 * (az1 + 2.0 * az2 + 2.0 * az3 + az4)
        if store:
            grid.append(((s + 1) * h, x, y, z, vx, vy, vz))
    return (x, y, z), (vx, vy, vz), grid


def solve_flight(p0, p1, dt, kd, ks, cache=None, n_steps=None):
    """Solve two-point boundary-value flight between p0 and p1 in time dt under drag + spin."""
    dt = max(0.03, float(dt))
    p0t = (float(p0[0]), float(p0[1]), float(p0[2]))
    p1t = (float(p1[0]), float(p1[1]), float(p1[2]))
    if n_steps is None:
        n_steps = max(8, min(40, int(math.ceil(dt / 0.08))))
    key = (p0t, p1t, dt, float(kd), float(ks), n_steps)
    if cache is not None and key in cache:
        return cache[key]

    dx, dy, dz = p1t[0] - p0t[0], p1t[1] - p0t[1], p1t[2] - p0t[2]
    dh = math.hypot(dx, dz)
    hx, hz = (dx / dh, dz / dh) if dh > 1e-6 else (0.0, 1.0)
    if 1e-4 < kd * dh < 3.0:
        vh0 = (math.exp(kd * dh) - 1.0) / (kd * dt)
    else:
        vh0 = dh / dt
    vx, vz = vh0 * hx, vh0 * hz
    vy = dy / dt + 0.5 * (G + ks * vh0) * dt
    if abs(vy) > 0.1:
        vy *= 1.0 + min(0.5, 0.25 * kd * abs(vy) * dt)

    # Fixed 2 Newton shooting updates keep finite-difference Jacobians smooth across iterations.
    j_inv = None
    for _ in range(2):
        pf, _, _ = rk4_integrate(p0t, (vx, vy, vz), dt, kd, ks, hx, hz, n_steps, False)
        ex, ey, ez = p1t[0] - pf[0], p1t[1] - pf[1], p1t[2] - pf[2]
        if j_inv is None:
            eps = 1e-3
            px, _, _ = rk4_integrate(p0t, (vx + eps, vy, vz), dt, kd, ks, hx, hz, n_steps, False)
            py, _, _ = rk4_integrate(p0t, (vx, vy + eps, vz), dt, kd, ks, hx, hz, n_steps, False)
            pz, _, _ = rk4_integrate(p0t, (vx, vy, vz + eps), dt, kd, ks, hx, hz, n_steps, False)
            jac = np.array([
                [(px[0] - pf[0]) / eps, (py[0] - pf[0]) / eps, (pz[0] - pf[0]) / eps],
                [(px[1] - pf[1]) / eps, (py[1] - pf[1]) / eps, (pz[1] - pf[1]) / eps],
                [(px[2] - pf[2]) / eps, (py[2] - pf[2]) / eps, (pz[2] - pf[2]) / eps],
            ])
            try:
                j_inv = np.linalg.inv(jac)
            except np.linalg.LinAlgError:
                j_inv = np.eye(3) / dt
        dv = j_inv @ np.array([ex, ey, ez])
        vx += float(dv[0])
        vy += float(dv[1])
        vz += float(dv[2])

    _, vf, grid = rk4_integrate(p0t, (vx, vy, vz), dt, kd, ks, hx, hz, n_steps, True)
    res = ((vx, vy, vz), vf, grid, dt / n_steps, n_steps)
    if cache is not None:
        if len(cache) > 4000:
            cache.clear()
        cache[key] = res
    return res


def eval_grid(grid, h, n_steps, p0, p1, dt, tau):
    """Evaluate cubic Hermite spline of solved RK4 flight grid at local offset tau."""
    if tau <= 0.0:
        return np.array(p0, dtype=np.float64)
    if tau >= dt:
        return np.array(p1, dtype=np.float64)
    idx = min(n_steps - 1, int(tau / h))
    g0, g1 = grid[idx], grid[idx + 1]
    u = (tau - g0[0]) / h
    u2 = u * u
    u3 = u2 * u
    h00 = 2.0 * u3 - 3.0 * u2 + 1.0
    h10 = u3 - 2.0 * u2 + u
    h01 = -2.0 * u3 + 3.0 * u2
    h11 = u3 - u2
    return np.array([
        h00 * g0[1] + h10 * h * g0[4] + h01 * g1[1] + h11 * h * g1[4],
        h00 * g0[2] + h10 * h * g0[5] + h01 * g1[2] + h11 * h * g1[5],
        h00 * g0[3] + h10 * h * g0[6] + h01 * g1[3] + h11 * h * g1[6],
    ], dtype=np.float64)


def net_height_from_grid(grid, h, n_steps, p0, p1, dt):
    """Find ball height at net crossing (z = 0) along an integrated flight grid."""
    for idx in range(n_steps):
        z0 = grid[idx][3]
        z1 = grid[idx + 1][3]
        if z0 * z1 <= 0.0 and abs(z1 - z0) > 1e-6:
            lo, hi = grid[idx][0], grid[idx + 1][0]
            decreasing = z0 > z1
            for _ in range(6):
                mid = 0.5 * (lo + hi)
                pm = eval_grid(grid, h, n_steps, p0, p1, dt, mid)
                if (pm[2] > 0.0) if decreasing else (pm[2] < 0.0):
                    lo = mid
                else:
                    hi = mid
            return float(eval_grid(grid, h, n_steps, p0, p1, dt, 0.5 * (lo + hi))[1])
    return 1.5


def ode_bounce_constraints(r, p0, t0, tb, xb, zb, p1, t1, kd, ks, min_rh=0.38, ks0=0.05, ks_sig=0.18, cache=None, ns1=None, ns2=None):
    """Physical bounce restitution, straightness, net clearance, and spin/drag priors for ODE arcs."""
    pb = (xb, BALL_R, zb)
    _, v_in, grid1, h1, n1 = solve_flight(p0, pb, tb - t0, kd, ks, cache, ns1)
    v_out, _, _, _, _ = solve_flight(pb, p1, t1 - tb, kd, 0.25 * ks, cache, ns2)

    nh1 = math.hypot(v_in[0], v_in[2])
    nh2 = math.hypot(v_out[0], v_out[2])
    cross = (v_in[0] * v_out[2] - v_in[2] * v_out[0]) / max(1.0, nh1 * nh2)
    r.append(cross / 0.008)
    r.append(max(0.0, abs(cross) - 0.042) * 50.0)
    rh = nh2 / max(1.0, nh1)
    r.append(max(0.0, min_rh - rh) * 6.0 + max(0.0, rh - 0.90) * 6.0)
    e_y = v_out[1] / max(0.2, -v_in[1]) if v_in[1] < -0.2 else 0.0
    r.append(max(0.0, 0.42 - e_y) * 5.0 + max(0.0, e_y - 0.92) * 5.0)
    yn = net_height_from_grid(grid1, h1, n1, p0, pb, tb - t0)
    r.append(max(0.0, 0.94 - yn) * 12.0)
    r.append((kd - 0.021) / 0.0025)
    r.append((ks - ks0) / ks_sig)


def eval_flight_points(p0, p1, t0, t1, kd, ks, times_list, cache, ns):
    """Evaluate solved ODE flight at each timestamp in times_list."""
    if not times_list:
        return []
    dt = t1 - t0
    _, _, grid, h, ns_used = solve_flight(p0, p1, dt, kd, ks, cache, ns)
    return [eval_grid(grid, h, ns_used, p0, p1, dt, tau - t0) for tau in times_list]


def _build_joint_sparsity(n_vars, hit_off, shot_offs, post_off, init_shots, pre_assoc, assocs, post_assoc):
    """Assemble sparse block-diagonal Jacobian structure across pre, shot, post, and hit priors."""
    n_hits, n_shots = len(shot_offs) + 1, len(shot_offs)

    def res_count(i):
        return 2 * len(assocs[i]) + (3 if init_shots[i][0] == "volley" else 7)

    n_res = (2 * len(pre_assoc) + 7) + sum(res_count(i) for i in range(n_shots)) + (2 * len(post_assoc) + 7) + 4 * n_hits
    sp = lil_matrix((n_res, n_vars), dtype=int)
    row = 0
    cnt_pre = 2 * len(pre_assoc) + 7
    sp[row : row + cnt_pre, list(range(0, 12))] = 1
    row += cnt_pre
    for i in range(n_shots):
        n_sv = 2 if init_shots[i][0] == "volley" else 5
        cols = list(range(hit_off + 4 * i, hit_off + 4 * i + 8)) + list(range(shot_offs[i], shot_offs[i] + n_sv))
        cnt = res_count(i)
        sp[row : row + cnt, cols] = 1
        row += cnt
    cnt_post = 2 * len(post_assoc) + 7
    sp[row : row + cnt_post, list(range(hit_off + 4 * (n_hits - 1), hit_off + 4 * n_hits)) + list(range(post_off, post_off + 8))] = 1
    row += cnt_post
    for i in range(n_hits):
        sp[row : row + 4, hit_off + 4 * i : hit_off + 4 * i + 4] = 1
        row += 4
    return sp


def _match_obs_batched(obs, eval_fn, cams, gate, t_lo, t_hi):
    """Match observations in [t_lo, t_hi] within pixel gate against batched eval_fn(ts)."""
    sub = [(f, t, pts) for f, t, pts in obs if t_lo <= t <= t_hi]
    if not sub:
        return []
    pos_list = eval_fn([t for _, t, _ in sub])
    out = []
    for (f, t, pts), pos in zip(sub, pos_list):
        uv = project_px(cams[f], pos)
        if 0 <= uv[0] <= W_IMG and 0 <= uv[1] <= H_IMG:
            ds = np.hypot(pts[:, 0] - uv[0], pts[:, 1] - uv[1])
            j = int(np.argmin(ds))
            if ds[j] < gate:
                out.append((f, t, pts[j]))
    return out


def fit_joint_algebraic(t_start, t_end, hit_anchors, pre_init, pre_obs, init_shots, hit_hints, post_init, post_obs, cams, get_player):
    """Stage A fast algebraic warm-start across pre, hit, shot, and post segments."""
    n_hits, n_shots = len(hit_anchors), len(hit_anchors) - 1
    x0_vec, lb_vec, ub_vec = [], [], []

    xs0, ys0, zs0, tb_p0, xb_p0, zb_p0 = pre_init
    x0_vec.extend([xs0, ys0, zs0, tb_p0, xb_p0, zb_p0, 0.54, 11.0])
    lb_vec.extend([-5.5, 1.0, -8.0, t_start + 0.20, -5.2, -12.5, 0.48, 7.0])
    ub_vec.extend([5.5, 8.5, 12.0, hit_anchors[0][0] - 0.15, 5.2, -2.0, 0.62, 16.0])

    hit_off = len(x0_vec)
    dt_eps = 1e-6
    for idx, (th, side, _) in enumerate(hit_anchors):
        pl = get_player(side, th)
        zg = pl[1] - (0.55 if side == "near" else -0.55)
        xh0, yh0 = hit_hints.get(idx, (pl[0], 1.0))
        x0_vec.extend([th, xh0, yh0, zg])
        lb_vec.extend([th - dt_eps, pl[0] - 1.55, 0.28, zg - 0.95])
        ub_vec.extend([th + dt_eps, pl[0] + 1.55, 2.25, zg + 0.95])

    shot_offs = []
    for i in range(n_shots):
        shot_offs.append(len(x0_vec))
        kind, tb, xb, zb, a0, g0, _ = init_shots[i]
        t0, _, _ = hit_anchors[i]
        t1, s1, _ = hit_anchors[i + 1]
        dt_s = t1 - t0
        if kind == "volley":
            x0_vec.extend([0.50, G])
            lb_vec.extend([0.46, 6.0])
            ub_vec.extend([0.56, 15.0])
        elif kind == "lob":
            x0_vec.extend([tb, xb, zb, 0.58, G])
            lb_vec.extend([t0 + 0.50 * dt_s, -5.2, 2.0 if s1 == "near" else -12.6, 0.46, 7.5])
            ub_vec.extend([t1 - 0.20, 5.2, 12.6 if s1 == "near" else -2.0, 0.72, 13.5])
        elif kind == "drop":
            x0_vec.extend([tb, xb, zb, a0, g0])
            lb_vec.extend([t0 + 0.22 * dt_s, -4.8, 1.5, 0.46, 6.0])
            ub_vec.extend([t0 + 0.72 * dt_s, 4.8, 7.8, 0.60, 14.0])
        else:
            x0_vec.extend([tb, xb, zb, a0, g0])
            lb_vec.extend([t0 + 0.30 * dt_s, -5.5, 1.0 if s1 == "near" else -12.6, 0.46, 6.5])
            ub_vec.extend([t1 - 0.12, 5.5, 12.6 if s1 == "near" else -1.0, 0.64, 16.5])

    post_off = len(x0_vec)
    tb_e0, xb_e0, zb_e0, xe0, ye0, ze0 = post_init
    x0_vec.extend([tb_e0, xb_e0, zb_e0, xe0, ye0, ze0, 0.52, G])
    lb_vec.extend([hit_anchors[-1][0] + 0.25, -5.5, 2.0, -7.0, 0.1, 6.0, 0.46, 6.5])
    ub_vec.extend([t_end - 0.15, 6.0, 12.6, 7.5, 4.0, 16.5, 0.60, 14.5])

    x_cur = np.clip(np.array(x0_vec, dtype=np.float64), np.array(lb_vec) + 1e-7, np.array(ub_vec) - 1e-7)
    n_vars = len(x_cur)

    def eval_pre_pos(t, x):
        xs, ys, zs, tb, xb, zb, alpha, geff = x[:8]
        t0, x0, y0, z0 = x[hit_off : hit_off + 4]
        return eval_bounce_flight(t, t_start, np.array([xs, ys, zs]), tb, xb, zb, t0, np.array([x0, y0, z0]), alpha, geff)

    def eval_shot_pos(t, x, i):
        t0, x0, y0, z0 = x[hit_off + 4 * i : hit_off + 4 * i + 4]
        t1, x1, y1, z1 = x[hit_off + 4 * (i + 1) : hit_off + 4 * (i + 1) + 4]
        p0, p1 = np.array([x0, y0, z0]), np.array([x1, y1, z1])
        kind, off = init_shots[i][0], shot_offs[i]
        if kind == "volley":
            return eval_volley_flight(t, t0, p0, t1, p1, x[off], x[off + 1])
        tb, xb, zb, alpha, geff = x[off : off + 5]
        return eval_bounce_flight(t, t0, p0, tb, xb, zb, t1, p1, alpha, geff)

    def eval_post_pos(t, x):
        th, xh, yh, zh = x[hit_off + 4 * (n_hits - 1) : hit_off + 4 * n_hits]
        tb, xb, zb, xe, ye, ze, alpha, geff = x[post_off : post_off + 8]
        return eval_bounce_flight(t, th, np.array([xh, yh, zh]), tb, xb, zb, t_end, np.array([xe, ye, ze]), alpha, geff)

    for gate, f_sc in ((26.0, 2.0), (14.0, 2.0), (6.5, 2.5)):
        t_first = float(x_cur[hit_off])
        t_last = float(x_cur[hit_off + 4 * (n_hits - 1)])
        pre_assoc = _match_obs_batched(pre_obs, lambda ts: [eval_pre_pos(t, x_cur) for t in ts], cams, gate, t_start, t_first - 0.01)
        assocs = [
            _match_obs_batched(
                init_shots[i][6],
                lambda ts, i=i: [eval_shot_pos(t, x_cur, i) for t in ts],
                cams,
                gate,
                float(x_cur[hit_off + 4 * i]) + 0.01,
                float(x_cur[hit_off + 4 * (i + 1)]) - 0.01,
            )
            for i in range(n_shots)
        ]
        post_assoc = _match_obs_batched(post_obs, lambda ts: [eval_post_pos(t, x_cur) for t in ts], cams, gate, t_last + 0.01, t_end)
        sp = _build_joint_sparsity(n_vars, hit_off, shot_offs, post_off, init_shots, pre_assoc, assocs, post_assoc)

        def res_fn(x):
            r = []
            xs, ys, zs, tb, xb, zb, alpha, geff = x[:8]
            t0, x0, y0, z0 = x[hit_off : hit_off + 4]
            for f, t, q in pre_assoc:
                uv = project_px(cams[f], eval_pre_pos(t, x))
                r.extend([(uv[0] - q[0]) / 2.0, (uv[1] - q[1]) / 2.0])
            bounce_constraints(r, np.array([xs, ys, zs]), t_start, tb, xb, zb, np.array([x0, y0, z0]), t0, alpha, geff, min_rh=0.30)

            for i in range(n_shots):
                t0, x0, y0, z0 = x[hit_off + 4 * i : hit_off + 4 * i + 4]
                t1, x1, y1, z1 = x[hit_off + 4 * (i + 1) : hit_off + 4 * (i + 1) + 4]
                p0, p1 = np.array([x0, y0, z0]), np.array([x1, y1, z1])
                kind, off = init_shots[i][0], shot_offs[i]
                for f, t, q in assocs[i]:
                    uv = project_px(cams[f], eval_shot_pos(t, x, i))
                    r.extend([(uv[0] - q[0]) / 2.0, (uv[1] - q[1]) / 2.0])
                if kind == "volley":
                    alpha, geff = x[off : off + 2]
                    tm = 0.5 * (t0 + t1)
                    zm = z0 + alpha * (z1 - z0)
                    ym = 0.5 * (y0 + y1) + 0.125 * geff * max(0.05, t1 - t0) ** 2
                    yn = net_crossing_height(z0, y0, z1, y1, zm, ym, t0, tm, t1)
                    r.append(max(0.0, 0.94 - yn) * 12.0)
                    r.append((alpha - 0.50) / 0.025)
                    r.append((geff - G) / 2.0)
                else:
                    tb, xb, zb, alpha, geff = x[off : off + 5]
                    min_rh = 0.22 if (kind == "drop" or (t1 - t0) > 1.5) else 0.38
                    a0 = 0.58 if kind == "lob" else 0.54
                    g0 = 8.2 if kind in ("drop", "slice") else (G if kind == "lob" else 11.0)
                    bounce_constraints(
                        r, p0, t0, tb, xb, zb, p1, t1, alpha, geff,
                        min_rh=min_rh, a0=a0, a_sig=(0.06 if kind == "lob" else 0.04),
                        g0=g0, g_sig=(2.0 if kind == "lob" else 3.0),
                    )

            th, xh, yh, zh = x[hit_off + 4 * (n_hits - 1) : hit_off + 4 * n_hits]
            tb, xb, zb, xe, ye, ze, alpha, geff = x[post_off : post_off + 8]
            for f, t, q in post_assoc:
                uv = project_px(cams[f], eval_post_pos(t, x))
                r.extend([(uv[0] - q[0]) / 2.0, (uv[1] - q[1]) / 2.0])
            bounce_constraints(
                r, np.array([xh, yh, zh]), th, tb, xb, zb, np.array([xe, ye, ze]), t_end,
                alpha, geff, min_rh=0.35, g0=G, g_sig=2.5,
            )

            for i, (th_a, side, _) in enumerate(hit_anchors):
                t_h, x_h, y_h, z_h = x[hit_off + 4 * i : hit_off + 4 * i + 4]
                pl = get_player(side, t_h)
                zg = pl[1] - (0.55 if side == "near" else -0.55)
                y_prior = 0.65 if (i > 0 and init_shots[i - 1][0] == "drop") else 1.0
                r.extend([(t_h - th_a) / 0.035, (x_h - pl[0]) / 0.75, (z_h - zg) / 0.50, (y_h - y_prior) / 0.55])
            return np.array(r, dtype=np.float64)

        sol = least_squares(res_fn, x_cur, loss="soft_l1", f_scale=f_sc, bounds=(lb_vec, ub_vec), jac_sparsity=sp, max_nfev=150)
        x_cur = sol.x

    return x_cur, hit_off, shot_offs, post_off


def fit_joint_ode(t_start, t_end, hit_anchors, pre_obs, init_shots, post_obs, alg_sol, alg_hit_off, alg_shot_offs, alg_post_off, cams, get_player):
    """Stage B jointly optimize continuous drag+spin ODE rally trajectory initialized from Stage A."""
    n_hits, n_shots = len(hit_anchors), len(hit_anchors) - 1
    x0_vec, lb_vec, ub_vec = [], [], []
    dt_eps = 1e-6

    xs, ys, zs, tb_p, xb_p, zb_p, _, geff_p = alg_sol[:8]
    ks_p0 = float(np.clip((geff_p - G) / 22.0, -0.20, 0.25))
    x0_vec.extend([xs, ys, zs, tb_p, xb_p, zb_p, 0.021, ks_p0])
    lb_vec.extend([-5.5, 1.0, -8.0, t_start + 0.20, -5.2, -12.5, 0.015, -0.25])
    ub_vec.extend([5.5, 8.5, 12.0, hit_anchors[0][0] - 0.15, 5.2, -2.0, 0.028, 0.35])

    hit_off = len(x0_vec)
    for idx, (th_a, side, _) in enumerate(hit_anchors):
        t_h, x_h, y_h, z_h = alg_sol[alg_hit_off + 4 * idx : alg_hit_off + 4 * idx + 4]
        pl = get_player(side, t_h)
        zg = pl[1] - (0.55 if side == "near" else -0.55)
        x0_vec.extend([t_h, x_h, y_h, z_h])
        lb_vec.extend([th_a - dt_eps, pl[0] - 1.55, 0.28, zg - 0.95])
        ub_vec.extend([th_a + dt_eps, pl[0] + 1.55, 2.25, zg + 0.95])

    shot_offs = []
    for i in range(n_shots):
        shot_offs.append(len(x0_vec))
        kind = init_shots[i][0]
        t0, s1 = hit_anchors[i][0], hit_anchors[i + 1][1]
        t1 = hit_anchors[i + 1][0]
        dt_s = t1 - t0
        a_off = alg_shot_offs[i]
        if kind == "volley":
            geff_v = alg_sol[a_off + 1]
            ks_v0 = float(np.clip((geff_v - G) / 22.0, -0.20, 0.20))
            x0_vec.extend([0.021, ks_v0])
            lb_vec.extend([0.015, -0.25])
            ub_vec.extend([0.028, 0.25])
        else:
            tb, xb, zb, _, geff_s = alg_sol[a_off : a_off + 5]
            ks_s0 = float(np.clip((geff_s - G) / 22.0, -0.25, 0.25))
            x0_vec.extend([tb, xb, zb, 0.021, ks_s0])
            if kind == "lob":
                lb_vec.extend([t0 + 0.50 * dt_s, -5.2, 2.0 if s1 == "near" else -12.6, 0.015, -0.20])
                ub_vec.extend([t1 - 0.20, 5.2, 12.6 if s1 == "near" else -2.0, 0.028, 0.35])
            elif kind == "drop":
                lb_vec.extend([t0 + 0.22 * dt_s, -4.8, 1.5, 0.015, -0.38])
                ub_vec.extend([t0 + 0.72 * dt_s, 4.8, 7.8, 0.028, 0.25])
            else:
                lb_vec.extend([t0 + 0.30 * dt_s, -5.5, 1.0 if s1 == "near" else -12.6, 0.015, -0.38])
                ub_vec.extend([t1 - 0.12, 5.5, 12.6 if s1 == "near" else -1.0, 0.028, 0.40])

    post_off = len(x0_vec)
    tb_e, xb_e, zb_e, xe, ye, ze, _, geff_e = alg_sol[alg_post_off : alg_post_off + 8]
    ks_e0 = float(np.clip((geff_e - G) / 20.0, -0.20, 0.25))
    x0_vec.extend([tb_e, xb_e, zb_e, xe, ye, ze, 0.021, ks_e0])
    lb_vec.extend([hit_anchors[-1][0] + 0.25, -5.5, 2.0, -7.0, 0.1, 6.0, 0.015, -0.25])
    ub_vec.extend([t_end - 0.15, 6.0, 12.6, 7.5, 4.0, 16.5, 0.028, 0.30])

    x_cur = np.clip(np.array(x0_vec, dtype=np.float64), np.array(lb_vec) + 1e-7, np.array(ub_vec) - 1e-7)
    n_vars = len(x_cur)
    flight_cache = {}

    def eval_pre_list(x, ts):
        xs, ys, zs, tb, xb, zb, kd, ks = x[:8]
        t0, x0, y0, z0 = x[hit_off : hit_off + 4]
        p0, pb, p1 = (xs, ys, zs), (xb, BALL_R, zb), (x0, y0, z0)
        r1 = eval_flight_points(p0, pb, t_start, tb, kd, ks, [t for t in ts if t <= tb], flight_cache, 16)
        r2 = eval_flight_points(pb, p1, tb, t0, kd, 0.25 * ks, [t for t in ts if t > tb], flight_cache, 14)
        it1, it2 = iter(r1), iter(r2)
        return [next(it1) if t <= tb else next(it2) for t in ts]

    def eval_shot_list(x, i, ts):
        t0, x0, y0, z0 = x[hit_off + 4 * i : hit_off + 4 * i + 4]
        t1, x1, y1, z1 = x[hit_off + 4 * (i + 1) : hit_off + 4 * (i + 1) + 4]
        p0, p1 = (x0, y0, z0), (x1, y1, z1)
        kind, off = init_shots[i][0], shot_offs[i]
        if kind == "volley":
            return eval_flight_points(p0, p1, t0, t1, x[off], x[off + 1], ts, flight_cache, 14)
        tb, xb, zb, kd, ks = x[off : off + 5]
        pb = (xb, BALL_R, zb)
        ns1 = 40 if kind == "lob" else 14
        r1 = eval_flight_points(p0, pb, t0, tb, kd, ks, [t for t in ts if t <= tb], flight_cache, ns1)
        r2 = eval_flight_points(pb, p1, tb, t1, kd, 0.25 * ks, [t for t in ts if t > tb], flight_cache, 12)
        it1, it2 = iter(r1), iter(r2)
        return [next(it1) if t <= tb else next(it2) for t in ts]

    def eval_post_list(x, ts):
        th, xh, yh, zh = x[hit_off + 4 * (n_hits - 1) : hit_off + 4 * n_hits]
        tb, xb, zb, xe, ye, ze, kd, ks = x[post_off : post_off + 8]
        ph, pb, pe = (xh, yh, zh), (xb, BALL_R, zb), (xe, ye, ze)
        r1 = eval_flight_points(ph, pb, th, tb, kd, ks, [t for t in ts if t <= tb], flight_cache, 12)
        r2 = eval_flight_points(pb, pe, tb, t_end, kd, 0.25 * ks, [t for t in ts if t > tb], flight_cache, 10)
        it1, it2 = iter(r1), iter(r2)
        return [next(it1) if t <= tb else next(it2) for t in ts]

    pre_assoc, assocs, post_assoc = [], [], []
    for gate, f_sc in ((16.0, 2.0), (9.0, 2.0), (6.5, 2.5)):
        t_first = float(x_cur[hit_off])
        t_last = float(x_cur[hit_off + 4 * (n_hits - 1)])
        pre_assoc = _match_obs_batched(pre_obs, lambda ts: eval_pre_list(x_cur, ts), cams, gate, t_start, t_first - 0.01)
        assocs = [
            _match_obs_batched(
                init_shots[i][6],
                lambda ts, i=i: eval_shot_list(x_cur, i, ts),
                cams,
                gate,
                float(x_cur[hit_off + 4 * i]) + 0.01,
                float(x_cur[hit_off + 4 * (i + 1)]) - 0.01,
            )
            for i in range(n_shots)
        ]
        post_assoc = _match_obs_batched(post_obs, lambda ts: eval_post_list(x_cur, ts), cams, gate, t_last + 0.01, t_end)
        sp = _build_joint_sparsity(n_vars, hit_off, shot_offs, post_off, init_shots, pre_assoc, assocs, post_assoc)

        def res_fn(x):
            r = []
            xs, ys, zs, tb, xb, zb, kd, ks = x[:8]
            t0, x0, y0, z0 = x[hit_off : hit_off + 4]
            for (f, t, q), pos in zip(pre_assoc, eval_pre_list(x, [t for _, t, _ in pre_assoc])):
                uv = project_px(cams[f], pos)
                r.extend([(uv[0] - q[0]) / 2.0, (uv[1] - q[1]) / 2.0])
            ode_bounce_constraints(r, (xs, ys, zs), t_start, tb, xb, zb, (x0, y0, z0), t0, kd, ks, min_rh=0.30, cache=flight_cache, ns1=16, ns2=14)

            for i in range(n_shots):
                t0, x0, y0, z0 = x[hit_off + 4 * i : hit_off + 4 * i + 4]
                t1, x1, y1, z1 = x[hit_off + 4 * (i + 1) : hit_off + 4 * (i + 1) + 4]
                p0, p1 = (x0, y0, z0), (x1, y1, z1)
                kind, off = init_shots[i][0], shot_offs[i]
                ts_i = [t for _, t, _ in assocs[i]]
                for (f, t, q), pos in zip(assocs[i], eval_shot_list(x, i, ts_i)):
                    uv = project_px(cams[f], pos)
                    r.extend([(uv[0] - q[0]) / 2.0, (uv[1] - q[1]) / 2.0])
                if kind == "volley":
                    kd_v, ks_v = x[off : off + 2]
                    _, _, grid_v, hv, nv = solve_flight(p0, p1, t1 - t0, kd_v, ks_v, flight_cache, 14)
                    yn = net_height_from_grid(grid_v, hv, nv, p0, p1, t1 - t0)
                    r.append(max(0.0, 0.94 - yn) * 12.0)
                    r.append((kd_v - 0.021) / 0.0025)
                    r.append(ks_v / 0.12)
                else:
                    tb, xb, zb, kd_s, ks_s = x[off : off + 5]
                    min_rh = 0.22 if (kind == "drop" or (t1 - t0) > 1.5) else 0.38
                    ks0 = -0.10 if kind in ("drop", "slice") else (0.05 if kind == "lob" else 0.03)
                    ns1 = 40 if kind == "lob" else 14
                    ode_bounce_constraints(r, p0, t0, tb, xb, zb, p1, t1, kd_s, ks_s, min_rh=min_rh, ks0=ks0, ks_sig=0.14, cache=flight_cache, ns1=ns1, ns2=12)

            th, xh, yh, zh = x[hit_off + 4 * (n_hits - 1) : hit_off + 4 * n_hits]
            tb, xb, zb, xe, ye, ze, kd_e, ks_e = x[post_off : post_off + 8]
            for (f, t, q), pos in zip(post_assoc, eval_post_list(x, [t for _, t, _ in post_assoc])):
                uv = project_px(cams[f], pos)
                r.extend([(uv[0] - q[0]) / 2.0, (uv[1] - q[1]) / 2.0])
            ode_bounce_constraints(r, (xh, yh, zh), th, tb, xb, zb, (xe, ye, ze), t_end, kd_e, ks_e, min_rh=0.35, ks0=0.0, ks_sig=0.14, cache=flight_cache, ns1=12, ns2=10)

            for i, (th_a, side, _) in enumerate(hit_anchors):
                t_h, x_h, y_h, z_h = x[hit_off + 4 * i : hit_off + 4 * i + 4]
                pl = get_player(side, t_h)
                zg = pl[1] - (0.55 if side == "near" else -0.55)
                y_prior = 0.65 if (i > 0 and init_shots[i - 1][0] == "drop") else 1.0
                r.extend([(t_h - th_a) / 0.035, (x_h - pl[0]) / 0.75, (z_h - zg) / 0.50, (y_h - y_prior) / 0.55])
            return np.array(r, dtype=np.float64)

        sol = least_squares(res_fn, x_cur, loss="soft_l1", f_scale=f_sc, bounds=(lb_vec, ub_vec), jac_sparsity=sp, x_scale="jac", max_nfev=120)
        x_cur = sol.x

    return x_cur, hit_off, shot_offs, post_off, pre_assoc, assocs, post_assoc, flight_cache


def build_refit_json(t_start, t_end, hit_anchors, init_shots, x_cur, hit_off, shot_offs, post_off, flight_cache=None):
    """Stage C densely sample continuous ODE trajectory (dt <= 0.012s) in src/model.js format."""
    ball_wp = []
    hits_near, hits_far = [], []
    n_hits = len(hit_anchors)
    if flight_cache is None:
        flight_cache = {}

    def emit_flight(p0, p1, t0, t1, kd, ks, ns, include_start, round_t_start_3=False, round_t_end_3=False):
        dt = t1 - t0
        n_sub = max(1, int(math.ceil(dt / 0.012)))
        _, _, grid, h, ns_used = solve_flight(p0, p1, dt, kd, ks, flight_cache, ns)
        for k in range(0 if include_start else 1, n_sub + 1):
            tau = dt * (k / n_sub)
            if k == 0:
                tk = round(t0, 3 if round_t_start_3 else 4)
                pos = p0
            elif k == n_sub:
                tk = round(t1, 3 if round_t_end_3 else 4)
                pos = p1
            else:
                tk = round(t0 + tau, 4)
                pos = eval_grid(grid, h, ns_used, p0, p1, dt, tau)
            ball_wp.append([tk, round(float(pos[0]), 4), round(float(pos[2]), 4), round(max(BALL_R, float(pos[1])), 4)])

    xs, ys, zs, tb_p, xb_p, zb_p, kd_p, ks_p = x_cur[:8]
    t0, x0, y0, z0 = x_cur[hit_off : hit_off + 4]
    emit_flight((float(xs), float(ys), float(zs)), (float(xb_p), BALL_R, float(zb_p)), t_start, float(tb_p), kd_p, ks_p, 16, True, True, False)
    emit_flight((float(xb_p), BALL_R, float(zb_p)), (float(x0), float(y0), float(z0)), float(tb_p), float(t0), kd_p, 0.25 * ks_p, 14, False, False, True)

    for i in range(n_hits - 1):
        t0, x0, y0, z0 = x_cur[hit_off + 4 * i : hit_off + 4 * i + 4]
        t1, x1, y1, z1 = x_cur[hit_off + 4 * (i + 1) : hit_off + 4 * (i + 1) + 4]
        t0_r = round(float(t0), 3)
        if hit_anchors[i][1] == "near":
            hits_near.append(t0_r)
        else:
            hits_far.append(t0_r)

        kind, off = init_shots[i][0], shot_offs[i]
        p0, p1 = (float(x0), float(y0), float(z0)), (float(x1), float(y1), float(z1))
        if kind == "volley":
            emit_flight(p0, p1, float(t0), float(t1), x_cur[off], x_cur[off + 1], 14, False, True, True)
        else:
            tb, xb, zb, kd_s, ks_s = x_cur[off : off + 5]
            pb = (float(xb), BALL_R, float(zb))
            ns1 = 40 if kind == "lob" else 14
            emit_flight(p0, pb, float(t0), float(tb), kd_s, ks_s, ns1, False, True, False)
            emit_flight(pb, p1, float(tb), float(t1), kd_s, 0.25 * ks_s, 12, False, False, True)

    th, xh, yh, zh = x_cur[hit_off + 4 * (n_hits - 1) : hit_off + 4 * n_hits]
    th_r = round(float(th), 3)
    if hit_anchors[-1][1] == "near":
        hits_near.append(th_r)
    else:
        hits_far.append(th_r)

    tb_e, xb_e, zb_e, xe, ye, ze, kd_e, ks_e = x_cur[post_off : post_off + 8]
    emit_flight((float(xh), float(yh), float(zh)), (float(xb_e), BALL_R, float(zb_e)), float(th), float(tb_e), kd_e, ks_e, 12, False, True, False)
    emit_flight((float(xb_e), BALL_R, float(zb_e)), (float(xe), float(ye), float(ze)), float(tb_e), t_end, kd_e, 0.25 * ks_e, 10, False, False, True)

    return {"ball": ball_wp, "hits": {"near": hits_near, "far": hits_far}}


def sample_model_js(track, t):
    """Exact replica of src/model.js sample(track, t) for serialized reprojection audit."""
    if t <= track[0][0]:
        return np.array([track[0][1], track[0][3], track[0][2]]), 0.0
    if t >= track[-1][0]:
        return np.array([track[-1][1], track[-1][3], track[-1][2]]), 0.0
    for i in range(1, len(track)):
        if track[i][0] >= t:
            s, x, z, y = track[i - 1]
            e, X, Z, Y = track[i]
            dt = e - s
            u = (t - s) / dt
            pos = np.array([
                x + (X - x) * u,
                y + (Y - y) * u + G * dt * dt * u * (1.0 - u) / 2.0,
                z + (Z - z) * u,
            ])
            spd = math.hypot((X - x) / dt, (Z - z) / dt, (Y - y) / dt + G * dt * (0.5 - u)) * 3.6
            return pos, spd
    return np.array([track[-1][1], track[-1][3], track[-1][2]]), 0.0


def main():
    t_wall = time.time()
    if not VIDEO_PATH or not os.path.exists(VIDEO_PATH):
        raise FileNotFoundError(f"Set TENNIS_CLIP to a valid video file (got {VIDEO_PATH!r})")
    corners_path = find_court_corners_path()
    player_path = find_player_data_path()
    with open(corners_path) as fp:
        corners_data = json.load(fp)
    with open(player_path) as fp:
        player_data = json.load(fp)

    near_arr = np.array(player_data["near"], dtype=np.float64)
    far_arr = np.array(player_data["far"], dtype=np.float64)
    near_map = {int(round(p[0] * FPS)): (p[1], p[2]) for p in player_data["near"]}
    far_map = {int(round(p[0] * FPS)): (p[1], p[2]) for p in player_data["far"]}

    def get_player(side, t):
        arr = near_arr if side == "near" else far_arr
        return np.array([float(np.interp(t, arr[:, 0], arr[:, 1])), float(np.interp(t, arr[:, 0], arr[:, 2]))])

    cc_frames = sorted(int(k) for k in corners_data)
    f_min = max(cc_frames[0], int(round(max(T_PRE_START, near_arr[0, 0], far_arr[0, 0]) * FPS)))
    f_max = min(cc_frames[-1], int(round(min(58.52, near_arr[-1, 0], far_arr[-1, 0]) * FPS)))
    t_start = max(T_PRE_START, f_min / FPS)
    t_end = min(T_POST_END, (f_max - 2) / FPS)

    cap = cv2.VideoCapture(VIDEO_PATH)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f_min)
    frames = {}
    for f in range(f_min, f_max + 1):
        ok, fr = cap.read()
        if not ok:
            break
        frames[f] = fr
    cap.release()

    cams = {f: solve_camera_from_corners(corners_data[str(f)]["corners"]) for f in frames}
    cands = detect_ball_candidates(frames, corners_data, near_map, far_map, f_min, f_max - 2)
    pre_init, pre_obs = ransac_init_pre(t_start, HIT_ANCHORS[0][0], HIT_ANCHORS[0][1], cands, cams, get_player, f_min, f_max - 2)
    init_shots, hit_hints = ransac_init_shots(HIT_ANCHORS, cands, cams, get_player, f_min, f_max - 2)
    post_init, post_obs = ransac_init_post(HIT_ANCHORS[-1][0], HIT_ANCHORS[-1][1], t_end, cands, cams, get_player, f_min, f_max - 2)

    alg_sol, a_ho, a_so, a_po = fit_joint_algebraic(
        t_start, t_end, HIT_ANCHORS, pre_init, pre_obs, init_shots, hit_hints, post_init, post_obs, cams, get_player
    )
    x_cur, hit_off, shot_offs, post_off, pre_assoc, assocs, post_assoc, flight_cache = fit_joint_ode(
        t_start, t_end, HIT_ANCHORS, pre_obs, init_shots, post_obs, alg_sol, a_ho, a_so, a_po, cams, get_player
    )
    out = build_refit_json(t_start, t_end, HIT_ANCHORS, init_shots, x_cur, hit_off, shot_offs, post_off, flight_cache)

    out_dir = os.path.dirname(os.path.abspath(OUT_JSON_PATH))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(OUT_JSON_PATH, "w") as fp:
        json.dump(out, fp, indent=2)

    ball = out["ball"]
    for k in range(len(ball)):
        assert ball[k][3] >= BALL_R, f"Underground ball at {k}: {ball[k]}"
        if k > 0:
            assert ball[k][0] > ball[k - 1][0], f"Non-monotonic time at {k}: {ball[k-1][0]} >= {ball[k][0]}"

    all_errs = []
    print(f"Refit range: {ball[0][0]:.3f}s .. {ball[-1][0]:.3f}s ({len(HIT_ANCHORS)} hits, {len(HIT_ANCHORS)-1} rally shots, {len(ball)} waypoints)")

    def _audit_seg(label, t0, t1, obs_assoc, n_raw):
        errs = []
        for f, t, q in obs_assoc:
            pos, _ = sample_model_js(ball, t)
            uv = project_px(cams[f], pos)
            errs.append(float(math.hypot(uv[0] - q[0], uv[1] - q[1])))
        all_errs.extend(errs)
        rms = math.sqrt(sum(e * e for e in errs) / max(1, len(errs)))
        yn_min = 99.0
        for j in range(len(ball) - 1):
            sa, xa, za, ya = ball[j]
            sb, Xb, Zb, Yb = ball[j + 1]
            if sa >= t0 - 1e-3 and sb <= t1 + 1e-3 and za * Zb <= 0 and abs(Zb - za) > 1e-6:
                tc = sa + (sb - sa) * (-za / (Zb - za))
                p_net, _ = sample_model_js(ball, tc)
                yn_min = min(yn_min, float(p_net[1]))
        print(f"{label} in={len(errs):2d}/{n_raw:2d} rms={rms:4.2f}px net_y={yn_min:4.2f}m")

    tb_p, xb_p, zb_p = x_cur[3], x_cur[4], x_cur[5]
    _audit_seg(f"PRE   {t_start:5.2f}->tb={tb_p:5.2f}->{x_cur[hit_off]:5.2f}         pb=({xb_p:5.2f},{zb_p:6.2f})            ", t_start, x_cur[hit_off], pre_assoc, len(pre_obs))

    for i in range(len(HIT_ANCHORS) - 1):
        t0, x0, y0, z0 = x_cur[hit_off + 4 * i : hit_off + 4 * i + 4]
        t1, x1, y1, z1 = x_cur[hit_off + 4 * (i + 1) : hit_off + 4 * (i + 1) + 4]
        kind, off = init_shots[i][0], shot_offs[i]
        pl0 = get_player(HIT_ANCHORS[i][1], t0)
        d_pl = math.hypot(x0 - pl0[0], z0 - pl0[1])
        if kind == "volley":
            desc = f"  S{i:02d} {t0:5.2f}({HIT_ANCHORS[i][1][0]})->VOLLEY->{t1:5.2f}({HIT_ANCHORS[i+1][1][0]})           y=({y0:.2f}->{y1:.2f}) d_pl={d_pl:4.2f}m"
        else:
            tb, xb, zb = x_cur[off], x_cur[off + 1], x_cur[off + 2]
            v1x, v1z = (xb - x0) / (tb - t0), (zb - z0) / (tb - t0)
            v2x, v2z = (x1 - xb) / (t1 - tb), (z1 - zb) / (t1 - tb)
            dtheta = math.degrees(math.atan2(v1x * v2z - v1z * v2x, v1x * v2x + v1z * v2z))
            desc = f"  S{i:02d} {t0:5.2f}({HIT_ANCHORS[i][1][0]})->tb={tb:5.2f}->{t1:5.2f}({HIT_ANCHORS[i+1][1][0]}) [{kind:6s}] pb=({xb:5.2f},{zb:6.2f}) dtheta={dtheta:+4.1f} d_pl={d_pl:4.2f}m"
        _audit_seg(desc, t0, t1, assocs[i], len(init_shots[i][6]))

    th = x_cur[hit_off + 4 * (len(HIT_ANCHORS) - 1)]
    tb_e, xb_e, zb_e = x_cur[post_off], x_cur[post_off + 1], x_cur[post_off + 2]
    _audit_seg(f"POST  {th:5.2f}({HIT_ANCHORS[-1][1][0]})->tb={tb_e:5.2f}->{t_end:5.2f}         pb=({xb_e:5.2f},{zb_e:6.2f})            ", th, t_end, post_assoc, len(post_obs))

    hit_times_all = out["hits"]["near"] + out["hits"]["far"]
    mid_jumps = []
    for k in range(1, len(ball) - 1):
        tw = ball[k][0]
        if any(abs(tw - ht) < 0.01 for ht in hit_times_all) or ball[k][3] <= BALL_R + 0.005:
            continue
        _, sb = sample_model_js(ball, tw - 1e-4)
        _, sa = sample_model_js(ball, tw + 1e-4)
        mid_jumps.append(abs(sa - sb))

    overall_rms = math.sqrt(sum(e * e for e in all_errs) / len(all_errs))
    print(
        f"Overall serialized reprojection ({len(all_errs)} obs): "
        f"RMS={overall_rms:.2f}px median={np.median(all_errs):.2f}px p95={np.percentile(all_errs, 95):.2f}px max={max(all_errs):.2f}px "
        f"| mid-air speed jump max={max(mid_jumps):.2f} km/h"
    )
    print(f"Wrote {OUT_JSON_PATH} in {time.time() - t_wall:.1f}s")


if __name__ == "__main__":
    main()
