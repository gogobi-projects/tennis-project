import json
import os
import cv2
import numpy as np
from scipy.optimize import least_squares

VIDEO_PATH = os.environ["TENNIS_CLIP"]
OUT_DIR = os.path.dirname(os.path.abspath(__file__))

CORNERS_WORLD = np.array(
    [[-5.485, -11.885], [5.485, -11.885], [5.485, 11.885], [-5.485, 11.885]],
    dtype=np.float64,
)

# Court line segments in world (x, z) metres (ground plane y=0 only, excluding net tape)
COURT_LINES = [
    # (x1, z1, x2, z2, n_samples)
    (-5.485, -11.885, -5.485, 11.885, 24),  # left doubles sideline
    (-4.115, -11.885, -4.115, 11.885, 24),  # left singles sideline
    (0.0, -6.40, 0.0, 6.40, 16),            # center service line
    (4.115, -11.885, 4.115, 11.885, 24),    # right singles sideline
    (5.485, -11.885, 5.485, 11.885, 24),    # right doubles sideline
    (-5.485, -11.885, 5.485, -11.885, 22),  # far baseline
    (-4.115, -6.40, 4.115, -6.40, 18),      # far service line
    (-4.115, 6.40, 4.115, 6.40, 18),        # near service line
    (-5.485, 11.885, 5.485, 11.885, 22),    # near baseline
]


def build_line_samples():
    pts = []
    dirs = []
    for x1, z1, x2, z2, n in COURT_LINES:
        for i in range(n):
            alpha = (i + 0.5) / n
            # Avoid the net shadow/occlusion strip around z in [-0.8, 0.8]
            x = x1 + (x2 - x1) * alpha
            z = z1 + (z2 - z1) * alpha
            if abs(z) < 0.9:
                continue
            pts.append([x, z])
            dx, dz = x2 - x1, z2 - z1
            L = np.hypot(dx, dz)
            dirs.append([dx / L, dz / L])
    return np.array(pts, dtype=np.float64), np.array(dirs, dtype=np.float64)


SAMPLE_PTS, SAMPLE_DIRS = build_line_samples()


def homography_from_corners(corners_uv):
    H, _ = cv2.findHomography(CORNERS_WORLD, corners_uv.reshape(4, 2))
    return H


def project_pts(H, pts):
    p = np.column_stack([pts, np.ones(len(pts))])
    q = (H @ p.T).T
    w = q[:, 2:3]
    valid = np.abs(w[:, 0]) > 1e-6
    uv = np.zeros((len(pts), 2), dtype=np.float64)
    uv[valid] = q[valid, :2] / w[valid]
    return uv, valid


def compute_line_map(bgr):
    # Blue court has low R (~60-90), white lines have high R (~210-255)
    b = bgr[:, :, 0].astype(np.float32)
    g = bgr[:, :, 1].astype(np.float32)
    r = bgr[:, :, 2].astype(np.float32)
    blur_r = cv2.GaussianBlur(r, (13, 13), 0)
    # White relative to local background, boosted where local neighborhood is bluish
    local_blue = cv2.GaussianBlur(b - r, (15, 15), 0)
    white_score = np.maximum(0.0, r - blur_r) * np.clip((local_blue - 10.0) / 30.0, 0.0, 1.0)
    # Suppress scoreboard at bottom-left (x < 192, y > 295)
    white_score[295:, :195] = 0.0
    # Also suppress MELBOURNE text near bottom center if needed (below near baseline, handled by search window)
    return white_score


def sample_bilinear(img, x, y):
    h, w = img.shape
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    if x0 < 0 or y0 < 0 or x0 + 1 >= w or y0 + 1 >= h:
        return 0.0
    dx = x - x0
    dy = y - y0
    return (
        img[y0, x0] * (1 - dx) * (1 - dy)
        + img[y0, x0 + 1] * dx * (1 - dy)
        + img[y0 + 1, x0] * (1 - dx) * dy
        + img[y0 + 1, x0 + 1] * dx * dy
    )


def refine_corners(line_map, init_corners_uv, search_half=7.0, step=0.5):
    h_img, w_img = line_map.shape
    corners = init_corners_uv.copy().astype(np.float64)
    offsets = np.arange(-search_half, search_half + 1e-6, step)

    for sh in (search_half, 3.5, 2.0):
        cur_offsets = offsets if sh == search_half else np.arange(-sh, sh + 1e-6, step)
        H = homography_from_corners(corners)
        uv, valid = project_pts(H, SAMPLE_PTS)
        uv_end, valid_end = project_pts(H, SAMPLE_PTS + 0.5 * SAMPLE_DIRS)

        obs_world = []
        obs_img = []
        obs_normal = []

        for i in range(len(SAMPLE_PTS)):
            if not (valid[i] and valid_end[i]):
                continue
            u, v = uv[i]
            if not (10 <= u <= w_img - 10 and 10 <= v <= h_img - 10):
                continue
            # Exclude scoreboard
            if u < 195 and v > 292:
                continue
            tx, ty = uv_end[i] - uv[i]
            tlen = np.hypot(tx, ty)
            if tlen < 1e-4:
                continue
            nx, ny = -ty / tlen, tx / tlen

            # Sample along normal
            vals = np.array([sample_bilinear(line_map, u + s * nx, v + s * ny) for s in cur_offsets])
            best_idx = int(np.argmax(vals))
            peak = vals[best_idx]
            med = float(np.median(vals))
            if peak < 15.0 or peak < med * 2.0 + 8.0:
                continue

            # Subpixel parabolic refinement around peak
            s_best = cur_offsets[best_idx]
            if 0 < best_idx < len(cur_offsets) - 1:
                vL, vC, vR = vals[best_idx - 1], vals[best_idx], vals[best_idx + 1]
                denom = 2.0 * (vL - 2.0 * vC + vR)
                if abs(denom) > 1e-6:
                    sub = np.clip((vL - vR) / denom, -0.5, 0.5)
                    s_best += sub * step

            obs_world.append(SAMPLE_PTS[i])
            obs_img.append([u + s_best * nx, v + s_best * ny])
            obs_normal.append([nx, ny])

        if len(obs_world) < 20:
            return corners, len(obs_world), 999.0

        obs_world = np.array(obs_world)
        obs_img = np.array(obs_img)
        obs_normal = np.array(obs_normal)
        obs_world_h = np.column_stack([obs_world, np.ones(len(obs_world))])

        # Optimize 8 parameters of H normalized by H[2,2]=1
        H0 = homography_from_corners(corners)
        H0 = H0 / H0[2, 2]
        h_init = H0.ravel()[:8]

        def res_fn(h8):
            Hm = np.array([h8[0], h8[1], h8[2], h8[3], h8[4], h8[5], h8[6], h8[7], 1.0]).reshape(3, 3)
            q = (Hm @ obs_world_h.T).T
            p_proj = q[:, :2] / q[:, 2:3]
            diff = p_proj - obs_img
            return np.sum(diff * obs_normal, axis=1)

        sol = least_squares(
            res_fn,
            h_init,
            loss="soft_l1",
            f_scale=0.6,
            x_scale="jac",
            max_nfev=80,
        )
        Hm = np.array([*sol.x, 1.0]).reshape(3, 3)
        corners, _ = project_pts(Hm, CORNERS_WORLD)

    rms = float(np.sqrt(np.mean(sol.fun ** 2)))
    return corners, len(obs_world), rms


def track_motion_homography(prev_gray, cur_gray):
    # Track static features to predict inter-frame camera motion
    mask = np.ones_like(prev_gray, dtype=np.uint8) * 255
    mask[295:, :195] = 0  # scoreboard
    pts0 = cv2.goodFeaturesToTrack(prev_gray, maxCorners=300, qualityLevel=0.01, minDistance=12, mask=mask)
    if pts0 is None or len(pts0) < 12:
        return np.eye(3, dtype=np.float64)
    pts1, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, cur_gray, pts0, None, winSize=(21, 21), maxLevel=3)
    good = st.ravel() == 1
    if good.sum() < 12:
        return np.eye(3, dtype=np.float64)
    H_delta, _ = cv2.findHomography(pts0[good], pts1[good], cv2.RANSAC, 1.5)
    if H_delta is None:
        return np.eye(3, dtype=np.float64)
    return H_delta


def apply_delta(H_delta, corners_uv):
    pts = corners_uv.reshape(-1, 1, 2).astype(np.float32)
    out = cv2.perspectiveTransform(pts, H_delta).reshape(4, 2).astype(np.float64)
    return out


def main():
    cap = cv2.VideoCapture(VIDEO_PATH)
    start_f = 125   # 5.00s
    end_f = 1463    # 58.52s
    anchor_f = 556  # 22.24s

    # Read frames [125..1463] into memory (1339 * 640 * 360 * 3 ~ 925 MB, very fast)
    frames = {}
    grays = {}
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
    for f in range(start_f, end_f + 1):
        ret, frame = cap.read()
        if not ret:
            break
        frames[f] = frame
        grays[f] = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    cap.release()
    print(f"Loaded {len(frames)} frames ({start_f}..{max(frames.keys())})")

    init_corners = np.array([[196, 90], [435, 90], [532, 261], [101, 261]], dtype=np.float64)
    lmap_anchor = compute_line_map(frames[anchor_f])
    c_anchor, n_obs, rms = refine_corners(lmap_anchor, init_corners, search_half=10.0, step=0.5)
    print(f"Anchor f={anchor_f}: n_obs={n_obs}, rms={rms:.3f}px, corners={np.round(c_anchor, 2).tolist()}")

    results = {anchor_f: {"corners": c_anchor, "n_obs": n_obs, "rms": rms}}

    # Propagate backward: anchor_f - 1 down to start_f
    cur_c = c_anchor.copy()
    for f in range(anchor_f - 1, start_f - 1, -1):
        H_delta = track_motion_homography(grays[f + 1], grays[f])
        pred_c = apply_delta(H_delta, cur_c)
        lmap = compute_line_map(frames[f])
        cur_c, n_obs, rms = refine_corners(lmap, pred_c, search_half=5.0, step=0.5)
        results[f] = {"corners": cur_c, "n_obs": n_obs, "rms": rms}

    # Propagate forward: anchor_f + 1 up to end_f
    cur_c = c_anchor.copy()
    for f in range(anchor_f + 1, max(frames.keys()) + 1):
        H_delta = track_motion_homography(grays[f - 1], grays[f])
        pred_c = apply_delta(H_delta, cur_c)
        lmap = compute_line_map(frames[f])
        cur_c, n_obs, rms = refine_corners(lmap, pred_c, search_half=5.0, step=0.5)
        results[f] = {"corners": cur_c, "n_obs": n_obs, "rms": rms}

    rms_vals = [results[f]["rms"] for f in sorted(results)]
    obs_vals = [results[f]["n_obs"] for f in sorted(results)]
    print(f"RMS median={np.median(rms_vals):.3f}px, p95={np.percentile(rms_vals, 95):.3f}px, max={np.max(rms_vals):.3f}px")
    print(f"Obs min={np.min(obs_vals)}, median={np.median(obs_vals)}")

    # Save corners JSON in scratch
    out_json = os.path.join(OUT_DIR, "court_corners.json")
    serializable = {
        str(f): {
            "t": round(f / 25.0, 3),
            "corners": results[f]["corners"].tolist(),
            "n_obs": results[f]["n_obs"],
            "rms": round(results[f]["rms"], 4),
        }
        for f in sorted(results)
    }
    with open(out_json, "w") as fp:
        json.dump(serializable, fp)

    # Render diagnostic overlay frames at key timestamps including tilt
    for sec in [5.0, 15.0, 30.0, 44.5, 45.5, 46.5, 47.5, 58.52]:
        f = int(round(sec * 25))
        if f not in results:
            continue
        vis = frames[f].copy()
        H = homography_from_corners(results[f]["corners"])
        for x1, z1, x2, z2, _ in COURT_LINES:
            p1 = cv2.perspectiveTransform(np.array([[[x1, z1]]], dtype=np.float32), H)[0, 0]
            p2 = cv2.perspectiveTransform(np.array([[[x2, z2]]], dtype=np.float32), H)[0, 0]
            cv2.line(vis, tuple(np.int32(np.round(p1))), tuple(np.int32(np.round(p2))), (0, 255, 0), 1)
        cv2.putText(
            vis,
            f"t={sec:.2f}s obs={results[f]['n_obs']} rms={results[f]['rms']:.2f}px",
            (15, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2,
        )
        cv2.imwrite(os.path.join(OUT_DIR, f"court_fit_{f:04d}.jpg"), vis)
    print("Saved court_corners.json and diagnostic overlays.")


if __name__ == "__main__":
    main()
