import json
import os
import time
import cv2
import numpy as np
from ultralytics import YOLO

VIDEO_PATH = os.environ["TENNIS_CLIP"]
OUT_DIR = os.path.dirname(os.path.abspath(__file__))

CORNERS_WORLD = np.array(
    [[-5.485, -11.885], [5.485, -11.885], [5.485, 11.885], [-5.485, 11.885]],
    dtype=np.float64,
)
ASPECT = 640.0 / 360.0
NOMINAL_EYE_HEIGHT_M = 1.64


def estimate_camera_from_corners(corners_px, w=640.0, h=360.0):
    pts_uv = [(u / w, v / h) for u, v in corners_px]
    rows, rhs = [], []
    for i in range(4):
        x, z = CORNERS_WORLD[i]
        u, v = pts_uv[i]
        uc = (u - 0.5) * ASPECT
        vc = v - 0.5
        rows.append([x, z, 1, 0, 0, 0, -uc * x, -uc * z])
        rhs.append(uc)
        rows.append([0, 0, 0, x, z, 1, -vc * x, -vc * z])
        rhs.append(vc)
    m = np.linalg.solve(np.array(rows, dtype=np.float64), np.array(rhs, dtype=np.float64))
    m00, m01, m02, m10, m11, m12, m20, m21 = m
    A1 = m20 * m21
    B1 = -(m00 * m01 + m10 * m11)
    A2 = m20 * m20 - m21 * m21
    B2 = -(m00 * m00 + m10 * m10 - m01 * m01 - m11 * m11)
    denom = A1 * A1 + A2 * A2
    if denom < 1e-10:
        return None
    f2 = (A1 * B1 + A2 * B2) / denom
    if not np.isfinite(f2) or f2 <= 0.01:
        return None
    f = np.sqrt(f2)
    v1 = np.array([m00 / f, m10 / f, m20])
    v3 = np.array([m01 / f, m11 / f, m21])
    vt = np.array([m02 / f, m12 / f, 1.0])
    s = (np.linalg.norm(v1) + np.linalg.norm(v3)) / 2.0
    r1 = v1 / np.linalg.norm(v1)
    v3_orth = v3 - np.dot(v3, r1) * r1
    r3 = v3_orth / np.linalg.norm(v3_orth)
    r2 = np.cross(r3, r1)
    r2 = r2 / np.linalg.norm(r2)
    t = vt / s
    C = np.array([-np.dot(r1, t), -np.dot(r2, t), -np.dot(r3, t)])
    if not np.isfinite(C[1]) or C[1] <= 0.25:
        return None
    return {"f": f, "r1": r1, "r2": r2, "r3": r3, "C": C}


def estimate_head_offset(cam, feet_xz, head_px, w=640.0, h=360.0):
    xf, zf = feet_xz
    uh, vh = head_px[0] / w, head_px[1] / h
    d_cam = np.array([((uh - 0.5) * ASPECT) / cam["f"], (vh - 0.5) / cam["f"], 1.0])
    dw = np.array([np.dot(cam["r1"], d_cam), np.dot(cam["r2"], d_cam), np.dot(cam["r3"], d_cam)])
    if abs(dw[2]) < 1e-6:
        return None
    lam = (zf - cam["C"][2]) / dw[2]
    if lam <= 0:
        return None
    x_head = cam["C"][0] + lam * dw[0]
    y_head = cam["C"][1] + lam * dw[1]
    if not np.isfinite(x_head) or not np.isfinite(y_head) or y_head < 0.3 or y_head > 2.8:
        return None
    dx = float(np.clip(x_head - xf, -2.0, 2.0))
    eye_h = float(np.clip(y_head, 0.3, 2.6))
    return dx, eye_h - NOMINAL_EYE_HEIGHT_M, eye_h


def compute_fg_mask(frame, bg_t, valid_bg_mask):
    k3 = np.ones((3, 3), np.uint8)
    bg_max = cv2.dilate(bg_t, k3).astype(np.int16)
    bg_min = cv2.erode(bg_t, k3).astype(np.int16)
    fr = frame.astype(np.int16)
    over = np.maximum(0, fr - bg_max)
    under = np.maximum(0, bg_min - fr)
    dist = np.maximum(over, under).max(axis=2)
    bright_gain = fr[:, :, 2] - bg_max[:, :, 2]
    is_fg = ((dist > 20) & (bright_gain > 5)) | (dist > 42)
    mask = is_fg.astype(np.uint8) * 255
    mask = cv2.bitwise_and(mask, valid_bg_mask)
    mask[292:, :198] = 0  # scoreboard
    return mask


def world_zone_mask(H_w2i, x_min, x_max, z_min, z_max, pad_up_px=0, h=360, w=640):
    poly_w = np.array(
        [[[x_min, z_min]], [[x_max, z_min]], [[x_max, z_max]], [[x_min, z_max]]],
        dtype=np.float32,
    )
    poly_img = cv2.perspectiveTransform(poly_w, H_w2i).reshape(-1, 2)
    m = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(m, [np.int32(np.round(poly_img))], 255)
    if pad_up_px > 0:
        shifted = np.zeros_like(m)
        for dy in range(1, pad_up_px + 1):
            shifted[:-dy, :] = np.maximum(shifted[:-dy, :], m[dy:, :])
        m = np.maximum(m, shifted)
    return m


def find_candidate_blobs(fg_zone, H_i2w, x_range, z_range, min_area, max_w, max_h, line_break_h=2):
    # Break 1-2px horizontal court line artifacts before closing vertically
    k_open = np.ones((line_break_h, 1), np.uint8)
    cleaned = cv2.morphologyEx(fg_zone, cv2.MORPH_OPEN, k_open)
    k_vert = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 7))
    closed = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, k_vert)
    num, _, stats, _ = cv2.connectedComponentsWithStats(closed)
    cands = []
    for i in range(1, num):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < min_area:
            continue
        x, y, w, h = stats[i, :4]
        if h < 10 or w > max_w or h > max_h:
            continue
        foot_pt = np.array([[[x + w / 2.0, y + h]]], dtype=np.float32)
        xz = cv2.perspectiveTransform(foot_pt, H_i2w)[0, 0]
        if not (x_range[0] <= xz[0] <= x_range[1] and z_range[0] <= xz[1] <= z_range[1]):
            continue
        cands.append(stats[i])
    cands.sort(key=lambda s: s[4], reverse=True)
    return cands[:3]


def run_pose_on_box(frame, fg, H_i2w, cam, model, side, bx, by, bw, bh, f_scale):
    if side == "near":
        x_range, z_range = (-7.0, 7.0), (0.3, 19.5)
        scale = 4.0
        min_pose_h = 22.0 * f_scale
        max_pose_h = 115.0
        shoe_offset_max = 3.5
        cap_to_eye_px = 3.2 * f_scale
    else:
        x_range, z_range = (-6.5, 6.5), (-19.2, -0.3)
        scale = 5.0 if f_scale > 0.8 else 6.0
        min_pose_h = 11.0 * f_scale
        max_pose_h = 58.0
        shoe_offset_max = 2.0
        cap_to_eye_px = 2.0 * f_scale

    pad = max(24, int(max(bw, bh) * 0.65))
    x0, y0 = max(0, int(bx - pad)), max(0, int(by - pad))
    x1, y1 = min(640, int(bx + bw + pad)), min(360, int(by + bh + pad))
    if x1 - x0 < 16 or y1 - y0 < 16:
        return []

    crop = frame[y0:y1, x0:x1]
    up = cv2.resize(crop, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    res = model(up, imgsz=384, conf=0.08, verbose=False)[0]
    if len(res.keypoints) == 0:
        return []

    boxes = res.boxes.xyxy.cpu().numpy() / scale + np.array([x0, y0, x0, y0])
    confs = res.boxes.conf.cpu().numpy()
    out = []

    for idx, b in enumerate(boxes):
        bh_box = b[3] - b[1]
        if not (min_pose_h <= bh_box <= max_pose_h):
            continue
        cx, cy = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
        # Pose center must fall near the search box
        if not (bx - 16 <= cx <= bx + bw + 16 and by - 16 <= cy <= by + bh + 16):
            continue

        kpts = res.keypoints.xy[idx].cpu().numpy() / scale + np.array([x0, y0])
        kconf = res.keypoints.conf[idx].cpu().numpy()

        ank_pts = [kpts[k] for k in (15, 16) if kconf[k] > 0.22]
        if not ank_pts:
            continue
        ank_pts = np.array(ank_pts)
        u_foot = float(np.mean(ank_pts[:, 0]))
        v_ank = float(np.mean(ank_pts[:, 1]))
        v_ank_max = float(np.max(ank_pts[:, 1]))

        # Refine v_foot downward to shoe sole via foreground strip below ankle
        u_int = int(round(u_foot))
        v_start = max(0, int(round(v_ank)))
        v_end = min(359, int(round(v_ank_max + shoe_offset_max)))
        u_l, u_r = max(0, u_int - 6), min(640, u_int + 7)
        fg_strip = fg[v_start : v_end + 1, u_l:u_r]
        ys_fg, _ = np.where(fg_strip > 0)
        if len(ys_fg) > 0:
            v_foot = float(v_start + np.percentile(ys_fg, 90))
        else:
            v_foot = v_ank + (2.2 if side == "near" else 1.2)

        xz = cv2.perspectiveTransform(np.array([[[u_foot, v_foot]]], dtype=np.float32), H_i2w)[0, 0]
        xf, zf = float(xz[0]), float(xz[1])
        if not (x_range[0] <= xf <= x_range[1] and z_range[0] <= zf <= z_range[1]):
            continue

        head_u, head_v = None, None
        eye_pts = [kpts[k] for k in (1, 2) if kconf[k] > 0.25]
        ear_pts = [kpts[k] for k in (3, 4) if kconf[k] > 0.25]
        if eye_pts:
            pts = eye_pts + ([kpts[0]] if kconf[0] > 0.25 else [])
            m = np.mean(pts, axis=0)
            head_u, head_v = float(m[0]), float(m[1])
        elif ear_pts:
            m = np.mean(ear_pts, axis=0)
            head_u, head_v = float(m[0]), float(m[1])
        elif kconf[0] > 0.18:
            head_u, head_v = float(kpts[0, 0]), float(kpts[0, 1])
        else:
            sh_pts = [kpts[k] for k in (5, 6) if kconf[k] > 0.22]
            if sh_pts:
                sm = np.mean(sh_pts, axis=0)
                sx, sy = int(round(sm[0])), int(round(sm[1]))
                top_search = max(0, sy - int(20 * f_scale if side == "near" else 12 * f_scale))
                patch = fg[top_search:sy, max(0, sx - 6) : min(640, sx + 7)]
                py_fg, px_fg = np.where(patch > 0)
                if len(py_fg) > 0:
                    cap_top_y = top_search + float(np.percentile(py_fg, 10))
                    head_u = float(max(0, sx - 6) + np.mean(px_fg[py_fg <= np.percentile(py_fg, 35)]))
                    head_v = cap_top_y + cap_to_eye_px

        head_res = estimate_head_offset(cam, (xf, zf), (head_u, head_v)) if (head_u is not None) else None
        out.append(
            {
                "xf": xf,
                "zf": zf,
                "u_foot": u_foot,
                "v_foot": v_foot,
                "head_uv": (head_u, head_v) if head_u is not None else None,
                "head_res": head_res,
                "pose_conf": float(confs[idx]),
                "ank_conf": float(np.mean([kconf[k] for k in (15, 16) if kconf[k] > 0.22])),
            }
        )
    return out


def link_trajectory(cands_by_frame, anchor_f, start_f, end_f):
    # Multi-segment linking: link forward/backward from anchor_f, and re-seed at confident detections if a gap exceeds 10 frames
    track = {}
    seeds = [anchor_f] + sorted(
        [f for f, cs in cands_by_frame.items() if any(c["pose_conf"] > 0.45 for c in cs)],
        key=lambda f: abs(f - anchor_f),
    )

    for seed_f in seeds:
        if seed_f in track or not cands_by_frame.get(seed_f):
            continue
        # Only re-seed if far from existing tracked frames or consistent with nearest tracked frame
        best_a = max(cands_by_frame[seed_f], key=lambda c: c["pose_conf"])
        if track:
            nearest_f = min(track.keys(), key=lambda tf: abs(tf - seed_f))
            dt_f = abs(nearest_f - seed_f)
            d_m = np.hypot(best_a["xf"] - track[nearest_f]["xf"], best_a["zf"] - track[nearest_f]["zf"])
            if d_m > 0.48 * dt_f + 0.8:
                continue
        track[seed_f] = best_a

        for direction in (-1, 1):
            prev_f = seed_f
            prev_r = best_a
            f = seed_f + direction
            while start_f <= f <= end_f:
                if f in track:
                    break
                cands = cands_by_frame.get(f, [])
                if cands:
                    dt_frames = abs(f - prev_f)
                    max_dist = min(4.5, 0.48 * dt_frames + 0.40)
                    best_c = min(
                        cands,
                        key=lambda c: np.hypot(c["xf"] - prev_r["xf"], c["zf"] - prev_r["zf"]) - 0.3 * c["pose_conf"],
                    )
                    dist = np.hypot(best_c["xf"] - prev_r["xf"], best_c["zf"] - prev_r["zf"])
                    if dist <= max_dist:
                        track[f] = best_c
                        prev_f = f
                        prev_r = best_c
                f += direction
    return track


def main():
    t0 = time.time()
    with open(os.path.join(OUT_DIR, "court_corners.json")) as fp:
        corners_data = json.load(fp)
    bg_ref = cv2.imread(os.path.join(OUT_DIR, "bg_clean_ref.jpg"))
    ref_corners = np.array(corners_data["556"]["corners"], dtype=np.float32)
    env_model = os.environ.get("YOLO_POSE_MODEL")
    if env_model and not os.path.isfile(env_model):
        raise FileNotFoundError(f"YOLO_POSE_MODEL not found: {env_model}")
    model_path = env_model or os.path.join(OUT_DIR, "yolo11s-pose.pt")
    model = YOLO(model_path)

    cap = cv2.VideoCapture(VIDEO_PATH)
    start_f, end_f = 125, 1463
    frames = {}
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
    for f in range(start_f, end_f + 1):
        ret, fr = cap.read()
        if not ret:
            break
        frames[f] = fr
    cap.release()

    pre = {}
    white_ref = np.full((360, 640), 255, dtype=np.uint8)
    k5 = np.ones((5, 5), np.uint8)
    for f, fr in frames.items():
        cur_c = np.array(corners_data[str(f)]["corners"], dtype=np.float32)
        cam = estimate_camera_from_corners(cur_c)
        H_inv, _ = cv2.findHomography(ref_corners, cur_c)
        H_w2i, _ = cv2.findHomography(CORNERS_WORLD.astype(np.float32), cur_c)
        H_i2w, _ = cv2.findHomography(cur_c, CORNERS_WORLD.astype(np.float32))
        bg_t = cv2.warpPerspective(bg_ref, H_inv, (640, 360), flags=cv2.INTER_LINEAR)
        valid_bg = cv2.warpPerspective(white_ref, H_inv, (640, 360), flags=cv2.INTER_NEAREST, borderValue=0)
        valid_bg = cv2.erode(valid_bg, k5)
        fg = compute_fg_mask(fr, bg_t, valid_bg)
        pre[f] = (fg, H_w2i, H_i2w, cam)

    print(f"Precomputed {len(pre)} frames in {time.time() - t0:.1f}s")

    # Pass 1: Detect poses on candidate foreground blobs in every frame
    cands_all = {"near": {}, "far": {}}
    for f in range(start_f, end_f + 1):
        fg, H_w2i, H_i2w, cam = pre[f]
        f_scale = float(np.clip(cam["f"] / 3.0, 0.55, 1.15))

        for side in ("near", "far"):
            if side == "near":
                zone = world_zone_mask(H_w2i, -6.8, 6.8, 0.3, 19.5, pad_up_px=75)
                blobs = find_candidate_blobs(
                    cv2.bitwise_and(fg, zone), H_i2w, (-7.0, 7.0), (0.3, 19.5),
                    int(60 * f_scale * f_scale), 170, 130, line_break_h=3
                )
            else:
                zone = world_zone_mask(H_w2i, -6.3, 6.3, -19.2, -0.3, pad_up_px=45)
                blobs = find_candidate_blobs(
                    cv2.bitwise_and(fg, zone), H_i2w, (-6.5, 6.5), (-19.2, -0.3),
                    max(8, int(18 * f_scale * f_scale)), 90, 68, line_break_h=2
                )

            frame_cands = []
            for st in blobs:
                bx, by, bw, bh, _ = st
                frame_cands.extend(run_pose_on_box(frames[f], fg, H_i2w, cam, model, side, bx, by, bw, bh, f_scale))
            if frame_cands:
                cands_all[side][f] = frame_cands

    tracks = {
        side: link_trajectory(cands_all[side], 375, start_f, end_f)
        for side in ("near", "far")
    }
    print(
        f"Pass 1 linked: near={len(tracks['near'])}/{len(frames)}, far={len(tracks['far'])}/{len(frames)} ({time.time() - t0:.1f}s)"
    )

    # Pass 2: Rescue missed frames using interpolated world positions
    for side in ("near", "far"):
        known_fs = sorted(tracks[side].keys())
        if len(known_fs) < 2:
            continue
        xs = np.array([tracks[side][kf]["xf"] for kf in known_fs])
        zs = np.array([tracks[side][kf]["zf"] for kf in known_fs])
        rescued = 0
        for f in range(start_f, end_f + 1):
            if f in tracks[side]:
                continue
            fg, H_w2i, H_i2w, cam = pre[f]
            f_scale = float(np.clip(cam["f"] / 3.0, 0.55, 1.15))
            px = float(np.interp(f, known_fs, xs))
            pz = float(np.interp(f, known_fs, zs))
            pf = cv2.perspectiveTransform(np.array([[[px, pz]]], dtype=np.float32), H_w2i)[0, 0]
            est_h = (64.0 if side == "near" else 34.0) * f_scale
            est_w = (44.0 if side == "near" else 22.0) * f_scale
            bx, by = int(pf[0] - est_w / 2), int(pf[1] - est_h)
            res = run_pose_on_box(frames[f], fg, H_i2w, cam, model, side, bx, by, int(est_w), int(est_h), f_scale)
            if res:
                best = min(res, key=lambda c: np.hypot(c["xf"] - px, c["zf"] - pz))
                if np.hypot(best["xf"] - px, best["zf"] - pz) < 1.2:
                    tracks[side][f] = best
                    rescued += 1
        print(f"Pass 2 {side}: rescued {rescued} frames -> total {len(tracks[side])}/{len(frames)}")

    for side in ("near", "far"):
        n_feet = len(tracks[side])
        n_head = sum(1 for r in tracks[side].values() if r["head_res"] is not None)
        print(f"Final {side}: feet={n_feet}/{len(frames)} ({100*n_feet/len(frames):.1f}%), head={n_head}/{len(frames)} ({100*n_head/len(frames):.1f}%)")

    raw_out = {
        side: {
            str(f): {
                "t": round(f / 25.0, 3),
                "x": r["xf"],
                "z": r["zf"],
                "u_foot": r["u_foot"],
                "v_foot": r["v_foot"],
                "head_uv": r["head_uv"],
                "dx": r["head_res"][0] if r["head_res"] else None,
                "dy": r["head_res"][1] if r["head_res"] else None,
                "eye_h": r["head_res"][2] if r["head_res"] else None,
                "conf": r["pose_conf"],
            }
            for f, r in sorted(tracks[side].items())
        }
        for side in ("near", "far")
    }
    with open(os.path.join(OUT_DIR, "raw_tracks.json"), "w") as fp:
        json.dump(raw_out, fp)
    print(f"Saved raw_tracks.json in {time.time() - t0:.1f}s total")


if __name__ == "__main__":
    main()
