import json
import os
import cv2
import numpy as np
from scipy.signal import savgol_filter


OUT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(OUT_DIR)

START_F = 125   # 5.00s
END_F = 1463    # 58.52s (frame 1464 cuts to close-up)


def remove_spatial_outliers(fs, xs, zs, max_dev_m):
    keep = np.ones(len(fs), dtype=bool)
    for _ in range(2):
        idx_valid = np.where(keep)[0]
        f_v, x_v, z_v = fs[idx_valid], xs[idx_valid], zs[idx_valid]
        for k, idx in enumerate(idx_valid):
            lo = max(0, k - 4)
            hi = min(len(idx_valid), k + 5)
            mx = np.median(x_v[lo:hi])
            mz = np.median(z_v[lo:hi])
            if np.hypot(x_v[k] - mx, z_v[k] - mz) > max_dev_m:
                keep[idx] = False
    return keep


def remove_head_outliers(fs, dxs, dys, ehs):
    keep = (ehs >= 0.85) & (ehs <= 2.05) & (np.abs(dxs) <= 1.5)
    for _ in range(2):
        idx_valid = np.where(keep)[0]
        dx_v, dy_v = dxs[idx_valid], dys[idx_valid]
        for k, idx in enumerate(idx_valid):
            lo = max(0, k - 4)
            hi = min(len(idx_valid), k + 5)
            mdx = np.median(dx_v[lo:hi])
            mdy = np.median(dy_v[lo:hi])
            if abs(dx_v[k] - mdx) > 0.30 or abs(dy_v[k] - mdy) > 0.28:
                keep[idx] = False
    return keep


def fill_and_smooth(valid_fs, vals, all_fs, win_len, poly=2, max_gap=15):
    # Interpolate linearly across gaps <= max_gap, then smooth contiguous segments
    interp = np.interp(all_fs, valid_fs, vals)
    # Mark frames outside [valid_fs[0], valid_fs[-1]] or inside gaps > max_gap as invalid
    valid_mask = np.zeros(len(all_fs), dtype=bool)
    f_to_i = {f: i for i, f in enumerate(all_fs)}
    for k in range(len(valid_fs)):
        valid_mask[f_to_i[valid_fs[k]]] = True
        if k + 1 < len(valid_fs) and (valid_fs[k + 1] - valid_fs[k]) <= max_gap:
            for f in range(valid_fs[k], valid_fs[k + 1] + 1):
                valid_mask[f_to_i[f]] = True

    smoothed = interp.copy()
    # Find contiguous True runs and smooth each
    i = 0
    while i < len(all_fs):
        if not valid_mask[i]:
            i += 1
            continue
        j = i
        while j < len(all_fs) and valid_mask[j]:
            j += 1
        seg_len = j - i
        wl = min(win_len, seg_len if seg_len % 2 == 1 else seg_len - 1)
        if wl >= poly + 2:
            smoothed[i:j] = savgol_filter(interp[i:j], window_length=wl, polyorder=poly, mode="interp")
        i = j
    return valid_mask, smoothed


def main():
    VIDEO_PATH = os.environ["TENNIS_CLIP"]
    with open(os.path.join(OUT_DIR, "raw_tracks.json")) as fp:
        raw = json.load(fp)
    with open(os.path.join(OUT_DIR, "court_corners.json")) as fp:
        corners_data = json.load(fp)

    all_fs = np.arange(START_F, END_F + 1)
    out = {}

    for side, max_dev, win_foot, win_head in [
        ("near", 0.55, 11, 11),
        ("far", 0.70, 13, 11),
    ]:
        fs_all = np.array(sorted(int(k) for k in raw[side]))
        xs_raw = np.array([raw[side][str(f)]["x"] for f in fs_all])
        zs_raw = np.array([raw[side][str(f)]["z"] for f in fs_all])

        keep_feet = remove_spatial_outliers(fs_all, xs_raw, zs_raw, max_dev)
        fs_f = fs_all[keep_feet]
        xs_f = xs_raw[keep_feet]
        zs_f = zs_raw[keep_feet]
        print(f"{side} feet: {len(fs_all)} raw -> removed {(~keep_feet).sum()} outliers -> {len(fs_f)} kept")

        mask_x, xs_s = fill_and_smooth(fs_f, xs_f, all_fs, win_len=win_foot, poly=2, max_gap=22)
        _, zs_s = fill_and_smooth(fs_f, zs_f, all_fs, win_len=win_foot, poly=2, max_gap=22)

        # Head tracks
        fs_h_all = np.array(sorted(int(k) for k in raw[side] if raw[side][k]["dx"] is not None))
        dxs_raw = np.array([raw[side][str(f)]["dx"] for f in fs_h_all])
        dys_raw = np.array([raw[side][str(f)]["dy"] for f in fs_h_all])
        ehs_raw = np.array([raw[side][str(f)]["eye_h"] for f in fs_h_all])

        keep_head = remove_head_outliers(fs_h_all, dxs_raw, dys_raw, ehs_raw)
        fs_h = fs_h_all[keep_head]
        dxs_h = dxs_raw[keep_head]
        dys_h = dys_raw[keep_head]
        print(f"{side} head: {len(fs_h_all)} raw -> removed {(~keep_head).sum()} outliers -> {len(fs_h)} kept")

        mask_h, dxs_s = fill_and_smooth(fs_h, dxs_h, all_fs, win_len=win_head, poly=2, max_gap=22)
        _, dys_s = fill_and_smooth(fs_h, dys_h, all_fs, win_len=win_head, poly=2, max_gap=22)

        # Build sorted arrays
        feet_list = []
        head_list = []
        for idx, f in enumerate(all_fs):
            t_sec = round(float(f) / 25.0, 3)
            if mask_x[idx]:
                feet_list.append([t_sec, round(float(xs_s[idx]), 3), round(float(zs_s[idx]), 3), 0])
            if mask_h[idx]:
                head_list.append([t_sec, round(float(dxs_s[idx]), 3), round(float(dys_s[idx]), 3), 0])

        out[side] = feet_list
        out[f"{side}Head"] = head_list

        # Print final trajectory diagnostics
        arr_f = np.array(feet_list)
        dts = np.diff(arr_f[:, 0])
        sp = np.hypot(np.diff(arr_f[:, 1]), np.diff(arr_f[:, 2])) / dts
        arr_h = np.array(head_list)
        print(
            f"  Final {side}: {len(feet_list)} pts ({arr_f[0,0]:.2f}..{arr_f[-1,0]:.2f}s), "
            f"x=[{arr_f[:,1].min():.2f},{arr_f[:,1].max():.2f}], z=[{arr_f[:,2].min():.2f},{arr_f[:,2].max():.2f}], "
            f"speed med={np.median(sp):.2f} p95={np.percentile(sp,95):.2f} max={sp.max():.2f} m/s"
        )
        print(
            f"  Final {side}Head: {len(head_list)} pts, "
            f"dx=[{arr_h[:,1].min():.2f},{arr_h[:,1].max():.2f}], "
            f"dy=[{arr_h[:,2].min():.2f},{arr_h[:,2].max():.2f}] (med={np.median(arr_h[:,2]):.2f})"
        )

    out_path = os.path.join(REPO_ROOT, "player-data.json")
    with open(out_path, "w") as fp:
        json.dump(out, fp, separators=(",", ":"))
    print(f"Wrote {out_path} ({os.path.getsize(out_path)} bytes)")

    # Reproject smoothed output back onto key video frames to verify alignment visually
    cap = cv2.VideoCapture(VIDEO_PATH)
    corners_world = np.array([[-5.485, -11.885], [5.485, -11.885], [5.485, 11.885], [-5.485, 11.885]], dtype=np.float32)
    near_map = {int(round(p[0] * 25)): p for p in out["near"]}
    far_map = {int(round(p[0] * 25)): p for p in out["far"]}
    nh_map = {int(round(p[0] * 25)): p for p in out["nearHead"]}
    fh_map = {int(round(p[0] * 25)): p for p in out["farHead"]}

    for sec in [5.0, 6.92, 15.0, 25.0, 36.3, 40.0, 45.5, 46.5, 55.0, 58.52]:
        f = int(round(sec * 25))
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ret, fr = cap.read()
        cur_c = np.array(corners_data[str(f)]["corners"], dtype=np.float32)
        H_w2i, _ = cv2.findHomography(corners_world, cur_c)
        for side, fmap, hmap, col in [("near", near_map, nh_map, (0, 255, 0)), ("far", far_map, fh_map, (255, 200, 0))]:
            if f in fmap:
                _, x, z, _ = fmap[f]
                uv = cv2.perspectiveTransform(np.array([[[x, z]]], dtype=np.float32), H_w2i)[0, 0]
                cv2.circle(fr, (int(round(uv[0])), int(round(uv[1]))), 4, (0, 0, 255), -1)
                h_txt = f" dx={hmap[f][1]:.2f} dy={hmap[f][2]:.2f}" if f in hmap else ""
                cv2.putText(fr, f"{side}: ({x:.2f},{z:.2f}){h_txt}", (10, 24 if side == "near" else 48), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
        cv2.imwrite(os.path.join(OUT_DIR, f"verify_final_{f:04d}.jpg"), fr)
    cap.release()
    print("Saved verify_final_*.jpg")


if __name__ == "__main__":
    main()
