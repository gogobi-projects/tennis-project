import json
import os
import cv2
import numpy as np

VIDEO_PATH = os.environ["TENNIS_CLIP"]
OUT_DIR = os.path.dirname(os.path.abspath(__file__))

CORNERS_WORLD = np.array(
    [[-5.485, -11.885], [5.485, -11.885], [5.485, 11.885], [-5.485, 11.885]],
    dtype=np.float64,
)
ASPECT = 640.0 / 360.0
NOMINAL_EYE_HEIGHT_M = 1.64


def estimate_camera_from_corners(corners_px, w=640.0, h=360.0):
    # Matches src/tracking.js estimateCameraFromCorners
    pts_uv = [(u / w, v / h) for u, v in corners_px]
    rows = []
    rhs = []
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
    return x_head - xf, y_head - NOMINAL_EYE_HEIGHT_M, y_head


def main():
    with open(os.path.join(OUT_DIR, "court_corners.json")) as fp:
        corners_data = json.load(fp)

    # Check camera extrinsics across timeline including tilt
    for f in [125, 375, 556, 875, 1112, 1138, 1162, 1188, 1463]:
        c = corners_data[str(f)]["corners"]
        cam = estimate_camera_from_corners(c)
        print(f"f={f:4d} t={f/25:5.2f}s f_len={cam['f']:.3f} C={np.round(cam['C'], 2).tolist()}")

    # Build stabilized median background in f=556 reference frame
    ref_corners = np.array(corners_data["556"]["corners"], dtype=np.float32)
    cap = cv2.VideoCapture(VIDEO_PATH)
    sample_fs = list(range(130, 1460, 25))
    warped = []
    for f in sample_fs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ret, frame = cap.read()
        if not ret:
            continue
        cur_c = np.array(corners_data[str(f)]["corners"], dtype=np.float32)
        H, _ = cv2.findHomography(cur_c, ref_corners)
        w_img = cv2.warpPerspective(frame, H, (640, 360), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        warped.append(w_img)
    bg_ref = np.median(np.stack(warped, axis=0), axis=0).astype(np.uint8)
    cv2.imwrite(os.path.join(OUT_DIR, "bg_clean_ref.jpg"), bg_ref)
    print("Saved bg_clean_ref.jpg")

    # Test foreground extraction at 5s, 25s, 45.5s, 55s
    for sec in [5.0, 25.0, 45.5, 55.0]:
        f = int(round(sec * 25))
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ret, frame = cap.read()
        cur_c = np.array(corners_data[str(f)]["corners"], dtype=np.float32)
        H_inv, _ = cv2.findHomography(ref_corners, cur_c)
        bg_t = cv2.warpPerspective(bg_ref, H_inv, (640, 360), flags=cv2.INTER_LINEAR)
        # Mask out pixels outside warped court area (crowd above far wall etc.)
        diff = np.abs(frame.astype(np.int16) - bg_t.astype(np.int16)).max(axis=2)
        # Also remove scoreboard
        diff[295:, :195] = 0
        # Bright foreground vs bg (reject dark shadows)
        bright_diff = (frame.astype(np.int16) - bg_t.astype(np.int16)).max(axis=2)
        mask = ((diff > 28) & (bright_diff > 10)).astype(np.uint8) * 255
        cv2.imwrite(os.path.join(OUT_DIR, f"fg_{f:04d}.jpg"), mask)
    cap.release()
    print("Saved foreground test masks.")


if __name__ == "__main__":
    main()
