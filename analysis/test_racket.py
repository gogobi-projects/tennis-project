"""Tests for broadcast racket shaft direction extraction and projection conventions.

Run from repository root:
  python analysis/test_racket.py
"""

import math
import os
import sys
import unittest
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import racket as rk


def _make_broadcast_corners():
    """Project CORNERS_WORLD through a realistic tilted broadcast camera."""
    f = 1.65
    tilt = math.radians(16.0)
    r1 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    r2 = np.array([0.0, -math.cos(tilt), -math.sin(tilt)], dtype=np.float64)
    r3 = np.array([0.0, math.sin(tilt), -math.cos(tilt)], dtype=np.float64)
    t = np.array([0.0, 1.2, 26.5], dtype=np.float64)
    cam = (f, r1, r2, r3, t)
    corners = np.array(
        [rk.project_px(cam, [x, 0.0, z])[0] for x, z in rk.CORNERS_WORLD],
        dtype=np.float32,
    )
    return cam, corners


def _make_synthetic_court_scene(cam, corners, px, pz, arm, shaft_vec_3d, side, add_racket=True):
    """Render a 5-frame sequence (f-2..f+2) on a blue court with body + optional racket."""
    h, w = int(rk.H_IMG), int(rk.W_IMG)
    bg = np.full((h, w, 3), (155, 105, 65), dtype=np.uint8)
    # Draw court boundary lines on background
    c_int = np.round(corners).astype(np.int32)
    cv2.polylines(bg, [c_int], True, (225, 225, 225), 2)

    sign = rk.SIDE_RIGHT_SIGN[side]
    f_center = 200
    corner_pts = {fn: corners.copy() for fn in range(f_center - 12, f_center + 13)}
    frame_win = {}

    rw_xyz = np.array([px + arm["rw"][0] * sign, arm["rw"][1], pz], dtype=np.float64)
    sh_mid_xyz = np.array([px + 0.5 * (arm["rs"][0] + arm["ls"][0]) * sign, 1.35, pz], dtype=np.float64)
    feet_xyz = np.array([px, 0.0, pz], dtype=np.float64)

    for fn in range(f_center - 2, f_center + 3):
        fr = bg.copy()
        df = fn - f_center
        # Draw player body silhouette (white shirt/cap, dark shorts, white shoes)
        pf_uv, _ = rk.project_px(cam, feet_xyz)
        ph_uv, _ = rk.project_px(cam, [px, rk.NOMINAL_EYE_H, pz])
        ps_uv, _ = rk.project_px(cam, sh_mid_xyz)
        hp = max(20.0, float(pf_uv[1] - ph_uv[1]))
        s_px = hp / rk.NOMINAL_EYE_H
        cv2.line(fr, tuple(np.round(ps_uv).astype(int)), tuple(np.round(pf_uv).astype(int)), (225, 225, 225), max(4, int(round(0.28 * s_px))))
        cv2.circle(fr, tuple(np.round(ph_uv).astype(int)), max(3, int(round(0.11 * s_px))), (235, 235, 235), -1)

        if add_racket:
            # Slight rotation across frames simulates natural swing motion
            ang_off = df * 0.07
            ca, sa = math.cos(ang_off), math.sin(ang_off)
            d_rot = np.array([
                shaft_vec_3d[0] * ca - shaft_vec_3d[1] * sa,
                shaft_vec_3d[0] * sa + shaft_vec_3d[1] * ca,
                shaft_vec_3d[2],
            ], dtype=np.float64)
            d_rot /= np.linalg.norm(d_rot)

            # Build orthogonal axis in image-ish plane for hoop ellipse
            u_perp = np.cross(d_rot, np.array([0.0, 0.0, 1.0]))
            if np.linalg.norm(u_perp) < 1e-4:
                u_perp = np.array([1.0, 0.0, 0.0])
            u_perp /= np.linalg.norm(u_perp)

            throat_xyz = rw_xyz + d_rot * 0.255
            rw_uv, _ = rk.project_px(cam, rw_xyz)
            th_uv, _ = rk.project_px(cam, throat_xyz)
            cv2.line(fr, tuple(np.round(rw_uv).astype(int)), tuple(np.round(th_uv).astype(int)), (35, 35, 35), max(1, int(round(0.03 * s_px))))

            hoop_c = rw_xyz + d_rot * rk.L_HOOP_C
            phis = np.linspace(0.0, 2.0 * np.pi, 32, endpoint=True)
            pts_3d = hoop_c[None, :] + 0.165 * np.cos(phis)[:, None] * d_rot[None, :] + 0.115 * np.sin(phis)[:, None] * u_perp[None, :]
            pts_uv = np.array([rk.project_px(cam, p)[0] for p in pts_3d], dtype=np.int32)
            col = (40, 40, 40) if side == "near" else (240, 240, 240)
            cv2.polylines(fr, [pts_uv], True, col, max(1, int(round(0.025 * s_px))))

        frame_win[fn] = fr

    return frame_win, corner_pts, bg, corners, f_center


class RacketTests(unittest.TestCase):
    def setUp(self):
        self.cam_true, self.corners = _make_broadcast_corners()
        self.cam = rk.solve_cam(self.corners)

    def test_camera_solve_roundtrips_world_corners(self):
        for i, (xw, zw) in enumerate(rk.CORNERS_WORLD):
            uv, depth = rk.project_px(self.cam, [xw, 0.0, zw])
            self.assertGreater(depth, 1.0)
            np.testing.assert_allclose(uv, self.corners[i], atol=1e-3)

    def test_detects_visible_racket_with_near_and_far_right_conventions(self):
        for side, pz, world_dir, expected_local in [
            ("near", 14.0, np.array([0.80, 0.60, 0.0]), (0.80, 0.60)),
            ("far", -11.0, np.array([-0.80, 0.60, 0.0]), (0.80, 0.60)),
        ]:
            sign = rk.SIDE_RIGHT_SIGN[side]
            # Extended right wrist away from body on player's right side
            arm = {
                "rw": [0.45, 1.05, 0.90],
                "lw": [-0.25, 1.00, 0.90],
                "re": [0.25, 1.05, 0.90],
                "le": [-0.20, 1.15, 0.90],
                "rs": [0.18, 1.38, 0.95],
                "ls": [-0.18, 1.38, 0.95],
            }
            frame_win, corner_pts, bg, ref_c, f = _make_synthetic_court_scene(
                self.cam, self.corners, 0.0, pz, arm, world_dir, side, add_racket=True
            )
            res = rk.detect_racket(
                frame_win, corner_pts, bg, ref_c, f, side, self.cam,
                [f / rk.FPS, 0.0, pz, 0.0], [f / rk.FPS, 0.0, 0.0, 0.0], arm,
            )
            self.assertIsNotNone(res, f"Expected detection on synthetic {side} racket")
            mag = math.hypot(res["right"], res["up"])
            self.assertGreater(mag, 0.1)
            dot = (res["right"] * expected_local[0] + res["up"] * expected_local[1]) / mag
            err_deg = math.degrees(math.acos(max(-1.0, min(1.0, dot))))
            self.assertLess(err_deg, 18.0, f"{side} shaft off by {err_deg:.1f}deg: {res}")

    def test_rejects_leg_shoe_solid_ball_and_static_line_false_cues(self):
        arm = {
            "rw": [0.22, 0.95, 0.90],
            "lw": [-0.22, 0.95, 0.90],
            "re": [0.22, 1.12, 0.90],
            "le": [-0.22, 1.12, 0.90],
            "rs": [0.18, 1.38, 0.95],
            "ls": [-0.18, 1.38, 0.95],
        }
        frame_win, corner_pts, bg, ref_c, f = _make_synthetic_court_scene(
            self.cam, self.corners, 0.0, 14.0, arm, np.array([1.0, 0.0, 0.0]), "near", add_racket=False
        )
        # Inject bright white wide-lunge shoe blob below right wrist + bright HUD scoreboard
        shoe_uv, _ = rk.project_px(self.cam, [0.32, 0.12, 14.0])
        ball_uv, _ = rk.project_px(self.cam, [0.64, 0.95, 14.0])
        for fn in frame_win:
            cv2.circle(frame_win[fn], tuple(np.round(shoe_uv).astype(int)), 8, (245, 245, 245), -1)
            cv2.circle(frame_win[fn], tuple(np.round(ball_uv).astype(int)), 4, (230, 245, 180), -1)
            frame_win[fn][rk.SCOREBOARD_Y0 + 5 : rk.SCOREBOARD_Y0 + 40, 20 : rk.SCOREBOARD_X1 - 10] = (240, 240, 240)

        res = rk.detect_racket(
            frame_win, corner_pts, bg, ref_c, f, "near", self.cam,
            [f / rk.FPS, 0.0, 14.0, 0.0], [f / rk.FPS, 0.0, 0.0, 0.0], arm,
        )
        self.assertIsNone(res, f"False cue leaked instead of None: {res}")

    def test_rejects_shifted_static_white_court_line(self):
        arm = {
            "rw": [0.35, 0.95, 0.90],
            "lw": [-0.20, 0.95, 0.90],
            "re": [0.22, 1.12, 0.90],
            "le": [-0.20, 1.12, 0.90],
            "rs": [0.18, 1.38, 0.95],
            "ls": [-0.18, 1.38, 0.95],
        }
        frame_win, corner_pts, bg, ref_c, f = _make_synthetic_court_scene(
            self.cam, self.corners, 0.0, 14.0, arm, np.array([1.0, 0.0, 0.0]), "near", add_racket=False
        )
        # Put a static white painted court stripe in bg near wrist and shift camera 1.5px in frame_win
        p0, _ = rk.project_px(self.cam, [0.45, 0.0, 11.5])
        p1, _ = rk.project_px(self.cam, [0.95, 0.0, 14.5])
        cv2.line(bg, tuple(np.round(p0).astype(int)), tuple(np.round(p1).astype(int)), (240, 240, 240), 3)
        for fn in frame_win:
            cv2.line(frame_win[fn], tuple(np.round(p0 + [1.5, 1.0]).astype(int)), tuple(np.round(p1 + [1.5, 1.0]).astype(int)), (240, 240, 240), 3)

        res = rk.detect_racket(
            frame_win, corner_pts, bg, ref_c, f, "near", self.cam,
            [f / rk.FPS, 0.0, 14.0, 0.0], [f / rk.FPS, 0.0, 0.0, 0.0], arm,
        )
        self.assertIsNone(res, f"Shifted static white line leaked: {res}")

    def test_temporal_filter_and_schema_validation(self):
        seq = [
            {"t": 5.00, "right": 0.60, "up": 0.80, "confidence": 0.85},
            {"t": 5.04, "right": 0.58, "up": 0.81, "confidence": 0.86},
            {"t": 5.08, "right": -0.58, "up": -0.81, "confidence": 0.82},  # 1-frame 180-deg flip spike
            {"t": 5.12, "right": 0.55, "up": 0.83, "confidence": 0.87},
            {"t": 6.40, "right": 0.10, "up": -0.95, "confidence": 0.60},  # isolated low-conf glitch
        ]
        kept = rk.filter_temporal_outliers(seq)
        self.assertEqual([r["t"] for r in kept], [5.00, 5.04, 5.12])
        rk.validate_output({"near": kept, "far": []})

        with self.assertRaises(AssertionError):
            rk.validate_output({"near": [{"t": 1.0, "right": 0.9, "up": 0.9, "confidence": 0.8}], "far": []})


if __name__ == "__main__":
    unittest.main()
