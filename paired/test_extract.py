"""Tests for synchronized paired tennis video feature extraction.

Run from the repository root with:
  uv run --with opencv-python --with numpy python paired/test_extract.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from paired.extract import broadcast_features, extract  # noqa: E402


def _rot_yaw(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_pitch(pitch: float) -> np.ndarray:
    c, s = math.cos(pitch), math.sin(pitch)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _make_textured_panorama(width: int = 1600, height: int = 1000) -> np.ndarray:
    rng = np.random.default_rng(12345)
    pano = np.full((height, width, 3), (85, 115, 70), dtype=np.uint8)

    # Multi-scale textured shapes so corners are well-distributed at any FOV.
    for _ in range(450):
        cx = int(rng.integers(20, width - 20))
        cy = int(rng.integers(20, height - 20))
        rx = int(rng.integers(6, 28))
        ry = int(rng.integers(6, 28))
        color = tuple(int(v) for v in rng.integers(30, 235, size=3))
        if int(rng.integers(0, 2)) == 0:
            cv2.rectangle(pano, (cx - rx, cy - ry), (cx + rx, cy + ry), color, -1)
        else:
            cv2.circle(pano, (cx, cy), max(4, rx // 2), color, -1)

    for x in range(80, width, 120):
        cv2.line(pano, (x, 0), (x, height - 1), (220, 220, 220), 2)
    for y in range(80, height, 120):
        cv2.line(pano, (0, y), (width - 1, y), (200, 210, 230), 2)
    return pano


def _render_pov_frame(
    pano: np.ndarray,
    yaw: float,
    pitch: float,
    hfov_deg: float,
    width: int = 320,
    height: int = 180,
    distractor_center: tuple[int, int] | None = None,
) -> np.ndarray:
    fx = (0.5 * width) / math.tan(0.5 * math.radians(hfov_deg))
    k_cam = np.array(
        [[fx, 0.0, 0.5 * width], [0.0, fx, 0.5 * height], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    ph, pw = pano.shape[:2]
    k_pano = np.array(
        [[fx, 0.0, 0.5 * pw], [0.0, fx, 0.5 * ph], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    r_cam = _rot_yaw(yaw) @ _rot_pitch(pitch)
    homography = k_cam @ r_cam.T @ np.linalg.inv(k_pano)
    frame = cv2.warpPerspective(
        pano,
        homography,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    if distractor_center is not None:
        dx, dy = distractor_center
        cv2.rectangle(frame, (dx - 28, dy - 38), (dx + 28, dy + 38), (20, 30, 235), -1)
        cv2.circle(frame, (dx, dy - 20), 10, (240, 240, 240), -1)
    return frame


def _render_broadcast_frame(
    width: int = 320,
    height: int = 180,
    near_px: tuple[float, float] = (0.5, 0.78),
    far_px: tuple[float, float] = (0.5, 0.25),
) -> np.ndarray:
    frame = np.full((height, width, 3), (45, 45, 50), dtype=np.uint8)
    cx0, cy0 = int(0.15 * width), int(0.14 * height)
    cx1, cy1 = int(0.85 * width), int(0.88 * height)
    cv2.rectangle(frame, (cx0, cy0), (cx1, cy1), (165, 105, 45), -1)

    # White court lines and net.
    cv2.rectangle(frame, (cx0 + 16, cy0 + 12), (cx1 - 16, cy1 - 12), (235, 235, 235), 2)
    mid_y = (cy0 + cy1) // 2
    mid_x = (cx0 + cx1) // 2
    cv2.line(frame, (cx0 + 10, mid_y), (cx1 - 10, mid_y), (220, 220, 220), 2)
    cv2.line(frame, (mid_x, cy0 + 36), (mid_x, cy1 - 36), (235, 235, 235), 1)

    # Near and far player silhouettes.
    nx, ny = int(near_px[0] * width), int(near_px[1] * height)
    fx, fy = int(far_px[0] * width), int(far_px[1] * height)
    cv2.rectangle(frame, (nx - 8, ny - 14), (nx + 8, ny + 8), (30, 220, 240), -1)
    cv2.rectangle(frame, (fx - 6, fy - 11), (fx + 6, fy + 6), (40, 80, 245), -1)
    return frame


def _write_mp4(path: Path, frames: list[np.ndarray], fps: float) -> None:
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter for {path}")
    try:
        for fr in frames:
            writer.write(fr)
    finally:
        writer.release()


class PairedExtractTests(unittest.TestCase):
    def test_synthetic_yaw_pitch_signs_and_distractor_robustness(self) -> None:
        pano = _make_textured_panorama()
        hfov = 90.0
        fps = 25.0
        n_frames = 36

        # Smooth positive yaw (turns right) + positive pitch (looks up), then negative return.
        yaws = [0.0]
        pitches = [0.0]
        for i in range(1, n_frames):
            t = i / fps
            yaws.append(0.22 * math.sin(2.0 * math.pi * 0.6 * t))
            pitches.append(0.14 * math.sin(2.0 * math.pi * 0.4 * t))

        pov_frames = []
        bcast_frames = []
        for i in range(n_frames):
            # Moving foreground distractor moves in opposite direction to camera rotation.
            dx = int(160 + 60 * math.sin(2.0 * math.pi * i / n_frames))
            pov_frames.append(
                _render_pov_frame(pano, yaws[i], pitches[i], hfov, distractor_center=(dx, 95))
            )
            bcast_frames.append(
                _render_broadcast_frame(
                    near_px=(0.35 + 0.3 * (i / n_frames), 0.78),
                    far_px=(0.65 - 0.3 * (i / n_frames), 0.26),
                )
            )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            _write_mp4(tmp_dir / "broadcast.mp4", bcast_frames, fps)
            _write_mp4(tmp_dir / "pov.mp4", pov_frames, fps)

            manifest = {
                "session": "synth-01",
                "side": "near",
                "source": "synthetic",
                "broadcast": "broadcast.mp4",
                "pov": "pov.mp4",
                "hfov": hfov,
                "anchors": [[0.0, 0.0], [(n_frames - 1) / fps, (n_frames - 1) / fps]],
            }
            manifest_path = tmp_dir / "manifest.json"
            out_path = tmp_dir / "out.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

            result = extract(manifest_path, out_path)
            loaded = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(result, loaded)
            self.assertEqual(loaded["session"], "synth-01")
            self.assertEqual(loaded["side"], "near")
            self.assertEqual(loaded["source"], "synthetic")

            rows = loaded["rows"]
            self.assertEqual(len(rows), n_frames)
            self.assertEqual(rows[0]["y"], [0.0, 0.0])

            yaw_errs = [abs(rows[i]["y"][0] - yaws[i]) for i in range(n_frames)]
            pitch_errs = [abs(rows[i]["y"][1] - pitches[i]) for i in range(n_frames)]
            self.assertLess(max(yaw_errs), 0.025, f"max yaw err {max(yaw_errs):.4f}")
            self.assertLess(max(pitch_errs), 0.025, f"max pitch err {max(pitch_errs):.4f}")

            # Verify signs explicitly at peak right turn, peak left turn, and peak look up.
            idx_right = int(np.argmax(yaws))
            idx_left = int(np.argmin(yaws))
            idx_up = int(np.argmax(pitches))
            self.assertGreater(rows[idx_right]["y"][0], 0.15)
            self.assertLess(rows[idx_left]["y"][0], -0.15)
            self.assertGreater(rows[idx_up]["y"][1], 0.10)

    def test_pure_pitch_negative_and_hfov_scaling(self) -> None:
        pano = _make_textured_panorama()
        fps = 20.0
        n_frames = 12
        true_pitches = [-0.015 * i for i in range(n_frames)]

        def run_for_hfov(hfov: float) -> list[dict]:
            pov_frames = [
                _render_pov_frame(pano, 0.0, p, hfov) for p in true_pitches
            ]
            bcast_frames = [_render_broadcast_frame() for _ in range(n_frames)]
            with tempfile.TemporaryDirectory() as tmp:
                tmp_dir = Path(tmp)
                _write_mp4(tmp_dir / "b.mp4", bcast_frames, fps)
                _write_mp4(tmp_dir / "p.mp4", pov_frames, fps)
                manifest = {
                    "session": f"fov-{hfov}",
                    "side": "far",
                    "source": "synthetic",
                    "broadcast": "b.mp4",
                    "pov": "p.mp4",
                    "hfov": hfov,
                    "anchors": [[0.0, 0.0], [(n_frames - 1) / fps, (n_frames - 1) / fps]],
                }
                mpath = tmp_dir / "manifest.json"
                opath = tmp_dir / "out.json"
                mpath.write_text(json.dumps(manifest), encoding="utf-8")
                return extract(mpath, opath)["rows"]

        rows_60 = run_for_hfov(60.0)
        rows_110 = run_for_hfov(110.0)

        self.assertLess(rows_60[-1]["y"][1], -0.12)
        self.assertLess(rows_110[-1]["y"][1], -0.12)
        self.assertAlmostEqual(rows_60[-1]["y"][1], true_pitches[-1], delta=0.02)
        self.assertAlmostEqual(rows_110[-1]["y"][1], true_pitches[-1], delta=0.02)
        self.assertLess(abs(rows_60[-1]["y"][0]), 0.015)

    def test_piecewise_linear_sync_multiple_anchors_and_mixed_fps(self) -> None:
        pano = _make_textured_panorama()
        b_fps = 20.0
        p_fps = 25.0
        n_b = 45
        n_p = 70
        hfov = 85.0

        # Non-linear piecewise-linear mapping between broadcast and POV seconds:
        # [0.4, 0.2] -> [1.2, 1.4] (rate 1.5x) -> [2.0, 2.0] (rate 0.75x)
        anchors = [[0.4, 0.2], [1.2, 1.4], [2.0, 2.0]]

        def pov_yaw_at(t_p: float) -> float:
            # 0.14 rad/s relative to t_p=0.2 so yaw(0.2) == 0.
            return 0.14 * (t_p - 0.2)

        pov_frames = [
            _render_pov_frame(pano, pov_yaw_at(i / p_fps), 0.0, hfov)
            for i in range(n_p)
        ]
        bcast_frames = [_render_broadcast_frame() for _ in range(n_b)]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            _write_mp4(tmp_dir / "b.mp4", bcast_frames, b_fps)
            _write_mp4(tmp_dir / "p.mp4", pov_frames, p_fps)
            manifest = {
                "session": "sync-pwl",
                "side": "near",
                "source": "real",
                "broadcast": "b.mp4",
                "pov": "p.mp4",
                "hfov": hfov,
                "anchors": anchors,
            }
            mpath = tmp_dir / "manifest.json"
            opath = tmp_dir / "out.json"
            mpath.write_text(json.dumps(manifest), encoding="utf-8")

            out = extract(mpath, opath)
            rows = out["rows"]
            self.assertGreater(len(rows), 25)
            # Only frames inside [0.4, 2.0] are emitted.
            self.assertGreaterEqual(rows[0]["t"], 0.4 - 1e-6)
            self.assertLessEqual(rows[-1]["t"], 2.0 + 1e-6)

            b_anc = [a[0] for a in anchors]
            p_anc = [a[1] for a in anchors]
            for row in rows:
                t_b = row["t"]
                t_p = float(np.interp(t_b, b_anc, p_anc))
                expected_yaw = pov_yaw_at(t_p)
                self.assertAlmostEqual(row["y"][0], expected_yaw, delta=0.025)

    def test_quality_checks_omit_invalid_frames_and_determinism(self) -> None:
        pano = _make_textured_panorama()
        fps = 25.0
        n_frames = 14
        hfov = 90.0
        yaws = [0.025 * i for i in range(n_frames)]

        pov_frames = [_render_pov_frame(pano, y, 0.0, hfov) for y in yaws]
        bcast_frames = [_render_broadcast_frame() for _ in range(n_frames)]

        # Inject a black broadcast frame at index 4 and a solid white POV frame at index 8.
        bcast_frames[4] = np.zeros_like(bcast_frames[4])
        pov_frames[8] = np.full_like(pov_frames[8], 255)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            _write_mp4(tmp_dir / "b.mp4", bcast_frames, fps)
            _write_mp4(tmp_dir / "p.mp4", pov_frames, fps)
            manifest = {
                "session": "quality-test",
                "side": "near",
                "source": "synthetic",
                "broadcast": "b.mp4",
                "pov": "p.mp4",
                "hfov": hfov,
                "anchors": [[0.0, 0.0], [(n_frames - 1) / fps, (n_frames - 1) / fps]],
            }
            mpath = tmp_dir / "manifest.json"
            out1 = tmp_dir / "out1.json"
            out2 = tmp_dir / "out2.json"
            mpath.write_text(json.dumps(manifest), encoding="utf-8")

            res1 = extract(mpath, out1)
            res2 = extract(mpath, out2)
            self.assertEqual(res1, res2)
            self.assertEqual(out1.read_text(encoding="utf-8"), out2.read_text(encoding="utf-8"))

            emitted_ts = [round(r["t"] * fps) for r in res1["rows"]]
            self.assertNotIn(4, emitted_ts)
            self.assertNotIn(8, emitted_ts)
            self.assertEqual(len(emitted_ts), n_frames - 2)
            self.assertAlmostEqual(res1["rows"][-1]["y"][0], yaws[-1], delta=0.025)

    def test_first_frame_omitted_rezeros_and_scene_cut_rejected(self) -> None:
        pano = _make_textured_panorama()
        rng_cut = np.random.default_rng(999)
        cut_pano = rng_cut.integers(0, 255, size=pano.shape, dtype=np.uint8)
        fps = 25.0
        n_frames = 14
        hfov = 90.0
        yaws = [0.03 * i for i in range(n_frames)]

        pov_frames = [
            _render_pov_frame(pano if i < 9 else cut_pano, yaws[i], 0.0, hfov)
            for i in range(n_frames)
        ]
        bcast_frames = [_render_broadcast_frame() for _ in range(n_frames)]
        # Make the very first synced broadcast frame invalid so row 1 becomes the origin.
        bcast_frames[0] = np.zeros_like(bcast_frames[0])

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            _write_mp4(tmp_dir / "b.mp4", bcast_frames, fps)
            _write_mp4(tmp_dir / "p.mp4", pov_frames, fps)
            manifest = {
                "session": "rezero-cut",
                "side": "near",
                "source": "synthetic",
                "broadcast": "b.mp4",
                "pov": "p.mp4",
                "hfov": hfov,
                "anchors": [[0.0, 0.0], [(n_frames - 1) / fps, (n_frames - 1) / fps]],
            }
            mpath = tmp_dir / "manifest.json"
            opath = tmp_dir / "out.json"
            mpath.write_text(json.dumps(manifest), encoding="utf-8")

            rows = extract(mpath, opath)["rows"]
            emitted_idxs = [round(r["t"] * fps) for r in rows]
            # Frame 0 omitted (blank broadcast); frames 9..13 omitted (hard scene cut).
            self.assertEqual(emitted_idxs, list(range(1, 9)))
            self.assertEqual(rows[0]["y"], [0.0, 0.0])
            self.assertAlmostEqual(rows[-1]["y"][0], yaws[8] - yaws[1], delta=0.025)

    def test_broadcast_features_inference_spatial_and_side_semantics(self) -> None:
        left_near = _render_broadcast_frame(near_px=(0.25, 0.78), far_px=(0.75, 0.24))
        right_near = _render_broadcast_frame(near_px=(0.75, 0.78), far_px=(0.25, 0.24))

        f_left_near = broadcast_features(left_near, "near")
        f_right_near = broadcast_features(right_near, "near")
        f_left_far = broadcast_features(left_near, "far")

        self.assertIsNotNone(f_left_near)
        self.assertIsNotNone(f_right_near)
        self.assertIsNotNone(f_left_far)
        assert f_left_near is not None and f_right_near is not None and f_left_far is not None

        self.assertEqual(len(f_left_near), 32)
        self.assertEqual(len(f_left_far), 32)
        self.assertTrue(all(math.isfinite(v) for v in f_left_near))

        # Index 6 = self_x (ego-right), index 10 = opp_x (ego-right), index 14 = rel_opp_x.
        # Near player on image-left and far on image-right => self_x < 0, opp_x > 0, rel_opp_x > 0.
        self.assertLess(f_left_near[6], -0.2)
        self.assertGreater(f_left_near[10], 0.2)
        self.assertGreater(f_left_near[14], 0.4)

        # Swapping players reverses signs for near perspective.
        self.assertGreater(f_right_near[6], 0.2)
        self.assertLess(f_right_near[10], -0.2)
        self.assertLess(f_right_near[14], -0.4)

        # Viewing same frame from 'far' perspective swaps self/opp and flips ego-right sign:
        # Far player is on image-right (which is far player's ego-left => self_x < 0),
        # Near player is on image-left (which is far player's ego-right => opp_x > 0).
        self.assertLess(f_left_far[6], -0.2)
        self.assertGreater(f_left_far[10], 0.2)
        self.assertEqual(f_left_far[5], -1.0)
        self.assertEqual(f_left_near[5], 1.0)

        # Resolution invariance: 640x360 vs 320x180 of the same scene.
        hi_res = cv2.resize(left_near, (640, 360), interpolation=cv2.INTER_LINEAR)
        f_hi = broadcast_features(hi_res, "near")
        self.assertIsNotNone(f_hi)
        assert f_hi is not None
        max_diff = max(abs(a - b) for a, b in zip(f_left_near, f_hi))
        self.assertLess(max_diff, 0.08)

        # Blank or uniform frame fails quality check and returns None.
        self.assertIsNone(broadcast_features(np.zeros((180, 320, 3), dtype=np.uint8), "near"))
        self.assertIsNone(broadcast_features(np.full((180, 320, 3), 120, dtype=np.uint8), "far"))

        with self.assertRaises(ValueError):
            broadcast_features(left_near, "invalid")

    def test_manifest_validation_rejects_bad_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            frame = _render_broadcast_frame()
            _write_mp4(tmp_dir / "b.mp4", [frame, frame], 25.0)
            _write_mp4(tmp_dir / "p.mp4", [frame, frame], 25.0)

            base = {
                "session": "bad",
                "side": "near",
                "source": "synthetic",
                "broadcast": "b.mp4",
                "pov": "p.mp4",
                "hfov": 90,
                "anchors": [[0.0, 0.0], [0.04, 0.04]],
            }
            bad_cases = [
                {**base, "side": "left"},
                {**base, "source": "other"},
                {**base, "hfov": 180},
                {**base, "hfov": 0},
                {**base, "anchors": [[0.0, 0.0]]},
                {**base, "anchors": [[0.0, 0.5], [0.5, 0.2]]},
            ]
            for idx, cfg in enumerate(bad_cases):
                mpath = tmp_dir / f"m_{idx}.json"
                mpath.write_text(json.dumps(cfg), encoding="utf-8")
                with self.assertRaises(ValueError):
                    extract(mpath, tmp_dir / f"o_{idx}.json")


if __name__ == "__main__":
    unittest.main()
