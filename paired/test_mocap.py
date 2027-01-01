"""Behavioral tests for paired/mocap.py.

Run from the repository root with:
  uv run --with numpy python paired/test_mocap.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from paired.mocap import (  # noqa: E402
    extract_dataset,
    extract_recording_trajectories,
    forward_kinematics,
    load_catalog,
    main,
    parse_bvh,
    validate_trajectories,
    verify_license,
)

BVH_HEADER = """HIERARCHY
ROOT Hips
{
    OFFSET 0.000000 0.000000 0.000000
    CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
    JOINT Chest
    {
        OFFSET 0.000000 30.000000 0.000000
        CHANNELS 3 Zrotation Xrotation Yrotation
        JOINT LeftCollar
        {
            OFFSET 0.000000 20.000000 0.000000
            CHANNELS 3 Zrotation Xrotation Yrotation
            JOINT LeftShoulder
            {
                OFFSET 18.000000 0.000000 0.000000
                CHANNELS 3 Zrotation Xrotation Yrotation
                JOINT LeftElbow
                {
                    OFFSET 25.000000 0.000000 0.000000
                    CHANNELS 3 Zrotation Xrotation Yrotation
                    JOINT LeftWrist
                    {
                        OFFSET 25.000000 0.000000 0.000000
                        CHANNELS 3 Zrotation Xrotation Yrotation
                        End Site
                        {
                            OFFSET 0.000000 -10.000000 0.000000
                        }
                    }
                }
            }
        }
        JOINT RightCollar
        {
            OFFSET 0.000000 20.000000 0.000000
            CHANNELS 3 Zrotation Xrotation Yrotation
            JOINT RightShoulder
            {
                OFFSET -18.000000 0.000000 0.000000
                CHANNELS 3 Zrotation Xrotation Yrotation
                JOINT RightElbow
                {
                    OFFSET -25.000000 0.000000 0.000000
                    CHANNELS 3 Zrotation Xrotation Yrotation
                    JOINT RightWrist
                    {
                        OFFSET -25.000000 0.000000 0.000000
                        CHANNELS 3 Zrotation Xrotation Yrotation
                        End Site
                        {
                            OFFSET 0.000000 -10.000000 0.000000
                        }
                    }
                }
            }
        }
    }
}
"""

# Channel offsets in BVH_HEADER (33 total):
# 0..5: Hips (X,Y,Z pos, Z,X,Y rot)
# 6..8: Chest (Z,X,Y)
# 9..11: LeftCollar, 12..14: LeftShoulder, 15..17: LeftElbow, 18..20: LeftWrist
# 21..23: RightCollar, 24..26: RightShoulder, 27..29: RightElbow, 30..32: RightWrist
NUM_CHANNELS = 33


def _write_bvh(path: Path, frames: np.ndarray, *, frame_time: float = 0.01, extra_rows: int = 0) -> Path:
    lines = [
        BVH_HEADER.rstrip(),
        "MOTION",
        f"Frames: {frames.shape[0]}",
        f"Frame Time: {frame_time:.6f}",
    ]
    for row in frames:
        lines.append(" ".join(f"{val:.6f}" for val in row))
    for _ in range(extra_rows):
        lines.append(" ".join(f"{val:.6f}" for val in frames[-1]))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _write_license_files(root: Path, *, license_line: str = "Creative Commons Attribution-ShareAlike 3.0 Unported License.") -> None:
    doi = "https://doi.org/10.1007/978-3-319-52277-7_38"
    (root / "Copyright.md").write_text(f"Licensed under a {license_line}\n{doi}\n", encoding="utf-8")
    (root / "README.md").write_text(f"Tennis MoCap\nLicensed under a {license_line}\n{doi}\n", encoding="utf-8")


def _make_forehand_frames(n_frames: int = 240, *, spike_frame: int | None = None) -> np.ndarray:
    frames = np.zeros((n_frames, NUM_CHANNELS), dtype=np.float64)
    frames[:, 1] = 90.0  # Hips Y = 0.90 m
    # Default arms lowered slightly
    frames[:, 12] = -60.0  # LeftShoulder Zrot
    frames[:, 24] = 60.0   # RightShoulder Zrot

    # Smooth forehand swing centered at frame 115 (1.15 s):
    # RightShoulder Yrot sweeps from -50 deg (behind) to +60 deg (forward)
    t = np.arange(n_frames, dtype=np.float64)
    s = np.tanh((t - 110.0) / 8.0)  # peak velocity at t=110, max forward reach after
    # Only localize swing around [70, 160]
    env = np.exp(-0.5 * ((t - 115.0) / 18.0) ** 2)
    frames[:, 26] = -55.0 * s * env  # RightShoulder Yrot: +Yrot rotates (-X) toward (+Z) forward!
    frames[:, 24] = 55.0 - 35.0 * env  # lift arm near shoulder height during swing
    frames[:, 29] = -25.0 * env  # slight elbow bend

    if spike_frame is not None:
        # Inject a sharp 1-frame shoulder rotation spike (simulating marker pop)
        frames[spike_frame, 26] += 80.0
    return frames


def _make_serve_frames(n_frames: int = 240) -> np.ndarray:
    frames = np.zeros((n_frames, NUM_CHANNELS), dtype=np.float64)
    frames[:, 1] = 90.0
    frames[:, 12] = -65.0
    t = np.arange(n_frames, dtype=np.float64)
    # Right arm raises overhead around frame 115 (Zrot=-90 raises (-X,0,0) to (0,+X,0)!)
    # Check: Rz(-90) @ (-1, 0, 0) = (0, +1, 0) -> overhead!
    raise_env = np.exp(-0.5 * ((t - 110.0) / 12.0) ** 2)
    whip = np.tanh((t - 116.0) / 5.0) * np.exp(-0.5 * ((t - 116.0) / 14.0) ** 2)
    frames[:, 24] = 65.0 - 155.0 * raise_env  # apex at t=110 (-90 deg = straight up)
    frames[:, 26] = -40.0 * whip
    return frames


def _make_backhand_frames(n_frames: int = 240, *, two_handed: bool) -> np.ndarray:
    frames = np.zeros((n_frames, NUM_CHANNELS), dtype=np.float64)
    frames[:, 1] = 90.0
    t = np.arange(n_frames, dtype=np.float64)
    env = np.exp(-0.5 * ((t - 115.0) / 18.0) ** 2)
    s = np.tanh((t - 110.0) / 8.0)
    # Right arm (-X) swings from left-back across toward forward-right (+Z):
    frames[:, 24] = 60.0 - 40.0 * env
    frames[:, 26] = 105.0 * env - 45.0 * s * env
    frames[:, 29] = 35.0 * env
    if two_handed:
        # Left arm (+X) rotates forward via Ry(-70 deg) and bends elbow inward (-55 deg) to meet right wrist.
        frames[:, 12] = -60.0 + 40.0 * env
        frames[:, 14] = -70.0 * env - 45.0 * s * env
        frames[:, 17] = -55.0 * env
    else:
        frames[:, 12] = -70.0
    return frames


class MocapTests(unittest.TestCase):
    def test_verify_license_accepts_cc_by_sa_and_rejects_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                verify_license(root)
            _write_license_files(root)
            info = verify_license(root)
            self.assertTrue(info["verified"])
            self.assertEqual(info["spdx_id"], "CC-BY-SA-3.0")
            self.assertTrue(info["permits_extraction"])
            self.assertTrue(info["share_alike"])

            _write_license_files(root, license_line="Proprietary All Rights Reserved.")
            with self.assertRaises(ValueError):
                verify_license(root)

    def test_parse_bvh_and_forward_kinematics_exact_geometry(self):
        with tempfile.TemporaryDirectory() as tmp:
            bvh = Path(tmp) / "test.bvh"
            frames = np.zeros((4, NUM_CHANNELS), dtype=np.float64)
            frames[:, 0] = 10.0  # Hips X = 0.10 m
            frames[:, 1] = 100.0  # Hips Y = 1.00 m
            frames[:, 2] = -20.0  # Hips Z = -0.20 m
            # Frame 1: RightShoulder Zrot = -90 deg -> arm points straight UP (+Y)
            frames[1, 24] = -90.0
            _write_bvh(bvh, frames, extra_rows=2)

            nodes, ft, motion = parse_bvh(bvh)
            self.assertEqual(ft, 0.01)
            self.assertEqual(motion.shape, (4, NUM_CHANNELS))

            pos_m, idx = forward_kinematics(nodes, motion)
            # Frame 0 T-pose: RightShoulder = (0.10 - 0.18, 1.50, -0.20) = (-0.08, 1.50, -0.20)
            np.testing.assert_allclose(pos_m[0, idx["RightShoulder"]], [-0.08, 1.50, -0.20], atol=1e-6)
            np.testing.assert_allclose(pos_m[0, idx["RightWrist"]], [-0.58, 1.50, -0.20], atol=1e-6)
            # Frame 1: RightShoulder rotated -90 around Z -> (-0.50, 0, 0) becomes (0, +0.50, 0)
            np.testing.assert_allclose(pos_m[1, idx["RightWrist"]], [-0.08, 2.00, -0.20], atol=1e-6)

    def test_load_catalog_case_insensitive_and_tracks_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            data_dir.mkdir()
            _write_license_files(root)
            _write_bvh(data_dir / "playerA_VReves.bvh", _make_forehand_frames(60))
            _write_bvh(data_dir / "unlisted.bvh", _make_forehand_frames(60))
            (root / "labels.csv").write_text(
                "Filename;HP;Perf;Gender;Stroke\n"
                "playera_Vreves.bvh;1;1;1;5\n"
                "missing_file.bvh;0;0;0;2\n",
                encoding="utf-8",
            )

            recs, missing, unlabeled = load_catalog(root)
            self.assertEqual(len(recs), 1)
            self.assertEqual(recs[0].filename, "playerA_VReves.bvh")
            self.assertEqual(recs[0].kind, "volley")
            self.assertEqual(recs[0].hand, "backhand")
            self.assertEqual(missing, ["missing_file.bvh"])
            self.assertEqual(unlabeled, ["unlisted.bvh"])

    def test_extracts_clean_trajectories_and_rejects_glitches(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            data_dir.mkdir()
            _write_license_files(root)

            _write_bvh(data_dir / "p1_Derecha.bvh", _make_forehand_frames())
            _write_bvh(data_dir / "p1_Derecha_glitch.bvh", _make_forehand_frames(spike_frame=112))
            _write_bvh(data_dir / "p1_Servicio.bvh", _make_serve_frames())
            _write_bvh(data_dir / "p1_Reves_2h.bvh", _make_backhand_frames(two_handed=True))
            _write_bvh(data_dir / "p1_Reves_1h.bvh", _make_backhand_frames(two_handed=False))

            (root / "labels.csv").write_text(
                "Filename;HP;Perf;Gender;Stroke\n"
                "p1_Derecha.bvh;1;1;1;2\n"
                "p1_Derecha_glitch.bvh;1;1;1;2\n"
                "p1_Servicio.bvh;1;1;1;0\n"
                "p1_Reves_2h.bvh;1;1;1;4\n"
                "p1_Reves_1h.bvh;1;1;1;4\n",
                encoding="utf-8",
            )

            out_json = root / "out.json"
            # Build minimal stroke-model.json matching ground|forehand shape
            tg = np.round(np.linspace(-0.5, 0.5, 21), 4).tolist()
            fake_model = root / "stroke-model.json"
            fake_model.write_text(
                json.dumps(
                    {
                        "timeGrid": tg,
                        "priors": {
                            "ground|forehand": {"count": 1, "mean": [[0.0] * 12 for _ in tg]},
                        },
                    }
                ),
                encoding="utf-8",
            )

            payload = extract_dataset(root, output_path=out_json, stroke_model_path=fake_model)
            self.assertTrue(out_json.is_file())
            clips = payload["clips"]
            metrics = payload["metrics"]

            # Glitch recording must be rejected while the 4 clean swings survive.
            self.assertEqual(metrics["clips_accepted"], 4)
            self.assertGreaterEqual(metrics["clips_rejected"], 1)
            self.assertIn("p1_Derecha_glitch.bvh", metrics["files_with_zero_accepted"])

            by_label = {(c["kind"], c["hand"], c["twoHanded"]): c for c in clips}
            self.assertIn(("ground", "forehand", False), by_label)
            self.assertIn(("serve", "forehand", False), by_label)
            self.assertIn(("ground", "backhand", True), by_label)
            self.assertIn(("ground", "backhand", False), by_label)

            # Verify poses.json-compatible coordinate convention: rs_right > ls_right
            fh = by_label[("ground", "forehand", False)]
            t0_frame = min(fh["frames"], key=lambda fr: abs(fr["t"]))
            self.assertAlmostEqual(t0_frame["t"], 0.0, places=4)
            self.assertGreater(t0_frame["rs"][0], t0_frame["ls"][0])
            self.assertEqual(t0_frame["rw"][2], 1.0)
            self.assertIn("frames3d", fh)

            # Verify serve apex alignment puts rw height above shoulder at t=0
            srv = by_label[("serve", "forehand", False)]
            srv_t0 = min(srv["frames"], key=lambda fr: abs(fr["t"]))
            self.assertGreater(srv_t0["rw"][1], 0.35)

            # Verify CLI extract runs end-to-end
            cli_out = root / "cli_out.json"
            rc = main(["extract", "--mocap-dir", str(root), "--stroke-model", str(fake_model), "-o", str(cli_out)])
            self.assertEqual(rc, 0)
            self.assertTrue(cli_out.is_file())

    def test_validate_trajectories_rejects_empty_list(self):
        with self.assertRaises(ValueError):
            validate_trajectories([])


if __name__ == "__main__":
    unittest.main()
