"""Behavioral tests for paired/thetis.py using synthetic Skelet3D AVI fixtures."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from paired.thetis import (  # noqa: E402
    MAX_RAW_DOWNLOAD_BYTES,
    acquire,
    build_index,
    evaluate_and_train,
    extract_clip_analysis,
    git_blob_sha1,
    predict_clip,
)


def _write_synthetic_skelet3d_avi(
    path: Path,
    *,
    trajectory: str,
    n_frames: int = 24,
    leading_blank: int = 0,
    fps: float = 17.0,
    rng_seed: int = 0,
) -> None:
    """Render a 640x480 synthetic Skelet3D AVI with static RGB axes and a moving stick figure."""
    rng = np.random.default_rng(rng_seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"XVID"),
        fps,
        (640, 480),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter for {path}")

    jitter_x = int(rng.integers(-6, 7))
    jitter_y = int(rng.integers(-6, 7))

    try:
        for idx in range(n_frames):
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            # Static 3D coordinate axes spanning >150px across the full frame (BGR).
            cv2.line(frame, (0, 60), (639, 340), (0, 0, 220), 2)
            cv2.line(frame, (440, 0), (410, 479), (0, 220, 0), 2)
            cv2.line(frame, (0, 430), (639, 60), (220, 0, 0), 2)

            if idx >= leading_blank and trajectory != "blank":
                u = (idx - leading_blank) / max(1, n_frames - leading_blank - 1)
                cx = 260 + jitter_x
                cy = 270 + jitter_y
                head = (cx, cy - 65)
                torso = (cx, cy)
                hip = (cx, cy + 40)
                l_foot = (cx - 18, cy + 95)
                r_foot = (cx + 18, cy + 95)

                if trajectory == "forehand_flat":
                    # Hand sweeps from right-back across to upper-left.
                    hand = (int(cx + 55 - 105 * u), int(cy + 5 - 35 * u))
                    off_hand = (cx - 25, cy + 5)
                elif trajectory == "backhand":
                    # Hand sweeps from left-back across to upper-right.
                    hand = (int(cx - 55 + 105 * u), int(cy + 5 - 35 * u))
                    off_hand = (cx + 20, cy + 10)
                elif trajectory == "smash":
                    # Hand reaches high overhead then snaps downward.
                    hand = (int(cx + 12 - 20 * u), int(cy - 105 + 85 * u))
                    off_hand = (cx - 22, cy - 30)
                elif trajectory == "flat_service":
                    # Trophy pose low-to-high overhead reach.
                    hand = (int(cx + 25 - 18 * u), int(cy - 20 - 90 * u))
                    off_hand = (int(cx - 18), int(cy - 65 + 45 * u))
                else:
                    raise ValueError(f"Unknown trajectory {trajectory}")

                bones = (
                    (head, torso),
                    (torso, hip),
                    (hip, l_foot),
                    (hip, r_foot),
                    (torso, hand),
                    (torso, off_hand),
                )
                for p0, p1 in bones:
                    cv2.line(frame, p0, p1, (0, 235, 235), 2)
                for pt in (head, torso, hip, l_foot, r_foot, hand, off_hand):
                    cv2.circle(frame, pt, 4, (0, 0, 240), -1)

            writer.write(frame)
    finally:
        writer.release()


class ThetisPipelineTests(unittest.TestCase):
    def test_rejects_excessive_download_cap(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                acquire(Path(tmp) / "dataset", max_bytes=MAX_RAW_DOWNLOAD_BYTES + 1)

    def test_extract_trims_leading_dropouts_and_rejects_blank_axes_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            valid_avi = tmp_dir / "p1_foreflat_skelet3D_s1.avi"
            _write_synthetic_skelet3d_avi(
                valid_avi, trajectory="forehand_flat", n_frames=24, leading_blank=5
            )
            stats, vec = extract_clip_analysis(valid_avi)
            self.assertTrue(stats["verified"])
            self.assertEqual(stats["validStartFrame"], 5)
            self.assertEqual(stats["fgFrames"], 19)
            self.assertIsNotNone(vec)
            self.assertTrue(np.all(np.isfinite(vec)))

            blank_avi = tmp_dir / "p1_foreflat_skelet3D_s2.avi"
            _write_synthetic_skelet3d_avi(blank_avi, trajectory="blank", n_frames=20)
            blank_stats, blank_vec = extract_clip_analysis(blank_avi)
            self.assertFalse(blank_stats["verified"])
            self.assertEqual(blank_stats["error"], "insufficient_skeleton_foreground")
            self.assertIsNone(blank_vec)

            missing_stats, missing_vec = extract_clip_analysis(tmp_dir / "missing.avi")
            self.assertFalse(missing_stats["verified"])
            self.assertEqual(missing_stats["error"], "unreadable_video")
            self.assertIsNone(missing_vec)

    def test_build_index_verifies_labels_rejects_bad_names_and_trains_loso_classifier(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            dataset_dir = tmp_dir / "dataset"
            skelet_dir = dataset_dir / "VIDEO_Skelet3D"
            out_dir = tmp_dir / "out"

            specs = [
                ("forehand_flat", "foreflat"),
                ("backhand", "backhand"),
                ("smash", "smash"),
                ("flat_service", "serflat"),
            ]

            # 4 subjects (2 beginners, 2 experts) x 4 classes x 2 sequences = 32 valid clips.
            seed = 1
            for actor_num in (1, 2, 32, 33):
                for folder, slug in specs:
                    for seq in (1, 2):
                        p = skelet_dir / folder / f"p{actor_num}_{slug}_skelet3D_s{seq}.avi"
                        _write_synthetic_skelet3d_avi(p, trajectory=folder, rng_seed=seed)
                        seed += 1

            # Also plant a mismatched folder/slug filename to verify rejection.
            bad_path = skelet_dir / "forehand_flat" / "p1_backhand_skelet3D_s9.avi"
            _write_synthetic_skelet3d_avi(bad_path, trajectory="forehand_flat", rng_seed=99)

            idx = build_index(dataset_dir, out_dir, verify_blob_sha=True)
            self.assertEqual(idx["summary"]["total_avi_files"], 33)
            self.assertEqual(idx["summary"]["verified_clips"], 32)
            self.assertEqual(idx["summary"]["rejected_clips"], 1)
            self.assertEqual(idx["summary"]["unique_actors"], 4)
            self.assertEqual(idx["summary"]["skill_counts"], {"beginner": 16, "expert": 16})
            self.assertTrue(idx["terms"]["research_only"])
            self.assertFalse(idx["terms"]["commercial_use_allowed"])
            self.assertEqual(len(git_blob_sha1(bad_path)), 40)

            report = evaluate_and_train(
                out_dir / "index.json",
                out_dir / "features.npz",
                model_out=out_dir / "baseline_model.joblib",
                report_out=out_dir / "evaluation.json",
            )
            self.assertEqual(report["n_clips"], 32)
            self.assertEqual(report["n_subjects"], 4)
            selected = report["selected_model"]
            self.assertGreater(
                report["models"][selected]["accuracy"],
                report["majority_baseline"]["accuracy"] + 0.5,
            )
            self.assertGreaterEqual(report["models"][selected]["accuracy"], 0.85)

            sample_clip = skelet_dir / "smash" / "p32_smash_skelet3D_s1.avi"
            pred = predict_clip(out_dir / "baseline_model.joblib", sample_clip)
            self.assertEqual(pred["label"], "smash")
            self.assertEqual(pred["kind"], "overhead")
            self.assertEqual(pred["hand"], "forehand")
            self.assertFalse(pred["twoHanded"])


if __name__ == "__main__":
    unittest.main()
