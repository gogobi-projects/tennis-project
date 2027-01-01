"""Tests for EOAD tennis subset indexing, terms gating, and motion statistics.

Run from the repository root with:
  uv run --with opencv-python --with numpy python paired/test_eoad.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from paired.eoad import (  # noqa: E402
    SourceProbe,
    build_tennis_index,
    classify_permission,
    compare_zenodo_and_repo_csv,
    compute_clip_motion_stats,
    extract_youtube_id,
    infer_mount_hint,
    is_permitted_license,
    parse_eoad_csv,
)
from paired.test_extract import _make_textured_panorama, _render_pov_frame  # noqa: E402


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


def _seed_offline_metadata(out_dir: Path, csv_rows: list[str]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_bytes = ("\n".join(csv_rows) + "\n").encode("utf-8")
    import hashlib

    md5 = hashlib.md5(csv_bytes).hexdigest()
    (out_dir / "video_clips_info.csv").write_bytes(csv_bytes)
    record = {
        "doi": "10.5281/zenodo.7742660",
        "metadata": {"access_right": "open", "license": {"id": "cc-by-4.0"}},
        "files": [
            {
                "key": "video_clips_info.csv",
                "checksum": f"md5:{md5}",
                "links": {"self": "https://example.invalid/video_clips_info.csv"},
            }
        ],
    }
    (out_dir / "zenodo_record_7742660.json").write_text(json.dumps(record), encoding="utf-8")

    repo_dir = out_dir / "upstream-repo"
    repo_dir.mkdir(parents=True, exist_ok=True)
    repo_rows = ["clip_name;" + csv_rows[0].split(";", 1)[1], *csv_rows[1:]]
    (repo_dir / "video_clips_info.csv").write_bytes(("\n".join(repo_rows) + "\n").encode("utf-8"))
    subprocess.run(["git", "init", "-q"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "core.autocrlf", "false"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo_dir, check=True)
    subprocess.run(["git", "add", "video_clips_info.csv"], cwd=repo_dir, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo_dir, check=True)


class EoadTests(unittest.TestCase):
    def test_csv_parsing_mount_hints_and_parity(self) -> None:
        zen_rows = [
            "segment_name;video_name;dataset;source;url;fps;activity_label;action_id;start_time;end_time;duration;start_frame;end_frame;total_frames",
            "tennis_clip_1;GoPro Tennis POV headcam Test;EOAD;YouTube;https://www.youtube.com/watch?v=AG3ySNXEOQg;24;tennis;28;1000;3000;2;24;72;49",
            "tennis_clip_2;Tennis with a GoPro Chest Mount;EOAD;YouTube;https://www.youtube.com/watch?v=7VdQxsbjcIU;30;tennis;28;0;2000;2;0;60;61",
            "tennis_clip_3;GoPro Tennis Using Hero 6 on the Head and Chest.;EOAD;YouTube;https://www.youtube.com/watch?v=mpSCjaLVwoc;30;tennis;28;0;1500;1.5;0;45;46",
            "soccer_clip_1;Soccer POV;EOAD;YouTube;https://www.youtube.com/watch?v=XXXXXXXXXXX;30;soccer;25;0;1000;1;0;30;31",
        ]
        repo_rows = ["clip_name;" + zen_rows[0].split(";", 1)[1], *zen_rows[1:]]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            zen_p = tmp_dir / "zen.csv"
            repo_p = tmp_dir / "repo.csv"
            zen_p.write_text("\n".join(zen_rows) + "\n", encoding="utf-8")
            repo_p.write_text("\n".join(repo_rows) + "\n", encoding="utf-8")

            clips = parse_eoad_csv(zen_p, activity="tennis")
            self.assertEqual(len(clips), 3)
            self.assertEqual([c.mount_hint for c in clips], ["head", "chest", "head_and_chest"])
            self.assertEqual(extract_youtube_id(clips[0].url), "AG3ySNXEOQg")

            parity = compare_zenodo_and_repo_csv(zen_p, repo_p, activity="tennis")
            self.assertTrue(parity["exact_subset_match"])
            self.assertEqual(parity["zenodo_count"], 3)

    def test_license_and_permission_gating(self) -> None:
        self.assertFalse(is_permitted_license(None))
        self.assertFalse(is_permitted_license("Standard YouTube License"))
        self.assertTrue(is_permitted_license("Creative Commons Attribution license (reuse allowed)"))
        self.assertTrue(is_permitted_license("cc-by-4.0"))

        perm_yt, reason_yt = classify_permission("YouTube", None)
        self.assertFalse(perm_yt)
        self.assertIn("Standard YouTube License", reason_yt)

        perm_cc, _ = classify_permission("YouTube", "Creative Commons Attribution license")
        self.assertTrue(perm_cc)
        self.assertEqual(infer_mount_hint("Tennis POV"), "unspecified_pov")

    def test_index_blocks_unpermitted_youtube_and_analyzes_permitted_footage(self) -> None:
        csv_rows = [
            "segment_name;video_name;dataset;source;url;fps;activity_label;action_id;start_time;end_time;duration;start_frame;end_frame;total_frames",
            "tennis_clip_1;GoPro Tennis POV headcam Test;EOAD;YouTube;https://www.youtube.com/watch?v=SYNTHVID001;25;tennis;28;0;1200;1.2;0;30;31",
        ]
        pano = _make_textured_panorama()
        fps = 25.0
        n_frames = 31
        hfov = 90.0
        yaws = [0.20 * math.sin(2.0 * math.pi * (i / (n_frames - 1))) for i in range(n_frames)]
        pitches = [0.10 * math.cos(2.0 * math.pi * (i / (n_frames - 1))) - 0.10 for i in range(n_frames)]
        frames = [_render_pov_frame(pano, yaws[i], pitches[i], hfov) for i in range(n_frames)]

        def fake_probe(url: str) -> SourceProbe:
            return SourceProbe(
                video_id="SYNTHVID001",
                url=url,
                available=True,
                availability="public",
                license=None,
                permitted=False,
                permission_reason="Standard YouTube License (license=None)",
                title="GoPro Tennis POV headcam Test",
                uploader="Test",
                channel_id="UC_TEST",
                upload_date="20230308",
                duration_s=10.0,
                fps=fps,
                width=320,
                height=180,
                playable_in_embed=True,
                age_limit=0,
            )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            out_dir = tmp_dir / "eoad"
            _seed_offline_metadata(out_dir, csv_rows)

            # 1. Without permitted local footage, Standard YouTube License stays gated.
            idx_unpermitted = build_tennis_index(out_dir=out_dir, probe_fn=fake_probe)
            self.assertEqual(idx_unpermitted["summary"]["available_sources"], 1)
            self.assertEqual(idx_unpermitted["summary"]["permitted_sources"], 0)
            self.assertEqual(idx_unpermitted["summary"]["permitted_clips_analyzed"], 0)
            motion_empty = json.loads((out_dir / "motion_stats.json").read_text(encoding="utf-8"))
            self.assertEqual(motion_empty["permitted_clips_analyzed"], 0)

            # 2. With explicitly supplied permitted local footage, motion stats are recovered accurately.
            perm_dir = tmp_dir / "permitted"
            perm_dir.mkdir()
            _write_mp4(perm_dir / "tennis_clip_1.mp4", frames, fps)

            idx_permitted = build_tennis_index(
                out_dir=out_dir,
                skip_probe=True,
                permitted_dir=perm_dir,
                assumed_hfov_deg=hfov,
            )
            self.assertEqual(idx_permitted["summary"]["permitted_clips_analyzed"], 1)
            motion = json.loads((out_dir / "motion_stats.json").read_text(encoding="utf-8"))
            self.assertEqual(motion["permitted_clips_analyzed"], 1)
            clip_stat = motion["clips"][0]
            expected_yaw_range = math.degrees(max(yaws) - min(yaws))
            expected_pitch_range = math.degrees(max(pitches) - min(pitches))
            self.assertGreater(clip_stat["tracking_rate"], 0.9)
            self.assertAlmostEqual(clip_stat["yaw_range_deg"], expected_yaw_range, delta=3.0)
            self.assertAlmostEqual(clip_stat["pitch_range_deg"], expected_pitch_range, delta=3.0)
            self.assertGreater(clip_stat["mean_angular_speed_deg_s"], 10.0)

            with self.assertRaises(ValueError):
                compute_clip_motion_stats(
                    perm_dir / "tennis_clip_1.mp4",
                    segment_name="bad",
                    video_id="SYNTHVID001",
                    assumed_hfov_deg=180.0,
                )


if __name__ == "__main__":
    unittest.main()
