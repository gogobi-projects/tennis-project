# EOAD tennis first-person subset

This note documents the EOAD tennis subset acquisition, terms check, source availability, and motion analysis pipeline in [eoad.py](eoad.py).

## Sources and terms

The official EOAD release consists of two upstream artifacts. Neither source hosts raw video files.

* Zenodo record `7742660` (`https://doi.org/10.5281/zenodo.7742660`) has open access under `CC-BY-4.0`. It distributes `video_clips_info.csv` (`230,902` bytes, MD5 `feedc15265dced77c27a08853b754039`) and `eoad_layout.png`.
* GitHub repository `https://github.com/maliarabaci/eoad` (commit `4513d191e45c4fb10b048f37276d5a9790fcf471`, tag `v1.0`) contains `README.md`, `download_videos.py`, `rawvideo2clips.py`, `video_clips_info.csv`, and `eoad_layout.png`. The repository has no `LICENSE` file and states that videos are not hosted due to policy constraints.
* Zenodo and GitHub `video_clips_info.csv` match on all `52` tennis clip records (`action_id=28`). Column 0 is named `segment_name` on Zenodo and `clip_name` on GitHub.

## Availability and download permission

All `52` EOAD tennis clips come from `9` public YouTube URLs totaling `2181.1` seconds of labeled clip duration. Public metadata probes ran without login, cookies, or access-control bypasses.

| Video ID | Uploader | Clips | Labeled duration (s) | CSV fps | Live stream | Availability | License field | Download permitted |
| --- | --- | ---: | ---: | ---: | --- | --- | --- | --- |
| `AG3ySNXEOQg` | Leo Blake | 1 | 14.0 | 24 | 1920x1080 @ 24 fps | public | `null` | No |
| `mpSCjaLVwoc` | Aksi Kanal | 9 | 289.0 | 30 | 1920x1080 @ 30 fps | public | `null` | No |
| `7VdQxsbjcIU` | tennisliang98 | 1 | 181.0 | 30 | 1280x720 @ 60 fps | public | `null` | No |
| `8mJuB48fPIY` | TennisFreaks | 7 | 95.7 | 29.97 | 1280x720 @ 60 fps | public | `null` | No |
| `B3fC2JkMs-8` | Mehmet Ali Arabacı | 4 | 1040.0 | 25 | 1280x720 @ 25 fps | public | `null` | No |
| `eXd2c-RtCfU` | Mehmet Ali Arabacı | 3 | 100.0 | 30 | 1280x720 @ 30 fps | public | `null` | No |
| `1hn04kQl2wI` | VasPOV | 20 | 281.0 | 29.97 | 3840x2160 @ 30 fps | public | `null` | No |
| `KV2Sk3WIMDM` | Lord Skiff | 1 | 86.0 | 30 | 1920x1080 @ 30 fps | public | `null` | No |
| `RRv_vw9u_Js` | Gumball10S | 6 | 94.4 | 29.97 | 854x480 @ 30 fps | public | `null` | No |

Although `9` of `9` source URLs are publicly reachable (`availability=public`, `age_limit=0`, `playable_in_embed=true`), none carry a Creative Commons license (`license=null` in `yt-dlp` metadata and no Creative Commons notice in YouTube watch page metadata). That includes `B3fC2JkMs-8` and `eXd2c-RtCfU` uploaded by the EOAD author. Under Standard YouTube License and YouTube Terms of Service, downloading streams without explicit authorization is not permitted, so `0` of `52` clips were downloaded or analyzed from YouTube.

## Reproduce index, checks, and tests

Run the indexer and public availability probe from the repository root.

	uv run --with opencv-python --with numpy --with yt-dlp python -m paired.eoad --out-dir paired-data/eoad

This writes `tennis_index.json`, `availability_report.json`, and `motion_stats.json` under `paired-data/eoad/`.

If you hold explicit local rights to EOAD clips or raw videos, pass `--permitted-dir` to run SO(3) optical-flow camera motion statistics from [extract.py](extract.py).

	uv run --with opencv-python --with numpy python -m paired.eoad --out-dir paired-data/eoad --skip-probe --permitted-dir path/to/permitted_videos --hfov 90

Run the test suite to verify CSV parsing, Zenodo and GitHub parity, license gating, and synthetic POV motion recovery.

	uv run --with opencv-python --with numpy python paired/test_eoad.py

## Limitations

* No real EOAD video motion metrics are reported here because `0` of `9` YouTube sources carry an open download license.
* EOAD provides no camera calibration or horizontal field of view (`hfov`), so local analysis defaults to an assumed `90` degree `hfov`, which scales estimated pitch and yaw angles.
* Mount metadata is absent from the CSV. Title inspection shows mixed mounts (`1` head-only clip, `1` chest-only clip, `9` head-and-chest clips, `41` unspecified POV clips).
* Two sources (`7VdQxsbjcIU` and `8mJuB48fPIY`) list `30` and `29.97` fps in the CSV while YouTube serves `60` fps streams.
* EOAD clips are single-view first-person recordings without synchronized broadcast views, so they cannot train the broadcast-to-POV regressor in [model.py](model.py) directly.
