<img src="assets/icon.svg" width="64" height="64" alt="">

# tennis pov

Created in [T3 Code](https://t3.codes).

## Paired camera training

Open [/paired/](paired/README.md) on the local Vite server to sync a broadcast and head camera. See the [recording and training guide](paired/README.md).

## Baseline replay prototype

Run `npm ci` and `npm run dev`. Open the local URL and select Near or Far. The sample uses synthetic data. For a fixed-camera clip, mark the far left, far right, near right and near left doubles corners. Mark feet at multiple timestamps. Click the selected player's head at eye level to start local tracking. Correct drift by clicking again. Mark ball ground projections and supply contact heights. The spin slider changes the modeled acceleration.

### Broadcast example

The supplied broadcast moves and zooms. Its offline analysis uses clip-specific court initialization and pose tracking in analysis/. The interactive editor uses a fixed calibration. Neither workflow measures gaze, ball spin or precise arm joint angles. The broadcast export blends tracked shoulders, elbows and wrists with stroke-specific animation. Joint depth and racket orientation are inferred. The interactive editor uses procedural swings when arm tracks are unavailable. Player positions and eye offsets are estimated, particularly when feet leave the frame. Contact and bounce estimates are less reliable around the net and the lob.

Run `npm test` for geometry and tracking tests. Run `npm run build`, `npx playwright install chromium` and `npm run smoke` for the browser check.

### Reproduce the side-by-side videos

Use the original 640 x 360, 25 fps broadcast. The analysis includes manual timing anchors specific to this clip. Install Node dependencies and Playwright Chromium as above. Put FFmpeg on PATH or set FFMPEG to its executable path. Set YOLO_POSE_MODEL to a local yolo11s-pose.pt file to reuse weights.

```sh
uv run --with opencv-python --with scipy --with ultralytics python checks/reconstruct.py videoplayback.mp4
```

The runner calibrates each frame, estimates the background, tracks both players and their heads, fits the ball, and renders near-comparison.mp4 and far-comparison.mp4. The original is on the left, with original match audio. The right panel shows the simulated view. Both use the shared time interval of the input tracks. The opening serve, reaction shots and alternate replay angles are outside that interval.

Use --from-stage ball to reuse court and player tracks, --from-stage export to reuse flight.json and arms.json, or --from-stage verify to check existing exports. Verification decodes both streams, checks frame counts and compares each left panel against its source frame. It checks movement in the right panel. These checks cannot certify 3D accuracy.

The 35 contacts use hand, grip and stroke annotations from checks/stroke-types.json. The earlier checks/reviewed.json supplies a timing check from seconds 10 through 25. Run node checks/contacts.mjs arms.json to verify racket contact and compare the animated dominant wrist against the tracker during swings. This comparison uses the same measurements as the animation and cannot establish absolute accuracy. The earlier checks/assemble.mjs and ball-data.json are experimental and are excluded from the reconstruction runner.


### Smooth replay

The 50 fps renderer evaluates the 3D scene twice per broadcast frame. The original panel repeats each 25 fps source frame. The camera follows a filtered eye path with a 0.2-second look-ahead. Run `node checks/visibility.mjs` to compare camera rotation and framing with stabilization disabled and enabled.

`analysis/flight.py` fits drag and spin-related acceleration after the initial reconstruction. It scores alternate flight paths against the same source detections and preserves contact times. Where the alternate fails the fit checks, the earlier trajectory is retained with local velocity blending around artificial intermediate points. A final lateral adjustment is limited to 8 cm and vanishes at both contacts. Alternating sets of detections must each improve the fit of the other set. Run `python analysis/test_flight.py` for synthetic recovery and outlier checks. This is an in-sample fit, not a ground-truth measurement of spin or trajectory.

### Learned stroke completion

The model predicts uncertain projected joint positions around reviewed groundstroke contacts. It needs player poses, shot labels, court calibration and ball tracking. It does not learn the entire broadcast-to-3D mapping. Use the supplied stroke-model.json or retrain from the extracted poses.

```sh
uv run --with numpy python checks/train.py
uv run --with opencv-python python checks/reconstruct.py videoplayback.mp4 --from-stage export --model stroke-model.json
```

After changing the reference bank, rebuild references/poses.json first with `uv run --with ultralytics --with scipy --with opencv-python python analysis/reference_poses.py`. The media must be available locally. For the example, 75 clips from 23 sources passed extraction. The 35 Melbourne clips are excluded. The 200 ms wrist masking benchmark uses estimated wrist positions as targets, not independent ground truth. checks/heldout-results.txt reports the first evaluation. checks/ground-policy-results.txt reports the groundstroke-only policy selected using that evaluation. A new match is needed to test this decision independently. The model leaves the original input files unchanged.
