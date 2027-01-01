# Paired camera training

Run `npm ci` and `npm run dev`, then open `/paired/` on the printed local URL.
The videos stay local. Keep each session in a separate folder under the ignored
`paired-data/` directory. Install Python dependencies with `uv venv` and
`uv pip install opencv-python numpy imageio-ffmpeg`, then activate the environment.

## Practice

Run `python -m paired.demo videoplayback.mp4 --side far` with the original broadcast.
Load the two MP4s from `paired-data/demo-far/`. Select **synthetic**. The files
start together and end at 9.96 seconds. The demo uses a generated view and an
illustrative field of view. It cannot establish real-world accuracy.

## Record and label

Record the same uninterrupted rally from a fixed elevated end camera and a secure
head camera. Keep resolution, zoom, camera placement and frame rate consistent
between sessions. Disable electronic stabilization and use a rectilinear view
with known horizontal field of view. Start with the player facing the net.
Record a visible sync event at both ends. Use at least two distinct sessions
for the same player side. Keep every segment from one recording under one
session ID so it cannot leak across validation folds.

Load both clips, select the side, enter the field of view in degrees and mark
matching events near the start and end. Add intermediate matches to correct
drift. Review linked playback, mark strokes at contact and save the manifest
beside both videos as session.json. Stroke labels are annotations for review.
The camera regressor uses image features, not those labels.

## Train and export

Run these commands from the repository root with your own paths and times.

```sh
python -m paired extract paired-data/a/session.json -o paired-data/a.json
python -m paired extract paired-data/b/session.json -o paired-data/b.json
python -m paired train paired-data/a.json paired-data/b.json -o paired-data/model.json
python -m paired apply paired-data/model.json videoplayback.mp4 ground-trained.json --start 5 --end 58.44 -o paired-data/replay.json
node checks/export.mjs paired-data/replay.json near paired-data/preview.mp4 5 58.44 videoplayback.mp4 --side-by-side
```

Use the model's side in the export command. The replay JSON must already
describe the same broadcast and timeline. Use a continuous shot without cuts.
Choose new output names on repeat runs. The exporter requires FFmpeg and Playwright Chromium.

The model estimates relative yaw and pitch from broadcast imagery. Camera
motion estimated from headcam optical flow can drift during translation,
occlusion or tracking loss. It does not measure eye gaze, ball spin or joint
depth. Compare held-out sessions against the stationary baseline and inspect
the rendered result before adopting it. The renderer limits corrections to
0.35 radians per axis and fades back to ball tracking at interval boundaries.
Synthetic training requires --allow-synthetic. Applying synthetic models or
ones that fail the pooled stationary comparison requires --experimental.
No paired model is enabled in existing replays by default.

## External data

[Calibrated EgoHumans tennis pairs and evaluation](egohumans.md) ? [EOAD availability and metadata](eoad.md)

[Motion-capture reference extraction and attribution](mocap.md)

[THETIS skeleton stroke classification and evaluation](thetis.md)
