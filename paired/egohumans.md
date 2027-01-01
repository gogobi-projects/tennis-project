# EgoHumans tennis import

Use Python 3.11 or newer with NumPy and OpenCV. The [EgoHumans-300 release](https://huggingface.co/datasets/zmq232/egohumans300-clips-20261110) contains 25 parts of one compressed archive. Put them under `paired-data/ego/` in their original names. Allow about 15 GB for the archive and selected tennis files. With the Hugging Face CLI installed, run

```sh
hf download zmq232/egohumans300-clips-20261110 --repo-type dataset --include "chunk_*" --local-dir paired-data/ego
python -m paired.egohumans paired-data/ego --unpack --train
```

After unpacking, omit --unpack on subsequent runs. The importer extracts only tennis videos, pose data, calibration and manifests. It checks SHA-256 for both videos and camera data, verifies source frame IDs, then writes a local index and review sheets. Original files and derived weights stay under the ignored paired-data folder.

Camera targets use the recorded Aria optical axis in the first camera's coordinate system. Positive yaw is right and positive pitch is up. These estimates depend on camera calibration and represent head orientation, not eye fixation. The source pairs are aligned by frame ID, without a hardware timestamp error measurement.

The far-player model uses only clips in which the median dot product of the head and external camera forward axes is below -0.7. This selects roughly opposing directions, not necessarily a broadcast camera height. Every wearer, window and camera from the same source take stays together in validation. Compare held-out angular error with a stationary view before considering deployment. Two takes cannot establish transfer to professional TV coverage.

Credit to Khirodkar et al., [EgoHumans, ICCV 2023](https://github.com/rawalkhirodkar/egohumans), and the derived clip packager. See the source terms before reuse or redistribution.

## Local evaluation

The 44 paired windows contain 2,156 synchronized frame pairs. The orientation
filter retained 39 windows and 1,911 frame pairs from two takes. On this small
benchmark, angular RMSE was 27.49 degrees versus 26.28 degrees for a fixed
camera. The model performed worse on take 001 (21.98 vs 17.77 degrees) and
slightly better on take 013 (31.08 vs 31.30 degrees). These figures measure
relative yaw and pitch against calibrated camera poses. They do not measure
the accuracy of a TV reconstruction. The normal apply command rejects this
model. An exploratory first-frame feature subtraction also failed to beat
the fixed baseline. Keep the existing gaze controller enabled.
