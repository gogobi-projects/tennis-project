# Evidence checks for the original broadcast

The clip runs at 25 fps. The renderer interpolates to 50 fps. A second rendered frame adds no new measurement.

## Camera center

Run `python analysis/head_fit.py` after the player export to generate a candidate under paired-data. The court stage of `checks/reconstruct.py` applies it automatically. For each original head pixel, the camera ray is intersected with the player's estimated depth. Fit the resulting world positions with an acceleration penalty and robust residual weights. Only then subtract player position to obtain head offsets. This avoids carrying noisy foot motion into a separate head-offset filter.

Validation hides three consecutive head samples at a time in five interleaved folds before outlier removal. Player depth, calibration and foot detections remain available. Scoring includes the renderer's five-frame position smoothing. The target is the detector's head point. It is neither measured eye position nor head orientation.

| Camera | Hidden frames | Median before / after (px) | 95th percentile before / after (px) |
| --- | ---: | ---: | ---: |
| Near | 1,328 | 1.800 / 1.610 | 5.509 / 4.618 |
| Far | 1,268 | 0.882 / 0.772 | 3.184 / 2.510 |

## Impact timing

Run `python analysis/contact_audio.py videoplayback.mp4` with FFmpeg on PATH or set FFMPEG. The script measures positive spectral changes around each modeled contact and compares their timing to the median transient delay at other contacts. The one-frame tolerance is 40 ms. The report flags 7 disagreements and 5 unclear onsets among 35 hits. Peaks can be grunts, bounces, or other sounds. The audit never moves an impact.

## Next experiments

1. **Ball and shadow triangulation.** Estimate sunlight direction from upright court objects and their shadows. Match each visible ball to a moving ground shadow in adjacent frames. Intersect the viewing ray with the light ray through that ground point. Reject near-parallel rays and ambiguous matches. Compare against held-out cameras before trusting height. Diffuse light and broadcast compression may leave no usable shadow.
2. **Replay as a second camera.** Find replays of the same point from a different camera. Align them using bounce and contact order, fitting a time map for slow motion. Calibrate both views independently. Triangulate corresponding ball and racket points and check reprojection on withheld frames. Repeated crops of the same camera provide no extra depth.
3. **Racket geometry from the rim.** Fit the projected hoop and shaft jointly across consecutive unblurred frames, using measured racket dimensions when available. Retain both possible face orientations until wrist position or subsequent frames disambiguate them. Compare held-out rim landmarks rather than the pose prior.
4. **Spin bounds.** Fit a range of drag and lift values compatible with the camera observations and bounce. Show the range of compatible trajectories. A resolved logo or seam across high-speed frames would provide direct evidence for rotation. Ordinary blurred frames cannot establish exact RPM.

## Ball flight validation

On the original clip, every fourth frame was omitted from the correction stage in turn. All 820 scored detections were selected within 6.5 pixels of the original reviewed fit. The underlying anchors and candidate selection still use information from the same rally. This checks image agreement, not independent 3D accuracy.

| Correction method | RMS px | Median px | 95th percentile px |
| --- | ---: | ---: | ---: |
| Previous flight fit (aa328bc) | 2.399 | 1.390 | 5.110 |
| Split at contacts and bounces | 2.284 | 1.339 | 4.888 |

Set FLIGHT_CROSS_VALIDATE=1 when running analysis/flight.py to repeat the current four-fold audit. The all-detections fit adjusted 23 of 69 segments. Maximum measured midair speed discontinuity was 2.52 km/h. The baseline contact and bounce coordinates are fixed assumptions, including their times.
