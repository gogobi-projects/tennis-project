# THETIS skeleton stroke reference and baseline

This reference covers THETIS skeleton acquisition, verified stroke indexing, and baseline stroke classification in `paired/thetis.py`.

## Usage terms and source

* Source repository. `https://github.com/THETIS-dataset/dataset` (pinned commit `2c68a9426afb5a9528b8f7c58091fb8a254ccbea`).
* Official mirror. `http://thetis.image.ece.ntua.gr/` redirects to `https://github.com/THETIS-dataset`.
* License status. The upstream repository contains no `LICENSE` file, and GitHub metadata reports no open-source license.
* Terms. Gourgari et al. (2013) state that the database is freely available for research purposes. Commercial use and redistribution are not granted.
* Local storage rule. Keep raw videos, extracted indexes, feature caches, and trained baseline models under the gitignored `paired-data/thetis/` directory. Do not commit THETIS data or model artifacts.
* Citations. Cite Gourgari et al. (CVPRW 2013), Goudelis et al. (IEEE CIG 2017), and Varia et al. (IEEE CIG 2018) when reporting THETIS experiments.

## Data format and verification findings

Upstream `VIDEO_Skelet3D` provides 1,217 XVID-encoded `640 x 480` `.avi` videos showing rendered 3D skeletons against static coordinate axes, rather than raw numeric joint coordinate files. `VIDEO_Skelet2D` covers the same 1,217 action sequences (3,468.02 MB) overlaid on depth frames. `paired/thetis.py` downloads only `VIDEO_Skelet3D`, `README.md`, and `papers/`.

* Raw `.avi` size. 633,999,346 bytes (604.63 MiB) across 1,217 files.
* Cloned directory size. 1,180,221,042 bytes (1.10 GiB) including `.git` object storage and `papers/`, under the 5 GiB cap.
* Subjects. 55 actors (`p1` to `p31` beginner with 709 clips, `p32` to `p55` expert with 508 clips).
* Verified clips. 1,217 of 1,217 clips passed filename, class-slug, git blob SHA-1, stream decoding, and foreground pixel checks.
* Frame rates and lengths. 8.0 to 19.0 fps, 24 to 142 frames per clip (median 74 frames), valid foreground pixel ratio 0.3942 to 1.0 (5th percentile 1.0), and mean foreground area 629.87 to 946.81 pixels per valid frame.
* Leading dropouts. Some clips start with empty calibration frames that contain only the static axes, so `extract_clip_analysis` trims leading and trailing frames with fewer than 50 foreground pixels before temporal binning.

## Stroke label mapping

Each of the 12 THETIS folders maps to a canonical `hand`, `kind`, `twoHanded`, and 5-class `coarseGroup` label in `paired/thetis.py`.

| THETIS folder | Filename slug | Clips | Hand | Kind | Two-handed | Coarse group |
| --- | --- | ---: | --- | --- | --- | --- |
| `backhand` | `backhand` | 97 | `backhand` | `ground` | No | `backhand` |
| `backhand2hands` | `backhand2h` | 107 | `backhand` | `ground` | Yes | `backhand` |
| `backhand_slice` | `bslice` | 100 | `backhand` | `slice` | No | `backhand` |
| `backhand_volley` | `bvolley` | 103 | `backhand` | `volley` | No | `volley` |
| `flat_service` | `serflat` | 96 | `forehand` | `serve` | No | `serve` |
| `forehand_flat` | `foreflat` | 110 | `forehand` | `ground` | No | `forehand` |
| `forehand_openstands` | `foreopen` | 101 | `forehand` | `ground` | No | `forehand` |
| `forehand_slice` | `fslice` | 97 | `forehand` | `slice` | No | `forehand` |
| `forehand_volley` | `fvolley` | 93 | `forehand` | `volley` | No | `volley` |
| `kick_service` | `serkick` | 109 | `forehand` | `serve` | No | `serve` |
| `slice_service` | `serslice` | 100 | `forehand` | `serve` | No | `serve` |
| `smash` | `smash` | 104 | `forehand` | `overhead` | No | `overhead` |

## Commands

Run all commands from the repository root.

	uv run --with opencv-python --with numpy --with scikit-learn --with joblib python -m paired.thetis run
	uv run --with opencv-python --with numpy --with scikit-learn --with joblib python -m paired.thetis predict paired-data/thetis/baseline_model.joblib paired-data/thetis/dataset/VIDEO_Skelet3D/forehand_openstands/p32_foreopen_skelet3D_s2.avi
	uv run --with opencv-python --with numpy --with scikit-learn --with joblib python -m unittest paired/test_thetis.py -v

`paired.thetis run` executes `acquire`, `index`, and `train` in sequence and writes five outputs under `paired-data/thetis/`: `dataset/`, `index.json`, `features.npz`, `baseline_model.joblib`, and `evaluation.json`.

## Measured baseline results

Every model uses the 402-dimensional clip-normalized spatio-temporal feature vector extracted from `VIDEO_Skelet3D` and strict 55-fold leave-one-subject-out cross-validation across all 1,217 verified clips.

| Model | Target classes | Accuracy | Balanced accuracy | Macro F1 | Top-3 accuracy |
| --- | --- | ---: | ---: | ---: | ---: |
| `majority_baseline` | 12 THETIS classes | 0.0871 | 0.0803 | 0.0147 | - |
| `linear_svm` | 12 THETIS classes | 0.4297 | 0.4288 | 0.4262 | 0.6993 |
| `logreg_l2` | 12 THETIS classes | 0.4486 | 0.4472 | 0.4484 | 0.7634 |
| `pca_rbf_svm` | 12 THETIS classes | 0.4618 | 0.4611 | 0.4601 | 0.8044 |
| `pca_rbf_svm` | 5 coarse groups | 0.6869 | 0.6153 | 0.6210 | 0.9548 |

For `pca_rbf_svm` on the 12-class task, accuracy is 0.4358 on beginners (`p1` to `p31`) and 0.4980 on experts (`p32` to `p55`). Most errors occur between the three serve spin classes (`flat_service`, `kick_service`, `slice_service`) and between short front-court swings (`forehand_slice` vs `forehand_volley`, and `backhand_slice` vs `backhand_volley`). For `pca_rbf_svm` on the 5-class coarse task, per-class recall is 0.8590 for `serve`, 0.7565 for `forehand`, 0.7105 for `backhand`, 0.5102 for `volley`, and 0.2404 for `overhead`.
