# Private Tennis-MoCap Stroke Trajectory Extraction

`paired/mocap.py` verifies and extracts upper-body stroke trajectory references from a private local checkout of [`jdpulgarin/Tennis-MoCap`](https://github.com/jdpulgarin/Tennis-MoCap) under `paired-data/mocap/`.

## License and Terms

* **Dataset.** `jdpulgarin/Tennis-MoCap` (17 players in protocol, 16 present in `data/`, 100 Hz BVH motion capture with 23 3D skeleton nodes).
* **License.** Creative Commons Attribution-ShareAlike 3.0 Unported (`CC BY-SA 3.0`).
* **Attribution and Citation.** Published work using this data must attribute the authors and cite:
  Pulgarin-Giraldo J.D., Alvarez-Meza A.M., Melo-Betancourt L.G., Ramos-Bermudez S., Castellanos-Dominguez G., *A Similarity Indicator for Differentiating Kinematic Performance Between Qualified Tennis Players*, LNCS 10125, pp. 309-317, 2017, DOI `10.1007/978-3-319-52277-7_38`.
* **Privacy and ShareAlike Boundary.** Keep raw BVH files and extracted outputs exclusively inside the gitignored `paired-data/` directory. Do not vendor, commit, or redistribute `CC BY-SA 3.0` trajectories into tracked repository files.

## Extraction Pipeline

1. **License and Catalog Check.** `verify_license` asserts the `CC BY-SA 3.0` notice and DOI in `Copyright.md` and `README.md`. `load_catalog` parses `labels.csv` (`;` delimiter) and matches filenames case-insensitively against `data/*.bvh`.
2. **BVH Forward Kinematics.** `parse_bvh` and `forward_kinematics` convert BVH `Zrotation Xrotation Yrotation` channels and centimeter offsets into world-space joint coordinates in meters. Extra trailing lines beyond `Frames:` are trimmed cleanly.
3. **Event Detection and Alignment.** Wrist positions are smoothed with a 5-frame (`50 ms`) edge-padded boxcar filter to detect swing speed peaks (`min_distance = 0.95 s`). Contact time `t = 0.0` is refined per stroke family. Serves and overheads align to peak wrist height relative to shoulder midpoint (`[-0.20, +0.10] s` around peak speed). Groundstrokes and volleys align to peak forward wrist reach (`[-0.05, +0.20] s` around peak speed).
4. **Quality Control.** Each `[-0.52, +0.52] s` window is rejected if raw wrist step speed exceeds `22.0 m/s`, hip step speed exceeds `4.5 m/s`, second-difference midpoint deviation exceeds `0.08 m` (wrists) or `0.04 m` (hips), shoulder width leaves `[0.20, 0.65] m`, forearm length standard deviation exceeds `0.01 m`, or horizontal shoulder projection degenerates.
5. **Projection and Output Schema.** Extracted clips are resampled at `25 Hz` over `[-0.52, +0.52] s` (`27` frames) relative to per-frame shoulder midpoint along the window-median shoulder axis (`right` positive toward `RightShoulder - LeftShoulder`, `height` positive up, `forward` positive toward net). Backhand groundstrokes classify `twoHanded` when minimum wrist separation near contact is `<= 0.23 m` and `lw/rw` peak speed ratio is `>= 0.65`. Each clip includes `poses.json`-compatible `frames` (`[right, height, 1.0]`) and 3D `frames3d` (`[right, height, forward]`).

## Commands

Run from the repository root.

```sh
uv run --with numpy python -m paired.mocap audit
uv run --with numpy python -m paired.mocap extract -o paired-data/mocap/extracted_trajectories.json
uv run --with numpy python paired/test_mocap.py
```

## Measured Validation Metrics

Measured on the local `paired-data/mocap/` checkout (`106` rows in `labels.csv`, `100` matched BVH files across `16` players; `6` `sgomez_*.bvh` entries are absent in upstream `data/`, and `jangel_Vreves.bvh` matches `jangel_VReves.bvh` case-insensitively).

* **Extraction Yield.** `948` raw speed peaks detected, `930` clean stroke trajectories accepted, `18` rejected (`8` wrist step spike, `5` wrist midpoint glitch, `2` hip step spike, `1` duplicate contact, `1` boundary clip, `1` degenerate shoulder yaw), `0` files with zero accepted clips.
* **Kinematic Invariants.** `0.0 m` max forearm bone-length standard deviation across all `100` files, `0` non-finite clips, `0.3969 m` max `25 Hz` wrist sample step, `0.715 m` max shoulder-relative wrist reach, and `930/930` clips accepted by `analysis/train_strokes.py` (`normalize_clip` and `resample_clip_to_grid` with minimum grid weight `> 0.9`).
* **Category Breakdown.** `ground|forehand` `152`, `ground|backhand|1` (two-handed) `138`, `ground|backhand|0` (one-handed) `18`, `serve|forehand` `98`, `overhead|forehand` `161`, `volley|forehand` `182`, `volley|backhand` `181`.
* **Cross-Modal Comparison vs `stroke-model.json`.**
  * `ground|forehand` (`152` MoCap vs `25` broadcast): `RMSE_all = 8.77 cm`, `RMSE_rw = 11.05 cm`, `r_right = 0.821`, `r_height = 0.837`.
  * `ground|backhand|1` (`138` MoCap vs `15` broadcast): `RMSE_all = 10.80 cm`, `RMSE_rw = 12.18 cm`, `r_right = 0.855`, `r_height = 0.892`.
  * `ground|backhand|0` (`18` MoCap vs `4` broadcast): `RMSE_all = 11.87 cm`, `RMSE_rw = 15.53 cm`, `r_right = 0.753`, `r_height = 0.802`.
  * `overhead|forehand` (`161` MoCap vs `3` broadcast): `RMSE_all = 8.44 cm`, `RMSE_rw = 14.56 cm`, `r_right = 0.516`, `r_height = 0.911`.
  * `serve|forehand` (`98` MoCap vs `3` broadcast): `RMSE_all = 11.48 cm`, `RMSE_rw = 17.65 cm`, `r_right = 0.368`, `r_height = 0.880`.
  * `volley|forehand` (`182` MoCap vs `2` broadcast) and `volley|backhand` (`181` MoCap vs `1` broadcast): higher divergence (`RMSE_rw = 20.76 cm` and `21.65 cm`, `r_height = -0.051` and `-0.620`) because `stroke-model.json` contains only 1-2 broadcast volley clips shrunk toward the ready/groundstroke hierarchy (`enabledKinds: ["ground"]`).
