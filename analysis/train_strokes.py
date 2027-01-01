"""Train hierarchical tennis stroke motion priors from references/poses.json.

Reads an array of extracted stroke clips:
  {id, source, side, kind, hand, twoHanded, frames: [{t, rw, lw, re, le, rs, ls}]}
where t is seconds relative to contact in [-0.5, 0.5] and each joint is
[right, height, confidence] in player-local POV metres (same as arms.json).

Excludes all ao-* and Sinner-Rune Melbourne clips from training and validation,
validates completion by masking wrist windows on held-out external matches grouped
by source, trains the full external model, and writes stroke-model.json at root.
"""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = REPO_ROOT / "references" / "poses.json"
DEFAULT_OUTPUT = REPO_ROOT / "stroke-model.json"

JOINTS = ("rw", "lw", "re", "le", "rs", "ls")
N_JOINTS = len(JOINTS)
N_COORDS = N_JOINTS * 2
TIME_GRID = [round(-0.5 + 0.05 * k, 4) for k in range(21)]
N_GRID = len(TIME_GRID)

PHASE_BINS = [
    (-0.55, -0.25),
    (-0.25, -0.08),
    (-0.08, 0.08),
    (0.08, 0.25),
    (0.25, 0.55),
]
N_PHASE_BINS = len(PHASE_BINS)

HYPERPARAMS = {
    "minObsConf": 0.20,
    "protectConfLow": 0.45,
    "cleanProtectConf": 0.65,
    "protectConfHigh": 0.80,
    "obsSigma": [0.007, 0.007, 0.010, 0.010, 0.008, 0.008],
    "temporalLambda": 1.5e-3,
    "shoulderSmoothLambda": 8.0e-5,
    "windowInnerS": 0.42,
    "windowOuterS": 0.52,
    "pcaMaxModes": 6,
    "pcaSigmaFloor": 0.035,
    "spatialRidge": 0.00025,
}


def clamp(v, lo, hi):
    return hi if v > hi else lo if v < lo else v


def smoothstep(e0, e1, x):
    u = clamp((x - e0) / (e1 - e0), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def is_excluded_clip(item):
    """Exclude ao-* and Sinner-Rune Melbourne clips from training and target fitting."""
    clip_id = str(item.get("id", "")).strip().lower()
    source = str(item.get("source", "")).strip().lower()
    if clip_id.startswith("ao-"):
        return True
    if "sinner" in source and "rune" in source:
        return True
    if "melbourne" in source and ("sinner" in source or "rune" in source or clip_id.startswith("ao-")):
        return True
    return False


def parse_joint(raw):
    if isinstance(raw, (list, tuple)) and len(raw) >= 3:
        r, h, c = float(raw[0]), float(raw[1]), float(raw[2])
        if math.isfinite(r) and math.isfinite(h) and math.isfinite(c) and c > 0.0:
            return [r, h, clamp(c, 0.0, 1.0)]
    elif isinstance(raw, dict):
        r = float(raw.get("right", 0.0))
        h = float(raw.get("height", 0.0))
        c = float(raw.get("confidence", 0.0))
        if math.isfinite(r) and math.isfinite(h) and math.isfinite(c) and c > 0.0:
            return [r, h, clamp(c, 0.0, 1.0)]
    return [0.0, 0.0, 0.0]


def normalize_clip(item):
    if not isinstance(item, dict) or is_excluded_clip(item):
        return None
    raw_frames = item.get("frames")
    if not isinstance(raw_frames, list) or len(raw_frames) < 4:
        return None

    frames = []
    for f in raw_frames:
        if not isinstance(f, dict) or not isinstance(f.get("t"), (int, float)):
            continue
        t = float(f["t"])
        if not math.isfinite(t) or t < -0.60 or t > 0.60:
            continue
        rec = {"t": t}
        for j in JOINTS:
            rec[j] = parse_joint(f.get(j))
        frames.append(rec)

    if len(frames) < 4:
        return None
    frames.sort(key=lambda r: r["t"])

    # Collapse near-duplicate timestamps keeping higher-confidence joints.
    deduped = [frames[0]]
    for cur in frames[1:]:
        prev = deduped[-1]
        if cur["t"] - prev["t"] < 1e-4:
            for j in JOINTS:
                if cur[j][2] > prev[j][2]:
                    prev[j] = cur[j]
        else:
            deduped.append(cur)
    if len(deduped) < 4:
        return None

    hand = "backhand" if str(item.get("hand", "")).strip().lower() == "backhand" else "forehand"
    kind = str(item.get("kind") or "ground").strip().lower()
    raw_2h = item.get("twoHanded")
    two_handed = bool(raw_2h) if isinstance(raw_2h, bool) else (hand == "backhand" and kind in ("ground", "lob"))
    side = "far" if str(item.get("side", "")).strip().lower() == "far" else "near"

    return {
        "id": str(item.get("id", "")).strip(),
        "source": str(item.get("source") or "unknown").strip() or "unknown",
        "side": side,
        "kind": kind,
        "hand": hand,
        "twoHanded": two_handed,
        "frames": deduped,
    }


def solve_pentadiagonal_spline(times, y, w, lam):
    """Confidence-weighted zero-lag smoothing spline (mirrors src/armTrack.js)."""
    n = len(times)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    if n == 1:
        return np.array(y, dtype=np.float64)
    if n == 2:
        if w[0] > 0.0 and w[1] > 0.0:
            return np.array(y, dtype=np.float64)
        v = y[0] if w[0] > 0.0 else (y[1] if w[1] > 0.0 else 0.0)
        return np.array([v, v], dtype=np.float64)

    d = np.asarray(w, dtype=np.float64) + 1e-10
    rhs = np.asarray(w, dtype=np.float64) * np.asarray(y, dtype=np.float64)
    u1 = np.zeros(n - 1, dtype=np.float64)
    u2 = np.zeros(n - 2, dtype=np.float64)

    lam_arr = np.full(n, lam, dtype=np.float64) if np.isscalar(lam) else np.asarray(lam, dtype=np.float64)
    for k in range(1, n - 1):
        h0 = max(1e-4, times[k] - times[k - 1])
        h1 = max(1e-4, times[k + 1] - times[k])
        mk = 0.5 * (h0 + h1)
        ak = 1.0 / h0
        ck = 1.0 / h1
        bk = -(ak + ck)
        alpha = lam_arr[k] / mk
        d[k - 1] += alpha * ak * ak
        d[k] += alpha * bk * bk
        d[k + 1] += alpha * ck * ck
        u1[k - 1] += alpha * ak * bk
        u1[k] += alpha * bk * ck
        u2[k - 1] += alpha * ak * ck

    D = np.zeros(n, dtype=np.float64)
    l1 = np.zeros(n - 1, dtype=np.float64)
    l2 = np.zeros(n - 2, dtype=np.float64)

    for i in range(n):
        diag = d[i]
        if i >= 1:
            diag -= l1[i - 1] * l1[i - 1] * D[i - 1]
        if i >= 2:
            diag -= l2[i - 2] * l2[i - 2] * D[i - 2]
        D[i] = max(1e-12, diag)
        if i + 1 < n:
            off1 = u1[i]
            if i >= 1:
                off1 -= l2[i - 1] * l1[i - 1] * D[i - 1]
            l1[i] = off1 / D[i]
        if i + 2 < n:
            l2[i] = u2[i] / D[i]

    z = np.zeros(n, dtype=np.float64)
    for i in range(n):
        val = rhs[i]
        if i >= 1:
            val -= l1[i - 1] * z[i - 1]
        if i >= 2:
            val -= l2[i - 2] * z[i - 2]
        z[i] = val

    x = np.zeros(n, dtype=np.float64)
    for i in range(n - 1, -1, -1):
        val = z[i] / D[i]
        if i + 1 < n:
            val -= l1[i] * x[i + 1]
        if i + 2 < n:
            val -= l2[i] * x[i + 2]
        x[i] = val
    return x


def estimate_shoulder_mid(frames, min_conf=0.20, smooth_lam=8.0e-5):
    """Estimate smooth shoulder midpoint trajectory (N, 2) across frames."""
    n = len(frames)
    times = np.array([f["t"] for f in frames], dtype=np.float64)

    # Track typical half-shoulder offset from frames where both shoulders are observed.
    half_r, half_h, half_w = 0.0, 0.0, 0.0
    for f in frames:
        rs, ls = f["rs"], f["ls"]
        if rs[2] >= min_conf and ls[2] >= min_conf:
            w = min(rs[2], ls[2]) ** 2
            half_r += w * 0.5 * (rs[0] - ls[0])
            half_h += w * 0.5 * (rs[1] - ls[1])
            half_w += w
    if half_w > 0.0:
        half_r /= half_w
        half_h /= half_w
    else:
        half_r, half_h = 0.12, 0.0

    raw_r = np.zeros(n, dtype=np.float64)
    raw_h = np.zeros(n, dtype=np.float64)
    w_arr = np.zeros(n, dtype=np.float64)
    for i, f in enumerate(frames):
        rs, ls = f["rs"], f["ls"]
        cr, cl = rs[2], ls[2]
        if cr >= min_conf and cl >= min_conf:
            raw_r[i] = 0.5 * (rs[0] + ls[0])
            raw_h[i] = 0.5 * (rs[1] + ls[1])
            w_arr[i] = min(cr, cl) ** 2
        elif cr >= min_conf:
            raw_r[i] = rs[0] - half_r
            raw_h[i] = rs[1] - half_h
            w_arr[i] = 0.25 * (cr ** 2)
        elif cl >= min_conf:
            raw_r[i] = ls[0] + half_r
            raw_h[i] = ls[1] + half_h
            w_arr[i] = 0.25 * (cl ** 2)

    if float(w_arr.sum()) <= 0.0:
        out = np.zeros((n, 2), dtype=np.float64)
        out[:, 1] = 1.33
        return out

    sr = solve_pentadiagonal_spline(times, raw_r, w_arr, smooth_lam)
    sh = solve_pentadiagonal_spline(times, raw_h, w_arr, smooth_lam)
    return np.column_stack([sr, sh])


def resample_clip_to_grid(clip, time_grid=TIME_GRID, min_conf=0.20):
    """Project clip onto shoulder-relative coordinates and resample to canonical TIME_GRID.

    Returns (X: (K, 12), W: (K, 6)) where W is observation weight in [0, 1].
    """
    frames = clip["frames"]
    sh_mid = estimate_shoulder_mid(frames, min_conf=min_conf)
    times = [f["t"] for f in frames]

    K = len(time_grid)
    X = np.zeros((K, N_COORDS), dtype=np.float64)
    W = np.zeros((K, N_JOINTS), dtype=np.float64)

    for j, jname in enumerate(JOINTS):
        valid_idx = [i for i, f in enumerate(frames) if f[jname][2] >= min_conf]
        if not valid_idx:
            continue
        vt = [times[i] for i in valid_idx]
        vr = [frames[i][jname][0] - sh_mid[i, 0] for i in valid_idx]
        vh = [frames[i][jname][1] - sh_mid[i, 1] for i in valid_idx]
        vc = [frames[i][jname][2] for i in valid_idx]

        p = 0
        for k, g in enumerate(time_grid):
            while p + 1 < len(vt) and vt[p + 1] <= g:
                p += 1
            if vt[p] <= g and p + 1 < len(vt):
                t0, t1 = vt[p], vt[p + 1]
                if t1 - t0 <= 0.11 and (g - t0) <= 0.06 and (t1 - g) <= 0.06:
                    u = (g - t0) / max(1e-6, t1 - t0)
                    X[k, 2 * j] = vr[p] + (vr[p + 1] - vr[p]) * u
                    X[k, 2 * j + 1] = vh[p] + (vh[p + 1] - vh[p]) * u
                    W[k, j] = (min(vc[p], vc[p + 1]) ** 2)
                    continue
            # Single nearby endpoint
            best_idx = p
            if p + 1 < len(vt) and abs(vt[p + 1] - g) < abs(vt[p] - g):
                best_idx = p + 1
            dist = abs(vt[best_idx] - g)
            if dist <= 0.045:
                X[k, 2 * j] = vr[best_idx]
                X[k, 2 * j + 1] = vh[best_idx]
                W[k, j] = (vc[best_idx] ** 2) * math.exp(-((dist / 0.05) ** 2))

    return X, W


def category_lineage(kind, hand, two_handed):
    """Most-specific to coarsest prior keys."""
    th = 1 if two_handed else 0
    keys = [
        f"{kind}|{hand}|{th}",
        f"{kind}|{hand}",
        f"{hand}|{th}",
        f"{hand}",
        "global",
    ]
    seen = set()
    out = []
    for k in keys:
        if k not in seen:
            seen.add(k)
            out.append(k)
    return out


def compute_weighted_mean(X_list, W_list, parent_mean, tau_mean=2.5):
    """Compute (K, 12) confidence-weighted mean shrunk toward parent_mean."""
    K = X_list[0].shape[0]
    W_coord = np.repeat(W_list, 2, axis=2)  # (N, K, 12)
    sum_w = np.sum(W_coord, axis=0)
    sum_wx = np.sum(W_coord * X_list, axis=0)
    if parent_mean is None:
        return np.divide(sum_wx, np.maximum(sum_w, 1e-8))
    return (sum_wx + tau_mean * parent_mean) / np.maximum(sum_w + tau_mean, 1e-8)


def fit_em_pca(R_list, W_coord_list, n_modes, n_iter=15):
    """Fit masked/weighted PCA modes on residuals R (N, K*12) -> (modes (M, K, 12), var (M,))."""
    N, K, D = R_list.shape
    M = min(n_modes, max(1, N - 1))
    R_flat = R_list.reshape(N, K * D)
    W_flat = W_coord_list.reshape(N, K * D)

    # Initial imputation with 0 where missing
    filled = np.where(W_flat > 0.0, R_flat, 0.0)
    for _ in range(n_iter):
        # Weighted covariance SVD via centered data
        _, svals, vt = np.linalg.svd(filled, full_matrices=False)
        modes = vt[:M]  # (M, K*D)
        scores = filled @ modes.T  # (N, M)
        recon = scores @ modes
        # Keep observed values, fill missing with current low-rank reconstruction
        blend = np.clip(W_flat, 0.0, 1.0)
        filled = blend * R_flat + (1.0 - blend) * recon

    _, svals, vt = np.linalg.svd(filled, full_matrices=False)
    var = (svals[:M] ** 2) / max(1, N - 1)
    keep = var > 1e-4
    if not np.any(keep):
        keep[0] = True
    modes_kept = vt[:M][keep]
    var_kept = np.maximum(var[keep], 2e-4)
    return modes_kept.reshape(-1, K, D), var_kept


def phase_bin_index(dt):
    for b, (lo, hi) in enumerate(PHASE_BINS):
        if lo <= dt <= hi:
            return b
    return 0 if dt < PHASE_BINS[0][0] else N_PHASE_BINS - 1


def compute_spatial_precision(R_res, W_coord, parent_cov=None, tau_cov=25.0, ridge=0.0025):
    """Estimate (B, 12, 12) precision matrices from post-PCA residuals."""
    N, K, D = R_res.shape
    covs = np.zeros((N_PHASE_BINS, D, D), dtype=np.float64)
    precs = np.zeros((N_PHASE_BINS, D, D), dtype=np.float64)

    for b in range(N_PHASE_BINS):
        k_idxs = [k for k, t in enumerate(TIME_GRID) if phase_bin_index(t) == b]
        if not k_idxs:
            base = parent_cov[b] if parent_cov is not None else np.eye(D) * 0.02
            covs[b] = base
            precs[b] = np.linalg.inv(base + ridge * np.eye(D))
            continue

        Rb = R_res[:, k_idxs, :].reshape(-1, D)
        Wb = W_coord[:, k_idxs, :].reshape(-1, D)

        pair_w = Wb.T @ Wb
        pair_xy = (Rb * Wb).T @ (Rb * Wb)
        eff_n = float(np.mean(np.diag(pair_w)))

        emp_cov = np.zeros((D, D), dtype=np.float64)
        for i in range(D):
            for j in range(D):
                if pair_w[i, j] > 0.5:
                    emp_cov[i, j] = pair_xy[i, j] / pair_w[i, j]
                elif parent_cov is not None:
                    emp_cov[i, j] = parent_cov[b, i, j]
                elif i == j:
                    emp_cov[i, j] = 0.02

        if parent_cov is not None:
            cov = (eff_n * emp_cov + tau_cov * parent_cov[b]) / max(1e-6, eff_n + tau_cov)
        else:
            diag_target = np.diag(np.maximum(np.diag(emp_cov), 0.005))
            cov = (eff_n * emp_cov + 8.0 * diag_target) / max(1e-6, eff_n + 8.0)

        # Symmetrize & project eigenvalues >= ridge so matrix is strictly SPD
        cov = 0.5 * (cov + cov.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        eigvals = np.maximum(eigvals, ridge)
        cov_spd = (eigvecs * eigvals) @ eigvecs.T
        covs[b] = 0.5 * (cov_spd + cov_spd.T)
        precs[b] = np.linalg.inv(covs[b])

    return covs, precs


def fit_priors(clips):
    """Fit hierarchical priors across all category levels from a list of normalized clips."""
    if not clips:
        raise ValueError("No training clips available after exclusion.")

    grids = [resample_clip_to_grid(c) for c in clips]
    X_all = np.array([g[0] for g in grids], dtype=np.float64)
    W_all = np.array([g[1] for g in grids], dtype=np.float64)

    # Group clip indices by every hierarchical key.
    buckets = defaultdict(list)
    for idx, c in enumerate(clips):
        for key in category_lineage(c["kind"], c["hand"], c["twoHanded"]):
            buckets[key].append(idx)

    # Order keys coarsest -> finest so every parent exists before its children.
    def key_depth(k):
        if k == "global":
            return 0
        parts = k.split("|")
        if len(parts) == 1:
            return 1
        if parts[0] in ("forehand", "backhand"):
            return 2
        return 2 + len(parts)

    ordered_keys = sorted(buckets.keys(), key=lambda k: (key_depth(k), k))
    priors = {}
    covs_cache = {}

    def parent_of(key):
        if key == "global":
            return None
        parts = key.split("|")
        if len(parts) == 3:
            cands = [f"{parts[0]}|{parts[1]}", f"{parts[1]}|{parts[2]}", parts[1], "global"]
        elif len(parts) == 2 and parts[0] in ("forehand", "backhand"):
            cands = [parts[0], "global"]
        elif len(parts) == 2:
            cands = [parts[1], "global"]
        else:
            cands = ["global"]
        for c in cands:
            if c in priors:
                return c
        return "global"

    for key in ordered_keys:
        idxs = buckets[key]
        Xk = X_all[idxs]
        Wk = W_all[idxs]
        W_coord = np.repeat(Wk, 2, axis=2)

        pkey = parent_of(key)
        p_mean = np.array(priors[pkey]["mean"], dtype=np.float64) if pkey else None
        p_cov = covs_cache.get(pkey)

        tau_mean = 0.0 if key == "global" else 2.5
        mean_k = compute_weighted_mean(Xk, Wk, p_mean, tau_mean=tau_mean)
        R_k = Xk - mean_k[None, :, :]

        if len(idxs) >= 6 or pkey is None:
            n_modes = (
                min(HYPERPARAMS["pcaMaxModes"], max(1, (len(idxs) - 1) // 2))
                if pkey is not None
                else HYPERPARAMS["pcaMaxModes"]
            )
            modes_k, var_k = fit_em_pca(R_k, W_coord, n_modes)
        else:
            # Small bucket: inherit parent PCA modes with gently shrunk variance
            modes_k = np.array(priors[pkey]["pcaModes"], dtype=np.float64)
            var_k = np.array(priors[pkey]["pcaVar"], dtype=np.float64) * 0.9

        M = modes_k.shape[0]
        U_flat = modes_k.reshape(M, -1).T  # (K*12, M)
        R_res = np.zeros_like(R_k)
        obs_sig_sq = np.repeat(np.array(HYPERPARAMS["obsSigma"], dtype=np.float64) ** 2, 2)
        obs_sig_grid = np.tile(obs_sig_sq, N_GRID)
        for n in range(len(idxs)):
            rn = R_k[n].reshape(-1)
            wn = W_coord[n].reshape(-1) / obs_sig_grid
            UW = U_flat.T * wn[None, :]
            A = UW @ U_flat + np.diag(1.0 / np.maximum(var_k, 1e-4))
            b = UW @ rn
            zn = np.linalg.solve(A, b)
            max_z = 3.0 * np.sqrt(np.maximum(var_k, 1e-4))
            zn = np.clip(zn, -max_z, max_z)
            R_res[n] = (rn - U_flat @ zn).reshape(N_GRID, N_COORDS)

        covs_k, precs_k = compute_spatial_precision(
            R_res, W_coord, parent_cov=p_cov, ridge=HYPERPARAMS["spatialRidge"]
        )
        covs_cache[key] = covs_k

        priors[key] = {
            "count": len(idxs),
            "mean": np.round(mean_k, 5).tolist(),
            "pcaModes": np.round(modes_k, 5).tolist(),
            "pcaVar": np.round(var_k, 6).tolist(),
            "spatialPrec": np.round(precs_k, 3).tolist(),
        }

    return {
        "version": 1,
        "timeGrid": TIME_GRID,
        "joints": list(JOINTS),
        "phaseBins": [list(b) for b in PHASE_BINS],
        "hyperparams": dict(HYPERPARAMS),
        "priors": priors,
    }


def select_prior(model, kind, hand, two_handed):
    priors = model["priors"]
    for key in category_lineage(kind, hand, two_handed):
        if key in priors:
            return priors[key]
    return priors["global"]


def interp_grid_sequence(arr, dts, time_grid=TIME_GRID):
    """Linearly interpolate (K, ...) table at each dt in dts."""
    arr_np = np.asarray(arr, dtype=np.float64)
    n = len(dts)
    out = np.zeros((n,) + arr_np.shape[1:], dtype=np.float64)
    t0 = time_grid[0]
    step = time_grid[1] - time_grid[0]
    max_idx = len(time_grid) - 1
    for i, dt in enumerate(dts):
        pos = clamp((dt - t0) / step, 0.0, float(max_idx))
        lo = min(int(math.floor(pos)), max_idx - 1)
        u = pos - lo
        out[i] = arr_np[lo] * (1.0 - u) + arr_np[lo + 1] * u
    return out


def interp_spatial_prec(precs, dt, phase_bins=PHASE_BINS):
    """Linearly interpolate SPD precision matrices across phase bin centers."""
    k_max = min(len(precs), len(phase_bins))
    if k_max <= 1:
        return precs[0]
    centers = [0.5 * (phase_bins[b][0] + phase_bins[b][1]) for b in range(k_max)]
    if dt <= centers[0]:
        return precs[0]
    if dt >= centers[-1]:
        return precs[k_max - 1]
    for b in range(k_max - 1):
        if centers[b] <= dt <= centers[b + 1]:
            u = (dt - centers[b]) / max(1e-6, centers[b + 1] - centers[b])
            return precs[b] * (1.0 - u) + precs[b + 1] * u
    return precs[k_max - 1]


def complete_clip_window(frames, contact, model):
    """Complete missing/low-confidence joints in a single contact window (mirrors src/strokeModel.js)."""
    hp = model["hyperparams"]
    min_c = hp["minObsConf"]
    p_low = hp["protectConfLow"]
    p_high = hp["protectConfHigh"]
    clean_high = hp.get("cleanProtectConf", p_high)
    obs_sigma = hp["obsSigma"]
    lam_t = hp["temporalLambda"]
    time_grid = model.get("timeGrid", TIME_GRID)
    phase_bins = model.get("phaseBins", PHASE_BINS)
    grid_step = max(1e-4, time_grid[1] - time_grid[0])

    n = len(frames)
    if n == 0:
        return []

    dts = np.array([f["t"] - contact["t"] for f in frames], dtype=np.float64)
    times = np.array([f["t"] for f in frames], dtype=np.float64)
    sh_mid = estimate_shoulder_mid(frames, min_conf=min_c, smooth_lam=hp["shoulderSmoothLambda"])

    dt_span = np.full(n, grid_step, dtype=np.float64)
    if n >= 2:
        dt_span[0] = max(1e-4, times[1] - times[0])
        dt_span[-1] = max(1e-4, times[-1] - times[-2])
        for i in range(1, n - 1):
            dt_span[i] = max(1e-4, 0.5 * (times[i + 1] - times[i - 1]))

    raw_pos = np.zeros((n, N_COORDS), dtype=np.float64)
    raw_conf = np.zeros((n, N_JOINTS), dtype=np.float64)
    trust = np.zeros((n, N_JOINTS), dtype=np.float64)
    outlier_score = np.zeros((n, N_JOINTS), dtype=np.float64)

    for i, f in enumerate(frames):
        for j, jname in enumerate(JOINTS):
            r, h, c = f[jname]
            raw_pos[i, 2 * j] = r - sh_mid[i, 0]
            raw_pos[i, 2 * j + 1] = h - sh_mid[i, 1]
            raw_conf[i, j] = c
            trust[i, j] = (smoothstep(min_c, p_high, c) ** 1.5) if c > min_c else 0.0

        # Downweight non-high-confidence anthropometric wrist glitches (> 0.85m from shoulder or > 0.50m from elbow)
        for wr, sh, el in ((0, 4, 2), (1, 5, 3)):
            cw = raw_conf[i, wr]
            if min_c < cw < p_high and raw_conf[i, sh] >= 0.40:
                d_sh = math.hypot(raw_pos[i, 2 * wr] - raw_pos[i, 2 * sh], raw_pos[i, 2 * wr + 1] - raw_pos[i, 2 * sh + 1])
                if d_sh > 0.85:
                    outlier_score[i, wr] = max(outlier_score[i, wr], 0.95)
                    trust[i, wr] *= 0.05
                elif raw_conf[i, el] >= 0.40:
                    d_el = math.hypot(raw_pos[i, 2 * wr] - raw_pos[i, 2 * el], raw_pos[i, 2 * wr + 1] - raw_pos[i, 2 * el + 1])
                    if d_el > 0.50:
                        outlier_score[i, wr] = max(outlier_score[i, wr], 0.95)
                        trust[i, wr] *= 0.05

    prior = select_prior(model, contact["kind"], contact["hand"], contact["twoHanded"])
    mean_seq = interp_grid_sequence(prior["mean"], dts, time_grid)  # (n, 12)

    # Downweight temporal-jump outliers below protectConfHigh against stronger neighbor residuals
    if n >= 3:
        for j in range(N_JOINTS):
            for i in range(n):
                c = raw_conf[i, j]
                if c <= min_c or c >= p_high:
                    continue
                anchor_min = max(0.60, c)
                li = -1
                for k in range(i - 1, -1, -1):
                    if raw_conf[k, j] >= anchor_min and times[i] - times[k] <= 0.28:
                        li = k
                        break
                ri = -1
                for k in range(i + 1, n):
                    if raw_conf[k, j] >= anchor_min and times[k] - times[i] <= 0.28:
                        ri = k
                        break
                if li >= 0 and ri >= 0:
                    u = (times[i] - times[li]) / max(1e-6, times[ri] - times[li])
                    pred_r = mean_seq[i, 2 * j] + (raw_pos[li, 2 * j] - mean_seq[li, 2 * j]) + (
                        (raw_pos[ri, 2 * j] - mean_seq[ri, 2 * j]) - (raw_pos[li, 2 * j] - mean_seq[li, 2 * j])
                    ) * u
                    pred_h = mean_seq[i, 2 * j + 1] + (raw_pos[li, 2 * j + 1] - mean_seq[li, 2 * j + 1]) + (
                        (raw_pos[ri, 2 * j + 1] - mean_seq[ri, 2 * j + 1]) - (raw_pos[li, 2 * j + 1] - mean_seq[li, 2 * j + 1])
                    ) * u
                    dt_gap = times[ri] - times[li]
                    tol = (0.09 + 1.05 * dt_gap) * (0.80 + 0.45 * smoothstep(0.30, p_high, c))
                    dev = math.hypot(raw_pos[i, 2 * j] - pred_r, raw_pos[i, 2 * j + 1] - pred_h)
                    if dev > tol:
                        s = smoothstep(tol, tol * 1.8, dev)
                        outlier_score[i, j] = max(outlier_score[i, j], s)
                        trust[i, j] *= (1.0 - 0.95 * s)

    modes = np.asarray(prior["pcaModes"], dtype=np.float64)  # (M, K, 12)
    pca_var = np.asarray(prior["pcaVar"], dtype=np.float64)
    M = modes.shape[0]

    obs_w = np.zeros((n, N_COORDS), dtype=np.float64)
    for i in range(n):
        for j in range(N_JOINTS):
            w_val = (trust[i, j] ** 2) / (obs_sigma[j] ** 2)
            obs_w[i, 2 * j] = w_val
            obs_w[i, 2 * j + 1] = w_val

    # Step 1: Global trajectory PCA MAP projection (continuous-time weighted)
    traj_prior = mean_seq.copy()
    if M > 0:
        U_seq = np.stack([interp_grid_sequence(modes[m], dts, time_grid) for m in range(M)], axis=2)  # (n, 12, M)
        U_flat = U_seq.reshape(n * N_COORDS, M)
        dt_scale = np.repeat(dt_span / grid_step, N_COORDS)
        w_flat = obs_w.reshape(-1) * dt_scale
        res_flat = (raw_pos - mean_seq).reshape(-1)
        UW = U_flat.T * w_flat[None, :]
        A = UW @ U_flat + np.diag(1.0 / np.maximum(pca_var, 1e-4))
        b = UW @ res_flat
        z = np.linalg.solve(A, b)
        max_z = 3.0 * np.sqrt(np.maximum(pca_var, 1e-4))
        z = np.clip(z, -max_z, max_z)
        traj_prior += (U_flat @ z).reshape(n, N_COORDS)

    # Step 2: Per-frame cross-joint spatial Gaussian MAP on residual (raw_pos - traj_prior)
    precs = np.asarray(prior["spatialPrec"], dtype=np.float64)
    e_spatial = np.zeros((n, N_COORDS), dtype=np.float64)
    var_post = np.zeros((n, N_COORDS), dtype=np.float64)
    for i in range(n):
        P = interp_spatial_prec(precs, dts[i], phase_bins)
        wi = obs_w[i]
        A = P + np.diag(wi)
        ri = raw_pos[i] - traj_prior[i]
        rhs = wi * ri
        A_inv = np.linalg.inv(A)
        e_spatial[i] = A_inv @ rhs
        var_post[i] = np.maximum(np.diag(A_inv), 1e-5)

    # Step 3: Temporal residual spline bridging anchors + spatial observations
    e_smooth = np.zeros((n, N_COORDS), dtype=np.float64)
    for c in range(N_COORDS):
        wt_c = dt_span / var_post[:, c]
        e_smooth[:, c] = solve_pentadiagonal_spline(times, e_spatial[:, c], wt_c, lam_t)

    # Step 4: Convert back to POV metres and apply confidence protection + calibrated output confidence
    completed = np.zeros((n, N_COORDS), dtype=np.float64)
    out_conf = np.zeros((n, N_JOINTS), dtype=np.float64)
    for i, f in enumerate(frames):
        for j, jname in enumerate(JOINTS):
            pred_r = traj_prior[i, 2 * j] + e_smooth[i, 2 * j] + sh_mid[i, 0]
            pred_h = traj_prior[i, 2 * j + 1] + e_smooth[i, 2 * j + 1] + sh_mid[i, 1]

            rr, rh, rc = f[jname]
            sigma_xy = math.sqrt(0.5 * (var_post[i, 2 * j] + var_post[i, 2 * j + 1]))
            min_dt = 0.5
            for k in range(n):
                if raw_conf[k, j] >= 0.55 and outlier_score[k, j] < 0.5:
                    d = abs(times[k] - times[i])
                    if d < min_dt:
                        min_dt = d
            pred_c = clamp(0.76 * math.exp(-sigma_xy / 0.22) * math.exp(-min_dt / 0.22), 0.20, 0.78)
            if rc >= p_high:
                completed[i, 2 * j] = rr
                completed[i, 2 * j + 1] = rh
                out_conf[i, j] = rc
            elif rc <= min_c:
                completed[i, 2 * j] = pred_r
                completed[i, 2 * j + 1] = pred_h
                out_conf[i, j] = max(rc, pred_c)
            else:
                protect = smoothstep(p_low, clean_high, rc) * (1.0 - outlier_score[i, j])
                eff_w = 1.0 - protect
                completed[i, 2 * j] = rr + (pred_r - rr) * eff_w
                completed[i, 2 * j + 1] = rh + (pred_h - rh) * eff_w
                out_conf[i, j] = rc + (max(rc, pred_c) - rc) * eff_w

    return completed, out_conf


def evaluate_masked_cv(clips):
    """Validate by masking wrist windows on held-out external matches grouped by source."""
    sources = sorted({c["source"] for c in clips})
    if len(sources) < 2:
        return {
            "nSources": len(sources),
            "nWindows": 0,
            "nMaskedFrames": 0,
            "note": "Need >= 2 distinct external sources for grouped validation.",
        }

    # Group into up to 12 source folds (exact Leave-One-Source-Out when <= 12 sources, else 12-fold GroupKFold)
    n_folds = min(len(sources), 12)
    source_to_fold = {s: idx % n_folds for idx, s in enumerate(sources)}

    windows = [(-0.32, -0.08), (-0.12, 0.12), (0.08, 0.32)]
    lin_errs, spl_errs, mod_errs = [], [], []
    high_conf_drifts = []
    n_windows = 0

    for fold in range(n_folds):
        train_clips = [c for c in clips if source_to_fold[c["source"]] != fold]
        val_clips = [c for c in clips if source_to_fold[c["source"]] == fold]
        if not train_clips or not val_clips:
            continue

        fold_model = fit_priors(train_clips)
        hp = fold_model["hyperparams"]

        for clip in val_clips:
            frames = clip["frames"]
            times = np.array([f["t"] for f in frames], dtype=np.float64)
            contact = {
                "t": 0.0,
                "kind": clip["kind"],
                "hand": clip["hand"],
                "twoHanded": clip["twoHanded"],
            }

            # Check high-confidence preservation on unmasked clip
            comp_unmasked, _ = complete_clip_window(frames, contact, fold_model)
            for i, f in enumerate(frames):
                for j, jname in enumerate(("rw", "lw")):
                    if f[jname][2] >= hp["protectConfHigh"]:
                        drift = math.hypot(comp_unmasked[i, 2 * j] - f[jname][0], comp_unmasked[i, 2 * j + 1] - f[jname][1])
                        high_conf_drifts.append(drift)

            # Mask wrist windows and measure against linear and unassisted spline baselines
            for j, jname in enumerate(("rw", "lw")):
                for w_lo, w_hi in windows:
                    in_win = [i for i, f in enumerate(frames) if w_lo <= f["t"] <= w_hi]
                    gt_idx = [i for i in in_win if frames[i][jname][2] >= 0.70]
                    pre_idx = [i for i, f in enumerate(frames) if f["t"] < w_lo and f[jname][2] >= 0.70]
                    post_idx = [i for i, f in enumerate(frames) if f["t"] > w_hi and f[jname][2] >= 0.70]
                    if len(gt_idx) < 3 or not pre_idx or not post_idx:
                        continue

                    i0, i1 = pre_idx[-1], post_idx[0]
                    masked_frames = []
                    for i, f in enumerate(frames):
                        copy_f = {k: (list(v) if isinstance(v, list) else v) for k, v in f.items()}
                        if w_lo <= f["t"] <= w_hi:
                            copy_f[jname] = [0.0, 0.0, 0.0]
                        masked_frames.append(copy_f)

                    # Baseline 1: linear interpolation between endpoints i0 and i1
                    t0, t1 = frames[i0]["t"], frames[i1]["t"]
                    p0, p1 = frames[i0][jname], frames[i1][jname]

                    # Baseline 2: unassisted smoothing spline (mimics prepareArmTrack on masked data)
                    raw_r = np.array([f[jname][0] for f in masked_frames], dtype=np.float64)
                    raw_h = np.array([f[jname][1] for f in masked_frames], dtype=np.float64)
                    w_spl = np.array([
                        (times[i] - times[max(0, i - 1)] if i == len(times) - 1 else 0.5 * (times[min(len(times) - 1, i + 1)] - times[max(0, i - 1)]))
                        * (smoothstep(0.05, 0.85, masked_frames[i][jname][2]) ** 2 if masked_frames[i][jname][2] > 0 else 0.0)
                        for i in range(len(masked_frames))
                    ], dtype=np.float64)
                    spl_r = solve_pentadiagonal_spline(times, raw_r, w_spl, 2.0e-6)
                    spl_h = solve_pentadiagonal_spline(times, raw_h, w_spl, 2.0e-6)

                    # Learned model completion
                    comp_masked, _ = complete_clip_window(masked_frames, contact, fold_model)

                    n_windows += 1
                    for i in gt_idx:
                        gt_r, gt_h, _ = frames[i][jname]
                        u = (frames[i]["t"] - t0) / max(1e-6, t1 - t0)
                        lr = p0[0] + (p1[0] - p0[0]) * u
                        lh = p0[1] + (p1[1] - p0[1]) * u
                        lin_errs.append(math.hypot(lr - gt_r, lh - gt_h))
                        spl_errs.append(math.hypot(spl_r[i] - gt_r, spl_h[i] - gt_h))
                        mod_errs.append(math.hypot(comp_masked[i, 2 * j] - gt_r, comp_masked[i, 2 * j + 1] - gt_h))

    n_pts = len(mod_errs)
    return {
        "nSources": len(sources),
        "nFolds": n_folds,
        "nWindows": n_windows,
        "nMaskedFrames": n_pts,
        "linearMeanCm": round(100.0 * float(np.mean(lin_errs)), 2) if n_pts else None,
        "splineMeanCm": round(100.0 * float(np.mean(spl_errs)), 2) if n_pts else None,
        "modelMeanCm": round(100.0 * float(np.mean(mod_errs)), 2) if n_pts else None,
        "linearMedianCm": round(100.0 * float(np.median(lin_errs)), 2) if n_pts else None,
        "modelMedianCm": round(100.0 * float(np.median(mod_errs)), 2) if n_pts else None,
        "highConfMaxDriftCm": round(100.0 * float(np.max(high_conf_drifts)), 4) if high_conf_drifts else 0.0,
    }


def train_from_poses(raw_poses):
    """Filter ao-*/Melbourne, validate on held-out external sources, and fit final model."""
    excluded_ids = []
    clips = []
    for item in raw_poses:
        if isinstance(item, dict) and is_excluded_clip(item):
            excluded_ids.append(str(item.get("id", "")))
            continue
        norm = normalize_clip(item)
        if norm is not None:
            clips.append(norm)

    if not clips:
        raise ValueError("No valid non-excluded external stroke clips found in poses input.")

    # Guard against any accidental leakage before fitting or validation.
    for c in clips:
        assert not is_excluded_clip(c), f"Excluded clip leaked into training: {c['id']} / {c['source']}"

    validation = evaluate_masked_cv(clips)
    model = fit_priors(clips)
    model["trainingIds"] = [c["id"] for c in clips]
    model["excludedCount"] = len(excluded_ids)
    model["sources"] = sorted({c["source"] for c in clips})
    model["validation"] = validation
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Path to references/poses.json")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Path to stroke-model.json")
    args = parser.parse_args()

    if not args.input.is_file():
        raise FileNotFoundError(
            f"Poses file not found: {args.input}. Extract poses first or pass --input <path>."
        )

    raw_poses = json.loads(args.input.read_text(encoding="utf-8-sig"))
    if not isinstance(raw_poses, list):
        raise ValueError(f"Expected JSON array in {args.input}")

    model = train_from_poses(raw_poses)
    args.output.write_text(json.dumps(model, separators=(",", ":")), encoding="utf-8")

    v = model["validation"]
    print(
        f"Trained stroke model on {len(model['trainingIds'])} clips across {len(model['sources'])} sources "
        f"(excluded {model['excludedCount']} ao-*/Melbourne clips)."
    )
    print(
        f"Masked wrist CV ({v.get('nWindows', 0)} windows, {v.get('nMaskedFrames', 0)} frames): "
        f"linear={v.get('linearMeanCm')} cm, spline={v.get('splineMeanCm')} cm, "
        f"model={v.get('modelMeanCm')} cm (high-conf max drift={v.get('highConfMaxDriftCm')} cm)"
    )
    print(f"Wrote {args.output} ({args.output.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
