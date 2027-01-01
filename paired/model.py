"""Paired POV camera yaw/pitch regression from broadcast feature vectors."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

MODEL_VERSION = 1
VALID_SIDES = ("near", "far")
VALID_SOURCES = ("real", "synthetic")
LAM_GRID = (1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)


def _as_finite_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise ValueError(f"{field_name} must be a finite number")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{field_name} must be finite")
    return out


def _as_finite_vector(
    value: Any,
    field_name: str,
    *,
    expected_len: int | None = None,
    allow_empty: bool = False,
) -> np.ndarray:
    if isinstance(value, (str, bytes, bytearray, dict)):
        raise ValueError(f"{field_name} must be a 1D numeric sequence")

    if isinstance(value, np.ndarray):
        if value.ndim != 1:
            raise ValueError(f"{field_name} must be 1D")
        if value.dtype == np.bool_ or not np.issubdtype(value.dtype, np.number):
            raise ValueError(f"{field_name} must contain numeric values")
        arr = value.astype(np.float64, copy=False)
    elif isinstance(value, Sequence):
        items = [_as_finite_float(v, field_name) for v in value]
        arr = np.asarray(items, dtype=np.float64)
    else:
        raise ValueError(f"{field_name} must be a 1D numeric sequence")

    if not allow_empty and arr.size == 0:
        raise ValueError(f"{field_name} must not be empty")
    if expected_len is not None and arr.shape[0] != expected_len:
        raise ValueError(f"{field_name} must have length {expected_len}, got {arr.shape[0]}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{field_name} must contain only finite numbers")
    return arr


def _load_sessions(
    paths: Iterable[str | os.PathLike[str]],
    allow_synthetic: bool,
) -> tuple[str, list[str], dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]], int]:
    if isinstance(paths, (str, bytes, bytearray, os.PathLike)):
        raise ValueError("paths must be a sequence of JSON file paths")
    path_list = list(paths)
    if not path_list:
        raise ValueError("paths must not be empty")

    expected_side: str | None = None
    feature_dim: int | None = None
    seen_paths: set[Path] = set()
    sources: set[str] = set()
    grouped_rows: dict[str, list[tuple[float, np.ndarray, np.ndarray]]] = {}

    for raw_path in path_list:
        path = Path(raw_path)
        resolved = path.resolve()
        if resolved in seen_paths:
            raise ValueError(f"Duplicate input path: {path}")
        seen_paths.add(resolved)

        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(payload, dict):
            raise ValueError(f"Input file {path} must contain a JSON object")

        source = payload.get("source")
        if not isinstance(source, str) or source not in VALID_SOURCES:
            raise ValueError(f"Invalid source in {path}: {source!r}; expected one of {VALID_SOURCES}")
        if source == "synthetic" and not allow_synthetic:
            raise ValueError(
                f"Synthetic input rejected by default ({path}); pass allow_synthetic=True to allow"
            )
        sources.add(source)

        side = payload.get("side")
        if not isinstance(side, str) or side not in VALID_SIDES:
            raise ValueError(f"Invalid side in {path}: {side!r}; expected one of {VALID_SIDES}")
        if expected_side is None:
            expected_side = side
        elif side != expected_side:
            raise ValueError(f"All inputs must have the same side; got {expected_side!r} and {side!r}")

        session = payload.get("session")
        if not isinstance(session, str) or not session.strip():
            raise ValueError(f"Invalid session in {path}: expected non-empty string")
        session_id = session.strip()

        rows = payload.get("rows")
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"Input file {path} must contain a non-empty rows list")

        bucket = grouped_rows.setdefault(session_id, [])
        for row_idx, row in enumerate(rows):
            if not isinstance(row, dict):
                raise ValueError(f"Row {row_idx} in {path} must be an object")
            t_val = _as_finite_float(row.get("t"), f"{path}:rows[{row_idx}].t")
            x_vec = _as_finite_vector(
                row.get("x"),
                f"{path}:rows[{row_idx}].x",
                expected_len=feature_dim,
            )
            if feature_dim is None:
                feature_dim = int(x_vec.shape[0])
            y_vec = _as_finite_vector(
                row.get("y"),
                f"{path}:rows[{row_idx}].y",
                expected_len=2,
            )
            bucket.append((t_val, x_vec, y_vec))

    if len(grouped_rows) < 2:
        raise ValueError(f"At least 2 distinct sessions are required, got {len(grouped_rows)}")

    assert expected_side is not None and feature_dim is not None
    sessions: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for session_id in sorted(grouped_rows):
        entries = grouped_rows[session_id]
        t_arr = np.asarray([e[0] for e in entries], dtype=np.float64)
        order = np.argsort(t_arr, kind="mergesort")
        X_arr = np.vstack([e[1] for e in entries])[order]
        Y_arr = np.vstack([e[2] for e in entries])[order]
        sessions[session_id] = (t_arr[order], X_arr, Y_arr)

    return expected_side, sorted(sources), sessions, feature_dim


# Limit leverage from near-constant features when the camera or court changes.
Z_LIMIT = 3.0


def _standardize_train(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_mean = np.mean(X, axis=0)
    x_std = np.std(X, axis=0)
    x_scale = np.where(x_std > 1e-12, x_std, 1.0)
    Z = np.clip((X - x_mean) / x_scale, -Z_LIMIT, Z_LIMIT)
    return Z, x_mean, x_scale


def _solve_ridge_standardized(Z: np.ndarray, Y_centered: np.ndarray, lam: float) -> np.ndarray:
    n_samples, n_features = Z.shape
    reg = max(float(n_samples) * float(lam), 1e-9)
    if n_features <= n_samples:
        gram = Z.T @ Z
        gram[np.diag_indices(n_features)] += reg
        return np.linalg.solve(gram, Z.T @ Y_centered)
    gram = Z @ Z.T
    gram[np.diag_indices(n_samples)] += reg
    return Z.T @ np.linalg.solve(gram, Y_centered)


def _fit_ridge(X: np.ndarray, Y: np.ndarray, lam: float) -> dict[str, np.ndarray]:
    Z, x_mean, x_scale = _standardize_train(X)
    y_mean = np.mean(Y, axis=0)
    weights = _solve_ridge_standardized(Z, Y - y_mean, lam)
    return {
        "x_mean": x_mean,
        "x_scale": x_scale,
        "weights": weights,
        "bias": y_mean,
    }


def _predict_batch(fitted: dict[str, np.ndarray], X: np.ndarray) -> np.ndarray:
    Z = np.clip((X - fitted["x_mean"]) / fitted["x_scale"], -Z_LIMIT, Z_LIMIT)
    return Z @ fitted["weights"] + fitted["bias"]


def _cv_select_lambda(folds: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]) -> float:
    prepared: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for X_tr, Y_tr, X_va, Y_va in folds:
        Z_tr, x_mean, x_scale = _standardize_train(X_tr)
        y_mean = np.mean(Y_tr, axis=0)
        Z_va = np.clip((X_va - x_mean) / x_scale, -Z_LIMIT, Z_LIMIT)
        prepared.append((Z_tr, Y_tr - y_mean, y_mean, Z_va, Y_va))

    best_lam = LAM_GRID[0]
    best_mse = math.inf
    for lam in LAM_GRID:
        total_sq_err = 0.0
        total_elems = 0
        for Z_tr, Y_tr_c, y_mean, Z_va, Y_va in prepared:
            weights = _solve_ridge_standardized(Z_tr, Y_tr_c, lam)
            err = (Z_va @ weights + y_mean) - Y_va
            total_sq_err += float(np.sum(err * err))
            total_elems += int(err.size)
        mse = total_sq_err / total_elems
        if mse < best_mse:
            best_mse = mse
            best_lam = lam
    return best_lam


def _select_lambda(sessions: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]) -> float:
    session_ids = sorted(sessions)
    if len(session_ids) >= 2:
        folds: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        for held_out in session_ids:
            X_tr = np.vstack([sessions[s][1] for s in session_ids if s != held_out])
            Y_tr = np.vstack([sessions[s][2] for s in session_ids if s != held_out])
            _, X_va, Y_va = sessions[held_out]
            folds.append((X_tr, Y_tr, X_va, Y_va))
        return _cv_select_lambda(folds)

    _, X_only, Y_only = sessions[session_ids[0]]
    n_rows = X_only.shape[0]
    if n_rows < 6:
        return 1e-3

    # Single training session (when outer LOSO has 2 total sessions): use contiguous time blocks
    # so temporally correlated adjacent frames stay together within each block.
    n_blocks = min(5, n_rows // 2)
    blocks = np.array_split(np.arange(n_rows), n_blocks)
    folds = []
    for block_idx, va_idx in enumerate(blocks):
        tr_idx = np.concatenate([b for j, b in enumerate(blocks) if j != block_idx])
        folds.append((X_only[tr_idx], Y_only[tr_idx], X_only[va_idx], Y_only[va_idx]))
    return _cv_select_lambda(folds)


def _compute_error_metrics(y_pred: np.ndarray, y_true: np.ndarray) -> dict[str, float]:
    diff = y_pred - y_true
    sq = diff * diff
    abs_err = np.abs(diff)
    ang_dist = np.linalg.norm(diff, axis=1)
    mse = float(np.mean(sq))
    return {
        "mse": mse,
        "rmse": float(math.sqrt(mse)),
        "mae": float(np.mean(abs_err)),
        "angular_rmse": float(math.sqrt(float(np.mean(np.sum(sq, axis=1))))),
        "angular_mae": float(np.mean(ang_dist)),
        "yaw_rmse": float(math.sqrt(float(np.mean(sq[:, 0])))),
        "pitch_rmse": float(math.sqrt(float(np.mean(sq[:, 1])))),
        "yaw_mae": float(np.mean(abs_err[:, 0])),
        "pitch_mae": float(np.mean(abs_err[:, 1])),
    }


def _evaluate_loso(sessions: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]) -> dict[str, Any]:
    session_ids = sorted(sessions)
    all_preds: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    per_session: list[dict[str, Any]] = []

    for held_out in session_ids:
        train_subset = {s: sessions[s] for s in session_ids if s != held_out}
        fold_lam = _select_lambda(train_subset)
        X_tr = np.vstack([train_subset[s][1] for s in sorted(train_subset)])
        Y_tr = np.vstack([train_subset[s][2] for s in sorted(train_subset)])
        fold_model = _fit_ridge(X_tr, Y_tr, fold_lam)

        _, X_va, Y_va = sessions[held_out]
        Y_pred = _predict_batch(fold_model, X_va)
        Y_base = np.zeros_like(Y_va)

        model_metrics = _compute_error_metrics(Y_pred, Y_va)
        base_metrics = _compute_error_metrics(Y_base, Y_va)
        per_session.append(
            {
                "session": held_out,
                "n_rows": int(Y_va.shape[0]),
                "alpha": float(fold_lam),
                "model": model_metrics,
                "stationary_baseline": base_metrics,
                "beats_stationary": bool(model_metrics["mse"] < base_metrics["mse"]),
            }
        )
        all_preds.append(Y_pred)
        all_targets.append(Y_va)

    pooled_pred = np.vstack(all_preds)
    pooled_true = np.vstack(all_targets)
    pooled_base = np.zeros_like(pooled_true)

    model_summary = _compute_error_metrics(pooled_pred, pooled_true)
    base_summary = _compute_error_metrics(pooled_base, pooled_true)

    mse_red = base_summary["mse"] - model_summary["mse"]
    rmse_red = base_summary["rmse"] - model_summary["rmse"]
    rel_mse = mse_red / base_summary["mse"] if base_summary["mse"] > 0.0 else 0.0
    rel_rmse = rmse_red / base_summary["rmse"] if base_summary["rmse"] > 0.0 else 0.0

    return {
        "evaluation": "leave_one_session_out",
        "n_sessions": len(session_ids),
        "n_rows": int(pooled_true.shape[0]),
        "model": model_summary,
        "stationary_baseline": base_summary,
        "vs_stationary": {
            "mse_reduction": float(mse_red),
            "rmse_reduction": float(rmse_red),
            "relative_mse_improvement": float(rel_mse),
            "relative_rmse_improvement": float(rel_rmse),
            "beats_stationary": bool(model_summary["mse"] < base_summary["mse"]),
            "sessions_beating_stationary": sum(1 for item in per_session if item["beats_stationary"]),
        },
        "session_mean": {
            "model_mse": float(np.mean([item["model"]["mse"] for item in per_session])),
            "model_rmse": float(np.mean([item["model"]["rmse"] for item in per_session])),
            "stationary_mse": float(
                np.mean([item["stationary_baseline"]["mse"] for item in per_session])
            ),
            "stationary_rmse": float(
                np.mean([item["stationary_baseline"]["rmse"] for item in per_session])
            ),
        },
        "per_session": per_session,
    }


def train(
    paths: Iterable[str | os.PathLike[str]],
    output_path: str | os.PathLike[str],
    allow_synthetic: bool = False,
) -> dict[str, Any]:
    """Train a paired POV yaw/pitch regression model with session-held-out evaluation."""
    side, sources, sessions, feature_dim = _load_sessions(paths, allow_synthetic=allow_synthetic)
    metrics = _evaluate_loso(sessions)

    final_lam = _select_lambda(sessions)
    session_ids = sorted(sessions)
    X_all = np.vstack([sessions[s][1] for s in session_ids])
    Y_all = np.vstack([sessions[s][2] for s in session_ids])
    fitted = _fit_ridge(X_all, Y_all, final_lam)

    model: dict[str, Any] = {
        "version": MODEL_VERSION,
        "model_type": "ridge_regression",
        "side": side,
        "allow_synthetic": bool(allow_synthetic),
        "sources": sources,
        "sessions": session_ids,
        "feature_dim": feature_dim,
        "target_names": ["yaw", "pitch"],
        "alpha": float(final_lam),
        "z_limit": Z_LIMIT,
        "x_mean": fitted["x_mean"].tolist(),
        "x_scale": fitted["x_scale"].tolist(),
        "weights": fitted["weights"].tolist(),
        "bias": fitted["bias"].tolist(),
        "metrics": metrics,
    }

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(model, indent=2), encoding="utf-8")
    return model


def predict(model: dict[str, Any], x: Sequence[float] | np.ndarray) -> list[float]:
    """Predict [yaw, pitch] radians for a single broadcast feature vector."""
    if not isinstance(model, dict):
        raise ValueError("model must be a parsed JSON model dict")

    for key in ("x_mean", "x_scale", "weights", "bias"):
        if key not in model:
            raise ValueError(f"model missing required key {key!r}")

    x_mean = _as_finite_vector(model["x_mean"], "model.x_mean")
    feature_dim = int(x_mean.shape[0])
    declared_dim = model.get("feature_dim")
    if declared_dim is not None and (isinstance(declared_dim, bool) or int(declared_dim) != feature_dim):
        raise ValueError(
            f"model.feature_dim ({declared_dim!r}) does not match model.x_mean length ({feature_dim})"
        )

    x_scale = _as_finite_vector(model["x_scale"], "model.x_scale", expected_len=feature_dim)
    if np.any(x_scale <= 0.0):
        raise ValueError("model.x_scale entries must be strictly positive")

    raw_weights = model["weights"]
    if not isinstance(raw_weights, list) or len(raw_weights) != feature_dim:
        raise ValueError(f"model.weights must have shape ({feature_dim}, 2)")
    weights = np.vstack(
        [_as_finite_vector(row, f"model.weights[{i}]", expected_len=2) for i, row in enumerate(raw_weights)]
    )
    bias = _as_finite_vector(model["bias"], "model.bias", expected_len=2)

    x_vec = _as_finite_vector(x, "x", expected_len=feature_dim)
    z = (x_vec - x_mean) / x_scale
    if "z_limit" in model:
        limit = float(model["z_limit"])
        if not math.isfinite(limit) or limit <= 0:
            raise ValueError("Invalid feature limit")
        z = np.clip(z, -limit, limit)
    y_hat = z @ weights + bias
    return [float(y_hat[0]), float(y_hat[1])]
