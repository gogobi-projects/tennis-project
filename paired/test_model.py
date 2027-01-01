"""Behavioral tests for paired/model.py using synthetic sessions."""

from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from paired.model import predict, train


def _write_session_file(
    directory: Path,
    filename: str,
    *,
    session: str,
    side: str = "near",
    source: str = "synthetic",
    rows: list[dict],
) -> Path:
    path = directory / filename
    payload = {
        "session": session,
        "side": side,
        "source": source,
        "rows": rows,
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _make_linear_rows(
    rng: np.random.Generator,
    n_rows: int,
    weights: np.ndarray,
    bias: np.ndarray,
    *,
    noise_std: float = 0.002,
    include_constant_col: bool = False,
) -> list[dict]:
    # Mix feature scales to verify per-fold standardization handles heterogeneous units.
    scales = np.array([200.0, 0.5, 50.0, 1.0, 10.0], dtype=np.float64)
    X_core = rng.normal(size=(n_rows, len(scales))) * scales
    if include_constant_col:
        X = np.hstack([X_core, np.full((n_rows, 1), 7.5)])
    else:
        X = X_core

    Y = (X_core / scales) @ weights + bias + rng.normal(scale=noise_std, size=(n_rows, 2))
    # Force first synced frame relative convention on row 0 when needed by shifting around mean-zero
    rows = []
    for i in range(n_rows):
        rows.append(
            {
                "t": float(i) * 0.04,
                "x": [float(v) for v in X[i]],
                "y": [float(Y[i, 0]), float(Y[i, 1])],
            }
        )
    return rows


class PairedModelTests(unittest.TestCase):
    def test_trains_evaluates_vs_stationary_and_predicts_roundtrip(self):
        rng = np.random.default_rng(42)
        true_w = np.array(
            [
                [0.18, -0.05],
                [-0.12, 0.14],
                [0.07, 0.09],
                [0.15, -0.11],
                [-0.04, 0.06],
            ],
            dtype=np.float64,
        )
        true_b = np.array([0.02, -0.01], dtype=np.float64)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            paths = [
                _write_session_file(
                    tmp_dir,
                    f"s{i}.json",
                    session=f"session_{i}",
                    side="near",
                    source="synthetic",
                    rows=_make_linear_rows(
                        rng, 40, true_w, true_b, noise_std=0.002, include_constant_col=True
                    ),
                )
                for i in range(3)
            ]
            out_path = tmp_dir / "nested" / "model.json"

            returned = train(paths, out_path, allow_synthetic=True)
            self.assertTrue(out_path.is_file())
            loaded = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(loaded["side"], "near")
            self.assertEqual(loaded["feature_dim"], 6)
            self.assertEqual(loaded["sessions"], ["session_0", "session_1", "session_2"])
            self.assertEqual(returned["metrics"], loaded["metrics"])

            metrics = loaded["metrics"]
            self.assertEqual(metrics["evaluation"], "leave_one_session_out")
            self.assertEqual(metrics["n_sessions"], 3)
            self.assertEqual(metrics["n_rows"], 120)
            self.assertTrue(metrics["vs_stationary"]["beats_stationary"])
            self.assertEqual(metrics["vs_stationary"]["sessions_beating_stationary"], 3)
            self.assertLess(metrics["model"]["rmse"], 0.01)
            self.assertGreater(metrics["stationary_baseline"]["rmse"], 0.1)

            # Predict on a fresh synthetic feature vector and check accuracy against ground truth.
            test_unit = np.array([1.2, -0.8, 0.4, -1.5, 0.7], dtype=np.float64)
            scales = np.array([200.0, 0.5, 50.0, 1.0, 10.0], dtype=np.float64)
            test_x = [float(v) for v in (test_unit * scales)] + [7.5]
            expected_y = test_unit @ true_w + true_b

            pred = predict(loaded, test_x)
            self.assertIsInstance(pred, list)
            self.assertEqual(len(pred), 2)
            self.assertAlmostEqual(pred[0], float(expected_y[0]), delta=0.01)
            self.assertAlmostEqual(pred[1], float(expected_y[1]), delta=0.01)

            # Also verify ndarray input works identically.
            self.assertEqual(predict(loaded, np.asarray(test_x)), pred)

    def test_rejects_synthetic_by_default_and_allows_when_opted_in(self):
        rng = np.random.default_rng(7)
        true_w = np.ones((5, 2), dtype=np.float64) * 0.1
        true_b = np.zeros(2, dtype=np.float64)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            p_real = _write_session_file(
                tmp_dir,
                "real.json",
                session="s_real",
                side="far",
                source="real",
                rows=_make_linear_rows(rng, 20, true_w, true_b),
            )
            p_synth = _write_session_file(
                tmp_dir,
                "synth.json",
                session="s_synth",
                side="far",
                source="synthetic",
                rows=_make_linear_rows(rng, 20, true_w, true_b),
            )
            out_path = tmp_dir / "model.json"

            with self.assertRaises(ValueError):
                train([p_real, p_synth], out_path)
            self.assertFalse(out_path.exists())

            model = train([p_real, p_synth], out_path, allow_synthetic=True)
            self.assertTrue(out_path.is_file())
            self.assertEqual(model["sources"], ["real", "synthetic"])
            self.assertTrue(model["allow_synthetic"])

    def test_prevents_cross_session_leakage(self):
        rng = np.random.default_rng(123)
        true_w = np.array(
            [
                [0.2, 0.05],
                [-0.1, 0.2],
                [0.05, -0.15],
                [0.12, 0.08],
                [-0.08, -0.04],
            ],
            dtype=np.float64,
        )
        true_b = np.array([-0.03, 0.04], dtype=np.float64)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            p0 = _write_session_file(
                tmp_dir,
                "s0.json",
                session="s0",
                source="real",
                rows=_make_linear_rows(rng, 25, true_w, true_b, noise_std=0.01),
            )
            p1 = _write_session_file(
                tmp_dir,
                "s1.json",
                session="s1",
                source="real",
                rows=_make_linear_rows(rng, 25, true_w, true_b, noise_std=0.01),
            )
            # Held-out session s2 has large shift and different distribution.
            s2_rows = _make_linear_rows(rng, 30, true_w * -1.5, true_b + 0.5, noise_std=0.05)
            p2 = _write_session_file(
                tmp_dir,
                "s2.json",
                session="s2",
                source="real",
                rows=s2_rows,
            )

            model_01 = train([p0, p1], tmp_dir / "m01.json")
            model_012 = train([p0, p1, p2], tmp_dir / "m012.json")

            # Fold evaluation on s2 inside model_012 must match predicting s2 with model_01
            # trained strictly on [s0, s1], proving zero leakage from s2 into fold s2.
            preds_s2 = np.asarray([predict(model_01, r["x"]) for r in s2_rows], dtype=np.float64)
            true_s2 = np.asarray([r["y"] for r in s2_rows], dtype=np.float64)
            expected_mse = float(np.mean((preds_s2 - true_s2) ** 2))
            expected_rmse = math.sqrt(expected_mse)

            per_s2 = next(item for item in model_012["metrics"]["per_session"] if item["session"] == "s2")
            self.assertAlmostEqual(per_s2["model"]["mse"], expected_mse, places=12)
            self.assertAlmostEqual(per_s2["model"]["rmse"], expected_rmse, places=12)

    def test_groups_multiple_files_by_session_without_within_session_leakage(self):
        rng = np.random.default_rng(99)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            # Two files share session "alpha" with constant target +0.25 and a session-id feature;
            # session "beta" has constant target -0.25. Grouping by session must hold out both alpha files together.
            alpha_a = [
                {"t": float(i) * 0.04, "x": [1.0, float(rng.normal())], "y": [0.25, -0.10]}
                for i in range(10)
            ]
            alpha_b = [
                {"t": float(i + 10) * 0.04, "x": [1.0, float(rng.normal())], "y": [0.25, -0.10]}
                for i in range(10)
            ]
            beta = [
                {"t": float(i) * 0.04, "x": [-1.0, float(rng.normal())], "y": [-0.25, 0.10]}
                for i in range(20)
            ]

            p_aa = _write_session_file(tmp_dir, "aa.json", session="alpha", source="real", rows=alpha_a)
            p_ab = _write_session_file(tmp_dir, "ab.json", session="alpha", source="real", rows=alpha_b)
            p_b = _write_session_file(tmp_dir, "b.json", session="beta", source="real", rows=beta)

            model = train([p_aa, p_ab, p_b], tmp_dir / "grouped.json")
            self.assertEqual(model["metrics"]["n_sessions"], 2)
            alpha_eval = next(
                item for item in model["metrics"]["per_session"] if item["session"] == "alpha"
            )
            self.assertEqual(alpha_eval["n_rows"], 20)
            # Trained only on beta (mean [-0.25, 0.10]), alpha ([0.25, -0.10]) cannot be predicted accurately.
            self.assertGreater(alpha_eval["model"]["rmse"], 0.25)

    def test_two_session_and_high_dim_and_zero_target_edge_cases(self):
        rng = np.random.default_rng(5)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            # High-dimensional D=16 > N_train=8 per session
            w_hd = rng.normal(scale=0.05, size=(16, 2))
            p0 = _write_session_file(
                tmp_dir,
                "hd0.json",
                session="hd0",
                source="synthetic",
                rows=[
                    {
                        "t": float(i) * 0.04,
                        "x": (x := rng.normal(size=16)).tolist(),
                        "y": (x @ w_hd).tolist(),
                    }
                    for i in range(8)
                ],
            )
            p1 = _write_session_file(
                tmp_dir,
                "hd1.json",
                session="hd1",
                source="synthetic",
                rows=[
                    {
                        "t": float(i) * 0.04,
                        "x": (x := rng.normal(size=16)).tolist(),
                        "y": (x @ w_hd).tolist(),
                    }
                    for i in range(8)
                ],
            )
            hd_model = train([p0, p1], tmp_dir / "hd.json", allow_synthetic=True)
            self.assertTrue(hd_model["metrics"]["vs_stationary"]["beats_stationary"])

            # Stationary target y == [0, 0] everywhere should not divide by zero.
            z0 = _write_session_file(
                tmp_dir,
                "z0.json",
                session="z0",
                source="real",
                rows=[{"t": float(i), "x": [float(i), 1.0], "y": [0.0, 0.0]} for i in range(6)],
            )
            z1 = _write_session_file(
                tmp_dir,
                "z1.json",
                session="z1",
                source="real",
                rows=[{"t": float(i), "x": [float(i), 2.0], "y": [0.0, 0.0]} for i in range(6)],
            )
            z_model = train([z0, z1], tmp_dir / "zero.json")
            self.assertEqual(z_model["metrics"]["stationary_baseline"]["mse"], 0.0)
            self.assertFalse(z_model["metrics"]["vs_stationary"]["beats_stationary"])

    def test_validates_side_session_count_and_bad_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            rows_a = [{"t": 0.0, "x": [1.0, 2.0], "y": [0.0, 0.0]}, {"t": 0.04, "x": [2.0, 3.0], "y": [0.1, -0.1]}]
            rows_b = [{"t": 0.0, "x": [1.5, 2.5], "y": [0.0, 0.0]}, {"t": 0.04, "x": [2.5, 3.5], "y": [0.1, -0.1]}]

            near_1 = _write_session_file(tmp_dir, "near1.json", session="s1", side="near", source="real", rows=rows_a)
            near_1_dup_session = _write_session_file(
                tmp_dir, "near1b.json", session="s1", side="near", source="real", rows=rows_b
            )
            far_2 = _write_session_file(tmp_dir, "far2.json", session="s2", side="far", source="real", rows=rows_b)
            bad_dim = _write_session_file(
                tmp_dir,
                "bad_dim.json",
                session="s3",
                side="near",
                source="real",
                rows=[{"t": 0.0, "x": [1.0, 2.0, 3.0], "y": [0.0, 0.0]}],
            )
            bad_side = _write_session_file(
                tmp_dir, "bad_side.json", session="s4", side="left", source="real", rows=rows_a
            )
            bad_source = _write_session_file(
                tmp_dir, "bad_src.json", session="s5", side="near", source="sim", rows=rows_a
            )
            empty_rows = _write_session_file(
                tmp_dir, "empty.json", session="s6", side="near", source="real", rows=[]
            )

            out = tmp_dir / "out.json"
            with self.assertRaises(ValueError):
                train([near_1], out)
            with self.assertRaises(ValueError):
                train([near_1, near_1_dup_session], out)
            with self.assertRaises(ValueError):
                train([near_1, far_2], out)
            with self.assertRaises(ValueError):
                train([near_1, bad_dim], out)
            with self.assertRaises(ValueError):
                train([near_1, bad_side], out)
            with self.assertRaises(ValueError):
                train([near_1, bad_source], out)
            with self.assertRaises(ValueError):
                train([near_1, empty_rows], out)
            with self.assertRaises(ValueError):
                train(str(near_1), out)
            with self.assertRaises(ValueError):
                train([near_1, near_1], out)

    def test_predict_validates_model_and_feature_vector(self):
        valid_model = {
            "feature_dim": 2,
            "x_mean": [0.0, 0.0],
            "x_scale": [1.0, 1.0],
            "weights": [[0.5, -0.5], [0.25, 0.25]],
            "bias": [0.1, -0.1],
        }
        self.assertEqual(predict(valid_model, [2.0, 4.0]), [2.1, -0.1])

        for bad_x in ([1.0], [1.0, 2.0, 3.0], [[1.0, 2.0]], [True, False], [math.nan, 0.0], "12"):
            with self.assertRaises(ValueError):
                predict(valid_model, bad_x)  # type: ignore[arg-type]

        with self.assertRaises(ValueError):
            predict({"x_mean": [0.0]}, [1.0])


if __name__ == "__main__":
    unittest.main()
