"""Numerical regression tests for stage-B comparison metrics."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from mlip_compare_lib.metrics import (compute_metrics, macro_metrics, paired_bootstrap,
                                    pooled_metrics, structure_bootstrap, summarize_seeds)

try:
    from sklearn.metrics import r2_score
except ImportError:
    r2_score = None


class MetricTests(unittest.TestCase):
    @unittest.skipIf(r2_score is None, "scikit-learn unavailable in this interpreter")
    def test_r2_agrees_with_sklearn_and_is_not_squared_correlation(self):
        reference = np.array([0.0, 1.0, 2.0, 3.0])
        prediction = reference + 3
        result = compute_metrics(reference, prediction)
        self.assertAlmostEqual(result["R2"], r2_score(reference, prediction))
        self.assertLess(result["R2"], 0)
        self.assertAlmostEqual(result["RMSE"], 3.0)
        self.assertAlmostEqual(result["MAE"], 3.0)
        self.assertAlmostEqual(result["mean_err"], 3.0)
        self.assertAlmostEqual(result["max_err"], 3.0)
        self.assertAlmostEqual(result["offset_corrected_RMSE"], 0.0)
        self.assertAlmostEqual(result["test_std"], np.std(reference, ddof=0))

    def test_constant_or_single_reference_has_explicitly_undefined_r2(self):
        self.assertIsNone(compute_metrics([1, 1], [1, 2])["R2"])
        self.assertIsNone(compute_metrics([1, 1], [1, 2])["rmse_over_std"])
        self.assertIsNone(compute_metrics([1], [1])["R2"])

    def test_nonfinite_empty_and_wrong_shape_are_not_silently_discarded(self):
        for ref, pred in (([0, np.nan], [1, 2]), ([0, 1], [np.inf, 1]),
                          ([], []), ([[0, 1]], [0, 1]), ([1e308], [-1e308])):
            with self.subTest(ref=ref, pred=pred), self.assertRaises(ValueError):
                compute_metrics(ref, pred)

    def test_pooled_uses_values_and_macro_weights_subsets_equally(self):
        a = pooled_metrics({"x": [0], "y": [1]}, {"x": [1], "y": [2]})
        b = pooled_metrics({"z": [0] * 10, "w": [1] * 10},
                           {"z": [3] * 10, "w": [4] * 10})
        macro = macro_metrics({"a": a, "b": b})
        self.assertAlmostEqual(macro["RMSE"], 2.0)
        self.assertEqual(macro["n_subsets"], 2)
        self.assertEqual(macro["n_structs"], 4)
        self.assertEqual(macro["n_values"], 22)
        b["R2"] = None
        macro = macro_metrics({"a": a, "b": b})
        self.assertIsNone(macro["R2"])
        self.assertEqual(macro["n_undefined"]["R2"], 1)

    def test_bootstrap_resamples_whole_structures_with_fixed_seed(self):
        ref = {"a": [0], "b": [0] * 9}
        pred = {"a": [0], "b": [2] * 9}
        got = structure_bootstrap(ref, pred, n_resamples=200, seed=42)
        self.assertEqual(got, structure_bootstrap(ref, pred, n_resamples=200, seed=42))
        self.assertAlmostEqual(got["estimate"]["RMSE"], np.sqrt(3.6))
        rng = np.random.default_rng(42)
        possible = []
        for _ in range(200):
            idx = rng.integers(0, 2, size=2)
            n_b = int(np.sum(idx == 1))
            possible.append(np.sqrt((n_b * 9 * 4) / ((2 - n_b) + n_b * 9)))
        low, high = np.quantile(possible, [0.025, 0.975])
        ci = got["intervals"]["RMSE"]
        self.assertAlmostEqual(ci["low"], low)
        self.assertAlmostEqual(ci["high"], high)
        self.assertEqual(ci["n_valid"], 200)
        self.assertIsNone(got["intervals"]["R2"]["low"])
        self.assertEqual(got["intervals"]["R2"]["n_undefined"], 200)

    def test_pairing_requires_matching_structures_and_is_reproducible(self):
        ref = {str(i): [float(i), i + 0.5] for i in range(10)}
        a = {k: np.asarray(v) + 1 for k, v in ref.items()}
        b = {k: np.asarray(v) + 2 for k, v in ref.items()}
        result = paired_bootstrap(ref, a, b, n_resamples=100, seed=7)
        self.assertEqual(result, paired_bootstrap(ref, a, b, n_resamples=100, seed=7))
        self.assertAlmostEqual(result["metrics"]["RMSE"]["difference_a_minus_b"], -1)
        self.assertAlmostEqual(result["metrics"]["RMSE"]["low"], -1)
        self.assertFalse(result["metrics"]["RMSE"]["contains_zero"])
        with self.assertRaises(ValueError):
            paired_bootstrap(ref, a, {"missing": [0]}, n_resamples=5)

    def test_seed_summary_requires_known_seeds_and_three_for_std(self):
        two = summarize_seeds({0: 1, 1: 3})
        self.assertEqual((two["mean"], two["min"], two["max"]), (2, 1, 3))
        self.assertIsNone(two["std"])
        self.assertTrue(two["insufficient_seeds"])
        three = summarize_seeds({0: 1, 1: 2, 2: 3})
        self.assertAlmostEqual(three["std"], 1)
        self.assertFalse(three["insufficient_seeds"])
        with self.assertRaises(ValueError):
            summarize_seeds({None: 0.5})

    def test_group_keys_and_resampling_configuration_are_strict(self):
        with self.assertRaises(ValueError):
            pooled_metrics({"a": [1]}, {"b": [1]})
        with self.assertRaises(ValueError):
            structure_bootstrap({"a": [1]}, {"a": [1]}, n_resamples=0)
        with self.assertRaises(ValueError):
            structure_bootstrap({"a": [1]}, {"a": [1]}, seed=-1)

    def test_single_structure_cannot_generate_a_pseudo_precise_ci(self):
        reference = {"only": [0, 1, 2]}
        a, b = {"only": [1, 2, 3]}, {"only": [2, 3, 4]}
        result = structure_bootstrap(reference, a, n_resamples=100)
        self.assertEqual(result["n_draws_evaluated"], 0)
        self.assertIsNone(result["intervals"]["RMSE"]["low"])
        paired = paired_bootstrap(reference, a, b, n_resamples=100)
        self.assertEqual(paired["n_draws_evaluated"], 0)
        self.assertIsNone(paired["metrics"]["RMSE"]["contains_zero"])
        self.assertAlmostEqual(paired["metrics"]["RMSE"]["difference_a_minus_b"], -1)


if __name__ == "__main__":
    unittest.main()
