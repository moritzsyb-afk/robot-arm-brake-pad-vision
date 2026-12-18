"""Numerical contracts for per-comparison reuse (no cross-frame cache)."""
import unittest
from unittest.mock import patch

import numpy as np

import core


class ComparisonReuseTests(unittest.TestCase):
    def test_lbp_reused_support_matches_original_for_sizes_and_holes(self):
        rng = np.random.default_rng(607)
        for shape in ((1, 1), (2, 8), (3, 3), (32, 43), (256, 256)):
            for density in (0.0, 0.6, 1.0):
                gray = rng.integers(0, 256, shape, dtype=np.uint8)
                valid = rng.random(shape) < density
                with self.subTest(shape=shape, density=density):
                    expected = core._lbp_histogram(gray, valid)
                    actual = core._cached_lbp_histogram(
                        {"gray": gray}, valid, support=core._lbp_support(valid)
                    )
                    np.testing.assert_array_equal(actual, expected)

    def test_lab_reuse_is_exact_and_reduces_histogram_work(self):
        rng = np.random.default_rng(608)
        shape = (64, 64)
        features = []
        for _ in range(2):
            features.append(core.feature_planes({
                "color": rng.integers(0, 256, (*shape, 3), dtype=np.uint8),
                "depth": rng.uniform(760, 800, shape).astype(np.float32),
                "mask": np.full(shape, 255, np.uint8),
            }))
        template, candidate = features
        for density in (0.0, 0.02, 0.7, 1.0):
            valid = rng.random(shape) < density
            scores = core._lab_histogram_scores(template, candidate, valid)
            expected = core._dense_global_appearance_similarity(
                template, candidate, valid, 0.93
            )
            actual = core._dense_global_appearance_similarity(
                template, candidate, valid, 0.93, lab_scores=scores
            )
            self.assertEqual(actual, expected)
        with patch.object(core, "_masked_histogram", wraps=core._masked_histogram) as hist:
            core.compare_features(template, candidate, np.ones(shape, np.uint8), 1.0)
        # Six Lab histograms plus two magnitude and two depth histograms.
        self.assertEqual(hist.call_count, 10)

    def test_missing_lab_channels_keep_fallback(self):
        shape = (32, 32)
        valid = np.ones(shape, bool)
        features = {"depth_valid": valid, "depth_rel": np.zeros(shape, np.float32)}
        self.assertIsNone(core._lab_histogram_scores(features, features, valid))
        self.assertIsNone(core._dense_global_appearance_similarity(features, features, valid, 0.9))


if __name__ == "__main__":
    unittest.main()
