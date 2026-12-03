"""Paired tests: bootstrap/Wilcoxon on users, sign test on seeds, Holm correction."""

import unittest

import numpy as np

from steamrec.evaluation.paired import holm, paired_seeds, paired_users


class PairedTests(unittest.TestCase):
    def test_identical_models_have_no_difference(self):
        a = np.random.default_rng(0).random(500)
        result = paired_users(a, a.copy(), n_boot=200)
        self.assertEqual(result["mean_difference"], 0.0)
        self.assertEqual((result["wins_a"], result["wins_b"], result["ties"]), (0, 0, 500))
        self.assertEqual(result["wilcoxon_pvalue"], 1.0)

    def test_consistent_gain_is_detected_and_signed(self):
        rng = np.random.default_rng(1)
        a = rng.random(2000)
        b = a + 0.01 + rng.normal(0, 0.01, 2000)
        result = paired_users(a, b, n_boot=300)
        low, high = result["bootstrap_ci"]
        self.assertLess(low, 0.01)
        self.assertGreater(high, 0.01)
        self.assertGreater(low, 0)
        self.assertLess(result["wilcoxon_pvalue"], 1e-10)
        self.assertGreater(result["wins_b"], result["wins_a"])
        reverse = paired_users(b, a, n_boot=300)
        self.assertAlmostEqual(reverse["mean_difference"], -result["mean_difference"])

    def test_shapes_are_checked(self):
        with self.assertRaises(ValueError):
            paired_users([1, 2, 3], [1, 2])

    def test_seed_sign_test(self):
        result = paired_seeds([0.1, 0.2, 0.3], [0.2, 0.3, 0.4])
        self.assertEqual((result["wins_b"], result["wins_a"]), (3, 0))
        self.assertAlmostEqual(result["sign_test_pvalue"], 0.25)
        self.assertAlmostEqual(result["mean_difference"], 0.1)
        five = paired_seeds([0] * 5, [1, 2, 1, 3, 1])
        self.assertAlmostEqual(five["sign_test_pvalue"], 0.0625)

    def test_holm(self):
        np.testing.assert_allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
        np.testing.assert_allclose(holm([0.2, 0.9]), [0.4, 0.9])
        np.testing.assert_allclose(holm([0.5, 0.9]), [1.0, 1.0])


if __name__ == "__main__":
    unittest.main()
