import unittest

import numpy as np
from affine import Affine

from banana_insar.common import bias_corrected_floor, bias_corrected_looks, effective_looks, multilook
from banana_insar.events import Parameters, classify, objects, runs


def synthetic_stack(seed=0, n=60, size=60, floor=0.3, noise=0.03):
    rng = np.random.default_rng(seed)
    stack = floor + noise * rng.standard_normal((n, size, size))
    stack[20:32, 10:30, 10:30] += 0.35
    stack[:, 40:50, 40:50] += 0.4
    times = np.arange(n) * 6.0 + 3
    return np.clip(stack, 0, 1).astype("float32"), times


class TestEvents(unittest.TestCase):
    def test_runs(self):
        self.assertEqual(runs(np.array([0, 1, 1, 0, 1, 0, 1, 1, 1], bool)), [(1, 2), (4, 4), (6, 8)])

    def test_detects_synthetic_event(self):
        stack, times = synthetic_stack()
        mask = np.ones(stack.shape[1:], bool)
        result = classify(stack, times, mask, 20.0, 0.3, Parameters())
        self.assertTrue((result["label"][12:28, 12:28] == 1).all())
        self.assertTrue((result["label"][42:48, 42:48] == 2).all())
        self.assertLess((result["label"][:8, :8] != 0).mean(), 0.05)
        found = objects(result, times, Affine(20, 0, 0, 0, -20, 0), 1.0)
        largest = max(found, key=lambda e: e["area_ha"])
        self.assertAlmostEqual(largest["area_ha"], 16.0, delta=3.0)
        self.assertEqual(largest["start"][:7], "2025-05")

    def test_threshold_increases_with_k(self):
        stack, times = synthetic_stack()
        mask = np.ones(stack.shape[1:], bool)
        low = classify(stack, times, mask, 20.0, 0.3, Parameters(k_sigma=2))["threshold"]
        high = classify(stack, times, mask, 20.0, 0.3, Parameters(k_sigma=4))["threshold"]
        self.assertGreater(high, low)


class TestCoherence(unittest.TestCase):
    def test_noise_floor_of_independent_samples(self):
        rng = np.random.default_rng(1)
        s1 = rng.standard_normal((400, 400)) + 1j * rng.standard_normal((400, 400))
        s2 = rng.standard_normal((400, 400)) + 1j * rng.standard_normal((400, 400))
        looks = (8, 8)
        g = np.abs(multilook(s1 * np.conj(s2), looks)) / np.sqrt(
            multilook(np.abs(s1) ** 2, looks) * multilook(np.abs(s2) ** 2, looks))
        self.assertAlmostEqual(effective_looks(g.mean()), 64, delta=8)

    def test_bias_corrections(self):
        self.assertEqual(float(bias_corrected_floor(0.2, 0.3)), 0.0)
        self.assertAlmostEqual(float(bias_corrected_floor(0.5, 0.3)), 0.4)
        self.assertAlmostEqual(float(bias_corrected_looks(1.0, 10)), 1.0)


if __name__ == "__main__":
    unittest.main()
