"""Run from the repository root with python analysis/test_flight.py."""
import unittest
import numpy as np
from flight import refine_lateral, refit


class LateralFit(unittest.TestCase):
    def setUp(self):
        self.path = [[0, 0, 0, 1], [.5, 1, 0, 1], [1, 2, 0, 1]]
        self.cams = {i: (1, *np.eye(3), np.array([0, 0, 10])) for i in range(1, 21)}

    def fit(self, offset):
        obs = []
        for i, cam in self.cams.items():
            t = i / 21
            xyz = refit.sample_model_js(self.path, t)[0]
            xyz[0] += offset(i) * (1 - abs(2*t-1))
            obs.append((i, t, refit.project_px(cam, xyz)))
        return refine_lateral(self.path, obs, self.cams)

    def test_preserves_impacts_and_recovers_known_offset(self):
        result = self.fit(lambda i: .04)
        self.assertEqual(result[::2], self.path[::2])
        self.assertAlmostEqual(result[1][1], 1.04)
        self.assertEqual(result[1][2:], self.path[1][2:])

    def test_rejects_conflicting_frames_and_isolated_outlier(self):
        self.assertEqual(self.fit(lambda i: (-1)**i * .05), self.path)
        self.assertEqual(self.fit(lambda i: .5 if i == 10 else 0), self.path)


if __name__ == '__main__':
    unittest.main()
