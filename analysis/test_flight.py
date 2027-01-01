"""Run from the repository root with python analysis/test_flight.py."""
import unittest
import numpy as np
from flight import BALL_R, choose_paths, refine_lateral, refine_subarc, refit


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


class SubarcRefinement(unittest.TestCase):
    def setUp(self):
        # Camera at (0, 2, 18) looking along -z (camera +z = world -z, camera +y = world -y).
        r1 = np.array([1.0, 0.0, 0.0])
        r2 = np.array([0.0, -1.0, 0.0])
        r3 = np.array([0.0, 0.0, -1.0])
        t = np.array([0.0, 2.0, 18.0])
        self.cams = {i: (1.5, r1, r2, r3, t) for i in range(1, 41)}

    def _obs_from_warp(self, sub, dt_peak=0.0, dy_peak=0.0, n_frames=16, t_lo=0.05, t_hi=0.95):
        ta, tb = sub[0][0], sub[-1][0]
        obs = []
        for idx, u in enumerate(np.linspace(t_lo, t_hi, n_frames), 1):
            t_raw = ta + u * (tb - ta)
            sv = 4.0 * u * (1.0 - u)
            pos = refit.sample_model_js(sub, float(np.clip(t_raw + dt_peak * sv, ta, tb)))[0]
            pos = np.array([pos[0], max(BALL_R, pos[1] + dy_peak * sv), pos[2]])
            obs.append((idx, t_raw, refit.project_px(self.cams[idx], pos)))
        return obs

    def test_recovers_bounded_height_and_temporal_correction_with_fixed_endpoints(self):
        sub = [[0.0, -1.0, 10.0, 1.0], [1.0, 1.0, -10.0, BALL_R]]
        obs = self._obs_from_warp(sub, dt_peak=.015, dy_peak=-.15)
        refined = refine_subarc(sub, obs, self.cams, modes=('t', 'y', 'ty'), reg=1.0)
        self.assertEqual(refined[0], sub[0])
        self.assertEqual(refined[-1], sub[-1])
        self.assertGreater(len(refined), 2)
        base_err = np.mean([np.linalg.norm(refit.project_px(self.cams[f], refit.sample_model_js(sub, t)[0]) - q) for f, t, q in obs])
        new_err = np.mean([np.linalg.norm(refit.project_px(self.cams[f], refit.sample_model_js(refined, t)[0]) - q) for f, t, q in obs])
        self.assertLess(new_err, base_err * 0.35)
        self.assertTrue(all(p[3] >= BALL_R for p in refined))
        xs = [p[1] for p in refined]
        self.assertLessEqual(sum(abs(a - b) for a, b in zip(xs, xs[1:])) - abs(xs[-1] - xs[0]), .02)

    def test_rejects_narrow_span_and_single_outlier(self):
        sub = [[0.0, -1.0, 10.0, 1.0], [1.0, 1.0, -10.0, BALL_R]]
        narrow_obs = self._obs_from_warp(sub, dy_peak=-.15, n_frames=12, t_lo=0.05, t_hi=0.45)
        self.assertEqual(refine_subarc(sub, narrow_obs, self.cams), sub)

        outlier_obs = self._obs_from_warp(sub, dt_peak=0.0, dy_peak=0.0, n_frames=14)
        f, t, q = outlier_obs[7]
        outlier_obs[7] = (f, t, q + np.array([0.0, 12.0]))
        self.assertEqual(refine_subarc(sub, outlier_obs, self.cams), sub)

    def test_choose_paths_fixes_contacts_and_bounces_without_sideways_darts(self):
        from flight import HIT_ANCHORS
        t0, t1 = HIT_ANCHORS[0][0], HIT_ANCHORS[1][0]
        tb = 0.5 * (t0 + t1)
        tm = 0.5 * (t0 + tb)
        old = [
            [5.0, 0.0, 8.0, 5.0],
            [6.2, 0.5, -8.0, BALL_R],
            [t0, 1.0, -11.0, 1.2],
            [tm, 0.0, -1.0, 1.8],
            [tb, -1.0, 7.0, BALL_R],
            [t1, -1.5, 11.0, 1.0],
        ]
        # Rest of HIT_ANCHORS after t1: keep short dummy contacts matching remaining HIT_ANCHORS
        for ht, _, _ in HIT_ANCHORS[2:]:
            old.append([ht, -1.5, 11.0, 1.0])
        old.append([58.44, -1.5, 11.0, 1.0])
        sub = [old[2], old[3], old[4]]
        obs = []
        for idx, u in enumerate(np.linspace(0.08, 0.92, 16), 1):
            t_raw = t0 + u * (tb - t0)
            sv = 4.0 * u * (1.0 - u)
            pos = refit.sample_model_js(sub, t_raw)[0]
            pos = np.array([pos[0], max(BALL_R, pos[1] - 0.12 * sv), pos[2]])
            obs.append((idx, t_raw, refit.project_px(self.cams[idx], pos)))
        out = choose_paths(old, old, obs, self.cams)
        for anchor in [old[0], old[1], old[2], old[4], old[5]]:
            self.assertIn(anchor, out)
        xs = [p[1] for p in out if t0 <= p[0] <= t1]
        self.assertLessEqual(sum(abs(a - b) for a, b in zip(xs, xs[1:])) - abs(xs[-1] - xs[0]), .02)


if __name__ == '__main__':
    unittest.main()
