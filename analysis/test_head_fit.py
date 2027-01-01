import unittest
import numpy as np
from head_fit import on_ray, fit
from refit import project_px


class HeadTests(unittest.TestCase):
    def test_head_projects_back_to_original_pixel(self):
        camera = (1.2, *np.eye(3), np.array([.2,-2,12]))
        pt = np.array([1.1,1.72,4])
        np.testing.assert_allclose(on_ray(camera,project_px(camera,pt),pt[2]), pt[:2])

    def test_constant_velocity_through_missing_samples(self):
        path = np.column_stack([np.arange(20)*.06,np.full(20,1.6)])
        valid = np.ones(20,dtype=bool)
        valid[6:10] = False
        inputs = path.copy()
        inputs[~valid] = 1000
        np.testing.assert_allclose(fit(inputs,valid),path,atol=1e-8)


if __name__ == '__main__':
    unittest.main()
