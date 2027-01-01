import unittest
import numpy as np
from paired.egohumans import orientations, Parts
from pathlib import Path
from tempfile import TemporaryDirectory


class CameraTests(unittest.TestCase):
    def test_relative_yaw_pitch_ignore_world_position_and_heading(self):
        def rotation(x,y):
            a,b = np.cos(x),np.sin(x)
            c,d = np.cos(y),np.sin(y)
            return np.array([[c,0,d],[0,1,0],[-d,0,c]]) @ np.array([[1,0,0],[0,a,-b],[0,b,a]])
        poses=np.tile(np.eye(4),(3,1,1))
        poses[:, :3, :3] = rotation(.1,-.7) @ np.array(
            [rotation(0,0),rotation(.2,.35),rotation(-.1,-.3)])
        poses[1, :3, 3] = [2,4,-1]
        np.testing.assert_allclose(orientations(poses),[[0,0],[.35,.2],[-.3,-.1]],atol=1e-9)
        poses[0,0,0]=np.nan
        with self.assertRaises(ValueError):
            orientations(poses)

    def test_stream_crosses_chunk_boundary(self):
        with TemporaryDirectory() as d:
            paths=[Path(d)/str(i) for i in range(3)]
            for path, content in zip(paths,[b'abc',b'',b'de']):
                path.write_bytes(content)
            source=Parts(paths)
            self.assertEqual(b''.join(iter(lambda:source.read(2),b'')),b'abcde')
            source.close()

    def test_nearly_constant_feature_has_bounded_leverage_at_inference(self):
        from paired.model import predict
        model = dict(feature_dim=1,x_mean=[0],x_scale=[1e-7],
                     weights=[[.01,-.01]],bias=[0,0],z_limit=3)
        np.testing.assert_allclose(predict(model,[10]),[.03,-.03])
        np.testing.assert_allclose(predict(model,[-10]),[-.03,.03])
