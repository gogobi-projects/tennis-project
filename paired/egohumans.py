"""Import only tennis clips from the EgoHumans-300 multipart release."""
import argparse
import hashlib
import json
import re
import shutil
import tarfile
from pathlib import Path

import cv2
import numpy as np

DATASET = 'zmq232/egohumans300-clips-20261110'
FILES = {'ego.mp4', 'exo.mp4', 'manifest.json', 'cameras.npz', 'official_body_49frames.npz'}


class Parts:
    """Supply a sequential tar reader without creating a second 12 GB archive."""
    def __init__(self, parts):
        self.parts = iter(parts)
        self.current = None

    def read(self, n):
        while True:
            if self.current is None:
                part = next(self.parts, None)
                if part is None:
                    return b''
                self.current = part.open('rb')
            data = self.current.read(n)
            if data:
                return data
            self.close()

    def close(self):
        if self.current:
            self.current.close()
            self.current = None


def unpack(folder):
    parts = sorted(folder.glob('chunk_???_??'))
    if len(parts) != 25:
        raise ValueError('Expected all 25 parts of the EgoHumans-300 release')
    reader = Parts(parts)
    try:
        with tarfile.open(fileobj=reader, mode='r|gz', bufsize=1024*1024) as archive:
            for item in archive:
                path = Path(item.name)
                if not item.isfile() or len(path.parts) != 2 or path.name not in FILES:
                    continue
                if not re.fullmatch(r'egohumans_07_tennis_[a-zA-Z0-9_]+', path.parts[0]):
                    continue
                out = folder / path
                out.parent.mkdir(exist_ok=True)
                with archive.extractfile(item) as src, out.open('wb') as dst:
                    shutil.copyfileobj(src, dst)
    finally:
        reader.close()


def orientations(c2w):
    """Return rightward yaw and upward elevation from OpenCV camera-to-world poses."""
    rotations = c2w[:, :3, :3]
    if not np.isfinite(rotations).all() or not np.allclose(
            rotations.transpose(0, 2, 1) @ rotations, np.eye(3), atol=1e-3):
        raise ValueError('Invalid rotation matrices')
    rays = rotations[:, :, 2] @ rotations[0]
    x, y, z = rays.T
    return np.column_stack((np.arctan2(x, z), np.arctan2(-y, np.hypot(x, z))))


def inspect_clip(folder):
    info = json.loads((folder/'manifest.json').read_text())
    if info['axes'] != 'OpenCV_x_right_y_down_z_forward' or info['id'] != folder.name:
        raise ValueError(folder)
    hashes = {k+'.mp4': info['videos'][k]['sha256'] for k in ['exo','ego']}
    hashes['cameras.npz'] = info['geometry_sha256']
    for name, expected in hashes.items():
        with (folder/name).open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest() != expected:
                raise ValueError(folder/name)
    with np.load(folder/'cameras.npz') as z:
        if not np.array_equal(z['source_frame_ids'], info['source_frame_ids']):
            raise ValueError('Camera frame mismatch')
        y = orientations(z['ego_c2w'])
        # Distinguish courtside views from cameras behind either baseline.
        forward = z['ego_c2w'][:, :3, 2]
        viewing = z['exo_c2w'][:, :3, 2]
        alignment = np.sum(forward * viewing, axis=1)
    images = []
    for name in ('exo','ego'):
        cap = cv2.VideoCapture(str(folder/(name+'.mp4')))
        try:
            if int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != len(y):
                raise ValueError('Video length mismatch')
            cap.set(cv2.CAP_PROP_POS_FRAMES, len(y)//2)
            ok, frame = cap.read()
            if not ok:
                raise ValueError('Cannot decode '+name)
            images.append(cv2.resize(frame,(224 if name=='exo' else 128,128)))
        finally:
            cap.release()
    return dict(id=folder.name, session=info['source_family'], wearer=info['wearer'],
                camera=info['exo_camera'], alignment=float(np.median(alignment)),
                frames=info['source_frame_ids'], angles=y.tolist()), np.hstack(images)


def index(folder):
    clips, previews = [], []
    for path in sorted(folder.glob('egohumans_07_tennis_*')):
        row, preview = inspect_clip(path)
        cv2.putText(preview, f"{len(clips)} {row['camera']} {row['alignment']:.2f}",
                    (4,18), cv2.FONT_HERSHEY_SIMPLEX, .48, (0,255,255), 1)
        clips.append(row)
        previews.append(preview)
    if not clips:
        raise ValueError('No tennis clips')
    (folder/'index.json').write_text(json.dumps(clips,allow_nan=False))
    for i in range(0,len(clips),12):
        group = previews[i:i+12]
        group += [np.zeros_like(group[0])]*(-len(group)%3)
        cv2.imwrite(str(folder/f'views-{i}.jpg'),np.vstack(
            [np.hstack(group[j:j+3]) for j in range(0,len(group),3)]))
    print(len(clips), 'clips', len(set(c['session'] for c in clips)), 'takes')


def train_camera(folder):
    from paired.extract import broadcast_features
    from paired.model import train

    clips = json.loads((folder/'index.json').read_text())
    paths = []
    for clip in clips:
        # Keep frontal views of the far player. Never label a side camera as TV.
        if clip['alignment'] > -.7:
            continue
        path = folder / clip['id']
        rows = []
        cap = cv2.VideoCapture(str(path/'exo.mp4'))
        try:
            for frame_id, angles in zip(clip['frames'], clip['angles'], strict=True):
                ok, frame = cap.read()
                if not ok:
                    raise ValueError(f"Missing external frame {frame_id} in {path}")
                features = broadcast_features(frame, 'far')
                if features is not None:
                    rows.append(dict(t=frame_id/20, x=features, y=angles))
        finally:
            cap.release()
        if len(rows) < 2:
            continue
        sample = dict(session=clip['session'], side='far', source='real', rows=rows)
        dest = path/'samples.json'
        dest.write_text(json.dumps(sample,allow_nan=False))
        paths.append(dest)
    model = train(paths,folder/'far-model.json')
    metrics = model['metrics']
    print(len(paths),'frontal clips,',metrics['n_rows'],'samples')
    for run in [metrics, *metrics['per_session']]:
        print(run.get('session','overall'), 'angular RMSE in degrees, stationary vs trained:',
              *(round(float(np.degrees(run[k]['angular_rmse'])),2)
                for k in ('stationary_baseline','model')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--unpack',action='store_true')
    parser.add_argument('--train',action='store_true')
    args = parser.parse_args()
    if args.unpack:
        unpack(args.folder)
    index(args.folder)
    if args.train:
        train_camera(args.folder)
