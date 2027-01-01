"""Fit camera centers to observed head pixels at the reconstructed player's depth."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from scipy.ndimage import convolve1d
from export_player_data import remove_head_outliers, fill_and_smooth
from refit import solve_camera_from_corners, project_px


def on_ray(camera, uv, depth):
    f, r1, r2, r3, trans = camera
    rotation = np.array([r1, r2, r3])
    origin = -rotation @ trans
    ray = rotation @ np.array([(uv[0]-320)/(360*f), (uv[1]-180)/(360*f), 1])
    return (origin + ray*((depth-origin[2])/ray[2]))[:2]


def fit(points, valid):
    # Penalize acceleration in world coordinates, not foot-relative offsets.
    n = len(points)
    diff = diags([1.,-2.,1.],[0,1,2],shape=(n-2,n))
    weights = valid.astype(float)
    for _ in range(3):
        result = spsolve((diags(weights)+4*diff.T@diff).tocsc(), weights[:,None]*points)
        distance = np.linalg.norm(result-points,axis=1)
        weights = valid * np.minimum(1.,.08/np.maximum(distance,1e-8))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('paired-data/head-candidate.json'))
    args = parser.parse_args()
    raw = json.loads(Path('analysis/raw_tracks.json').read_text())
    corners = json.loads(Path('analysis/court_corners.json').read_text())
    data = json.loads(Path('player-data.json').read_text())
    for side in ['near','far']:
        feet = np.array(data[side])
        frames = np.rint(feet[:,0]*25).astype(int)
        if len(frames)<10 or not np.all(np.diff(frames)==1):
            print('Skipping incomplete foot track for',side)
            continue
        cameras = [solve_camera_from_corners(np.array(corners[str(f)]['corners'])) for f in frames]
        entries = [raw[side].get(str(f),{}) for f in frames]
        ids = np.array([i for i,e in enumerate(entries) if e.get('dx') is not None])
        if len(ids)<10:
            print('Too few head observations for',side)
            continue
        offsets = np.array([[entries[i][k] for k in ('dx','dy','eye_h')] for i in ids])
        targets = np.zeros((len(feet),2))
        for i in ids:
            targets[i] = on_ray(cameras[i],entries[i]['head_uv'],feet[i,2])
        origin = np.column_stack([feet[:,1],np.full(len(feet),1.64)])
        kernel = np.array([1,4,6,4,1])/16
        depth = convolve1d(feet[:,2],kernel,mode='nearest')
        def score(world, test):
            pred = convolve1d(world,kernel,axis=0,mode='nearest')
            return [np.linalg.norm(project_px(cameras[i],(*pred[i],depth[i]))-entries[i]['head_uv']) for i in test]
        errors = [[],[]]
        for fold in range(5):
            # Hold out 3 consecutive frames at a time, before outlier filtering.
            held = ids//3%5==fold
            train = ~held
            keep = remove_head_outliers(frames[ids[train]],*offsets[train].T)
            idx = ids[train][keep]
            if len(idx)<2:
                break
            test = ids[held & (ids>idx[0]) & (ids<idx[-1])]
            old = np.column_stack([fill_and_smooth(frames[idx],v,frames,11,2,22)[1]
                                   for v in offsets[train][keep,:2].T])
            errors[0].extend(score(origin+old,test))
            errors[1].extend(score(fit(targets,np.isin(np.arange(len(feet)),idx)),test))
        if len(idx)<2 or not errors[0]:
            continue
        stats = np.array([[np.median(e),np.percentile(e,95),np.mean(e)] for e in errors])
        print(side,len(errors[0]),'held-out views (median, p95, mean px)',stats.round(3).tolist())
        if not np.all(stats[1] < stats[0]):
            print('Keeping original head track for',side)
            continue
        keep=remove_head_outliers(frames[ids],*offsets.T)
        valid = np.isin(np.arange(len(feet)),ids[keep])
        if valid.sum()<2:
            continue
        new = fit(targets,valid)-origin
        for row in data[side+'Head']:
            i=round(row[0]*25)-frames[0]
            if 0 <= i < len(new) and valid[:i+1].any() and valid[i:].any():
                row[1:3]=new[i].round(3).tolist()
    args.output.parent.mkdir(exist_ok=True,parents=True)
    args.output.write_text(json.dumps(data,separators=(',',':'),allow_nan=False))


if __name__=='__main__':
    main()
