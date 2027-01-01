"""Rebuild the broadcast example and check the two synchronized exports."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    start = time.monotonic()
    print('Running', *args, flush=True)
    subprocess.run(args, check=True)
    print(f'Elapsed {time.monotonic()-start:.1f}s', flush=True)


def verify(source, video, first, count):
    original = cv2.VideoCapture(str(source))
    result = cv2.VideoCapture(str(video))
    assert result.get(cv2.CAP_PROP_FPS) == 50
    assert original.get(cv2.CAP_PROP_FPS) == 25
    original.set(cv2.CAP_PROP_POS_FRAMES, first)
    errors, movement = [], []
    previous = None
    for i in range(2*count):
        ok, frame = result.read()
        assert ok and frame.shape[:2] == (540, 1920), i
        if i % 2 == 0:
            ok, ref = original.read()
        assert ok, first+i//2
        # Exclude the labels and compare the court and players in grayscale.
        left = cv2.resize(frame[:, :960], (640,360), interpolation=cv2.INTER_AREA)
        diff = cv2.absdiff(cv2.cvtColor(left, cv2.COLOR_BGR2GRAY),
                           cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY))
        errors.append(diff[70:330, 40:600].mean())
        current = cv2.resize(frame[100:,960:], (120,55))
        if previous is not None:
            movement.append(cv2.absdiff(previous, current).mean())
        previous = current
    assert not result.read()[0], 'Unexpected extra frames'
    result.release()
    original.release()
    print(f'{video}: {2*count} frames, source mean/max frame error '
          f'{np.mean(errors):.2f}/{max(errors):.2f} grayscale levels, '
          f'POV mean frame change {np.mean(movement):.2f}')
    assert max(errors) < 12 and np.mean(movement) > .1
    run(os.environ.get('FFMPEG','ffmpeg'), '-v','error','-xerror','-i',video,
        '-map','0:v:0','-map','0:a:0','-f','null','-')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--from-stage', choices=['court','ball','export','verify'],default='court')
    parser.add_argument('--model', type=Path, help='Apply trained arm motion completion before rendering')
    args = parser.parse_args()
    model = args.model.resolve(strict=True) if args.model else None
    replay = 'ground-trained.json' if model else 'corrected.json'
    source = args.source.resolve(strict=True)
    os.chdir(ROOT)
    os.environ['TENNIS_CLIP'] = str(source)
    os.environ['COURT_CORNERS_JSON'] = str(ROOT/'analysis/court_corners.json')
    if args.from_stage == 'court':
        for script in ['track_court','test_bg_and_cam','track_players','export_player_data']:
            run(sys.executable, f'analysis/{script}.py')
        run(sys.executable,'analysis/head_fit.py','--output','player-data.json')
    if args.from_stage in ['court','ball']:
        run(sys.executable,'analysis/refit.py')
        run(sys.executable,'analysis/flight.py')
        run(sys.executable,'analysis/arms.py')
        run(sys.executable,'analysis/racket.py')
    if args.from_stage != 'verify':
        run('node','checks/compare.mjs')
        run('node','checks/contacts.mjs','arms.json')
        if model:
            run('node','checks/apply-model.mjs','corrected.json',replay,str(model))
            run('node','checks/contacts.mjs','arms.json',replay)
    data = json.loads(Path(replay).read_text())
    tracks = [data[key] for key in ['ball','near','far','nearHead','farHead']]
    first = int(np.ceil(max(t[0][0] for t in tracks)*25))
    stop = int(np.floor(min(t[-1][0] for t in tracks)*25))
    print(f'Shared interval {first/25:.2f} to {stop/25:.2f} seconds',flush=True)
    for side in ('near','far'):
        video = f'{side}-learned.mp4' if model else f'{side}-comparison.mp4'
        if args.from_stage != 'verify':
            run('node','checks/export.mjs',replay,side,video,
                str(first/25),str(stop/25),str(source),'--side-by-side')
        verify(source,video,first,stop-first)


if __name__ == '__main__':
    main()
