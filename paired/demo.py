"""Build a local, non-training demo manifest from the supplied broadcast and our replay."""
import argparse
import json
from pathlib import Path
import cv2
import subprocess
import imageio_ffmpeg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('broadcast', type=Path)
    parser.add_argument('--side', choices=['near', 'far'], default='near')
    parser.add_argument('--offset', type=int, default=0, choices=range(44))
    args = parser.parse_args()
    start = 5 + args.offset
    folder = Path('paired-data') / ('demo-' + args.side + (f'-{args.offset}' if args.offset else ''))
    folder.mkdir(parents=True, exist_ok=False)
    source = cv2.VideoCapture(str(args.broadcast))
    replay = cv2.VideoCapture(args.side + '-learned.mp4')
    source.set(cv2.CAP_PROP_POS_FRAMES, start * 25)
    replay.set(cv2.CAP_PROP_POS_FRAMES, args.offset * 50)
    writers = [cv2.VideoWriter(str(folder/name), cv2.VideoWriter_fourcc(*'mp4v'), 25, (640,360))
               for name in ('broadcast.mp4', 'synthetic-pov.mp4')]
    try:
        if not all(w.isOpened() for w in writers):
            raise RuntimeError('MP4 writer unavailable')
        for i in range(250):
            ok, frame = source.read()
            valid, pair = replay.read()
            if not ok or not valid or not replay.grab():
                raise ValueError('Expected 10 seconds of source and generated comparison')
            writers[0].write(cv2.resize(frame, (640,360)))
            writers[1].write(cv2.resize(pair[:,pair.shape[1]//2:], (640,360)))
    finally:
        for stream in [source, replay, *writers]:
            stream.release()
    # Browser playback needs H.264 on machines without MPEG-4 Part 2 decoding.
    for name in ('broadcast.mp4', 'synthetic-pov.mp4'):
        raw = folder / name
        encoded = raw.with_suffix('.h264.mp4')
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-v', 'error', '-i', str(raw),
                        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', str(encoded)], check=True)
        encoded.replace(raw)
    strokes = json.loads(Path('checks/stroke-types.json').read_text())
    manifest = dict(session=folder.name, side=args.side, source='synthetic',
                    broadcast='broadcast.mp4', pov='synthetic-pov.mp4', hfov=90,
                    anchors=[[0,0],[9.96,9.96]],
                    strokes=[dict(t=round(s['t']-start,3), kind=s['kind']) for s in strokes
                             if s['side']==args.side and start<=s['t']<start+10])
    (folder/'session.json').write_text(json.dumps(manifest, indent=2))
    print(folder/'session.json')


if __name__ == '__main__':
    main()
