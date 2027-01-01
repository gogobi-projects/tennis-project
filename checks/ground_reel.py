"""Contact-centered slow-motion review, keeping the broadcast and POV together."""
import json
import os
from pathlib import Path
import subprocess

shots = json.loads(Path('checks/stroke-types.json').read_text())
# Two near forehands, a two-handed drive, a far forehand and two far backhands.
selection = [6,8,14,5,19,23]
args = [os.environ.get('FFMPEG','ffmpeg'),'-v','error','-y']
filters = []
for n,idx in enumerate(selection):
    s=shots[idx-1]
    assert s['kind']=='ground'
    first=round((s['t']-5)*50)-35
    args += ['-ss',str(first/50),'-t','1.5','-i',s['side']+'-comparison.mp4']
    filters.append(f'[{n}:v]setpts=2*(PTS-STARTPTS)[v{n}]')
filters.append(''.join(f'[v{i}]' for i in range(len(selection)))+
               f'concat=n={len(selection)}:v=1:a=0[out]')
subprocess.run(args+['-filter_complex',';'.join(filters),'-map','[out]','-r','25',
    '-c:v','libx264','-crf','16','-preset','veryfast','-movflags','+faststart','groundstroke-review.mp4'],check=True)

