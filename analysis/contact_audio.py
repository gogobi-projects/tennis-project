"""Cross-check modeled contacts against independent broadcast audio onsets."""
import argparse
import json
import os
from pathlib import Path
import subprocess

import numpy as np

RATE = 24000


def onset_strength(audio):
    # Positive spectral changes in 20 ms windows, evaluated every millisecond.
    windows = np.lib.stride_tricks.sliding_window_view(audio, 480)[::24]
    taper = np.hanning(480)
    spectra = np.concatenate([
        np.log1p(8 * np.abs(np.fft.rfft(block * taper, axis=1)[:, 4:160])).astype('f')
        for block in np.array_split(windows, max(1, len(windows)//2000))
    ])
    return np.maximum(0, spectra[8:] - spectra[:-8]).mean(axis=1)


def audit(strength, hits):
    times = np.arange(len(strength)) / 1000 + .018
    events = sorted((t, side) for side in ('near','far') for t in hits[side])
    peaks = []
    for t, side in events:
        region = np.flatnonzero(abs(times-t) <= .20)
        if not len(region):
            raise ValueError('Recording does not cover contact at '+str(t))
        j = region[np.argmax(strength[region])]
        context = strength[abs(times-t) < .45]
        # Require an isolated transient above local court and crowd noise.
        threshold = np.median(context) + 6*np.median(abs(context-np.median(context)))
        peaks.append((t,side,round(1000*(times[j]-t)),bool(strength[j]>threshold)))
    rows = []
    for i,(t,side,delay,clear) in enumerate(peaks):
        others = [p[2] for k,p in enumerate(peaks) if i!=k and p[3]]
        lag = round(float(np.median(others))) if len(others)>=5 else None
        residual = delay-lag if clear and lag is not None else None
        status = 'uncertain' if residual is None else 'aligned' if abs(residual)<=40 else 'review'
        rows.append(dict(t=t,side=side,peakOffsetMs=delay,otherHitsMedianMs=lag,
                         residualMs=residual,status=status))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source')
    parser.add_argument('--replay',default='ground-trained.json',type=Path)
    parser.add_argument('--output',default='checks/contact-audio.json',type=Path)
    args = parser.parse_args()
    raw = subprocess.check_output([os.environ.get('FFMPEG','ffmpeg'),'-v','error','-i',
        args.source,'-ac','1','-ar',str(RATE),'-f','f32le','-'])
    rows = audit(onset_strength(np.frombuffer(raw,'<f4')),json.loads(args.replay.read_text())['hits'])
    args.output.write_text(json.dumps(rows,indent=2)+'\n')
    for status in ('aligned','review','uncertain'):
        print(status,[r['t'] for r in rows if r['status']==status])


if __name__ == '__main__':
    main()
