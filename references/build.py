"""Build a local visual library and searchable motion index from reviewed broadcasts."""
import argparse
import json
import sqlite3
import subprocess
from pathlib import Path
from collections import Counter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def extract(source):
    import cv2
    import imageio_ffmpeg
    folder = HERE / 'melbourne'
    folder.mkdir(exist_ok=True)
    video = cv2.VideoCapture(str(source))
    if not video.isOpened() or video.get(5)!=25 or int(video.get(7))!=3051:
        raise ValueError('Expected the original 25 fps, 3051-frame Sinner–Rune broadcast')
    shots = load(ROOT/'checks/stroke-types.json')
    items=[]
    for n, shot in enumerate(shots):
        t=shot['t']
        hit=round(t*25)
        start=hit-25
        end=min(1464,hit+max(36,round(25*(shots[n+1]['t']-t)) if n+1<len(shots) else 36))
        uid=f'ao-{n+1:02d}'
        video.set(1,hit)
        ok,frame=video.read()
        assert ok and cv2.imwrite(str(folder/(uid+'.jpg')),frame)
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-y','-ss',str(start/25),
            '-i',str(source),'-frames:v',str(end-start),'-an','-c:v','libx264','-crf','16',
            '-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart',str(folder/(uid+'.mp4'))],check=True)
        note={
          34.48:'Compare the one-handed cut and extended finish with the two-handed drives.',
          40.955:'Watch the ball lift over the net player and the chase back toward the baseline.',
          43.73:'The ball leaves the picture. Follow the upward camera tilt and its re-entry.',
          51.946:'Running backhand slice. Watch the reach and the open racket face.',
          53.6:'Possible drop shot. The fitted contact side conflicts with the image. Exclude from automatic matching.',
          55.857:'Low, stretched backhand with one hand on the grip.',
        }.get(t,'')
        items.append(dict(shot,id=uid,source='Sinner vs Rune · Melbourne',url='',time=t,
            player='Rune' if shot['side']=='near' else 'Sinner',contact=1.0,fps=25,
            clip=f'melbourne/{uid}.mp4',poster=f'melbourne/{uid}.jpg',notes=note))
    video.release()
    (folder/'index.json').write_text(json.dumps(items,indent=2),encoding='utf8')

def describe_ground(row, players, ball):
    """Describe the shot context without guessing spin or stance."""
    t=row['time']
    side=row['side']
    body=players[side]
    before=min(body,key=lambda p:abs(p[0]-t+.4))
    after=min(body,key=lambda p:abs(p[0]-t-.4))
    contact=min(ball,key=lambda p:abs(p[0]-t))
    travel=(after[1]-before[1])*(1 if side=='near' else -1)
    height='low' if contact[3]<.75 else 'high' if contact[3]>1.25 else 'mid-height'
    direction=('moving right' if travel>0 else 'moving left') if abs(travel)>.75 else 'limited lateral movement'
    grip='two-handed' if row['twoHanded'] else 'one-handed'
    return (f"{grip.capitalize()} {row['hand']}, {height} contact, {direction}. "
            f"Estimated contact height {contact[3]:.2f} m. "
            f"Lateral displacement {abs(travel):.2f} m across 0.8 s.")

def build():
    import cv2
    rows=[]
    fingerprints=set()
    for manifest in sorted(HERE.glob('*/index.json')):
        for item in load(manifest):
            if item.get('angle','elevated-baseline')!='elevated-baseline': continue
            for key in ['clip','poster']:
                path=(HERE/item[key]).resolve()
                if not path.is_relative_to(HERE) or not path.is_file():
                    raise ValueError(path)
            cap=cv2.VideoCapture(str(HERE/item['clip']))
            fps=cap.get(cv2.CAP_PROP_FPS)
            ok,first=cap.read()
            if not ok or fps<=0: raise ValueError(item['clip'])
            item['fps']=fps
            item['duration']=cap.get(cv2.CAP_PROP_FRAME_COUNT)/fps
            poster=cv2.imread(str(HERE/item['poster']))
            if poster is None: raise ValueError(item['poster'])
            if item.get('contact') is None:
                # Recover the contact frame if the provider used an exact frame as poster.
                target=cv2.resize(poster,(80,45))
                costs=[]
                while ok:
                    costs.append(cv2.absdiff(cv2.resize(first,(80,45)),target).mean())
                    ok,first=cap.read()
                item['contact']=costs.index(min(costs))/fps
                item['contactEstimated']=True
            assert 0<=item['contact']<item['duration'], item
            cap.set(1,round(item['contact']*fps))
            ok,frame=cap.read()
            cap.release()
            if not ok: raise ValueError(item['id'])
            fingerprint=(item.get('url') or item['source'],round(item['time'],2))
            if fingerprint in fingerprints: continue
            fingerprints.add(fingerprint)
            rows.append(item)
    if not rows: raise ValueError('No reviewed references found')
    db=sqlite3.connect(HERE/'strokes.sqlite')
    with db:
        db.execute('DROP TABLE IF EXISTS motion')
        db.execute('DROP TABLE IF EXISTS strokes')
        db.execute('''CREATE TABLE strokes(id TEXT PRIMARY KEY, source TEXT, url TEXT, time REAL,
          side TEXT, hand TEXT, kind TEXT, confidence TEXT, clip TEXT, poster TEXT,
          contact REAL, fps REAL, notes TEXT, twoHanded INTEGER, player TEXT)''')
        db.execute('CREATE INDEX match_stroke ON strokes(kind,hand,side,confidence)')
        db.execute('CREATE TABLE motion(id TEXT PRIMARY KEY REFERENCES strokes(id), joints TEXT, flight TEXT)')
        arms=load(ROOT/'arms.json')
        ball=load(ROOT/'flight.json')['ball']
        hits=sorted(sum(load(ROOT/'flight.json')['hits'].values(),[]))
        players=load(ROOT/'player-data.json')
        for row in rows:
            if row['id'].startswith('ao-') and row['kind']=='ground':
                row['notes']=describe_ground(row,players,ball)
            fields='id source url time side hand kind confidence clip poster contact fps notes twoHanded player'.split()
            db.execute('INSERT INTO strokes VALUES('+','.join('?' for _ in fields)+')',[row.get(k) for k in fields])
            if row['id'].startswith('ao-'):
                t=row['time']
                end=next((h for h in hits if h>t+.04),58.44)
                poses=[p for p in arms[row['side']] if abs(p['t']-t)<=.6]
                flight=[p for p in ball if t<=p[0]<=end]
                db.execute('INSERT INTO motion VALUES(?,?,?)',(row['id'],json.dumps(poses),json.dumps(flight)))
        assert db.execute('PRAGMA integrity_check').fetchone()[0]=='ok'
    db.close()
    rows.sort(key=lambda r:(r['confidence']=='low',r['kind'] not in ['slice','lob','drop'],r['id']))
    (HERE/'catalog.js').write_text('window.STROKES = '+json.dumps(rows,ensure_ascii=True)+';\n',encoding='utf8')
    print(len(rows),Counter(r['kind'] for r in rows),Counter(r['source'] for r in rows))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',type=Path)
    args=parser.parse_args()
    if args.source: extract(args.source)
    build()
