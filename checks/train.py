"""Train from reference clips and verify that the evaluation match is absent."""
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def main():
    catalog = json.loads(Path('references/catalog.js').read_text(encoding='utf8').split('=',1)[1].strip().rstrip(';'))
    allowed = {c['id']:c for c in catalog if not c['id'].startswith('ao-')
               and c['confidence'] != 'low' and 'rune' not in c['source'].lower()}
    poses = read('references/poses.json')
    ids = {p['id'] for p in poses}
    if len(ids)!=len(poses) or not ids or not ids.issubset(allowed):
        raise ValueError(f'Unexpected or duplicate records: {ids-set(allowed)}')
    for p in poses:
        if any(p[k]!=allowed[p['id']][k] for k in ('source','side','hand','kind')):
            raise ValueError('Reference metadata mismatch '+p['id'])
    subprocess.run([sys.executable,'analysis/train_strokes.py'],check=True)
    trained = read('stroke-model.json')
    if not set(trained['trainingIds']).issubset(ids):
        raise ValueError('Unknown training id')
    result = subprocess.run(['node','checks/heldout.mjs'],capture_output=True,text=True)
    print(result.stdout)
    if result.returncode:
        sys.exit(result.stderr)
    Path('checks/heldout-results.txt').write_text(result.stdout,encoding='utf8')
    # The broad model is measured first. Keep its report separate from the
    # groundstroke-only policy chosen after reviewing the Melbourne benchmark.
    trained['enabledKinds']=['ground']
    Path('stroke-model.json').write_text(json.dumps(trained,separators=(',',':')),encoding='utf8')
    selected = subprocess.run(['node','checks/heldout.mjs'],check=True,capture_output=True,text=True)
    Path('checks/ground-policy-results.txt').write_text(selected.stdout,encoding='utf8')
    print('Groundstroke-only policy',selected.stdout.splitlines()[3])
    subprocess.run(['node','checks/apply-model.mjs','corrected.json','ground-trained.json'],check=True)
    subprocess.run(['node','checks/contacts.mjs','arms.json','ground-trained.json'],check=True)

if __name__=='__main__':
    main()
