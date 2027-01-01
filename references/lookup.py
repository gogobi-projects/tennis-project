"""Find same-angle references. Uncertain labels are opt-in and never used as defaults."""
import argparse
import json
import sqlite3
from pathlib import Path

DB = Path(__file__).with_name('strokes.sqlite')

def find(kind,side=None,hand=None,exclude=None,include_low=False,limit=10):
    with sqlite3.connect(DB.as_uri()+'?mode=ro',uri=True) as db:
        db.row_factory=sqlite3.Row
        return [dict(r) for r in db.execute("""
          SELECT s.*, motion.id IS NOT NULL AS has_motion FROM strokes AS s
          LEFT JOIN motion USING(id)
          WHERE kind=:kind AND (:side IS NULL OR side=:side)
            AND (:hand IS NULL OR hand=:hand)
            AND (:exclude IS NULL OR s.id<>:exclude)
            AND (:include_low OR confidence IN ('high','medium'))
          ORDER BY CASE confidence WHEN 'high' THEN 0 WHEN 'medium' THEN 1 ELSE 2 END,
            has_motion DESC, source, time LIMIT :limit""",locals())]

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('kind',choices=['slice','lob','drop','volley','ground','serve','overhead'])
    p.add_argument('--side',choices=['near','far'])
    p.add_argument('--hand',choices=['forehand','backhand'])
    p.add_argument('--exclude',help='Reference id of the query shot')
    p.add_argument('--include-low',action='store_true')
    p.add_argument('--limit',type=int,default=10)
    print(json.dumps(find(**vars(p.parse_args())),indent=2))
