"""Inputs and grouped splits for the task/non-task gate benchmark."""
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'data/labeling/task-or-not-review.csv'
OUT = ROOT / 'data/labeling/task-gate-study'
OUT.mkdir(exist_ok=True)
rows = list(csv.DictReader(SOURCE.open()))
titles = [r['task'] for r in rows]
cats = [r['board_category'] for r in rows]
y = np.array([int(r['classification']=='Task') for r in rows])
# Group repeated templates, including actionable messages with a profile URL.
families = [(1,6,21,62,69,70,71,78), (19,20,39), (35,68,72,83), (31,33,38),
            (32,51), (4,8), (30,49), (37,55), (47,48), (28,29), (60,61)]
membership = {r: f'family-{ids[0]}' for ids in families for r in ids}
groups=np.array([membership.get(int(r['source_row']), 'single-'+r['source_row']) for r in rows])
seeds=(42,17,91,2029,107)
def splits(seed):
    from sklearn.model_selection import StratifiedGroupKFold
    out=list(StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(titles,y,groups))
    assert all(not set(groups[a]) & set(groups[b]) for a,b in out)
    assert sorted(np.concatenate([b for _,b in out]))==list(range(len(rows)))
    return out
def masked(s):
    return re.sub(r'(?i)(?:https?://|www\.)\S+|\b[a-z0-9-]+\.(?:app|com|org|net|io)\b(?:/\S*)?', ' WEBLINK ',s)
def save(name, value):
    dest=OUT/name
    tmp=dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=1))
    tmp.replace(dest)
if __name__=='__main__':
    assert len(rows)==85 and y.sum()==69
    save('folds.json', {str(s):[[int(i)+1 for i in b] for _,b in splits(s)] for s in seeds})
    print('rows, groups, tasks:',len(rows),len(set(groups)),y.sum())
    print('source hash:',hashlib.sha256(SOURCE.read_bytes()).hexdigest())
    for seed in seeds: print(seed,[(len(b),int((1-y[b]).sum())) for _,b in splits(seed)])
