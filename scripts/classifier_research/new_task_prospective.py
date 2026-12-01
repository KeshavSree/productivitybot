"""Prospective pseudo-arrivals with history sampled separately for each held-out task."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from .new_task_bank import OUT, b, logistic, payload, query, ref
from .new_task_sampling import coverage_order, hard, signature
from .new_task_voting import GOLD
from .paired_vote_benchmarks import write_rows

DEST = OUT / "prospective"
METHODS = {"lower-cost":(2,.75,.12,12), "balanced":(3,.75,.12,12), "cautious":(3,.75,.20,5)}
CASE_SEEDS = (982301, 982307)
CASES = [(r,int(i)) for r in range(len(CASE_SEEDS)) for i in np.flatnonzero(~ref.HW)]


def prepare(case, *, destination=DEST, seeds=CASE_SEEDS):
    r,i = case
    directory = destination/f"r{r}"/str(i)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory/"plan.npz"
    if path.exists(): return
    rng=np.random.default_rng([seeds[r],i])
    history=np.flatnonzero(b.groups!=b.groups[i])
    assert len(history)==84 and i not in history
    loc, examples = [],[]
    for _ in range(70):
        train=np.sort(rng.choice(history,size=round(.8*len(history)),replace=False))
        a,z=b.features(train,[i])
        loc.append(logistic(a,z,train,5)[0])
        rank=np.argsort(-cosine_similarity(z,a)[0],kind="stable")[:12][::-1]
        examples.append(train[rank])
    tmp=path.with_suffix(".partial.npz")
    np.savez_compressed(tmp,local=loc,demos=examples,input_hash=ref.INPUT_HASH, seed=seeds[r])
    tmp.replace(path)


def fixed_winner(counts, remaining):
    score=5*counts+np.arange(len(counts))
    order=np.argsort(score)
    return int(order[-1]) if score[order[-1]]>score[order[-2]]+5*remaining else None


def exact(local, obtain):
    preferred=hard(local.mean(0))-1
    score=np.minimum(local[:,preferred[0]],local[:,4+preferred[1]]).reshape(7,10)
    trial_order=np.argsort(-score.mean(1),kind="stable")
    outer=[np.zeros(4,dtype=int),np.zeros(3,dtype=int)]
    final=[None,None]
    for n,t in enumerate(trial_order,1):
        counts=[np.zeros(4,dtype=int),np.zeros(3,dtype=int)]
        winner=[None,None]
        for m,j in enumerate(np.argsort(-score[t],kind="stable"),1):
            v=hard(obtain(10*t+j))
            for k in range(2):
                if final[k] is None and winner[k] is None:
                    counts[k][v[k]-1]+=1
                    winner[k]=fixed_winner(counts[k],10-m)
            if all(final[k] is not None or winner[k] is not None for k in range(2)): break
        for k in range(2):
            if final[k] is None:
                outer[k][winner[k]]+=1
                final[k]=fixed_winner(outer[k],7-n)
        if all(v is not None for v in final): break
    return [k+1 for k in final]


def pilot(order, obtain, spec):
    minimum, fraction, required_gap, cap = spec
    totals=np.zeros(7)
    counts=[np.zeros(4,dtype=int),np.zeros(3,dtype=int)]
    for n,j in enumerate(order[:cap],1):
        p=obtain(j)
        for k,sl in enumerate((slice(0,4),slice(4,None))):
            totals[sl]+=p[sl]/p[sl].sum()
            counts[k][p[sl].argmax()]+=1
        if n<minimum: continue
        winners=[int((5*v+np.arange(len(v))).argmax()) for v in counts]
        gaps=[]
        for k,sl in enumerate((slice(0,4),slice(4,None))):
            w=winners[k]
            v=totals[sl]/n
            gaps.append(v[w]-np.delete(v,w).max())
        if min(v.max() for v in counts)/n>=fraction and min(gaps)>=required_gap:
            return [v+1 for v in winners]
    return None


def evaluate(case, *, destination=DEST, seeds=CASE_SEEDS, methods=("exact", *METHODS)):
    r,i=case
    directory=destination/f"r{r}"/str(i)
    out=directory/"result.json"
    if out.exists(): return json.loads(out.read_text())
    with np.load(directory/"plan.npz") as f:
        assert f["input_hash"].item()==ref.INPUT_HASH and f["seed"].item()==seeds[r]
        local,examples=f["local"],f["demos"]
    vec=signature(examples); order=coverage_order(vec@vec.T,12)
    token=ref.g.dotenv_values(b.ROOT/".env").get("OPENAI_API_KEY")
    if not token: raise RuntimeError("Missing configured credential")
    records=[]
    for method in methods:
        used={}
        def obtain(j):
            data=payload(i,examples[j])
            key=hashlib.sha256(data).hexdigest()
            if key not in used:
                path=directory/f"{key}.json"
                if path.exists(): response=json.loads(path.read_text())
                else:
                    answers,usage=query(data,token,with_usage=True)
                    response=dict(prob=b.parse_answers(answers)["prob"],tokens=usage["input_tokens"])
                    tmp=path.with_suffix(".tmp"); tmp.write_text(json.dumps(response)); tmp.replace(path)
                used[key]=response
            return local[j]+np.array(used[key]["prob"])
        pred=None if method=="exact" else pilot(order,obtain,METHODS[method])
        short=pred is not None
        if pred is None: pred=exact(local,obtain)
        records.append(dict(run=r,task_id=ref.IDS[i],method=method,interaction=pred[0],risk=pred[1],
                            early=short,calls=len(used),tokens=sum(d["tokens"] for d in used.values())))
    tmp=out.with_suffix(".tmp");tmp.write_text(json.dumps(records));tmp.replace(out)
    return records


def run():
    results=[]
    with ThreadPoolExecutor(max_workers=16) as pool:
        for start in range(0,len(CASES),16):
            for rows in pool.map(evaluate,CASES[start:start+16]): results.extend(rows)
            print(f"{min(start+16,len(CASES))}/{len(CASES)} pseudo-arrivals complete",flush=True)
    for r in range(len(CASE_SEEDS)):
        for i in np.flatnonzero(ref.HW):
            for method in ("exact",*METHODS):
                results.append(dict(run=r,task_id=ref.IDS[i],method=method,interaction=3,risk=3,
                                    early=False,calls=0,tokens=0))
    write_rows(DEST/"results.csv",results)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("action",choices=["prepare","run"])
    if p.parse_args().action=="prepare":
        with ProcessPoolExecutor(max_workers=4) as pool: list(pool.map(prepare,CASES))
        print(f"Prepared {len(CASES)} independently sampled held-out task plans",flush=True)
    else: run()
