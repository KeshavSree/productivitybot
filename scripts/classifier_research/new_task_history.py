"""Score the full-history and sampled-history factorial using actual Decisions usage."""

import itertools
import json
from collections import defaultdict

import numpy as np

from .new_task_bank import OUT, MODES, REPEATS, REGULARIZATION, ref
from .new_task_voting import GOLD
from .paired_vote_benchmarks import write_rows


def signals():
    obs = []
    for r in range(REPEATS):
        with np.load(OUT/f"fresh-{r}"/"signals.npz") as f:
            assert f["ids"].tolist()==ref.IDS and f["input_hash"].item()==ref.INPUT_HASH
            assert f["modes"].tolist()==MODES and (f["tokens"][:,~ref.HW]>0).all()
            obs.append({k:f[k] for k in ("luna","local","tokens","size","hashes")})
    return {k:np.stack([s[k] for s in obs]) for k in obs[0]}


def classify(scores):
    return np.stack([np.where(head.sum(-1)>0,head.argmax(-1)+1,0)
                     for head in (scores[...,:4],scores[...,4:])],axis=-1)


def group_labels(probs, groups, how):
    if how=="soft":
        p=classify(probs[groups].mean(1))
    else:
        v=classify(probs)[groups]
        count=np.stack([(v==k).sum(1) for k in range(4,0,-1)])
        p=np.where(count.max(0)>0,4-count.argmax(0),0)
    p[...,ref.HW,:]=3
    return p


def score_fresh():
    data=signals()
    pairings={}
    for q in (1,2,3):
        sets=np.array(list(itertools.combinations(range(REPEATS),q)))
        pairs=np.array([(a,b) for a,b in itertools.combinations(range(len(sets)),2)
                        if not np.isin(sets[a],sets[b]).any()])
        pairings[q]=(sets,pairs.T)
    rows,noise=[],[]
    for j,method in enumerate(MODES):
        provider=data["luna"][:,j]
        tokens=float(data["tokens"][:,j].mean())
        a,b=np.tril_indices(REPEATS,-1)
        matches=data["hashes"][a,j]==data["hashes"][b,j]
        same=matches & ~ref.HW
        classified=classify(provider)
        noise.append(dict(prompt=method, repeat_pairs=len(a), identical_payload_pairs=int(same.sum()),
                          eligible_task_pairs=int(len(a)*sum(~ref.HW)),
                          different_choices_on_identical=int(((classified[a]!=classified[b]).any(-1)&same).sum()),
                          different_probabilities_on_identical=int(((provider[a]!=provider[b]).any(-1)&same).sum()),
                          raw_repeat_pct=100*(classified[a][:,~ref.HW]==classified[b][:,~ref.HW]).all(-1).mean(),
                          tokens_per_eligible=tokens*85/76))
        for h,source in enumerate(("full","sample")):
            for c,reg in enumerate(REGULARIZATION):
                local=data["local"][:,h,c]
                for wi,wr in itertools.product((0,.25,.5,.75,1),repeat=2):
                    w=np.array([wi]*4+[wr]*3)
                    prob=w*provider+(1-w)*local
                    for q,(sets,(a,b)) in pairings.items():
                        for how in (("soft",) if q==1 else ("soft","hard")):
                            p=group_labels(prob,sets,how)
                            rows.append(dict(prompt=method,logistic_history=source,C=reg,luna_interaction=wi,
                                             luna_risk=wr,draws=q,aggregation=how,
                                             benchmark_pct=100*(p==GOLD).all(-1).mean(),
                                             repeat_pct=100*(p[a]==p[b]).all(-1).mean(),
                                             calls_per_task=q*(76/85)*int(any(w)),
                                             input_tokens=q*tokens*int(any(w))))
    write_rows(OUT/"fresh-grid.csv",rows)
    write_rows(OUT/"same-prompt.csv",noise)
    print(f"{len(rows)} fresh signal configurations",flush=True)


def historical_noise():
    # One observation per distinct payload per independent cache, excluding homework overrides.
    from .new_task_sampling import load_bank
    bank=load_bank()
    by_key=defaultdict(list)
    for hashes,model in zip(bank["hashes"],bank["luna"]):
        h=hashes[:,~ref.HW].ravel()
        p=model[:,~ref.HW].reshape(-1,7)
        uniq,indices=np.unique(h,return_index=True)
        for key,i in zip(uniq,indices):
            by_key[key].append(p[i])
    different=prob_changed=pairs=keys=0
    for v in by_key.values():
        if len(v)<2: continue
        keys+=1
        p=np.array(v); label=classify(p)
        a,b=np.tril_indices(len(v),-1)
        pairs+=len(a)
        prob_changed+=int((p[a]!=p[b]).any(1).sum())
        different+=int((label[a]!=label[b]).any(1).sum())
    result=dict(distinct_repeated_prompts=keys,independent_cache_pairs=pairs,
                differing_label_pairs=different,differing_probability_vectors=prob_changed)
    (OUT/"archived-identical-prompt.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["history","noise"])
    if parser.parse_args().action=="history":
        score_fresh()
    else:
        historical_noise()
