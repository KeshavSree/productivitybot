"""Cost in provider input tokens, deterministic-history gates and grouped policy selection."""

import itertools
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LinearRegression

from .new_task_bank import OUT, MODES, ref, b
from .new_task_history import signals
from .new_task_voting import GOLD, summarize
from .paired_vote_benchmarks import write_rows


def token_model(fresh):
    # Archived 12-demo outputs predate usage logging. Calibrate with measured 12-demo calls.
    indices=[j for j,m in enumerate(MODES) if "-12-" in m or "random12" in m]
    x=fresh["size"][:,indices]; y=fresh["tokens"][:,indices]
    errors=[]
    for train,test in b.partitions("99419"):
        tr=train[~ref.HW[train]];te=test[~ref.HW[test]]
        model=LinearRegression().fit(x[...,tr].reshape(-1,1),y[...,tr].ravel())
        errors.extend((model.predict(x[...,te].reshape(-1,1))-y[...,te].ravel()).tolist())
    model=LinearRegression().fit(x[...,~ref.HW].reshape(-1,1),y[...,~ref.HW].ravel())
    info=dict(intercept=float(model.intercept_),tokens_per_byte=float(model.coef_[0]),
              heldout_mae=float(np.abs(errors).mean()),heldout_p95=float(np.percentile(np.abs(errors),95)),
              mean_measured_tokens=float(y[...,~ref.HW].mean()))
    (OUT/"token-calibration.json").write_text(json.dumps(info,indent=2)+"\n")
    return info


def read_policies(f,fit):
    with np.load(OUT/f) as d:
        assert d["ids"].tolist()==ref.IDS
        names=d["names"].tolist()
        calls=d["calls"].astype(float)
        tokens=calls*fit["intercept"]+d["size"]*fit["tokens_per_byte"]
        return names,d["pred"].astype(np.int8),calls,tokens


def margins(scores):
    return np.minimum(*[np.diff(np.sort(scores[...,s],axis=-1)[...,-2:],axis=-1)[...,0]
                        for s in (slice(0,4),slice(4,None))])


def anchor_grid(fresh, ap, pilot):
    # All fixed support/order prompts here have six independently observed probability vectors.
    # Match repeats to each archive run cyclically; assert exact equality before treating as fixed.
    n,p,c,t=ap
    cn,cp,cc,ct=pilot
    fallbacks=[("exact",p[n.index("stop/local-first/exact/exact")],c[n.index("stop/local-first/exact/exact")],t[n.index("stop/local-first/exact/exact")])]
    for key,name in [("balanced","pilot/coverage/3/0.75/0.12/12"),("cautious","pilot/coverage/3/0.75/0.2/5")]:
        k=cn.index(name); fallbacks.append((key,cp[k],cc[k],ct[k]))
    setups=[("full-4-near-last",),("full-12-near-last",),("full-28-near-last",),
            ("full-all-near-last",),("full-12-near-last","full-4-near-last"),
            ("full-12-near-last","full-12-near-first")]
    names, pp, nn, tt, selected=[],[],[],[],[]
    for setup in setups:
        modes=[MODES.index(x) for x in setup]
        a=fresh["luna"][:,modes]
        np.testing.assert_array_equal(a,np.broadcast_to(a[0],a.shape))
        obs=a[0]
        fee=fresh["tokens"][:,modes].sum(1).mean(0)
        for reg,weight in itertools.product((1,2),(.25,.5,.75)):
            loc=fresh["local"][0,0,reg]
            raw=weight*obs+(1-weight)*loc
            # Renormalize abstentions to the available logistic mass as in the teacher.
            for sl in (slice(0,4),slice(4,None)): raw[...,sl]/=np.maximum(raw[...,sl].sum(-1,keepdims=True),1e-15)
            preds=np.stack([raw[...,:4].argmax(-1)+1,raw[...,4:].argmax(-1)+1],-1)
            choices=preds[0].copy();choices[ref.HW]=3
            same=(preds==preds[0]).all((0,2))
            for threshold in (0,.10,.20,.30,.40,.50,.60,.70,.80):
                use=(margins(raw).min(0)>=threshold)&same&~ref.HW
                for fn,fp,fc,ft in fallbacks:
                    name=f"anchor/{'+'.join(setup)}/C{reg}/w{weight}/g{threshold}/{fn}"
                    names.append(name);pp.append(np.where(use[None,:,None],choices[None],fp))
                    nn.append(len(setup)*(~ref.HW)[None,:]+np.where(use[None,:],0,fc))
                    tt.append(fee[None,:]+np.where(use[None,:],0,ft))
                    selected.append(use)
    return names,np.array(pp),np.array(nn),np.array(tt),np.array(selected)


def by_task_metrics(pred,base):
    # Per-task rates across independent runs for every policy.
    acc=(pred==GOLD).all(-1).mean(1)
    same=(pred==base[None]).all(-1).mean(1)
    # Count equal-label pairs per task without constructing a four-dimensional pair index.
    coded=pred[...,0]*4+pred[...,1]
    pairs=np.zeros(coded.shape[::2],dtype=float)
    for code in np.unique(coded):
        counts=(coded==code).sum(1)
        pairs+=counts*(counts-1)
    return acc, pairs/(pred.shape[1]*(pred.shape[1]-1)), same


def main():
    fresh=signals();fit=token_model(fresh)
    archive=read_policies("archive-policies.npz",fit)
    pilot=read_policies("cascade-policies.npz",fit)
    anchor=anchor_grid(fresh,archive,pilot)
    names=[*archive[0],*pilot[0],*anchor[0]]
    pp,cc,tt=[np.concatenate([archive[i],pilot[i],anchor[i]],axis=0) for i in (1,2,3)]
    assert len(names)==len(set(names))
    base=pp[names.index("original_70")]
    dacc,drep,dfid=by_task_metrics(pp[:,:9],base[:9])
    rows,chosen=[],[]
    for batch,sl in [("development",slice(0,9)),("verification",slice(9,None))]:
        acc,rep,fid=by_task_metrics(pp[:,sl],base[sl])
        for j,name in enumerate(names):
            rows.append(dict(method=name,batch=batch,benchmark_pct=100*acc[j].mean(),
                             repeat_pct=100*rep[j].mean(),full_match_pct=100*fid[j].mean(),
                             calls_per_task=cc[j,sl].mean(),input_tokens=tt[j,sl].mean(),
                             usd_per_1000=tt[j,sl].mean()/10000))
    write_rows(OUT/"combined-scores.csv",rows)
    outpred=[]; outcalls=[]; outtokens=[]; outnames=[]
    for floor in (.98,.99,.995,1.):
        result=np.zeros_like(base[9:]);calls=np.zeros(base[9:].shape[:2]);tokens=np.zeros_like(calls)
        def pick(train):
            bidx=names.index("original_70")
            a=dacc[:,train].mean(1);r=drep[:,train].mean(1);f=dfid[:,train].mean(1)
            allowed=(a>=a[bidx]-.010000001)&(r>=r[bidx]-.010000001)&(f>=floor-1e-9)
            fee=tt[:,:9,train].mean((1,2))
            return int(np.argmin(np.where(allowed,fee,np.inf)))
        global_choice=pick(np.arange(85))
        chosen.append(dict(fidelity_floor=floor,fold="all-development",method=names[global_choice]))
        for fold,(train,test) in enumerate(b.partitions("99419")):
            idx=pick(train)
            result[:,test]=pp[idx,9:][:,test]
            calls[:,test]=cc[idx,9:][:,test]
            tokens[:,test]=tt[idx,9:][:,test]
            chosen.append(dict(fidelity_floor=floor,fold=fold,method=names[idx]))
        outpred.append(result);outcalls.append(calls);outtokens.append(tokens)
        outnames.append(str(floor))
    write_rows(OUT/"policy-selection.csv",chosen)
    np.savez_compressed(OUT/"selected-holdout.npz",names=outnames,pred=outpred,calls=outcalls,tokens=outtokens,
                        baseline=base[9:],ids=ref.IDS)
    np.savez_compressed(OUT/"anchor-routing.npz",names=anchor[0],use=anchor[4],ids=ref.IDS)
    for n,v,c,t in zip(outnames,outpred,outcalls,outtokens):
        print(n,summarize(v,c,base[9:]),"tokens",float(t.mean()),flush=True)


if __name__=="__main__":
    main()
