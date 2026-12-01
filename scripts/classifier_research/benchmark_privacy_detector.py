"""Evaluate a separate privacy gate. Set every operating threshold on inner folds only."""
import argparse
from collections import Counter
import json

import numpy as np
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from .benchmark_retrieval_research import DATA,folds,load_data,lexical_kernel,metrics
from .benchmark_task_signals import signals,save_json


def detector(rows,z,emb,tr,te,y):
    # Balanced, regularized local classifier. No prompt contains the target's risk label.
    if len(set(y[tr]))<2:
        return np.full(len(te),y[tr].mean())
    gram=lexical_kernel(rows,tr)
    cat=np.array([r['input']['category'] or '' for r in rows])
    same_category=(cat[:,None]==cat).astype(float)
    zs=StandardScaler().fit(z[tr]).transform(z)
    kernel=.35*gram+.25*(emb@emb.T)+.25*(zs@zs.T)/z.shape[1]+.15*same_category
    # Eigenfeatures reproduce this linear combination of kernels in the train subspace.
    evals,evecs=np.linalg.eigh(kernel[np.ix_(tr,tr)])
    useful=evals>1e-7
    transform=evecs[:,useful]/np.sqrt(evals[useful])
    a=kernel[np.ix_(tr,tr)]@transform
    b=kernel[np.ix_(te,tr)]@transform
    model=LogisticRegression(C=3,class_weight='balanced',random_state=42).fit(a,y[tr])
    return model.predict_proba(b)[:,1]


def run(seed,tag=''):
    rows,rubric,groups=load_data()
    ids=[r['id'] for r in rows]
    y=np.array([r['expected']['risk']=='Private' for r in rows])
    actual=np.array([r['expected']['risk'] for r in rows])
    z=signals(rows)
    vectors=np.load(DATA/'research-minilm-vectors.npz')
    assert vectors['ids'].tolist()==ids
    x=vectors['title']
    baseline=json.loads((DATA/f'research-stacked-{seed}{tag}.json').read_text())
    assert baseline['ids']==ids
    risk=np.array(rubric['risk'])
    private=int(np.flatnonzero(risk=='Private')[0])
    nonprivate=np.flatnonzero(risk!='Private')
    start=sum(len(v) for k,v in rubric.items() if k!='risk')
    base=baseline['predictions']['luna']
    policies=['accuracy','miss_cost_3','balanced']
    pred={mode:[p.copy() for p in base] for mode in policies}
    thresholds={policy:[] for policy in policies}
    rank=np.zeros(len(rows))
    if tag:
        from .audit_factor_splits import group_tasks
        groups=group_tasks(tag.lstrip('-'))
    for fold,(tr,te) in enumerate(folds(rows,groups,seed),1):
        s=np.load(DATA/f'research-stack-input-{seed}-{fold}{tag}.npz')
        assert np.array_equal(tr,s['train']) and np.array_equal(te,s['test'])
        inner=s['innerLuna'][:,start:]
        outer=s['outerLuna'][:,start:]
        local=np.zeros(len(tr))
        for fit,val in GroupKFold(n_splits=4,shuffle=True,random_state=seed+fold).split(tr,groups=groups[tr]):
            local[val]=detector(rows,z,x,tr[fit],tr[val],y)
        inner_scores=(local+inner[:,private])/2
        outer_scores=(detector(rows,z,x,tr,te,y)+outer[:,private])/2
        rank[te]=outer_scores
        all_thresholds=[1.,.6,.5,.4,.35,.3,.25,.2,.15,.1,0.]
        for mode in policies:
            best=-np.inf
            chosen=None
            for threshold in all_thresholds:
                flagged=inner_scores>=threshold
                guess=risk[nonprivate[inner[:,nonprivate].argmax(axis=1)]].copy()
                guess[flagged]='Private'
                if mode=='accuracy':
                    value=(guess==actual[tr]).mean()
                elif mode=='miss_cost_3':
                    value=-((guess!=actual[tr]).sum()+2*(y[tr]&~flagged).sum())
                else:
                    value=((flagged[y[tr]].mean() if y[tr].any() else 0.)+(~flagged[~y[tr]]).mean())/2
                if value>best:
                    best=value
                    chosen=threshold
            thresholds[mode].append(chosen)
            for j,i in enumerate(te):
                pred[mode][i]['risk']='Private' if outer_scores[j]>=chosen else str(risk[nonprivate[outer[j,nonprivate].argmax()]])
    results={}
    for mode in policies:
        results[mode]=metrics(rows,pred[mode])
    print(seed,tag,'AP',round(average_precision_score(y,rank),3),results,flush=True)
    save_json(DATA/f'research-privacy-{seed}{tag}.json',dict(ids=ids,scores=rank.tolist(),predictions=pred,
        thresholds=thresholds,metrics=results))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds',type=int,nargs='+',default=[42])
    parser.add_argument('--tag',default='')
    args=parser.parse_args()
    for seed in args.seeds:run(seed,args.tag)
