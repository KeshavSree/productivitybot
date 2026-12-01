"""Use only cross-fitted errors from past tasks to illustrate this user's label boundaries."""
import argparse
import json
from collections import Counter
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from dotenv import dotenv_values

from scripts.benchmark_hosted_factors import payload
from scripts.benchmark_luna_folds import ROOT,DATA
from .benchmark_prompt_behaviors import classify_cache,pool_results
from .benchmark_retrieval_research import PREFIX,fields,folds,lexical_kernel,load_data,metrics
from .benchmark_task_signals import ATTRIBUTES, signals, save_json


def run(method,seed,offline=False):
    rows,rubric,groups=load_data()
    token=None if offline else dotenv_values(ROOT/'.env').get('OPENAI_API_KEY')
    cache_dir=DATA/'research-corrective-requests'
    cache_dir.mkdir(exist_ok=True)
    probs=[None]*len(rows)
    z=signals(rows) if method=='rules' else None
    bounds=np.cumsum([0]+[len(lab) for lab in rubric.values()])
    identity={f:{v:v for v in lab} for f,lab in rubric.items()}
    for fold,(tr,te) in enumerate(folds(rows,groups,seed),1):
        assert set(groups[tr]).isdisjoint(groups[te])
        s=np.load(DATA/f'research-stack-input-{seed}-{fold}.npz')
        assert np.array_equal(tr,s['train']) and np.array_equal(te,s['test'])
        outer_local=s['outerLocal']
        past={j:{f:labels[s['innerLuna'][u,bounds[h]:bounds[h+1]].argmax()]
                 for h,(f,labels) in enumerate(rubric.items())} for u,j in enumerate(tr)}
        sim=lexical_kernel(rows,tr)
        rules={}
        if method=='rules':
            for f in rubric:
                goal=np.array([r['expected'][f] for r in rows])
                tree=DecisionTreeClassifier(max_depth=3,min_samples_leaf=6,random_state=42).fit(z[tr],goal[tr])
                for j in te:
                    at=0
                    path=[]
                    while tree.tree_.children_left[at]!=tree.tree_.children_right[at]:
                        axis=tree.tree_.feature[at]
                        threshold=tree.tree_.threshold[at]
                        left=z[j,axis]<=threshold
                        attribute=list(ATTRIBUTES)[axis]
                        path.append([attribute,'at most' if left else 'above',round(float(threshold),2)])
                        at=(tree.tree_.children_left if left else tree.tree_.children_right)[at]
                    support=tr[tree.apply(z[tr])==at]
                    rules[j,f]={'attribute_path':path,'historical_labels':dict(Counter(goal[support]))}

        def one(pair):
            loc,i=pair
            ranked=sorted(tr.tolist(),key=lambda j:-sim[i,j])
            k={'short':4,'long':28}.get(method,12)
            neighbors=ranked[:k]
            ex=[fields(rows[j]) | {'labels':rows[j]['expected']} for j in sorted(neighbors)]
            evidence={'examples':ex}
            if method=='mistakes':
                # Start with same twelve. Add two nearby corrections per factor from remaining training rows.
                corrections={}
                for f in rubric:
                    errors=[j for j in ranked if j not in neighbors and rows[j]['expected'][f]!=past[j][f]][:2]
                    corrections[f]=[fields(rows[j]) | {'earlier_model_guess':past[j][f],
                                    'correct_human_label':rows[j]['expected'][f]} for j in errors]
                evidence['past_corrections']=corrections
            if method=='prior':
                evidence['local_model_estimates']={f:{lab:round(float(p),2) for lab,p in zip(labels,
                    outer_local[loc,bounds[h]:bounds[h+1]],strict=True)} for h,(f,labels) in enumerate(rubric.items())}
            if method=='category_prior':
                cohort=[j for j in tr if rows[j]['input']['category']==rows[i]['input']['category']]
                evidence['historical_counts_in_this_board_category']={f:dict(Counter(rows[j]['expected'][f] for j in cohort)) for f in rubric}
            if method=='rules':
                evidence['historical_groups_matching_target']={f:rules[i,f] for f in rubric}
            evidence['target']=fields(rows[i])
            body=payload('luna',rubric,fields(rows[i]))
            body['input']=PREFIX+json.dumps(evidence,ensure_ascii=False)
            return i,classify_cache(body,identity,token,cache_dir)
        for i,p in pool_results(one,enumerate(te)):probs[i]=p
        print(method,seed,fold,flush=True)
    preds=[{f:max(q,key=q.get) for f,q in p.items()} for p in probs]
    m=metrics(rows,preds)
    save_json(DATA/f'research-memory-{method}-{seed}.json',dict(ids=[r['id'] for r in rows],
        predictions=preds,probabilities=probs,metrics=m))
    print(method,seed,m,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('methods',nargs='+',choices=['short','long','mistakes','prior','category_prior','rules'])
    parser.add_argument('--seeds',type=int,nargs='+',default=[42])
    parser.add_argument('--offline',action='store_true')
    args=parser.parse_args()
    for seed in args.seeds:
        for method in args.methods:run(method,seed,args.offline)
