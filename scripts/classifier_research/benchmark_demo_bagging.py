"""Evaluate a fixed ensemble of five lexical demonstration sets per target."""
import argparse
import json
import numpy as np
from dotenv import dotenv_values

from scripts.benchmark_hosted_factors import payload
from scripts.benchmark_luna_folds import DATA,ROOT
from .benchmark_prompt_behaviors import classify_cache,pool_results
from .benchmark_retrieval_research import PREFIX,fields,folds,lexical_kernel,load_data,metrics
from .benchmark_stacked_factors import local_probs
from .benchmark_task_signals import save_json


def run(seed,offline=False,override=None,tag=''):
    rows,rubric,groups=load_data()
    if override is not None:groups=override
    mapping={f:{l:l for l in labels} for f,labels in rubric.items()}
    root=DATA/'research-bagging-requests'
    root.mkdir(exist_ok=True)
    token=None if offline else dotenv_values(ROOT/'.env').get('OPENAI_API_KEY')
    methods=['one','five','five_local']
    prob={m:[{} for _ in rows] for m in methods}
    for fold,(tr,te) in enumerate(folds(rows,groups,seed),1):
        assert set(groups[tr]).isdisjoint(groups[te])
        k=lexical_kernel(rows,tr)
        rng=np.random.default_rng(47+fold)
        train_groups=np.unique(groups[tr])
        bags=[tr]
        for _ in range(4):
            chosen=rng.choice(train_groups,size=int(np.ceil(len(train_groups)*.7)),replace=False)
            bags.append(tr[np.isin(groups[tr],chosen)])
        local=local_probs(rows,rubric,tr,te)
        def one(i):
            p_list=[]
            for pool in bags:
                near=sorted(sorted(pool,key=lambda j:-k[i,j])[:12])
                ex=[fields(rows[j]) | {'labels':rows[j]['expected']} for j in near]
                body=payload('luna',rubric,fields(rows[i]))
                body['input']=PREFIX+json.dumps({'examples':ex,'target':fields(rows[i])},ensure_ascii=False)
                p_list.append(classify_cache(body,mapping,token,root))
            return p_list
        for ix,dist in enumerate(pool_results(one,te)):
            i=te[ix]
            for f,lab in rubric.items():
                arr=np.array([[p[f][l] for l in lab] for p in dist])
                avg=arr.mean(axis=0)
                for m,ps in [('one',arr[0]),('five',avg),('five_local',.7*avg+.3*local[f][ix])]:
                    prob[m][i][f]=dict(zip(lab,ps.tolist(),strict=True))
        print('bag',seed,tag,fold,flush=True)
    for m in methods:
        pred=[{f:max(q,key=q.get) for f,q in p.items()} for p in prob[m]]
        score=metrics(rows,pred)
        save_json(DATA/f'research-bag-{m}-{seed}{tag}.json',dict(ids=[r['id'] for r in rows],
                predictions=pred,probabilities=prob[m],metrics=score))
        print(m,seed,tag,score,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds',type=int,nargs='+',default=[42])
    parser.add_argument('--stress',choices=['families','categories'])
    parser.add_argument('--offline',action='store_true')
    args=parser.parse_args()
    from .audit_factor_splits import group_tasks
    for seed in args.seeds:
        run(seed,args.offline,group_tasks(args.stress) if args.stress else None,'-'+args.stress if args.stress else '')
