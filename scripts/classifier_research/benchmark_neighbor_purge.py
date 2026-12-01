"""Keep evaluation folds fixed; remove related training rows for each target or matched random rows."""
import argparse
import json
import numpy as np
from dotenv import dotenv_values
from scripts.benchmark_hosted_factors import payload
from scripts.benchmark_luna_folds import DATA,ROOT
from .benchmark_prompt_behaviors import classify_cache,pool_results
from .benchmark_retrieval_research import PREFIX,fields,folds,lexical_kernel,load_data,metrics
from .benchmark_task_signals import save_json
from .audit_factor_splits import group_tasks


def run(seed,offline=False):
    rows,rubric,groups=load_data()
    families=group_tasks('families')
    cats=np.array([r['input']['category'] or '' for r in rows])
    root=DATA/'research-bagging-requests'
    mapping={f:{v:v for v in labels} for f,labels in rubric.items()}
    token=None if offline else dotenv_values(ROOT/'.env').get('OPENAI_API_KEY')
    methods=['purge_family','random_family','purge_category','random_category']
    pred={m:[None]*len(rows) for m in methods}
    history={m:[] for m in methods}
    for fold,(tr,te) in enumerate(folds(rows,groups,seed),1):
        assert set(groups[tr]).isdisjoint(groups[te])
        def test(i):
            results={}
            for mode in methods:
                cov=families if mode.endswith('family') else cats
                remove=tr[cov[tr]==cov[i]]
                if mode.startswith('random'):
                    remove=np.random.default_rng(361+int(i)).choice(tr,size=len(remove),replace=False)
                pool=np.setdiff1d(tr,remove)
                sim=lexical_kernel(rows,pool)
                ns=sorted(sorted(pool,key=lambda j:-sim[i,j])[:12])
                ex=[fields(rows[j]) | {'labels':rows[j]['expected']} for j in ns]
                b=payload('luna',rubric,fields(rows[i]))
                b['input']=PREFIX+json.dumps({'examples':ex,'target':fields(rows[i])},ensure_ascii=False)
                p=classify_cache(b,mapping,token,root)
                results[mode]=({f:max(v,key=v.get) for f,v in p.items()},len(remove))
            return i,results
        for i,items in pool_results(test,te):
            for m,(v,n) in items.items():
                pred[m][i]=v
                history[m].append(n)
        print(seed,fold,'paired purge',flush=True)
    for m in methods:
        score=metrics(rows,pred[m])
        save_json(DATA/f'research-purge-{m}-{seed}.json',dict(ids=[r['id'] for r in rows],metrics=score,
                 predictions=pred[m],n_affected=int(np.count_nonzero(history[m])),mean_removed=np.mean(history[m])))
        print(seed,m,score,'affected',np.count_nonzero(history[m]),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--offline',action='store_true')
    args=parser.parse_args()
    run(42,args.offline)
