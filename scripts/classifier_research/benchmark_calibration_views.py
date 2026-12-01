"""Compare prompt-order ensembling and contextual calibration offline."""
import argparse
import json
import numpy as np

from .benchmark_retrieval_research import DATA,load_data,folds,metrics
from .benchmark_task_signals import save_json


def normalize(values):
    return values/values.sum(axis=1,keepdims=True)


def run(seed):
    rows,rubric,groups=load_data()
    ids=[r['id'] for r in rows]
    d=json.loads((DATA/f'research-stacked-{seed}.json').read_text())
    assert d['ids']==ids
    base=d['probabilities']['luna']
    probabilities={}
    for m in ('empty','reverse_examples','reverse_choices','nearest_last','coded'):
        p=json.loads((DATA/f'research-prompt-{m}-{seed}.json').read_text())
        assert p['ids']==ids
        probabilities[m]=p['probabilities']
    outputs={}
    for tr,te in folds(rows,groups,seed):
        for f,labels in rubric.items():
            def matrix(data):
                return np.array([[data[i][f][k] for k in labels] for i in te])
            lp=matrix(base)
            empty=np.maximum(matrix(probabilities['empty']),.005)
            y=[rows[i]['expected'][f] for i in tr]
            prior=(np.array([y.count(k) for k in labels])+1)/(len(tr)+len(labels))
            order=(lp+matrix(probabilities['reverse_examples'])+matrix(probabilities['reverse_choices']))/3
            vote=(order*3+matrix(probabilities['nearest_last'])+matrix(probabilities['coded']))/5
            methods={'order_mean':order,'five_views':vote,'divide_null':lp/empty,
                     'prior_null':lp*np.sqrt(prior/empty)}
            for method,p in methods.items():
                if method not in outputs:outputs[method]=[{} for _ in rows]
                for i,v in zip(te,normalize(p),strict=True):
                    outputs[method][i][f]=dict(zip(labels,v.tolist(),strict=True))
    for method,dists in outputs.items():
        pred=[{f:max(p,key=p.get) for f,p in v.items()} for v in dists]
        scores=metrics(rows,pred)
        print(seed,method,scores)
        save_json(DATA/f'research-cal-{method}-{seed}.json',dict(ids=ids,probabilities=dists,predictions=pred,metrics=scores))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds',nargs='+',default=[42,17],type=int)
    for seed in parser.parse_args().seeds:run(seed)
