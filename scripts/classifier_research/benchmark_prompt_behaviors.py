"""Ablations for order, arbitrary labels and content-free contextual calibration."""
import argparse
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from dotenv import dotenv_values
from sklearn.feature_extraction.text import TfidfVectorizer

from scripts.benchmark_hosted_factors import payload
from scripts.benchmark_luna_folds import DATA,ROOT,query
from .benchmark_retrieval_research import PREFIX, fields, folds, lexical_kernel, load_data, metrics
from .benchmark_task_signals import digest,save_json


def method_body(rows,rubric,i,order,method):
    codes={f:{lab:chr(ord('A')+j) if method=='coded' else lab for j,lab in enumerate(labels)}
           for f,labels in rubric.items()}
    def visible(j):
        task=fields(rows[j])
        if method in ('title_only','hide_category'): task['category']=None
        if method=='category_only': task['title']=''
        return task
    examples=[visible(j) | {'labels':{f:codes[f][v] for f,v in rows[j]['expected'].items()}} for j in order]
    target=visible(i) if method!='empty' else {'title':'N/A','category':'N/A'}
    body=payload('luna',rubric,target)
    body['input']=PREFIX+json.dumps({'examples':examples,'target':target},ensure_ascii=False)
    for q in body['questions']:
        f=q['name']
        if method=='coded':
            q['instructions']=f"Predict the annotator's {f} code using the examples. Each code is an arbitrary symbol."
            q['choices']=[{'value':v,'description':v} for v in codes[f].values()]
        elif method=='reverse_choices':
            q['choices'].reverse()
    return body,{f:{v:k for k,v in d.items()} for f,d in codes.items()}


CACHE_LOCKS = [threading.Lock() for _ in range(64)]


def classify_cache(body,mapping,token,cache_dir):
    key = digest(body)
    with CACHE_LOCKS[int(key[:4],16) % len(CACHE_LOCKS)]:
        return _fetch(body,mapping,token,cache_dir/(key+'.json'))


def _fetch(body,mapping,token,path):
    if path.exists():
        return json.loads(path.read_text())
    if not token:raise SystemExit('Missing response in offline mode.')
    results=query(json.dumps(body).encode(),token)
    probs={a['name']:{mapping[a['name']][entry['value']]:entry['probability'] for entry in a['probabilities']}
           for a in results if a['type']=='choice'}
    if set(probs)!=set(mapping) or any(set(probs[f])!=set(conversion.values()) for f,conversion in mapping.items()):
        raise ValueError('Incomplete decision.')
    save_json(path,probs)
    return probs


def run(method,seed,offline=False):
    rows,rubric,groups=load_data()
    cache_dir=DATA/'research-prompt-behaviors'
    cache_dir.mkdir(exist_ok=True)
    token=None if offline else dotenv_values(ROOT/'.env').get('OPENAI_API_KEY')
    pred=[None]*len(rows)
    probs=[None]*len(rows)
    for fold,(tr,te) in enumerate(folds(rows,groups,seed),1):
        assert set(groups[tr]).isdisjoint(groups[te])
        sim=lexical_kernel(rows,tr)
        if method in ('title_only','retrieve_titles'):
            docs=[r['input']['title'] for r in rows]
            vec=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5)).fit([docs[j] for j in tr]).transform(docs)
            sim=(vec@vec.T).toarray()
        elif method=='category_only':
            categories=np.array([r['input']['category'] or '' for r in rows])
            sim=(categories[:,None]==categories).astype(float)
        def one(i):
            near=sorted(tr.tolist(),key=lambda j:-sim[i,j])[:12]
            if method=='nearest_last':
                order=near[::-1]
            elif method=='reverse_examples':
                order=sorted(near,reverse=True)
            else:
                order=sorted(near)
            body,mapping=method_body(rows,rubric,i,order,method)
            p=classify_cache(body,mapping,token,cache_dir)
            return i,p
        for i,p in pool_results(one,te):
            pred[i]={f:max(q,key=q.get) for f,q in p.items()}
            probs[i]=p
        print(method,seed,fold,flush=True)
    m=metrics(rows,pred)
    save_json(DATA/f'research-prompt-{method}-{seed}.json',dict(ids=[r['id'] for r in rows],
        predictions=pred,probabilities=probs,metrics=m))
    print(method,seed,m,flush=True)


def pool_results(fn,ids):
    with ThreadPoolExecutor(max_workers=3) as pool:
        yield from pool.map(fn,ids)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('methods',nargs='+',choices=['nearest_last','reverse_examples','reverse_choices','coded','empty','title_only','hide_category','retrieve_titles','category_only'])
    parser.add_argument('--seeds',type=int,nargs='+',default=[42])
    parser.add_argument('--offline',action='store_true')
    args=parser.parse_args()
    for seed in args.seeds:
        for method in args.methods: run(method,seed,args.offline)
