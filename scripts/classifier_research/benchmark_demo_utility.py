"""Learn demonstration utility from single-demo training trials, then rerank candidates."""
import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from dotenv import dotenv_values
from scipy.stats import rankdata
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from scripts.benchmark_hosted_factors import payload
from scripts.benchmark_luna_folds import DATA,ROOT
from .benchmark_retrieval_research import PREFIX,load_data,fields,folds,lexical_kernel,metrics
from .benchmark_prompt_behaviors import classify_cache
from .benchmark_task_signals import signals,save_json


def run(seed,offline=False):
    rows,rubric,groups=load_data()
    ids=[r['id'] for r in rows]
    z=signals(rows)
    emb=np.load(DATA/'research-minilm-vectors.npz')
    assert emb['ids'].tolist()==ids
    semantic=emb['title']@emb['title'].T
    cache_dir=DATA/'research-demonstration-utility'
    cache_dir.mkdir(exist_ok=True)
    token=None if offline else dotenv_values(ROOT/'.env').get('OPENAI_API_KEY')
    identity={f:{v:v for v in labels} for f,labels in rubric.items()}
    def predict(i,neighbors):
        examples=[fields(rows[j]) | {'labels':rows[j]['expected']} for j in sorted(neighbors)]
        body=payload('luna',rubric,fields(rows[i]))
        body['input']=PREFIX+json.dumps({'examples':examples,'target':fields(rows[i])},ensure_ascii=False)
        return classify_cache(body,identity,token,cache_dir)
    probs=[None]*len(rows)
    for fold,(tr,te) in enumerate(folds(rows,groups,seed),1):
        assert set(groups[tr]).isdisjoint(groups[te])
        lex=lexical_kernel(rows,tr)
        def features(i,j):
            a,b=rows[i]['input'],rows[j]['input']
            return [lex[i,j],semantic[i,j],float(a['category']==b['category']),
                    *np.abs(z[i]-z[j]), *[float(rows[j]['expected'][f]==lab)
                    for f,labels in rubric.items() for lab in labels]]
        sampled=[]
        for i in tr:
            candidates=[j for j in tr if groups[i]!=groups[j]]
            # Four diverse candidates selected without access to the target's label.
            closest=max(candidates,key=lambda j:lex[i,j])
            others=[j for j in candidates if j!=closest]
            second=max(others,key=lambda j:semantic[i,j])
            remaining=[j for j in others if j!=second]
            random_order=sorted(remaining,key=lambda j:hashlib.sha256(f'{ids[i]}|{ids[j]}'.encode()).digest())
            sampled.extend((i,j) for j in [closest,second,*random_order[:2]])
        def trial(pair):
            i,j=pair
            assert i in tr and j in tr and groups[i]!=groups[j]
            dist=predict(i,[j])
            return [dist[f][rows[i]['expected'][f]] for f in rubric]
        with ThreadPoolExecutor(max_workers=3) as pool:
            scores=np.array(list(pool.map(trial,sampled))).reshape(len(tr),4,-1)
        # Center within each target. The model should learn which example helps, not which target is easy.
        raw_x=np.array([features(i,j) for i,j in sampled]).reshape(len(tr),4,-1)
        x=(raw_x-raw_x.mean(axis=1,keepdims=True)).reshape(len(sampled),-1)
        y=(scores-scores.mean(axis=1,keepdims=True)).reshape(len(sampled),-1)
        scaler=StandardScaler(with_mean=False).fit(x)
        model=Ridge(alpha=64.,fit_intercept=False).fit(scaler.transform(x),y)
        def decide(i):
            x=np.array([features(i,j) for j in tr])
            utility=model.predict(scaler.transform(x)).mean(axis=1)
            # Retain lexical relevance. Compare relative rank because utility and cosine have different scales.
            combined=.65*rankdata(lex[i,tr])+.35*rankdata(utility)
            selected=tr[np.argsort(-combined,kind='stable')[:12]]
            return i,predict(i,selected)
        with ThreadPoolExecutor(max_workers=3) as pool:
            for i,p in pool.map(decide,te):probs[i]=p
        print('utility',seed,'fold',fold,'training trials',len(sampled),flush=True)
    predictions=[{f:max(q,key=q.get) for f,q in p.items()} for p in probs]
    m=metrics(rows,predictions)
    save_json(DATA/f'research-utility-{seed}.json',dict(ids=ids,predictions=predictions,probabilities=probs,metrics=m))
    print(seed,m,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds',type=int,nargs='+',default=[42])
    parser.add_argument('--offline',action='store_true')
    args=parser.parse_args()
    for seed in args.seeds:run(seed,args.offline)
