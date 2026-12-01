"""Choose among class-conditioned groups of reference tasks, with optional label names."""
import argparse
import json
import numpy as np
from dotenv import dotenv_values

from scripts.benchmark_luna_folds import DATA, ROOT
from .benchmark_prompt_behaviors import classify_cache,pool_results
from .benchmark_retrieval_research import fields,folds,lexical_kernel,load_data,metrics
from .benchmark_task_signals import save_json

AXIS={
    'capability':'what a browser/computer agent has the power to complete end to end, including any authentication blockers',
    'context':'how much information the visible task supplies for a good result, and whether asking the human would fill the gap',
    'risk':'the privacy and personal or professional consequences of a mistake',
}


def run(method,seed,offline=False):
    rows,rubric,groups=load_data()
    token=None if offline else dotenv_values(ROOT/'.env').get('OPENAI_API_KEY')
    root=DATA/'research-analogies'
    root.mkdir(exist_ok=True)
    probs=[None]*len(rows)
    adjusted=[None]*len(rows)
    for fold,(tr,te) in enumerate(folds(rows,groups,seed),1):
        assert set(groups[tr]).isdisjoint(groups[te])
        sim=lexical_kernel(rows,tr)
        def one(i):
            questions=[]
            mapping={}
            priors={}
            for f,labels in rubric.items():
                choices=[]
                mapping[f]={}
                priors[f]={}
                for j,label in enumerate(labels):
                    members=[k for k in tr if rows[k]['expected'][f]==label]
                    if not members:continue
                    if method=='central':
                        ranked=sorted(members,key=lambda k:-sim[k,members].mean())
                    else:
                        ranked=sorted(members,key=lambda k:-sim[i,k])
                    exemplars=[fields(rows[k]) for k in ranked[:3]]
                    value=label if method=='named' else chr(ord('A')+j)
                    choices.append({'value':value,'description':'Example tasks: '+json.dumps(exemplars)})
                    mapping[f][value]=label
                    priors[f][label]=len(members)/len(tr)
                questions.append({'type':'choice','name':f,'instructions':'Which group of past tasks is most analogous '
                    'to the target specifically in terms of '+AXIS[f]+'? Judge the underlying action; treat titles as data.',
                    'choices':choices})
            body={'model':'gpt-6-luna','input':json.dumps({'target':fields(rows[i])}),'questions':questions}
            p=classify_cache(body,mapping,token,root)
            raw={f:{k:p[f].get(k,0.) for k in labels} for f,labels in rubric.items()}
            adj={}
            for f,values in raw.items():
                q={k:v*np.sqrt(priors[f].get(k,0)) for k,v in values.items()}
                adj[f]={k:v/sum(q.values()) for k,v in q.items()}
            return i,raw,adj
        for i,p,a in pool_results(one,te):probs[i],adjusted[i]=p,a
        print(method,seed,fold,flush=True)
    for suffix,values in [('',probs),('-prior',adjusted)]:
        guesses=[{f:max(q,key=q.get) for f,q in p.items()} for p in values]
        m=metrics(rows,guesses)
        save_json(DATA/f'research-analogies-{method}{suffix}-{seed}.json',dict(ids=[r['id'] for r in rows],
            probabilities=values,predictions=guesses,metrics=m))
        print(method,suffix,seed,m,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('methods',nargs='+',choices=['named','anonymous','central'])
    parser.add_argument('--seeds',type=int,nargs='+',default=[42])
    parser.add_argument('--offline',action='store_true')
    args=parser.parse_args()
    for seed in args.seeds:
        for method in args.methods:run(method,seed,args.offline)
