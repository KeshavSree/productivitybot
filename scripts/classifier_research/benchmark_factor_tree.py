"""Factor a multiclass judgment into smaller labeled decisions, with train-only examples."""
import argparse
import json

import numpy as np
from dotenv import dotenv_values

from scripts.benchmark_luna_folds import DATA,ROOT
from .benchmark_prompt_behaviors import classify_cache,pool_results
from .benchmark_retrieval_research import fields,folds,lexical_kernel,load_data,metrics
from .benchmark_task_signals import save_json


def branches(rubric):
    c0,c1,c2,c3=rubric['capability']
    x0,x1,x2=rubric['context']
    r0,r1,r2,r3=rubric['risk']
    return [
        ('possible','capability','Could the agent execute the full flow if authorized? Assess ability independently of quality.',
            {'full workflow possible':[c0,c1],'partial or no help':[c2,c3]}),
        ('authorized','capability','Assuming it can do the complete digital workflow, what is its access status?',
            {c0:[c0],c1:[c1]}),
        ('assist','capability','Assuming it cannot perform the whole task, could it still gather useful context?',
            {c2:[c2],c3:[c3]}),
        ('enough','context','Using only title and category, is the available context sufficient for a good job?',
            {x0:[x0],'missing context':[x1,x2]}),
        ('clarify','context','When context is missing, apply the human’s distinction between clarification and incomplete context.',
            {x1:[x1],x2:[x2]}),
        ('privacy','risk','Would this human classify this task as Private? Use the examples to infer what they personally reserve for this label.',
            {'Private':[r3],'ordinary risk scale':[r0,r1,r2]}),
        ('severity','risk','Assuming an ordinary non-Private task, how costly would a mistake be to this user?',
            {r0:[r0],r1:[r1],r2:[r2]})]


def run(mode,seed,offline=False,override=None,tag=''):
    rows,rubric,groups=load_data()
    if override is not None: groups=override
    nodes=branches(rubric)
    pred=[None]*len(rows)
    probs=[None]*len(rows)
    root=DATA/'research-tree-requests'
    root.mkdir(exist_ok=True)
    token=None if offline else dotenv_values(ROOT/'.env').get('OPENAI_API_KEY')
    for fold,(tr,te) in enumerate(folds(rows,groups,seed),1):
        assert set(groups[tr]).isdisjoint(groups[te])
        sim=lexical_kernel(rows,tr)
        def one(i):
            questions=[]
            known={}
            mapping={}
            for name,f,instruction,classes in nodes:
                lookup={leaf:branch for branch,leaves in classes.items() for leaf in leaves}
                candidates=sorted([j for j in tr if rows[j]['expected'][f] in lookup],key=lambda j:-sim[i,j])
                which={j:lookup[rows[j]['expected'][f]] for j in candidates}
                observed=set(which.values())
                if len(observed)==1:
                    # The user has supplied no positive examples for the other branch.
                    known[name]={k:float(k in observed) for k in classes}
                    continue
                if mode=='nature':
                    selected=candidates[:12]
                else:
                    selected=[]
                    for group in classes:
                        selected += [j for j in candidates if which[j]==group][:max(1,12//len(classes))]
                    selected += [j for j in candidates if j not in selected][:12-len(selected)]
                ex=[fields(rows[j]) | {'human_answer':which[j]} for j in sorted(selected)]
                q={'name':name,'type':'choice','instructions':instruction+'\nExamples: '+json.dumps(ex),
                   'choices':[{'value':b,'description':b} for b in classes]}
                questions.append(q)
                mapping[name]={v:v for v in classes}
            body={'model':'gpt-6-luna','input':'Predict the human judgments for this target: '+json.dumps(fields(rows[i])),
                  'questions':questions}
            p=known | classify_cache(body,mapping,token,root)
            out={f:{lab:1. for lab in labels} for f,labels in rubric.items()}
            for name,f,_,classes in nodes:
                for b,leaves in classes.items():
                    for leaf in leaves: out[f][leaf]*=p[name][b]
            assert all(abs(sum(v.values())-1)<.03 for v in out.values())
            return i,out
        for i,p in pool_results(one,te):
            probs[i]=p
            pred[i]={f:max(v,key=v.get) for f,v in p.items()}
        print(mode,seed,fold,flush=True)
    m=metrics(rows,pred)
    save_json(DATA/f'research-tree-{mode}-{seed}{tag}.json',dict(ids=[r['id'] for r in rows],
              predictions=pred,probabilities=probs,metrics=m))
    print(mode,seed,m,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('methods',nargs='+',choices=['nature','balanced'])
    parser.add_argument('--seeds',type=int,nargs='+',default=[42])
    parser.add_argument('--offline',action='store_true')
    args=parser.parse_args()
    for seed in args.seeds:
        for method in args.methods:run(method,seed,args.offline)
