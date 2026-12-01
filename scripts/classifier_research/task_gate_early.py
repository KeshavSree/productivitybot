"""Reduce local NLI work after structural routing; log operations and exactness."""
import itertools,json
import numpy as np
from .task_gate_data import OUT,titles,y,seeds,splits,save
from .task_gate_benchmark import structure,rule_score,metrics
from .task_gate_challenge import PAIRS

def arrays(challenge=False,model='large'):
    text=[s for p in PAIRS for s in p] if challenge else titles
    prefix='challenge-' if challenge else ''
    name='nli.npy' if model=='large' else 'nli-xsmall-plain.npy'
    raw=np.load(OUT/(prefix+name));diff=raw[:,::2]-raw[:,1::2]
    rules=np.array([rule_score(structure(s)) for s in text])
    return rules,diff
def policy(r,d,order,cut=2):
    # A pair score is bounded by [-1,1]; after two, |sum|>1 guarantees the same
    # decision as evaluating all three. The optional first-pair cutoff is approximate.
    first,second,third=d[:,order].T
    queries=np.zeros(len(r),int);pred=r>0
    for i in np.flatnonzero(r==.1):
        queries[i]=1;s=first[i]
        if abs(s)<cut:
            queries[i]+=1;s+=second[i]
            if abs(s)<=1:
                queries[i]+=1;s+=third[i]
        pred[i]=s>0
    return pred,queries
def report(a,b,ids):
    rule,d=a;rr,dd=b
    base=np.where(rule<0,False,np.where(rule==1,True,d.mean(1)>0))
    variants={};costs={}
    order=(1,0,2)
    def add(name,order,cut):
        pred,count=policy(rr,dd,order,cut)
        variants[name]=pred;costs[name]=count
    for cut in (2,.95,.8,.5,.25):
        add(f'Cascade early {cut}',order,cut)
    choices=[(k,c) for k in itertools.permutations(range(3)) for c in (2,.95,.8,.5,.25)]
    for budget in (0,1):
        feasible=[]
        for order,cut in choices:
            p,queries=policy(rule,d,order,cut)
            changes=sum(p[ids]!=base[ids])
            if changes<=budget:feasible.append((queries[ids].sum(),changes,order,cut))
        _,_,order,cut=min(feasible)
        add(f'Cascade train-tuned early {budget}',order,cut)
    return variants,costs

def main():
    a=arrays();b=arrays(True)
    for seed in seeds:
        result={};cost={}
        for tr,te in splits(seed):
            p,c=report(a,a,tr)
            for name in p:
                result.setdefault(name,np.zeros(len(y),bool))[te]=p[name][te]
                cost.setdefault(name,np.zeros(len(y),int))[te]=c[name][te]
        save(f'early-{seed}.json',{k:v.tolist() for k,v in result.items()})
        save(f'early-cost-{seed}.json',{k:v.tolist() for k,v in cost.items()})
    p,c=report(a,b,np.arange(len(y)))
    save('challenge-early.json',{k:v.tolist() for k,v in p.items()})
    for ext in (False,True):
        r,d=arrays(ext)
        target=np.where(r<0,False,np.where(r==1,True,d.mean(1)>0))
        for order in itertools.permutations(range(3)):
            pred,_=policy(r,d,order)
            assert np.array_equal(pred,target)
if __name__=='__main__':main()
