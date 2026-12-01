"""Evaluate fixed gates, fitted blends and train-only threshold/policy selection."""
import json
from collections import Counter
import numpy as np
from sklearn.linear_model import LogisticRegression
from .task_gate_data import OUT, y, titles, seeds, splits, save
from .task_gate_benchmark import Xshape, rule_score, structure, metrics
from .task_gate_challenge import PAIRS

def load_features(challenge=False):
    prefix='challenge-' if challenge else ''
    tasks=[s for pair in PAIRS for s in pair] if challenge else titles
    suffix='' if challenge else '-42'
    nli=np.load(OUT/(prefix+'nli.npy'))
    diff=nli[:,::2]-nli[:,1::2]
    q={kind:np.array(json.loads((OUT/f'{prefix}qwen-{kind}{suffix}.json').read_text()),dtype=float)
       for kind in ('short','rubric')}
    shape=np.array([structure(s) for s in tasks])
    rule=np.array([rule_score(s) for s in shape])
    return dict(diff=diff,q=q,shape=shape,rule=rule,nli=nli)

def choices(data):
    q={n:(v>.5) for n,v in data['q'].items()}
    rule=data['rule']; diff=data['diff'];mean=diff.mean(1)
    fixed={'Rules only':rule>0,'Qwen short only':q['short'],'Qwen rubric only':q['rubric'],
           'NLI mean only':mean>0}
    for name,pred in [('Qwen short',q['short']),('Qwen rubric',q['rubric']),('DeBERTa',mean>0)]:
        fixed['Rule veto + '+name]=(rule>=0)&pred
        fixed['Rule then '+name]=np.where(rule<0,False,np.where(rule==1,True,pred))
    fixed['Two Qwen prompts AND']=q['short']&q['rubric']
    fixed['Two Qwen prompts OR']=q['short']|q['rubric']
    fixed['Qwen and NLI majority']=(q['short'].astype(int)+q['rubric']+(mean>0))>=2
    fixed['Cheap pass + Qwen veto']=(rule>=0)&((rule==1)|q['short']|q['rubric'])
    return fixed

def fit_policies(train,ids,test,te):
    label=y[ids]; base=choices(train); target=choices(test)
    result=dict(target)
    # All scores for these candidates are from fixed predictors, independent of personal labels.
    # Ranking on training rows is sufficient; there are no inner-learned predictions to leak.
    def key(pred):
        m=metrics(label,pred[ids])
        return m['balanced'],m['accuracy']
    win=max(base,key=lambda n:key(base[n]))
    result['Train-selected fixed policy']=target[win]
    a,b=train['diff'].mean(1),test['diff'].mean(1)
    grid=np.linspace(-.8,.8,33)
    for name,goal in [('Balanced threshold','balanced'),('Accuracy threshold','accuracy')]:
        def threshold_key(v):
            met=metrics(label,a[ids]>v)
            return met[goal],-abs(v)
        threshold=max(grid,key=threshold_key)
        result['NLI '+name]=b>threshold
    def features(data,kind):
        arr=[data['q']['short'],data['q']['rubric']]
        if kind=='small':arr += [data['rule'],data['diff'].mean(1)]
        else:arr += [*data['nli'].T,*data['shape'].T]
        return np.stack(arr,axis=1)
    for kind in ('small','full'):
        for bal in (True,False):
            clf=LogisticRegression(C=1.,class_weight='balanced' if bal else None,max_iter=500)
            clf.fit(features(train,kind)[ids],label)
            result['Fusion '+kind+' '+('balanced' if bal else 'unweighted')]=clf.predict(features(test,kind))>0
    return {n:p[te] for n,p in result.items()},win

def main():
    train=load_features();ranklog={}
    for seed in seeds:
        preds={}; selected=[]
        for ids,te in splits(seed):
            vals,win=fit_policies(train,ids,train,te);selected.append(win)
            for n,v in vals.items():preds.setdefault(n,np.zeros(len(y),bool))[te]=v
        save(f'policies-{seed}.json',{n:v.tolist() for n,v in preds.items()})
        ranklog[str(seed)]=selected
    save('policy-selections.json',ranklog)
    if (OUT/'challenge-qwen-rubric.json').exists() and (OUT/'challenge-nli.npy').exists():
        test=load_features(True)
        vals,_=fit_policies(train,np.arange(len(y)),test,np.arange(len(test['rule'])))
        save('challenge-policies.json',{n:v.tolist() for n,v in vals.items()})
    print('Eligible fallthroughs',sum(train['rule']==.1),len(y),'selection',Counter(n for f in ranklog.values() for n in f))
if __name__=='__main__':main()
