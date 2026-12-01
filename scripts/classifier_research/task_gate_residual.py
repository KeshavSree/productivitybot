"""Fit residual classifiers only where a deterministic gate needs a decision."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize
from sklearn.dummy import DummyClassifier
from threadpoolctl import threadpool_limits
from .task_gate_data import OUT,y,titles,groups,seeds,splits,save
from .task_gate_benchmark import Xshape,rule_score,structure
from .task_gate_challenge import PAIRS
from .task_gate_augment import design

def data(external=False):
    prefix='challenge-' if external else ''
    text=[s for pair in PAIRS for s in pair] if external else titles
    shape=np.array([structure(s) for s in text])
    nli=np.load(OUT/(prefix+'nli.npy'));gte=np.load(OUT/(prefix+'gte.npz'))['title']
    return dict(text=text,shape=shape,rule=np.array([rule_score(s) for s in shape]),nli=nli,gte=gte)
def prediction(a,train,b,test):
    eligible_test=test[b['rule'][test]==.1]
    res={}
    for mode,weight in [('all',1),('weighted',.2),('ambiguous',0)]:
        train_ids=train if weight else train[a['rule'][train]==.1]
        sample_weight=np.where(a['rule'][train_ids]==.1,1.,weight)
        if not len(eligible_test):
            for kind in ('shape','text/shape','GTE','NLI'):
                res[f'Residual {kind} {mode}']=b['rule'][test]>0
            continue
        design_text=design([a['text'][i] for i in train_ids],[b['text'][i] for i in eligible_test],'shape')
        center=a['gte'][train_ids].mean(0)
        pairs={'shape':(a['shape'][train_ids],b['shape'][eligible_test]),'text/shape':design_text,
              'GTE':(normalize(a['gte'][train_ids]-center),normalize(b['gte'][eligible_test]-center)),
              'NLI':(a['nli'][train_ids],b['nli'][eligible_test])}
        for kind,(left,right) in pairs.items():
            classifier=(LogisticRegression(C=3,class_weight='balanced',max_iter=500)
                        if len(np.unique(y[train_ids]))>1 else DummyClassifier(strategy='most_frequent'))
            classifier.fit(left,y[train_ids],sample_weight=sample_weight)
            pred=b['rule'][test]>0
            pred[b['rule'][test]==.1]=classifier.predict(right)>0
            res[f'Residual {kind} {mode}']=pred
    return res
def main():
    a=data();b=data(True)
    with threadpool_limits(limits=1):
        for seed in seeds:
            results={}
            for train,test in splits(seed):
                for name,v in prediction(a,train,a,test).items():
                    results.setdefault(name,np.zeros(len(y),bool))[test]=v
            save(f'residual-{seed}.json',{n:v.tolist() for n,v in results.items()})
        res=prediction(a,np.arange(len(y)),b,np.arange(len(b['text'])))
        save('challenge-residual.json',{n:v.tolist() for n,v in res.items()})
if __name__=='__main__':main()
