"""How many historical examples do the inexpensive learned gates usefully exploit?"""
import json
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from .task_gate_data import OUT,groups,y,titles,seeds,splits,save
from .task_gate_benchmark import Xshape,rule_score,metrics
from .task_gate_augment import models

def predict(ids,te):
    r=np.array([rule_score(s) for s in Xshape]); raw=np.load(OUT/'nli.npy')
    pos=json.loads((OUT/'pos.json').read_text())
    v=DictVectorizer()
    ptrain=v.fit_transform([pos[i] for i in ids]);ptest=v.transform([pos[i] for i in te])
    res={}
    for name,c,left,right in [('Structure logistic',5,Xshape[ids],Xshape[te]),
                              ('Rule then POS syntax logistic',1,ptrain,ptest),('Residual NLI all',3,raw[ids],raw[te])]:
        model=LogisticRegression(C=c,class_weight='balanced',max_iter=500).fit(left,y[ids])
        pp=model.predict(right)>0
        if name!='Structure logistic':pp=np.where(r[te]<0,False,np.where(r[te]==1,True,pp))
        res[name]=pp
    res.update(models(ids,[titles[i] for i in te],weights=(.25,),forms=('shape',)))
    return res
def main():
    result={}
    with threadpool_limits(limits=1):
        for seed in seeds:
            history={};sizes={}
            for fold,(tr,te) in enumerate(splits(seed)):
                rng=np.random.default_rng(seed*7+fold)
                ranking=rng.permutation(np.unique(groups[tr]))
                for frac in (.25,.5,.75,1.):
                    n=max(2,int(len(ranking)*frac))
                    ids=tr[np.isin(groups[tr],ranking[:n])]
                    while len(np.unique(y[ids]))<2:
                        n+=1;ids=tr[np.isin(groups[tr],ranking[:n])]
                    key=str(frac);sizes.setdefault(key,[]).append(len(ids))
                    for name,p in predict(ids,te).items():
                        history.setdefault(key,{}).setdefault(name,np.zeros(len(y),bool))[te]=p
            result[str(seed)]={key:dict(average_train_rows=float(np.mean(sizes[key])),
                                      methods={name:metrics(y,p) for name,p in values.items()})
                              for key,values in history.items()}
    save('learning-curve.json',result)
if __name__=='__main__':main()
