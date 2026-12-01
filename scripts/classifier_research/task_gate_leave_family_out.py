"""Replay one previously unseen title family at a time with all other history available."""
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from .task_gate_data import OUT,y,titles,groups,save
from .task_gate_scorecard import get,checked
from .task_gate_augment import design,models
from .task_gate_benchmark import Xshape,rule_score
def main():
    pos=get('pos.json');rule=np.array([rule_score(s) for s in Xshape]);nli=np.load(OUT/'nli.npy')
    nli=(nli[:,::2]-nli[:,1::2]).mean(1)>0
    output=np.zeros(len(y),bool);fallbacks=0
    with threadpool_limits(limits=1):
        for group in np.unique(groups):
            test=np.flatnonzero(groups==group);train=np.flatnonzero(groups!=group)
            txt=[titles[i] for i in test];v=DictVectorizer()
            a=v.fit_transform([pos[i] for i in train]);b=v.transform([pos[i] for i in test])
            p=LogisticRegression(C=1,class_weight='balanced').fit(a,y[train]).predict(b)
            a,b=design([titles[i] for i in train],txt,'shape')
            rr=LogisticRegression(C=3,class_weight='balanced',max_iter=500).fit(a,y[train]).predict(b)
            aux=models(train,txt,weights=(.25,),forms=('shape',))['Aux shape SVM w0.25']
            route=rule[test];v=np.where(route==.1,p,route>0).astype(int)+aux+np.where(route==.1,rr,route>0)
            call=(route==.1)&(v>0)&(v<3)
            output[test]=np.where(call,nli[test],np.where(route==.1,v>=2,route>0))
            fallbacks+=int(call.sum())
    m=checked(y,output);save('leave-one-family-out.json',dict(metrics=m,fallbacks=fallbacks,groups=len(np.unique(groups))))
    print(m,'fallbacks',fallbacks)
if __name__=='__main__':main()
