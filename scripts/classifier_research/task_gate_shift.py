"""Hold out each board category in its entirety and purge cross-category title families."""
import json,warnings
import numpy as np
from threadpoolctl import threadpool_limits
from .task_gate_data import OUT, cats,y,titles,groups,save
from .task_gate_benchmark import evaluate_fold,ConvergenceWarning
from .task_gate_policies import load_features,fit_policies
from .task_gate_residual import data,prediction
from .task_gate_augment import models

def main():
    warnings.filterwarnings('ignore',category=ConvergenceWarning)
    categories=np.array(cats);results={};details=[]
    a=load_features();b=data()
    with threadpool_limits(limits=1):
        for cat in sorted(set(cats)):
            te=np.flatnonzero(categories==cat)
            tr=np.flatnonzero((categories!=cat)&~np.isin(groups,groups[te]))
            assert len(set(groups[te])&set(groups[tr]))==0
            details.append(dict(category=cat,test=len(te),train=len(tr),purged=len(y)-len(te)-len(tr)))
            scores={k:v>0 for k,v in evaluate_fold(tr,te).items()}
            scores.update(fit_policies(a,tr,a,te)[0]);scores.update(prediction(b,tr,b,te))
            for k,v in scores.items():results.setdefault(k,np.zeros(len(y),bool))[te]=v
    save('category-shift.json',{k:v.tolist() for k,v in results.items()})
    save('category-shift-folds.json',details)
if __name__=='__main__':main()
