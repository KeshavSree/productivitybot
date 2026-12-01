"""Perturb the outer-test labels in memory and repeat learned predictions."""
import warnings
import numpy as np
from threadpoolctl import threadpool_limits
from .task_gate_data import y,splits,titles,save
from .task_gate_benchmark import evaluate_fold,ConvergenceWarning
from .task_gate_policies import load_features,fit_policies
from .task_gate_augment import models
from .task_gate_residual import data,prediction

def main():
    policy_data=load_features();residual_data=data();results=[]
    with threadpool_limits(limits=1),warnings.catch_warnings():
        warnings.simplefilter('ignore',category=ConvergenceWarning)
        for tr,te in splits(42):
            def trial():
                out={k:v>0 for k,v in evaluate_fold(tr,te).items()}
                out.update(fit_policies(policy_data,tr,policy_data,te)[0])
                out.update(models(tr,[titles[i] for i in te]))
                out.update(prediction(residual_data,tr,residual_data,te))
                return out
            expected=trial()
            original=y[te].copy()
            try:
                y[te]=1-original
                disturbed=trial()
            finally:y[te]=original
            assert expected.keys()==disturbed.keys()
            for k in expected:assert np.array_equal(expected[k],disturbed[k]),k
            results.append(dict(held_out=len(te),policies=len(expected),unchanged=True))
    save('heldout-label-perturbation.json',results)
    print('PASS: label perturbation across all five primary folds;',len(expected),'predictors per fold.')
if __name__=='__main__':main()
