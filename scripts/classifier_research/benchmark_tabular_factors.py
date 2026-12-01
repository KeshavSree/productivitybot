"""Test tabular learners on label-free signals or strictly cross-fitted classifier outputs."""
import argparse
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from catboost import CatBoostClassifier
from tabicl import TabICLClassifier
import torch

from .benchmark_retrieval_research import DATA, folds, load_data, metrics
from .benchmark_task_signals import save_json, signals


def run(seed, learners, checkpoint, tag=''):
    torch.set_num_threads(4)
    rows,rubric,groups=load_data()
    y=np.array([[r['expected'][f] for f in rubric] for r in rows])
    z=signals(rows)
    emb=np.load(DATA/'research-minilm-vectors.npz',allow_pickle=False)
    assert emb['ids'].tolist()==[r['id'] for r in rows]
    x=emb['title']
    category=np.array([r['input']['category'] or '' for r in rows]).reshape(-1,1)
    names=['signals','stack','combined']
    result_by_name={}
    for learner in learners:
        probs={feat:[{} for _ in rows] for feat in names}
        preds={feat:[{} for _ in rows] for feat in names}
        for fold,(train,test) in enumerate(folds(rows,groups,seed),1):
            arrays=np.load(DATA/f'research-stack-input-{seed}-{fold}{tag}.npz')
            tr,te=arrays['train'],arrays['test']
            if not tag:
                assert np.array_equal(tr,train) and np.array_equal(te,test)
            assert set(tr).isdisjoint(te) and len(set(tr)|set(te))==len(rows)
            pca=PCA(n_components=8,random_state=42).fit(x[tr])
            cats=OneHotEncoder(sparse_output=False,handle_unknown='ignore').fit(category[tr])
            concepts=np.column_stack([z,pca.transform(x),cats.transform(category)])
            inside=np.column_stack([arrays['innerLocal'],arrays['innerLuna']])
            outside=np.column_stack([arrays['outerLocal'],arrays['outerLuna']])
            for feat,a,b in [('signals',concepts[tr],concepts[te]),('stack',inside,outside),
                    ('combined',np.column_stack([concepts[tr],inside]),np.column_stack([concepts[te],outside]))]:
                for j,(f,labels) in enumerate(rubric.items()):
                    if learner=='tabicl':
                        model=TabICLClassifier(model_path=checkpoint,allow_auto_download=False,
                            device='cpu',n_jobs=4,n_estimators=8,random_state=42)
                    elif learner=='catboost':
                        model=CatBoostClassifier(iterations=160,depth=3,learning_rate=.05,verbose=False,
                            random_seed=42,thread_count=3,allow_writing_files=False)
                    else:
                        model=LogisticRegression(C=.25,max_iter=400)
                    model.fit(a,y[tr,j])
                    values=model.predict_proba(b)
                    for i,p in zip(te,values,strict=True):
                        pred={lab:0. for lab in labels}
                        pred.update(dict(zip(model.classes_,p.astype(float),strict=True)))
                        probs[feat][i][f]=pred
                        preds[feat][i][f]=max(pred,key=pred.get)
            print(seed,learner,'fold',fold,flush=True)
        for feat in names:
            m=metrics(rows,preds[feat])
            result_by_name[learner,feat]=m
            save_json(DATA/f'research-tab-{learner}-{feat}-{seed}{tag}.json',dict(ids=[r['id'] for r in rows],
                    predictions=preds[feat],probabilities=probs[feat],metrics=m))
            print(seed,learner,feat,m,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint')
    parser.add_argument('--learners',nargs='+',choices=['tabicl','catboost','logistic'],default=['tabicl'])
    parser.add_argument('--seeds',nargs='+',type=int,default=[42])
    parser.add_argument('--tag',default='')
    args=parser.parse_args()
    for seed in args.seeds: run(seed,args.learners,args.checkpoint,args.tag)
