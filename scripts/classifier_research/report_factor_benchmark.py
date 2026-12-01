"""Summarize frozen candidates with paired, normalized-title-cluster uncertainty."""
from collections import Counter
import argparse
import json

import numpy as np
from sklearn.metrics import average_precision_score,balanced_accuracy_score
from scipy.stats import spearmanr

from .benchmark_retrieval_research import DATA,folds,load_data,lexical_kernel


def read(name,rows,key=None):
    obj=json.loads((DATA/name).read_text())
    assert obj['ids']==[r['id'] for r in rows]
    return obj['predictions'] if key is None else obj['predictions'][key]


def correct(rows,rubric,pred):
    return np.array([[r['expected'][f]==p[f] for f in rubric] for r,p in zip(rows,pred,strict=True)])


def ci(group_matrix):
    rng=np.random.default_rng(20261125)
    weights=rng.multinomial(len(group_matrix),np.full(len(group_matrix),1/len(group_matrix)),size=10000)
    numerator=weights@group_matrix[:,0]
    denominator=weights@group_matrix[:,1]
    return np.quantile(numerator/denominator,[.025,.975]).round(3).tolist()


def compare(rows,rubric,groups,seeds,name):
    delta=[]
    results=[]
    for seed in seeds:
        baseline=read(f'research-stacked-{seed}.json',rows,'luna')
        candidate=read(f'research-residual-{name}-{seed}.json',rows)
        a,b=correct(rows,rubric,baseline),correct(rows,rubric,candidate)
        results.append((int(a.sum()),int(b.sum()),int(a.all(axis=1).sum()),int(b.all(axis=1).sum())))
        delta.append((b.astype(float)-a).mean(axis=1))
    paired=np.mean(delta,axis=0)
    clustered=np.array([[paired[groups==g].sum(),(groups==g).sum()] for g in np.unique(groups)])
    return results,float(paired.mean()),ci(clustered)


def neighbors_diagnostic(rows,rubric,groups):
    pred=read('research-stacked-42.json',rows,'luna')
    acc=correct(rows,rubric,pred).mean(axis=1)
    maxsim=np.zeros(len(rows))
    for tr,te in folds(rows,groups,42):
        k=lexical_kernel(rows,tr)
        maxsim[te]=k[np.ix_(te,tr)].max(axis=1)
    bins=np.array_split(np.argsort(maxsim),4)
    return [(len(idx),round(float(maxsim[idx].mean()),3),round(float(acc[idx].mean()),3)) for idx in bins]


def main():
    rows,rubric,groups=load_data()
    for seeds in [(42,17,91),(731,2029,3991)]:
        for name in ['specialist','residual_signals']:
            res,mean,interval=compare(rows,rubric,groups,seeds,name)
            print(seeds,name,res,'paired gain',round(mean,3),interval)
    print('Similarity bins (N, mean max similarity, mean fraction correct)',neighbors_diagnostic(rows,rubric,groups))
    for tag in ['-families','-categories']:
        for which in ['luna','specialist','residual_signals']:
            if which=='luna':
                pred=read(f'research-stacked-42{tag}.json',rows,'luna')
            else:
                pred=read(f'research-residual-{which}-42{tag}.json',rows)
            c=correct(rows,rubric,pred)
            print(tag,which,c.sum(),c.all(axis=1).sum())
    for name in ('research-tree-balanced-42.json','research-residual-specialist-42.json','research-residual-residual_signals-42.json'):
        data=json.loads((DATA/name).read_text())
        p=[v['risk']['Private'] for v in data['probabilities']]
        y=np.array([r['expected']['risk']=='Private' for r in rows])
        print(name,'Private AP',round(average_precision_score(y,p),3),'top 10 hits',int(y[np.argsort(-np.array(p))[:10]].sum()))


if __name__=='__main__':main()
