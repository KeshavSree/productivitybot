"""Use similarity between cross-fitted prediction vectors to learn local error corrections."""
import argparse
import json
import itertools
import numpy as np
from scipy.special import softmax
from scipy.spatial.distance import cdist
from .benchmark_retrieval_research import DATA,load_data,metrics
from .benchmark_task_signals import save_json


def run(seed,tag=''):
    rows,rubric,groups=load_data()
    labels=list(rubric.values())
    y=np.array([[labs.index(r['expected'][f]) for f,labs in rubric.items()] for r in rows])
    combos=np.array(list(itertools.product(*(range(len(lab)) for lab in labels))))
    profiles=np.array([np.flatnonzero((combos==row).all(axis=1))[0] for row in y])
    bounds=np.cumsum([0]+[len(lab) for lab in labels])
    names=['vote','local_correction','profile_map','profile_marginal']
    pred={k:[{} for _ in rows] for k in names}
    for fold in range(1,6):
        s=np.load(DATA/f'research-stack-input-{seed}-{fold}{tag}.npz')
        tr,te=s['train'],s['test']
        assert set(groups[tr]).isdisjoint(groups[te])
        # Hellinger distances on probability vectors treat changes near zero more sensitively.
        a=np.sqrt(np.column_stack([s['innerLuna'],s['innerLocal']]).clip(0,1))
        b=np.sqrt(np.column_stack([s['outerLuna'],s['outerLocal']]).clip(0,1))
        distance=cdist(b,a)
        for it,i in enumerate(te):
            near=np.argsort(distance[it],kind='stable')[:12]
            base=[]
            for j,(f,lab) in enumerate(rubric.items()):
                cols=slice(bounds[j],bounds[j+1])
                ps=.7*s['outerLuna'][it,cols]+.3*s['outerLocal'][it,cols]
                base.append(ps)
                actual=np.bincount(y[tr[near],j],minlength=len(lab))
                expect=.7*s['innerLuna'][near,cols]+.3*s['innerLocal'][near,cols]
                gains=np.sqrt((actual+1)/(expect.sum(axis=0)+1))
                pred['vote'][i][f]=lab[(actual+ps*6).argmax()]
                pred['local_correction'][i][f]=lab[(ps*gains).argmax()]
            independent=np.prod([p[combos[:,j]] for j,p in enumerate(base)],axis=0)
            local_joint=np.bincount(profiles[tr[near]],minlength=len(combos))
            joint=(local_joint+12*independent)/24
            for j,(f,lab) in enumerate(rubric.items()):
                pred['profile_map'][i][f]=lab[combos[joint.argmax(),j]]
                pred['profile_marginal'][i][f]=lab[np.bincount(combos[:,j],weights=joint).argmax()]
    for name,guesses in pred.items():
        m=metrics(rows,guesses)
        save_json(DATA/f'research-predneighbors-{name}-{seed}{tag}.json',dict(ids=[r['id'] for r in rows],
                    predictions=guesses,metrics=m))
        print(seed,tag,name,m)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds',nargs='+',type=int,default=[42])
    parser.add_argument('--tag',default='')
    args=parser.parse_args()
    for seed in args.seeds:run(seed,args.tag)
