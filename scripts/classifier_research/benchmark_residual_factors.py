"""Cross-fitted probability correction, factor dependencies and fixed specialist combinations."""
import argparse
import itertools
import json

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp,softmax
from sklearn.preprocessing import StandardScaler

from .benchmark_retrieval_research import DATA,load_data,metrics
from .benchmark_task_signals import save_json,signals


def fit_residual(x,base,y,reg=2.):
    """Multinomial regression with the base classifier's log probabilities as an offset."""
    n,d=x.shape
    c=y.shape[1]
    def loss(flat):
        coef=flat.reshape(d,c)
        logits=base+x@coef
        value=(logsumexp(logits,axis=1)-(logits*y).sum(axis=1)).sum()+reg*(flat@flat)
        gradient=x.T@(softmax(logits,axis=1)-y)+2*reg*coef
        return value,gradient.ravel()
    fit=minimize(loss,np.zeros(d*c),jac=True,method='L-BFGS-B',options={'maxiter':250,'ftol':1e-9})
    if not fit.success: raise RuntimeError(fit.message)
    return fit.x.reshape(d,c)


def structured(ps,y,labels,strength):
    triples=np.array(list(itertools.product(*(range(len(lab)) for lab in labels))))
    counts=np.array([(y==triple).all(axis=1).sum() for triple in triples])
    priors=[(np.bincount(y[:,j],minlength=len(lab))+1)/(len(y)+len(lab)) for j,lab in enumerate(labels)]
    independent=np.prod([pr[triples[:,j]] for j,pr in enumerate(priors)],axis=0)
    empirical=(counts+16*independent)/(len(y)+16)
    logits=sum(np.log(np.maximum(p[:,triples[:,j]],1e-6)) for j,p in enumerate(ps))
    posterior=softmax(logits+strength*np.log(empirical/independent),axis=1)
    marginals=[np.column_stack([posterior[:,triples[:,j]==c].sum(axis=1) for c in range(len(lab))])
               for j,lab in enumerate(labels)]
    return marginals


def run(seed,tag=''):
    rows,rubric,groups=load_data()
    ids=[r['id'] for r in rows]
    names=['residual','residual_signals','softjoint','specialist']
    probs={name:[{} for _ in rows] for name in names}
    z=signals(rows)
    tabpath=DATA/f'research-tab-catboost-stack-{seed}{tag}.json'
    if not tabpath.exists():
        names.remove('specialist')
    else:
        cat=json.loads(tabpath.read_text())
        assert cat['ids']==ids
    previous=json.loads((DATA/f'research-stacked-{seed}{tag}.json').read_text())
    assert previous['ids']==ids
    y=np.array([[labels.index(r['expected'][f]) for f,labels in rubric.items()] for r in rows])
    split=np.cumsum([0]+[len(lab) for lab in rubric.values()])
    for fold in range(1,6):
        s=np.load(DATA/f'research-stack-input-{seed}-{fold}{tag}.npz')
        tr,te=s['train'],s['test']
        assert set(groups[tr]).isdisjoint(groups[te])
        def features(local,luna,indices,mode):
            x=np.column_stack([local,luna])
            return np.column_stack([x,z[indices]]) if mode=='residual_signals' else x
        per_factor=[]
        for name in ['residual','residual_signals']:
            a=features(s['innerLocal'],s['innerLuna'],tr,name)
            b=features(s['outerLocal'],s['outerLuna'],te,name)
            # Keep features on probability scale. Centring leaves intercept correction identifiable.
            mean=a.mean(axis=0)
            a=np.column_stack([np.ones(len(a)),a-mean])
            b=np.column_stack([np.ones(len(b)),b-mean])
            for j,(f,lab) in enumerate(rubric.items()):
                cols=slice(split[j],split[j+1])
                w=previous['weights'][fold-1][f]
                inside=np.log(np.maximum((1-w)*s['innerLocal'][:,cols]+w*s['innerLuna'][:,cols],1e-6))
                outside=np.log(np.maximum((1-w)*s['outerLocal'][:,cols]+w*s['outerLuna'][:,cols],1e-6))
                W=fit_residual(a,inside,np.eye(len(lab))[y[tr,j]])
                out=softmax(outside+b@W,axis=1)
                for i,p in zip(te,out,strict=True):
                    probs[name][i][f]=dict(zip(lab,p.tolist(),strict=True))
                if name=='residual':per_factor.append(out)
        marg=structured(per_factor,y[tr],list(rubric.values()),.5)
        for j,(f,lab) in enumerate(rubric.items()):
            for i,p in zip(te,marg[j],strict=True):
                probs['softjoint'][i][f]=dict(zip(lab,p.tolist(),strict=True))
                if 'specialist' in names:
                    if f=='risk': probs['specialist'][i][f]=cat['probabilities'][i][f]
                    else:
                        source='luna' if f=='capability' else 'learned'
                        probs['specialist'][i][f]=previous['probabilities'][source][i][f]
    for name in names:
        predictions=[{f:max(v,key=v.get) for f,v in p.items()} for p in probs[name]]
        m=metrics(rows,predictions)
        save_json(DATA/f'research-residual-{name}-{seed}{tag}.json',dict(ids=ids,metrics=m,
                  probabilities=probs[name],predictions=predictions))
        print(seed,name,m,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds',nargs='+',type=int,default=[42])
    parser.add_argument('--tag',default='')
    args=parser.parse_args()
    for seed in args.seeds:run(seed,args.tag)
