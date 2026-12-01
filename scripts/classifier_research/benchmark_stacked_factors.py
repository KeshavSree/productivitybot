"""Fit and evaluate local/Luna blends with two strictly separated levels of grouped CV."""
import argparse
import hashlib
import itertools
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from dotenv import dotenv_values
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import OneHotEncoder

from scripts.benchmark_hosted_factors import payload
from scripts.benchmark_luna_folds import DATA, ROOT, query
from .benchmark_retrieval_research import PREFIX, fields, folds, lexical_kernel, load_data, metrics, select_examples
from .benchmark_task_signals import save_json


def onehot(y, labels):
    return np.column_stack([y == x for x in labels]).astype(float)


def local_probs(rows, rubric, tr, te):
    text = np.array([[r['input']['title'],r['input']['category'] or ''] for r in rows])
    transform = ColumnTransformer([
        ('category',OneHotEncoder(handle_unknown='ignore'),[1]),
        ('words',TfidfVectorizer(ngram_range=(1,2)),0),
        ('chars',TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5)),0)],sparse_threshold=1.)
    a=transform.fit_transform(text[tr])
    b=transform.transform(text[te])
    out={}
    for f,labels in rubric.items():
        y=np.array([r['expected'][f] for r in rows])
        learner=LogisticRegression(C=4).fit(a,y[tr])
        p=np.full((len(te),len(labels)),1e-6)
        p[:,[labels.index(val) for val in learner.classes_]]=learner.predict_proba(b)
        out[f]=p/p.sum(axis=1,keepdims=True)
    return out


def luna_probs(rows,rubric,groups,tr,te,shared,token,cache_dir):
    assert set(groups[tr]).isdisjoint(groups[te])
    sim=lexical_kernel(rows,tr)
    def predict(i):
        neighbors=select_examples(sim,tr,i,'lexical',12,rows)
        assert set(neighbors).issubset(tr) and groups[i] not in groups[neighbors]
        ex=[fields(rows[j]) | {'labels': rows[j]['expected']} for j in neighbors]
        body=payload('luna',rubric,fields(rows[i]))
        body['input']=PREFIX+json.dumps({'examples':ex,'target':fields(rows[i])},ensure_ascii=False)
        encoded=json.dumps(body).encode()
        key=hashlib.sha256(str(rows[i]['id']).encode()+encoded).hexdigest()
        path=cache_dir/(key+'.json')
        if key in shared:
            return {f:shared[key][f]['probabilities'] for f in rubric}
        if path.exists():
            return json.loads(path.read_text())
        if not token:
            raise SystemExit('Missing cached Luna probabilities for this partition.')
        answers=query(encoded,token)
        p={a['name']:{item['value']:item['probability'] for item in a['probabilities']}
           for a in answers if a['type']=='choice'}
        if set(p)!=set(rubric) or any(set(p[f])!=set(labels) for f,labels in rubric.items()):
            raise ValueError('Incomplete choice probabilities')
        save_json(path,p)
        return p
    with ThreadPoolExecutor(max_workers=3) as pool:
        decisions=list(pool.map(predict,te))
    return {f:np.array([[d[f][lab] for lab in labels] for d in decisions]) for f,labels in rubric.items()}


def fit_blend(train_local,train_luna,truth):
    # Inner log loss for a single weight per factor. Avoid fitting a large multiclass stacker.
    weights=[0.,.25,.5,.75,1.]
    loss=[-(truth*np.log(np.maximum((1-w)*train_local+w*train_luna,1e-6))).sum(axis=1).mean() for w in weights]
    return weights[int(np.argmin(loss))]


def fit_offset(p, truth):
    # MAP estimate for per-class intercepts with zero-centered regularization.
    logits=np.log(np.maximum(p,1e-6))
    def objective(v):
        l=logits+v
        objective_value=(logsumexp(l,axis=1)-(l*truth).sum(axis=1)).sum()+2*np.dot(v,v)
        grad=(softmax(l,axis=1)-truth).sum(axis=0)+4*v
        return objective_value,grad
    return minimize(objective,np.zeros(truth.shape[1]),jac=True,method='L-BFGS-B').x


def joint_decode(distributions,rubric,rows,tr):
    arrays=list(distributions.values())
    indices=list(itertools.product(*(range(p.shape[1]) for p in arrays)))
    triples=np.array(indices)
    y=np.array([[labs.index(rows[i]['expected'][f]) for f,labs in rubric.items()] for i in tr])
    marginals=[(np.bincount(y[:,j],minlength=p.shape[1])+1)/(len(tr)+p.shape[1]) for j,p in enumerate(arrays)]
    ratio=[]
    for triple in triples:
        independent=np.prod([v[t] for v,t in zip(marginals,triple,strict=True)])
        count=(y==triple).all(axis=1).sum()
        ratio.append(np.log((count+16*independent)/((len(tr)+16)*independent)))
    scores=sum(np.log(np.maximum(p[:,triples[:,j]],1e-6)) for j,p in enumerate(arrays))
    best=triples[(scores+.5*np.array(ratio)).argmax(axis=1)]
    return [{f:labels[t] for (f,labels),t in zip(rubric.items(),idx,strict=True)} for idx in best]


def run(seed,offline=False,override_groups=None,tag=''):
    rows,rubric,groups=load_data()
    if override_groups is not None:
        groups=override_groups
    token=None if offline else dotenv_values(ROOT/'.env').get('OPENAI_API_KEY')
    shared=json.loads((DATA/'research-luna-requests.json').read_text())
    cache_dir=DATA/'research-crossfit-luna'
    cache_dir.mkdir(exist_ok=True)
    names=['luna','local','equal','learned','offset','joint']
    pred={k:[{} for r in rows] for k in names}
    probs={k:[{} for r in rows] for k in names if k!='joint'}
    chosen=[]
    for fold,(tr,te) in enumerate(folds(rows,groups,seed),1):
        outer_local=local_probs(rows,rubric,tr,te)
        outer_luna=luna_probs(rows,rubric,groups,tr,te,shared,token,cache_dir)
        idx=GroupKFold(n_splits=4,shuffle=True,random_state=seed+fold)
        oof_local={f:np.zeros((len(tr),len(labs))) for f,labs in rubric.items()}
        oof_luna={f:np.zeros_like(p) for f,p in oof_local.items()}
        for subtrain,val in idx.split(tr,groups=groups[tr]):
            fit,hold=tr[subtrain],tr[val]
            assert set(groups[fit]).isdisjoint(groups[te]) and set(groups[hold]).isdisjoint(groups[te])
            local=local_probs(rows,rubric,fit,hold)
            remote=luna_probs(rows,rubric,groups,fit,hold,shared,token,cache_dir)
            for f in rubric:
                oof_local[f][val]=local[f]
                oof_luna[f][val]=remote[f]
        crossfit = {k: np.column_stack([fields[f] for f in rubric]) for k,fields in [
            ('innerLocal',oof_local),('innerLuna',oof_luna),('outerLocal',outer_local),('outerLuna',outer_luna)]}
        np.savez_compressed(DATA/f'research-stack-input-{seed}-{fold}{tag}.npz', train=tr,test=te,**crossfit)
        adjusted={}
        weights={}
        for f,labels in rubric.items():
            target=onehot(np.array([rows[i]['expected'][f] for i in tr]),labels)
            weight=fit_blend(oof_local[f],oof_luna[f],target)
            weights[f]=weight
            inside=(1-weight)*oof_local[f]+weight*oof_luna[f]
            offset=fit_offset(inside,target)
            l,r=outer_local[f],outer_luna[f]
            blend=(1-weight)*l+weight*r
            adjusted[f]=softmax(np.log(np.maximum(blend,1e-6))+offset,axis=1)
            for name,dist in [('local',l),('luna',r),('equal',(l+r)/2),('learned',blend),('offset',adjusted[f])]:
                for i,scores in zip(te,dist,strict=True):
                    pred[name][i][f]=labels[int(scores.argmax())]
                    probs[name][i][f]=dict(zip(labels,scores.tolist(),strict=True))
        chosen.append(weights)
        for i,result in zip(te,joint_decode(adjusted,rubric,rows,tr),strict=True):
            pred['joint'][i]=result
        print(seed,'fold',fold,weights,flush=True)
    result={name:metrics(rows,labels) for name,labels in pred.items()}
    save_json(DATA/f'research-stacked-{seed}{tag}.json',dict(ids=[r['id'] for r in rows],weights=chosen,
              predictions=pred,probabilities=probs,metrics=result))
    print(seed,result,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds',type=int,nargs='+',default=[42])
    parser.add_argument('--offline',action='store_true')
    args=parser.parse_args()
    for seed in args.seeds: run(seed,args.offline)
