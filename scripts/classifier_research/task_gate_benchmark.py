"""Evaluate inexpensive binary gates with train-fold-only vocabulary, fits, and neighbors."""
import csv
import json
import re
import time
import warnings

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, HistGradientBoostingClassifier, AdaBoostClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, RidgeClassifier, SGDClassifier
from sklearn.naive_bayes import BernoulliNB, ComplementNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, Normalizer, normalize
from sklearn.preprocessing import OneHotEncoder
from sklearn.svm import LinearSVC, SVC
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits
from .task_gate_data import OUT,cats,titles,y,rows,splits,seeds,groups,masked,save

# Generic cues for the illustrative rules and structure models. These are author-designed.
ACTIONS=set('add answer apply arrange ask attend book bring build buy call change check choose clean collect compare complete configure confirm contact create decide delete deliver design do draft email evaluate file fill find finish fix follow gather get give implement improve install integrate investigate learn list look make meet message move order organize pay pick plan practice prepare print publish read record register remove repair replace reply request research return review revise run schedule search see select send set setup share ship sign solve sort start submit summarize test track translate try update verify visit watch write'.split())
DELIVERABLE=set('appointment assignment audit call deadline exam feedback homework hw interview meeting milestone oa presentation project redesign report reservation review workshop'.split())
def structure(s):
    m=masked(s).lower().strip(); words=re.findall(r"[a-z]+|\d+",m)
    first=words[0] if words else ''
    return [first in ACTIONS, bool(set(words)&ACTIONS), bool(set(words)&DELIVERABLE),
            first=='weblink', m.strip()=='weblink', 'weblink' in m,
            bool(re.match(r'^(what if|imagine|maybe|i wonder|idea\b)',m)),
            first in {'i','it','this','the','there','my','right'}, ' vs ' in m,
            m.endswith('?'),len(words)<=3, min(30,len(words))/30,
            any(ch.isdigit() for ch in m), ' should ' in ' '+m+' ',
            first.endswith('ing'), '\n' in s, sum(w in {'i','me','my','we'} for w in words)/(1+len(words))]
Xshape=np.array([structure(t) for t in titles],dtype=float)
def rule_score(x):
    verb,_,deliverable,_,bare,_,hyp,_,vs,*_=x
    return -1 if bare or hyp or vs else (1 if verb or deliverable else .1)
def score_model(model,a,b,label):
    model.fit(a,label)
    if hasattr(model,'decision_function'):return model.decision_function(b)
    return model.predict_proba(b)[:,1]-.5
def cosine_scores(a,b,labels,kind):
    mat=normalize(b)@normalize(a).T
    if hasattr(mat,'toarray'): mat=mat.toarray()
    if kind=='centroid':return mat[:,labels==1].mean(1)-mat[:,labels==0].mean(1)
    n=int(kind); rank=np.argsort(-mat,axis=1,kind='stable')[:,:n]
    weight=np.maximum(.001,np.take_along_axis(mat,rank,axis=1))**3
    return ((2*labels[rank]-1)*weight).sum(1)/weight.sum(1)
def nbsvm(a,b,labels):
    a=(a>0).astype(float);b=(b>0).astype(float)
    pos=np.asarray(a[labels==1].sum(0)).ravel()+1
    neg=np.asarray(a[labels==0].sum(0)).ravel()+1
    ratio=np.log((pos/pos.sum())/(neg/neg.sum()))
    return score_model(LinearSVC(C=1,class_weight='balanced'),a.multiply(ratio),b.multiply(ratio),labels)
def logistic(c=5,balanced=True):
    return LogisticRegression(C=c,class_weight='balanced' if balanced else None,max_iter=700)
def vector(tr,te,strings,**kwargs):
    v=TfidfVectorizer(sublinear_tf=True,**kwargs)
    return v.fit_transform([strings[i] for i in tr]),v.transform([strings[i] for i in te])

gte=np.load(OUT/'gte.npz')
def evaluate_fold(tr,te,*,titles=titles,cats=cats,Xshape=Xshape,gte=gte,nli=None):
    labels=y[tr]; result={}
    def learn(name,model,pair):
        result[name]=score_model(model,*pair,labels)
    result['Always task']=np.ones(len(te));result['Structural rule']=np.array([rule_score(x) for x in Xshape[te]])
    strings=[masked(t) for t in titles]
    word=vector(tr,te,strings,ngram_range=(1,2))
    char=vector(tr,te,strings,analyzer='char_wb',ngram_range=(2,5))
    initial=vector(tr,te,[s.strip().split()[0] or '_' for s in strings],analyzer='char',ngram_range=(2,4))
    category=OneHotEncoder(handle_unknown='ignore')
    cc=np.array(cats)[:,None]
    cat=(category.fit_transform(cc[tr]),category.transform(cc[te]))
    mix=[hstack(x).tocsr() for x in zip(word,char)]
    wordcat=[hstack(x).tocsr() for x in zip(word,char,cat)]
    dense=(Xshape[tr],Xshape[te]); combined=[hstack(x).tocsr() for x in zip(word,char,cat,dense)]
    learn('Category only',logistic(),cat)
    learn('First token logistic',logistic(),initial)
    learn('Word logistic',logistic(),word);learn('Character logistic',logistic(),char)
    learn('Word + character logistic',logistic(),mix);learn('Word + character + category logistic',logistic(),wordcat)
    learn('Text + structure + category logistic',logistic(),combined)
    learn('Linear SVM',LinearSVC(C=1,class_weight='balanced'),mix)
    learn('Ridge classifier',RidgeClassifier(class_weight='balanced'),wordcat)
    learn('Modified Huber SGD',SGDClassifier(loss='modified_huber',class_weight='balanced',random_state=24),mix)
    learn('RBF SVM on text',SVC(C=5,kernel='rbf',class_weight='balanced'),mix)
    learn('Complement NB',ComplementNB(alpha=.25),mix)
    learn('Multinomial NB',MultinomialNB(alpha=.25),mix)
    learn('Bernoulli NB',BernoulliNB(alpha=1,binarize=0),word)
    result['NB log-odds SVM']=nbsvm(*mix,labels)
    for k in ['1','5','centroid']:
        result['Text cosine '+k]=cosine_scores(*mix,labels,k)
    learn('Structure logistic',logistic(),dense)
    learn('Structure decision tree',DecisionTreeClassifier(max_depth=3,min_samples_leaf=2,class_weight='balanced',random_state=42),dense)
    learn('Structure random forest',RandomForestClassifier(n_estimators=80,min_samples_leaf=2,class_weight='balanced',random_state=42,n_jobs=1),dense)
    learn('Structure Extra Trees',ExtraTreesClassifier(n_estimators=80,min_samples_leaf=2,class_weight='balanced',random_state=42,n_jobs=1),dense)
    learn('Structure AdaBoost',AdaBoostClassifier(n_estimators=35,random_state=42),dense)
    learn('Structure histogram boosting',HistGradientBoostingClassifier(min_samples_leaf=5,max_iter=45,max_leaf_nodes=6,random_state=42),dense)
    learn('Structure MLP',make_pipeline(StandardScaler(),MLPClassifier((12,),solver='lbfgs',alpha=1.5,max_iter=220,random_state=42)),dense)
    for name,emb in [('Title',gte['title']),('Title + category',gte['full'])]:
        v=normalize(emb-emb[tr].mean(0))
        pair=(v[tr],v[te])
        learn(name+' GTE logistic',logistic(7),pair)
        learn(name+' GTE SVM',LinearSVC(C=2,class_weight='balanced'),pair)
        for k in ['3','centroid']:
            result[name+' GTE '+k]=cosine_scores(*pair,labels,k)
        if name=='Title':
            sv=PCA(n_components=10,random_state=42).fit(v[tr])
            pc=sv.transform(v)
            learn('GTE PCA + MLP',make_pipeline(StandardScaler(),MLPClassifier((12,),solver='lbfgs',alpha=2,max_iter=220,random_state=42)),(pc[tr],pc[te]))
            learn('GTE + text + structure SVM',LinearSVC(C=1,class_weight='balanced'),[hstack((x,em)).tocsr() for x,em in zip(combined,pair)])
            learn('GTE RBF SVM',SVC(C=4,class_weight='balanced'),pair)
    anc=gte['title'][te]@gte['anchors'].T
    result['GTE rubric similarity']=(anc[:,::2]-anc[:,1::2]).mean(1)
    if nli is not None or (OUT/'nli.npy').exists():
        vals=nli if nli is not None else np.load(OUT/'nli.npy');dif=vals[:,::2]-vals[:,1::2]
        for j in range(3): result[f'DeBERTa rubric {j+1}']=dif[te,j]
        result['DeBERTa rubric mean']=dif[te].mean(1)
        learn('DeBERTa calibrated logistic',logistic(),(vals[tr],vals[te]))
        fused=np.hstack((vals,Xshape))
        learn('DeBERTa + structure logistic',logistic(),(fused[tr],fused[te]))
    return result

def metrics(truth,pred):
    v=np.asarray(pred);a=int(((truth==1)&v).sum());b=int(((truth==0)&~v).sum())
    miss=int((truth==1).sum())-a;leak=int((truth==0).sum())-b
    return dict(correct=a+b,accuracy=(a+b)/len(truth),balanced=(a/(a+miss)+b/(b+leak))/2,
                allowed_ideas=leak,skipped_tasks=miss,macro_f1=(2*a/(2*a+miss+leak)+2*b/(2*b+miss+leak))/2)
def main():
    warnings.filterwarnings('ignore',category=ConvergenceWarning)
    with threadpool_limits(limits=1):
        for seed in seeds:
            margins={}
            for tr,te in splits(seed):
                for name,score in evaluate_fold(tr,te).items():
                    margins.setdefault(name,np.full(len(y),np.nan))[te]=score
            assert all(np.isfinite(v).all() for v in margins.values())
            save(f'margins-{seed}.json',{n:s.tolist() for n,s in margins.items()})
            print(seed,len(margins),flush=True)
if __name__=='__main__':main()
