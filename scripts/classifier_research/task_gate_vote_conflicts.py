"""Audit the cheap majority and disagreement route on the harder conflicting cues."""
import json
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from .task_gate_data import OUT,y,titles,save
from .task_gate_benchmark import rule_score,structure
from .task_gate_augment import design,models
from .task_gate_challenge import CONFLICT_PAIRS
def main():
    text=[s for p in CONFLICT_PAIRS for s in p];r=np.array([rule_score(structure(s)) for s in text])
    pos=json.loads((OUT/'conflict-pos-features.json').read_text())
    v=DictVectorizer();a=v.fit_transform(pos[:len(y)]);b=v.transform(pos[len(y):])
    def routed(p):return np.where(r==.1,p,r>0)
    p=routed(LogisticRegression(C=1,class_weight='balanced').fit(a,y).predict(b)>0)
    a,b=design(titles,text,'shape')
    residual=routed(LogisticRegression(C=3,class_weight='balanced',max_iter=500).fit(a,y).predict(b)>0)
    aux=models(np.arange(len(y)),text,weights=(.25,),forms=('shape',))['Aux shape SVM w0.25']
    n=p.astype(int)+residual+aux
    nli=np.load(OUT/'conflict-nli.npy');d=(nli[:,::2]-nli[:,1::2]).mean(1)>0
    agree=(n==0)|(n==3)
    results={'Lightweight vote of three':n>=2,'Rule then POS syntax logistic':p,
             'Rules then disagreement then NLI':routed(np.where(agree,n>=2,d)),
             'Residual text/shape all':residual,'Aux shape SVM w0.25':aux}
    save('conflict-vote.json',{k:v.tolist() for k,v in results.items()})
    for k,v in results.items():print(k,int(sum(v==np.tile([1,0],len(CONFLICT_PAIRS)))))
if __name__=='__main__':main()
