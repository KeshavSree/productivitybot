"""Warm single-entry timings for cheap rules, a text SVM, a tree ensemble, and POS head."""
import json,pickle,time
import numpy as np
from scipy.sparse import hstack,csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.feature_extraction import DictVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from .task_gate_data import OUT,y,titles,masked,save
from .task_gate_augment import generate
from .task_gate_benchmark import structure,rule_score,Xshape
from .task_gate_challenge import PAIRS
def main():
    with threadpool_limits(limits=1):
        pos=json.loads((OUT/'pos.json').read_text())
        dv=DictVectorizer();a=dv.fit_transform(pos[:len(y)])
        pc=LogisticRegression(class_weight='balanced',C=1).fit(a,y)
        forest=RandomForestClassifier(n_estimators=80,min_samples_leaf=2,class_weight='balanced',random_state=42,n_jobs=1).fit(Xshape,y)
        aux,ay=generate();corpus=titles+aux
        v_word=TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True);v_char=TfidfVectorizer(analyzer='char_wb',ngram_range=(2,5),sublinear_tf=True)
        def text_matrix(x,fit=False):
            data=list(map(masked,x))
            a=v_word.fit_transform(data) if fit else v_word.transform(data)
            b=v_char.fit_transform(data) if fit else v_char.transform(data)
            return hstack((a,b,csr_matrix(np.array([structure(s) for s in x])))).tocsr()
        svm=LinearSVC(C=1,class_weight='balanced').fit(text_matrix(corpus,True),np.r_[y,ay],sample_weight=np.r_[np.ones(len(y)),np.full(len(ay),.25)])
        tests=[s for p in PAIRS for s in p]
        funcs={'Structural rule':(lambda i:rule_score(structure(tests[i])),None),
               'Aux shape SVM w0.25':(lambda i:svm.predict(text_matrix([tests[i]])),(svm,v_word,v_char)),
               'Structure random forest':(lambda i:forest.predict([structure(tests[i])]),forest),
               'POS logistic head only':(lambda i:pc.predict(dv.transform([pos[len(y)+i]])),(pc,dv))}
        result={}
        for name,(fn,obj) in funcs.items():
            lat=[];fn(0)
            for _ in range(3):
                for i in range(len(tests)):
                    t=time.perf_counter_ns();fn(i);lat.append((time.perf_counter_ns()-t)/1e6)
            result[name]=dict(median_ms=float(np.median(lat)),p90_ms=float(np.quantile(lat,.9)),n=len(lat),
                              fitted_bytes=len(pickle.dumps(obj)) if obj else 0)
        save('lightweight-runtime.json',result)
if __name__=='__main__':main()
