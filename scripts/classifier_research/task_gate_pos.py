"""Sentence-shape, syntax, and imperative cues from a small, local JSON POS tagger."""
import csv, hashlib, json, re, time, sys
from pathlib import Path
import numpy as np
from .task_gate_challenge import PAIRS,CONFLICT_PAIRS
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'data/labeling/task-gate-study'
def extract(conflict=False):
    from nltk.tag.perceptron import PerceptronTagger
    from nltk.tokenize import TreebankWordTokenizer
    from zipfile import ZipFile
    from .task_gate_data import masked,titles
    import statistics
    src=Path('/tmp/tara-task-gate-english-pos.zip')
    with ZipFile(src) as z:
        def read(name):
            return json.loads(z.read(f'averaged_perceptron_tagger_eng/averaged_perceptron_tagger_eng.{name}.json'))
        tagger=PerceptronTagger(load=False);tagger.model.weights=read('weights');tagger.tagdict=read('tagdict')
        tagger.classes=set(read('classes'));tagger.model.classes=tagger.classes
    tok=TreebankWordTokenizer()
    def features(s):
        word=tok.tokenize(masked(s)); tags=[t for _,t in tagger.tag(word)]
        # After "must", POS disambiguation can recognize a verb that looks like a noun on its own.
        shifted=[t for _,t in tagger.tag(['I','must']+word)]
        return dict(first=tags[0],second=tags[1] if len(tags)>1 else '_',trigram=' '.join(tags[:3]),
                    lead_pair=' '.join(tags[:2]),bare=tags[0]=='VB',prompted=shifted[2]=='VB',
                    past=any(t in ('VBD','VBN') for t in tags),modal='MD' in tags,plural=tags[0]=='NNS',
                    finite=any(t in ('VBZ','VBP') for t in tags),pronoun=any(t.startswith('PRP') for t in tags),
                    verbs=sum(t.startswith('VB') for t in tags),nouns=sum(t.startswith('NN') for t in tags))
    items=titles+[s for pair in (CONFLICT_PAIRS if conflict else PAIRS) for s in pair]
    s=time.perf_counter();features(items[0]);lat=[];f=[]
    for title in items:
        start=time.perf_counter();f.append(features(title));lat.append(1000*(time.perf_counter()-start))
    (OUT/('conflict-pos-features.json' if conflict else 'pos.json')).write_text(json.dumps(f))
    if conflict:return
    (OUT/'pos-latency.json').write_text(json.dumps(dict(median_ms=statistics.median(lat),sha256=hashlib.sha256(src.read_bytes()).hexdigest())))
def train():
    from sklearn.feature_extraction import DictVectorizer
    from scipy.sparse import hstack
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.linear_model import LogisticRegression
    from .task_gate_data import y,titles,seeds,splits,save
    from .task_gate_benchmark import structure,rule_score
    features=json.loads((OUT/'pos.json').read_text())
    texts=titles+[s for p in PAIRS for s in p]
    shape=np.array([structure(s) for s in texts]);rule=np.array([rule_score(s) for s in shape])
    def score(tr,te):
        v=DictVectorizer()
        a=v.fit_transform([features[i] for i in tr]);b=v.transform([features[i] for i in te])
        combos={'syntax':(a,b),'syntax+shape':(hstack((a,shape[tr])),hstack((b,shape[te])))}
        res={}
        for mode,(left,right) in combos.items():
            for name,model in [('logistic',LogisticRegression(C=1,class_weight='balanced',max_iter=500)),
                               ('tree',DecisionTreeClassifier(max_depth=3,min_samples_leaf=3,class_weight='balanced',random_state=42))]:
                model.fit(left,y[tr]);p=model.predict(right)>0
                res[f'POS {mode} {name}']=p
                res[f'Rule then POS {mode} {name}']=np.where(rule[te]<0,False,np.where(rule[te]==1,True,p))
        return res
    for seed in seeds:
        res={}
        for tr,te in splits(seed):
            for k,v in score(tr,te).items():res.setdefault(k,np.zeros(len(y),bool))[te]=v
        save(f'pos-{seed}.json',{k:v.tolist() for k,v in res.items()})
    res=score(np.arange(len(y)),np.arange(len(y),len(texts)))
    save('challenge-pos.json',{k:v.tolist() for k,v in res.items()})
if __name__=='__main__':
    extract('--conflict' in sys.argv) if '--extract' in sys.argv else train()
