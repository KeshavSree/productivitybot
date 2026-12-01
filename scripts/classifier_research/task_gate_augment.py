"""Auxiliary procedural text, separate from the real records and the minimal-pair test."""
import json
import numpy as np
from scipy.sparse import hstack,csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits
from .task_gate_data import OUT,titles,y,groups,splits,seeds,masked,save
from .task_gate_benchmark import structure
from .task_gate_challenge import PAIRS

ACTIONS=[('translate','the brochure','translation'),('repair','the gazebo','repair'),('measure','the curtains','measurements'),
         ('photograph','the lighthouse','photos'),('inventory','the cables','inventory'),('polish','the fixtures','polishing'),
         ('digitize','the slides','digitization'),('alphabetize','the records','filing'),('bind','the catalog','binding'),
         ('restore','the mosaic','restoration'),('label','the seeds','labeling'),('move','the wardrobe','move')]
def generate():
    data=[];label=[]
    for verb,noun,activity in ACTIONS:
        positives=[f'{verb} {noun}',f'Need to {verb} {noun}',f'Can you {verb} {noun}?',f'I still have to {verb} {noun}',
                   f'{activity} for Friday',f'Put together a plan to {verb} {noun}',f'{noun} {activity} appointment']
        negatives=[f'Thoughts on {noun}',f'{activity} as a metaphor',f'What if we could {verb} {noun}?',
                   f'I used to {verb} {noun}',f'What I learned about {activity}',f'It is interesting how {noun} look',
                   f'Background material on {activity}']
        for class_id,items in enumerate((negatives,positives)):
            data.extend(items);label.extend([class_id]*len(items))
    return data,np.array(label)

def design(train,test,form):
    blocks=[]
    for kwargs in [dict(ngram_range=(1,2)),dict(analyzer='char_wb',ngram_range=(2,5))]:
        model=TfidfVectorizer(sublinear_tf=True,**kwargs)
        blocks.append((model.fit_transform(list(map(masked,train))),model.transform(list(map(masked,test)))))
    if form=='shape':
        blocks.append((csr_matrix(np.array([structure(s) for s in train])),csr_matrix(np.array([structure(s) for s in test]))))
    return tuple(hstack(x).tocsr() for x in zip(*blocks))

def models(ix,texts,weights=(0,.25,1),forms=('text','shape')):
    aux,ay=generate();real=[titles[i] for i in ix]
    result={}
    for form in forms:
        for weight in weights:
            train=real+aux if weight else real
            labels=np.r_[y[ix],ay] if weight else y[ix]
            sw=np.r_[np.ones(len(ix)),np.full(len(ay),weight)] if weight else np.ones(len(ix))
            a,b=design(train,texts,form)
            for k,model in [('LR',LogisticRegression(C=3,class_weight='balanced',max_iter=500)),
                            ('SVM',LinearSVC(C=1,class_weight='balanced'))]:
                model.fit(a,labels,sample_weight=sw)
                result[f'Aux {form} {k} w{weight}']=model.predict(b)>0
    return result
def main():
    with threadpool_limits(limits=1):
        for seed in seeds:
            result={}
            for tr,te in splits(seed):
                for name,p in models(tr,[titles[i] for i in te]).items():
                    result.setdefault(name,np.zeros(len(y),bool))[te]=p
            save(f'augment-{seed}.json',{k:v.tolist() for k,v in result.items()})
        preds=models(np.arange(len(y)),[s for pair in PAIRS for s in pair])
        save('challenge-augment.json',{k:v.tolist() for k,v in preds.items()})
if __name__=='__main__':main()
