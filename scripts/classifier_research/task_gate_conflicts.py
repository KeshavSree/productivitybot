"""Behavioral regression set for contradictory cues; score-rule patch kept separate."""
import sys,json,re,time
import numpy as np
from .task_gate_challenge import PAIRS, CONFLICT_PAIRS
from .task_gate_data import OUT,titles,y
items=[s for pair in CONFLICT_PAIRS for s in pair]
def embed():
    from .task_gate_semantic import (AutoTokenizer,AutoModelForSequenceClassification,
                        checkpoint,torch,batches,hypotheses)
    path=checkpoint('MoritzLaurer--deberta-v3-large-zeroshot-v2.0','cf44676c28ba7312e5c5f8f8d2c22b3e0c9cdae2')
    mod=AutoModelForSequenceClassification.from_pretrained(path,local_files_only=True).eval()
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    ent=next(k for k,v in mod.config.id2label.items() if v.lower()=='entailment')
    scores=[]
    for hyp in [h for pair in hypotheses for h in pair]:
        out=[]
        for b in batches(items):
            enc=tok(b,[hyp]*len(b),padding=True,truncation=True,max_length=192,return_tensors='pt')
            with torch.inference_mode():out.extend(mod(**enc).logits.softmax(1)[:,ent].tolist())
        scores.append(out)
    np.save(OUT/'conflict-nli.npy',np.stack(scores,axis=1))
def evaluate():
    from .task_gate_benchmark import structure,rule_score,ACTIONS
    note_cue=re.compile(r"\b(already|no longer|no need|yesterday|used to|for (?:my )?reference|quote|quoted|quotation|notes from|background material)\b",re.I)
    def policy(text,mat):
        rule=np.array([rule_score(structure(t)) for t in text])
        original=rule.copy(); patched=rule.copy()
        for i,t in enumerate(text):
            feat=structure(t)
            # Embedded alternatives can belong to an explicit action. Handle unresolved
            # cue conflicts by deferring; do not manufacture a label for every pattern.
            if ((feat[8] and feat[0]) or (feat[6] and re.search(r'[?!;.]\s+\w',t)) or
                (note_cue.search(t) and not feat[0]) or (feat[2] and feat[7] and not feat[0])):
                patched[i]=.1
        p=mat[:,::2]-mat[:,1::2]
        return {name:np.where(r<0,False,np.where(r==1,True,p.mean(1)>0))
                for name,r in [('Rule then DeBERTa',original),('Conflict-aware rule then DeBERTa',patched)]},int((patched==.1).sum())
    result={}
    for name,text,filename in [('real',titles,'nli.npy'),('challenge',[s for p in PAIRS for s in p],'challenge-nli.npy'),
                             ('conflict',items,'conflict-nli.npy')]:
        pred,calls=policy(text,np.load(OUT/filename));result[name]=dict(preds={k:v.tolist() for k,v in pred.items()},calls=calls)
    (OUT/'conflicts.json').write_text(json.dumps(result,indent=1))
if __name__=='__main__':
    embed() if '--embed' in sys.argv else evaluate()
