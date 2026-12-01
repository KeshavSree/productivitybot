"""Surface-form stability of the three-hypothesis-pair gate on the same board."""
import json,re,sys
import numpy as np
from .task_gate_data import OUT,titles,y,save
def variants():
    return {'lowercase':[' '.join(s.lower().split()) for s in titles],
            'terminal_period':[s if s.rstrip().endswith(('.','?','!')) else s.rstrip()+'.' for s in titles]}
def prepare():
    from .task_gate_benchmark import structure,rule_score
    save('format-routes.json',{k:[rule_score(structure(s)) for s in vals] for k,vals in variants().items()})
def check():
    from .task_gate_semantic import checkpoint,AutoModelForSequenceClassification,AutoTokenizer,torch,hypotheses
    path=checkpoint('MoritzLaurer--deberta-v3-large-zeroshot-v2.0','cf44676c28ba7312e5c5f8f8d2c22b3e0c9cdae2')
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True);m=AutoModelForSequenceClassification.from_pretrained(path,local_files_only=True).eval()
    ent=next(i for i,v in m.config.id2label.items() if v.lower()=='entailment')
    base=np.array(json.loads((OUT/'policies-42.json').read_text())['Rule then DeBERTa'])
    routes=json.loads((OUT/'format-routes.json').read_text());res={}
    for k,items in variants().items():
        r=np.array(routes[k]);pred=r>0
        for i in np.flatnonzero(r==.1):
            h=[s for p in hypotheses for s in p];enc=tok([items[i]]*6,h,truncation=True,padding=True,max_length=192,return_tensors='pt')
            with torch.inference_mode():a=m(**enc).logits.softmax(1)[:,ent].numpy()
            pred[i]=(a[::2]-a[1::2]).mean()>0
        res[k]=dict(changed_predictions=int(sum(pred!=base)),correct=int(sum(pred==y)))
    save('formatting.json',res);print(res)
if __name__=='__main__':
    check() if '--check' in sys.argv else prepare()
