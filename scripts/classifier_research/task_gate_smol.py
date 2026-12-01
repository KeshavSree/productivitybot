"""Forced-choice decoding and content-free calibration with a 135M local LM."""
import json,sys,time
from pathlib import Path
import numpy as np
from .task_gate_data import OUT,titles,y,seeds,splits,save
from .task_gate_challenge import PAIRS,CONFLICT_PAIRS
titles_all=titles+[s for p in PAIRS+CONFLICT_PAIRS for s in p]
def generate():
    from .task_gate_semantic import torch,AutoTokenizer
    from transformers import AutoModelForCausalLM
    path=Path('/tmp/tara-task-gate-smollm-12fd25f')
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True);tok.padding_side='left'
    if not tok.pad_token:tok.pad_token=tok.eos_token
    model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True).eval()
    ids=[tok.encode(label,add_special_tokens=False) for label in ('A','B')]
    assert all(len(t)==1 for t in ids)
    pair=[t[0] for t in ids]
    out={};times=[]
    for reverse in (False,True):
        task_label,note_label=('B','A') if reverse else ('A','B')
        options=f'{task_label}: an action to do, a deliverable, or a scheduled commitment. {note_label}: an observation, bookmark, or an idea without a specific outcome.'
        def format_prompt(s):
            text=f'Classify this personal board entry. {options} Reply with the letter only.\nEntry: {s}'
            return tok.apply_chat_template([{'role':'user','content':text}],tokenize=False,add_generation_prompt=True)
        inputs=titles_all+['N/A','[entry omitted]',''];scores=[]
        with torch.inference_mode():
            for start in range(0,len(inputs),4):
                batch=[format_prompt(s) for s in inputs[start:start+4]]
                inp=tok(batch,padding=True,truncation=True,max_length=256,return_tensors='pt',add_special_tokens=False)
                pos=(inp.attention_mask.cumsum(-1)-1).clamp_min(0)
                logits=model(**inp,position_ids=pos,use_cache=False,logits_to_keep=1).logits[:,-1,pair]
                scores.extend(((logits[:,0]-logits[:,1])*(-1 if reverse else 1)).tolist())
            out[str(reverse)]=scores
            for s in titles_all[len(y):len(y)+7]:
                inp=tok(format_prompt(s),return_tensors='pt',add_special_tokens=False)
                start=time.perf_counter();model(**inp,use_cache=False,logits_to_keep=1);times.append((time.perf_counter()-start)*1000)
    save('smol-margins.json',out);save('smol-runtime.json',{'median_one_prompt_ms':float(np.median(times[1:]))})
def run():
    from .task_gate_benchmark import structure,rule_score
    result=json.loads((OUT/'smol-margins.json').read_text())
    a=np.asarray(result['False']);b=np.asarray(result['True']);N=len(titles_all)
    scores={'Smol single prompt':a[:N],'Smol order ensemble':(a[:N]+b[:N])/2,
            'Smol empty-input calibrated':(a[:N]+b[:N]-a[N:].mean()-b[N:].mean())/2}
    rules=np.array([rule_score(structure(s)) for s in titles_all])
    def predict(tr,te):
        from sklearn.linear_model import LogisticRegression
        feats=np.stack((a[tr],b[tr]),axis=1)
        model=LogisticRegression(C=2,class_weight='balanced').fit(feats,y[tr])
        res={n:s[te]>0 for n,s in scores.items()}
        res['Smol fitted logits']=model.predict(np.stack((a[te],b[te]),axis=1))>0
        return {**res,**{f'Rule then {n}':np.where(rules[te]<0,False,np.where(rules[te]==1,True,p)) for n,p in res.items()}}
    for seed in seeds:
        preds={}
        for tr,te in splits(seed):
            for k,p in predict(tr,te).items():preds.setdefault(k,np.zeros(len(y),bool))[te]=p
        save(f'smol-{seed}.json',{k:v.tolist() for k,v in preds.items()})
    for k,te in [('challenge',np.arange(len(y),len(y)+2*len(PAIRS))),('conflict',np.arange(len(y)+2*len(PAIRS),N))]:
        pred=predict(np.arange(len(y)),te);save(f'{k}-smol.json',{k:v.tolist() for k,v in pred.items()})
if __name__=='__main__':
    generate() if '--generate' in sys.argv else run()
