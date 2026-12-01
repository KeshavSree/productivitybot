"""Compute frozen semantic features from two already-cached checkpoints, on CPU."""
import csv
import os
import time
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
import numpy as np
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'data/labeling/task-gate-study'
rows=list(csv.DictReader((OUT.parent/'task-or-not-review.csv').open()))
titles=[r['task'] for r in rows]
full=[f"{r['task']} [Category: {r['board_category']}]" for r in rows]
anchors=[
    'An action for someone to do, a concrete deliverable, an assignment, or a scheduled commitment.',
    'A thought, an observation, a reference or a bookmark with no intended action.',
    'There is something concrete the owner intends to accomplish.',
    'The owner is saving this for reference or thinking out loud.',
    'An item on a personal to-do list: work to carry out or an obligation to fulfill.',
    'A note containing an idea, link, or topic without a specific next step.',
]
hypotheses=[
    ('The writer intends to do something specific.', 'The writer is saving a thought or a reference.'),
    ('This is a task to complete.', 'This is a note without an action.'),
    ('This describes an actionable to-do, deliverable, or scheduled commitment.',
     'This describes a topic, observation, bookmark, or hypothetical idea.'),
]
cache=Path.home()/'.cache/huggingface/hub'
def checkpoint(name,revision):
    return cache/('models--'+name)/'snapshots'/revision
torch.set_num_threads(3)
def batches(xs,n=8):
    for start in range(0,len(xs),n): yield xs[start:start+n]
def main(challenge=False):
    prefix="challenge-" if challenge else ""
    inputs=titles
    expanded=full
    if challenge:
        from .task_gate_challenge import PAIRS
        inputs=[s for pair in PAIRS for s in pair]
        expanded=[s+" [Category: Inbox]" for s in inputs]
    t=time.monotonic()
    path=checkpoint('thenlper--gte-large','4bef63f39fcc5e2d6b0aae83089f307af4970164')
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    model=AutoModel.from_pretrained(path,local_files_only=True).eval()
    def encode(xs):
        v=[]
        with torch.inference_mode():
            for b in batches(xs):
                inp=tok(b,padding=True,truncation=True,max_length=160,return_tensors='pt')
                hidden=model(**inp).last_hidden_state
                att=inp.attention_mask[:,:,None]
                v.append(torch.nn.functional.normalize((hidden*att).sum(1)/att.sum(1),dim=1).numpy())
        return np.vstack(v)
    np.savez(OUT/(prefix+'gte.npz'),title=encode(inputs),full=encode(expanded),anchors=encode(anchors))
    print('GTE complete',round(time.monotonic()-t,1),flush=True)
    del model
    path=checkpoint('MoritzLaurer--deberta-v3-large-zeroshot-v2.0','cf44676c28ba7312e5c5f8f8d2c22b3e0c9cdae2')
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    model=AutoModelForSequenceClassification.from_pretrained(path,local_files_only=True).eval()
    ent=next(i for i,label in model.config.id2label.items() if label.lower()=='entailment')
    scores=[]
    for hyp in [h for pair in hypotheses for h in pair]:
        values=[]
        with torch.inference_mode():
            for b in batches(inputs):
                inp=tok(b,[hyp]*len(b),padding=True,truncation=True,max_length=192,return_tensors='pt')
                values.extend(model(**inp).logits.softmax(1)[:,ent].tolist())
        scores.append(values)
        print('NLI hypotheses evaluated',len(scores),flush=True)
    np.save(OUT/(prefix+'nli.npy'),np.array(scores).T)
    print('Finished in seconds',round(time.monotonic()-t,1))
if __name__=='__main__':
    import sys
    main('--challenge' in sys.argv)
