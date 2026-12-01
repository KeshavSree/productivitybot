"""Local MiniLM adaptation, held-out groups completely excluded from training."""
import csv,json,os,sys,time
from pathlib import Path
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel,AutoTokenizer
from .task_gate_challenge import PAIRS
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'data/labeling/task-gate-study'
PATH=Path('/tmp/tara-task-gate-minilm-1110a243')
rows=list(csv.DictReader((OUT.parent/'task-or-not-review.csv').open()))
titles=[r['task'] for r in rows]+[s for pair in PAIRS for s in pair]
Y=torch.tensor([int(r['classification']=='Task') for r in rows])
torch.set_num_threads(3)
tok=AutoTokenizer.from_pretrained(PATH,local_files_only=True)
def tokens(ix):
    return tok([titles[i] for i in ix],truncation=True,max_length=128,padding=True,return_tensors='pt')
def embed(model,ix):
    inp=tokens(ix);w=inp.attention_mask[:,:,None]
    return F.normalize((model(**inp).last_hidden_state*w).sum(1)/w.sum(1),dim=1)
def vectors(model,ix):
    model.eval()
    with torch.no_grad():return torch.cat([embed(model,ix[i:i+12]) for i in range(0,len(ix),12)])
def fit_predict(mode,tr,te,seed):
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    model=AutoModel.from_pretrained(PATH,local_files_only=True)
    for p in model.parameters():p.requires_grad_(False)
    if mode!='frozen':
        for layer in model.encoder.layer[-2:]:
            for p in layer.parameters():p.requires_grad_(True)
        head=torch.nn.Linear(384,2)
        opt=torch.optim.AdamW([{'params':[p for p in model.parameters() if p.requires_grad],'lr':3e-5},
                               {'params':head.parameters(),'lr':2e-3}])
        for epoch in range(5):
            model.train()
            trpos=tr[Y[tr].numpy()==1];trneg=tr[Y[tr].numpy()==0]
            for _ in range(5):
                ix=rng.permutation(np.r_[rng.choice(trpos,7,replace=False),rng.choice(trneg,7,replace=len(trneg)<7)])
                vec=embed(model,ix);target=Y[ix]
                if mode=='direct':
                    loss=F.cross_entropy(head(vec*8),target)
                else:
                    sim=vec@vec.T
                    same=target[:,None]==target[None,:]
                    pos=same&~torch.eye(len(ix),dtype=torch.bool)
                    loss=((1-sim[pos]).square().mean()+sim[~same].clamp_min(0).square().mean())/2
                opt.zero_grad();loss.backward();opt.step()
    # A deterministic dual ridge head with equal total class weight; no held-out labels.
    a,b=vectors(model,tr).double(),vectors(model,te).double()
    lab=Y[tr].double();weights=torch.where(lab==1,.5/lab.sum(),.5/(1-lab).sum())
    center=(a*weights[:,None]).sum(0)
    a=F.normalize(a-center,dim=1);b=F.normalize(b-center,dim=1)
    kernel=a@a.T
    dual=torch.linalg.solve(kernel+torch.diag(.006/weights),2*lab-1)
    return (b@a.T@dual).numpy()
if __name__=='__main__':
    folds=json.loads((OUT/'folds.json').read_text())
    for seed in sys.argv[1:] or ['42']:
        for mode in ('frozen','direct','contrastive'):
            dst=OUT/f'minilm-{mode}-{seed}.json'
            if dst.exists():continue
            start=time.monotonic();margins=np.full(len(rows),np.nan)
            for fold,idx in enumerate(folds[seed]):
                te=np.array(idx)-1;tr=np.setdiff1d(np.arange(len(rows)),te)
                margins[te]=fit_predict(mode,tr,te,int(seed)+fold)
            assert np.isfinite(margins).all();dst.write_text(json.dumps(margins.tolist()))
            print(mode,seed,'elapsed',round(time.monotonic()-start),'correct',int(((margins>0)==Y.numpy()).sum()),flush=True)
    for mode in ('frozen','direct','contrastive'):
        dest=OUT/f'challenge-minilm-{mode}.json'
        if not dest.exists():
            score=fit_predict(mode,np.arange(len(rows)),np.arange(len(rows),len(titles)),42)
            dest.write_text(json.dumps(score.tolist()))
