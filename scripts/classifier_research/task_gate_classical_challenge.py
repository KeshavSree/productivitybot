"""Refit estimators on the 85 originals, score the authored behavioral test once."""
import warnings
import numpy as np
from threadpoolctl import threadpool_limits
from .task_gate_benchmark import evaluate_fold,OUT,structure,titles,cats,y,ConvergenceWarning
from .task_gate_challenge import PAIRS
from .task_gate_data import save
if __name__=='__main__':
    text=titles+[s for p in PAIRS for s in p];categories=cats+['Inbox']*(len(text)-len(y))
    old=np.load(OUT/'gte.npz');fresh=np.load(OUT/'challenge-gte.npz')
    emb={n:np.vstack((old[n],fresh[n])) for n in ('title','full')};emb['anchors']=old['anchors']
    nli=np.vstack([np.load(OUT/n) for n in ('nli.npy','challenge-nli.npy')])
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter('ignore',category=ConvergenceWarning)
        p=evaluate_fold(np.arange(len(y)),np.arange(len(y),len(text)),titles=text,cats=categories,Xshape=np.array([structure(s) for s in text]),gte=emb,nli=nli)
    save('challenge-classical.json',{n:(v>0).tolist() for n,v in p.items()})
