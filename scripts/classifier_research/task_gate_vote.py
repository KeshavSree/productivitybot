"""Resource-limited voting and conditional escalation, all components from the same held-out fold."""
import json
import numpy as np
from .task_gate_data import OUT,seeds,save,titles
from .task_gate_challenge import PAIRS
from .task_gate_benchmark import structure,rule_score

def read(name):return json.loads((OUT/name).read_text())
def votes(challenge,seed):
    prefix='challenge-' if challenge else '';suffix='' if challenge else f'-{seed}'
    def get(gr,n):
        fname=f'{prefix}{gr}{suffix}.json'
        p=np.asarray(read(fname)[n])
        return p>0
    text=[s for pair in PAIRS for s in pair] if challenge else titles
    r=np.array([rule_score(structure(s)) for s in text])
    pos=get('pos','Rule then POS syntax logistic');aux=get('augment','Aux shape SVM w0.25')
    residual=get('residual','Residual text/shape all')
    structural=r>0
    dense=get('classical' if challenge else 'margins','Structure logistic')
    scores=np.stack((pos,aux,residual)).sum(0)
    expand=scores+structural+dense
    nli=np.load(OUT/(prefix+'nli.npy')); fallback=(nli[:,::2]-nli[:,1::2]).mean(1)>0
    eligible=r==.1
    same=(scores==0)|(scores==3)
    result={'Lightweight vote of three':scores>=2,'Lightweight vote of five':expand>=3,
            'Rules then lightweight vote':np.where(eligible,scores>=2,structural),
            'Disagreement then NLI':np.where(same,scores>=2,fallback),
            'Rules then disagreement then NLI':np.where(eligible,np.where(same,scores>=2,fallback),structural)}
    return {k:v.tolist() for k,v in result.items()},int((~same).sum()),int((eligible&~same).sum())
def main():
    costs={}
    for seed in seeds:
        res,a,b=votes(False,seed);save(f'vote-{seed}.json',res);costs[seed]=[a,b]
    res,a,b=votes(True,42);save('challenge-vote.json',res);costs['challenge']=[a,b]
    save('vote-model-calls.json',costs)
if __name__=='__main__':main()
