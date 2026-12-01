"""An offline canary: changing held-out answers must leave predictions unchanged."""
import copy
import json
import numpy as np
from .benchmark_retrieval_research import DATA,folds,load_data
from .benchmark_stacked_factors import local_probs,luna_probs
from .benchmark_task_signals import signals
from .benchmark_learned_retrieval import pair_scores


def main():
    rows,rubric,groups=load_data()
    z=signals(rows)
    vec=np.load(DATA/'research-minilm-vectors.npz')
    assert vec['ids'].tolist()==[r['id'] for r in rows]
    shared=json.loads((DATA/'research-luna-requests.json').read_text())
    cache_dir=DATA/'research-crossfit-luna'
    checked=0
    for tr,te in folds(rows,groups,42):
        changed=copy.deepcopy(rows)
        for i in te:
            for f,labs in rubric.items():
                old=changed[i]['expected'][f]
                changed[i]['expected'][f]=labs[(labs.index(old)+1)%len(labs)]
        for before,after in [
            (local_probs(rows,rubric,tr,te),local_probs(changed,rubric,tr,te)),
            (luna_probs(rows,rubric,groups,tr,te,shared,None,cache_dir),
             luna_probs(changed,rubric,groups,tr,te,shared,None,cache_dir)),
            (pair_scores(rows,rubric,groups,tr,z,vec['title'])[1],
             pair_scores(changed,rubric,groups,tr,z,vec['title'])[1]),
        ]:
            for f in rubric:np.testing.assert_array_equal(before[f],after[f])
        checked+=len(te)
    assert checked==len(rows)
    print(f'Altered all three held-out labels for each of {checked} tasks. Local and cached Luna predictions and learned retrieval scores stayed identical.')


if __name__=='__main__':main()
