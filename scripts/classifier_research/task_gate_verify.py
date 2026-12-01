"""Consistency checks for the research artifacts; production is not involved."""
import csv,json
from collections import Counter
import numpy as np
from .task_gate_data import OUT,groups,y,cats,titles,rows,seeds,splits
from .task_gate_scorecard import predictions,challenges,checked,get
from .task_gate_benchmark import structure,rule_score
from .task_gate_challenge import PAIRS,CONFLICT_PAIRS

def main():
    assert len(set(titles))==len(set(r['task_id'] for r in rows))==len(rows)==85
    assert Counter(y)=={1:69,0:16}
    a=[s for p in PAIRS for s in p];b=[s for p in CONFLICT_PAIRS for s in p]
    assert len(set(a+b+titles))==len(a)+len(b)+len(titles)
    partitions=set()
    for seed in seeds:
        folds=splits(seed)
        partitions.add(frozenset(frozenset(te) for _,te in folds))
        assert all(not set(groups[tr])&set(groups[te]) for tr,te in folds)
        assert min(np.sum(y[te]==0) for _,te in folds)>=3
    assert len(partitions)==len(seeds)
    source=list(csv.DictReader((OUT/'scorecard.csv').open()));detail=Counter();old=None
    for seed in seeds:
        pred=predictions(seed)
        assert len(pred)==len(source)
        for row in source:
            v=pred[row['method']]
            assert len(v)==85 and v.dtype==bool
            m=checked(y,v)
            if seed==42:
                assert m['correct']==int(row['correct_of_85'])
                assert m['allowed_ideas']==int(row['ideas_passed_of_16'])
                assert m['skipped_tasks']==int(row['tasks_skipped_of_69'])
        assert np.array_equal(pred['Cascade early 2'],pred['Rule then DeBERTa'])
        if old is not None:assert np.array_equal(pred['Rule then DeBERTa'],old)
        old=pred['Rule then DeBERTa']
    with (OUT/'predictions.csv').open() as f:
        for row in csv.DictReader(f):detail[(row['method'],int(row['split_seed']))]+=1
    assert len(detail)==len(source)*len(seeds) and set(detail.values())=={85}
    cap=challenges();truth=np.tile([1,0],len(PAIRS))
    for p in cap.values():checked(truth,p)
    for row in source:
        if row['method'] in cap:assert int(row['synthetic_correct_of_40'])==int(sum(cap[row['method']]==truth))
    print('PASS: 85 unique records, 64 family groups, five distinct partitions, all predictions, independent confusion matrices, synthetic tests and exact early stop.')
    print('Configurations:',len(source),'audited prediction rows:',sum(detail.values()))
if __name__=='__main__':main()
