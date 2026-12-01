"""Compare the four-vote generator with its frozen benchmark without rewriting labels."""
import argparse
import csv
import numpy as np
from . import interaction_consensus as g

def run(seeds, replay):
    reference = list(csv.DictReader((g.DATA/'tara-interaction-risk-consensus.csv').open()))
    assert [r['task_id'] for r in reference] == [r['task_id'] for r in g.rows]
    token = None if replay else g.dotenv_values(g.ROOT/'.env').get('OPENAI_API_KEY')
    votes = []
    for seed in seeds:
        pred = np.zeros((len(reference),2), dtype=int)
        seen = []
        for fold,(tr,te) in enumerate(g.partitions(seed),1):
            pred[te] = g.decode((g.classify(tr,te,'reverse',token)+g.local(tr,te))/2)
            seen.extend(te)
            if replay: assert all(int(reference[i][f'fold_{seed}'])==fold for i in te)
        assert sorted(seen)==list(range(len(pred)))
        for i,r in enumerate(reference):
            if g.homework(r['task'],r['board_category']): pred[i]=[3,3]
            if replay: assert pred[i].tolist()==[int(r[f'{k}_{seed}']) for k in ('interaction','risk')]
        assert np.all((pred>=1)&(pred<=[4,3]))
        votes.append(pred)
    result=np.array([[g.mode(v)[0] for v in pair.T] for pair in np.stack(votes,axis=1)])
    gold=np.array([[int(r[k]) for k in ('necessary_human_interaction','risk')] for r in reference])
    correct=result==gold
    print('interaction, risk, both:',*correct.sum(0),correct.all(1).sum())
    if not replay:
        dest=g.DATA/'consensus-student-evaluation'/'four-split-generator-repeat.csv'
        with dest.open('w') as stream:
            w=csv.writer(stream)
            w.writerow(['number','task','benchmark_interaction','benchmark_risk','repeat_interaction','repeat_risk']+[f'{k}_{s}' for s in seeds for k in ('interaction','risk')])
            for i,r in enumerate(reference):w.writerow([r['number'],r['task'],*gold[i],*result[i],*[x for pred in votes for x in pred[i]]])
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--new-splits',action='store_true');a=parser.parse_args()
    run(('1049','8111','19031','2029') if a.new_splits else ('42','17','91','731'),not a.new_splits)
