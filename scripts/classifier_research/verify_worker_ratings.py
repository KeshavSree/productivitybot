"""Offline parity check against the saved prospective runs. No provider or Notion calls."""

import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from tara.rating_model import History, Target, exact_requests, homework, plan_votes

DATA = Path(__file__).resolve().parents[2] / 'data/labeling'
RUNS = DATA / 'paired-vote-benchmarks/new-task-cost/prospective'


def verify(row):
    history = History.load(DATA / 'runtime/task-rating-history.csv')
    i = history.ids.index(row['task_id'])
    sample = history.examples[i]
    target = Target(row['task_id'], sample['title'], sample['category'])
    expected = int(row['interaction']), int(row['risk'])
    if homework(target.title, target.category):
        assert expected == (3, 3) and int(row['calls']) == 0
        return
    folder = RUNS / ('r' + row['run']) / str(i)
    with np.load(folder / 'plan.npz') as saved:
        plan = plan_votes(history, target, [int(saved['seed']), i])
        np.testing.assert_allclose(plan.local, saved['local'], atol=1e-12, rtol=1e-12)
        for prompt, indices in zip(plan.prompts, saved['demos']):
            data = json.loads(json.loads(prompt)['input'].split('\n', 1)[1])
            assert data['examples'] == [history.examples[k] for k in indices]
    voter = exact_requests(plan.local, plan.hashes, np.array([len(p) for p in plan.prompts]))
    index = next(voter)
    calls = tokens = 0
    while True:
        response = json.loads((folder / f'{plan.hashes[index]}.json').read_text())
        calls += 1
        tokens += response['tokens']
        try:
            index = voter.send(response['prob'])
        except StopIteration as decision:
            assert decision.value == expected
            assert calls == int(row['calls']) and tokens == int(row['tokens'])
            return


if __name__ == '__main__':
    with (RUNS / 'full-results.csv').open() as source:
        cases = [row for row in csv.DictReader(source) if row['method'] == 'short-medium']
    assert len(cases) == 170
    with ProcessPoolExecutor(max_workers=4) as pool:
        for n, _ in enumerate(pool.map(verify, cases), 1):
            if n % 40 == 0 or n == len(cases):
                print(f'{n}/{len(cases)} offline worker decisions verified', flush=True)
