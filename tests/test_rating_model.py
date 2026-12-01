import csv
import json
from collections import Counter

import numpy as np
import pytest

from scripts.prepare_task_rating_history import export
from tara.rating_model import History, Target, exact_requests, homework, plan_votes, probabilities


def mode(values):
    counts = Counter(values)
    return max(counts, key=lambda k: (counts[k], k))


def exhaustive(local, luna):
    ratings = []
    for head in (slice(0, 4), slice(4, 7)):
        votes = (local[:, head] + luna[:, head]).argmax(1).reshape(7, 10) + 1
        ratings.append(mode([mode(trial) for trial in votes]))
    return tuple(ratings)


def run_exact(local, hashes, luna):
    sizes = np.array([100 + int(k) for k in hashes])
    voter = exact_requests(local, hashes, sizes)
    j, used = next(voter), set()
    while True:
        assert hashes[j] not in used
        used.add(hashes[j])
        try:
            j = voter.send(luna[j])
        except StopIteration as decision:
            return decision.value, len(used)


def test_exact_stopping_matches_full_vote_even_with_duplicate_prompts_and_abstentions():
    rng = np.random.default_rng(761)
    for _ in range(80):
        local, luna = [np.column_stack((rng.dirichlet(np.ones(4), 70), rng.dirichlet(np.ones(3), 70)))
                       for _ in range(2)]
        hashes = rng.integers(0, 50, 70)
        luna[:12, :4] = 0
        luna = luna[hashes]
        result, _ = run_exact(local, hashes, luna)
        assert result == exhaustive(local, luna)


def test_higher_ties_at_both_levels_and_one_request_for_identical_prompts():
    local = np.tile([.25]*4 + [1/3]*3, (70, 1))
    luna = np.zeros_like(local)
    inner = [[1]*10]*3 + [[1]*5 + [2]*5]*3 + [[4]*10]
    for j, interaction in enumerate(np.ravel(inner)):
        luna[j, interaction-1] = luna[j, 4 + (j % 2)] = 1.
    assert run_exact(local, np.arange(70), luna)[0] == (2, 2)
    assert run_exact(local, np.zeros(70, int), np.broadcast_to(luna[0], luna.shape)) == ((1, 1), 1)


def test_history_export_and_new_task_do_not_include_target_or_unrelated_fields(tmp_path):
    source, destination = tmp_path/'research.csv', tmp_path/'private'/'worker.csv'
    with source.open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['task_id','task','board_category','necessary_human_interaction','risk','interpretation'])
        for i in range(28):
            writer.writerow([f'p{i}', f'Synthetic task {i}', 'Lab', i % 4 + 1, i % 3 + 1, 'unused private notes'])
    assert export(source, destination) == 28
    assert destination.stat().st_mode & 0o777 == 0o600
    assert 'unused private notes' not in destination.read_text() and 'interpretation' not in destination.read_text()
    history = History.load(destination)
    assert history.digest == History.load(source).digest
    target = Target('p0', 'SYNTHETIC--task 1', '(none)')
    first = plan_votes(history, target, 17)
    assert first.local.shape == (70, 7)
    for p in first.prompts:
        body = json.loads(p)
        assert body['model'] == 'gpt-6-luna'
        inputs = json.loads(body['input'].split('\n', 1)[1])
        assert inputs['target'] == target.fields() and len(inputs['examples']) == 12
        for demo in inputs['examples']:
            assert set(demo) == {'title','category','interaction','risk'}
            assert demo['title'] not in ('Synthetic task 0','Synthetic task 1')
    assert homework('Complete HW2', 'Inbox') and homework('Final project', 'CS 373')
    assert not homework('Call the project advisor', 'Inbox')


def test_decisions_response_rejects_malformed_votes_and_supports_single_head_refusal():
    choice = {'name': 'interaction', 'type':'choice', 'choice':'2',
              'probabilities':[{'value':str(i), 'probability':.25} for i in range(1,5)]}
    refused = {'name':'risk', 'type':'refusal'}
    assert probabilities({'answers':[refused,choice]}) == [.25]*4 + [0.]*3
    for bad in (float('nan'), -1., 2., True, .7, '1'):
        invalid = {**choice, 'probabilities':[{'value':'1','probability':bad}, *choice['probabilities'][1:]]}
        with pytest.raises(ValueError):
            probabilities({'answers':[invalid,refused]})
    with pytest.raises(ValueError):
        probabilities({'answers':[choice,choice]})
