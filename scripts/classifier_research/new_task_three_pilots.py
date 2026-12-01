"""Fresh stress test of three separate pilot prompts with an exact fallback."""

import hashlib
import json
import argparse

import numpy as np

from .new_task_bank import OUT, payload, ref
from .new_task_certificates import classify
from .new_task_prospective import CASES, CASE_SEEDS, DEST
from .new_task_sampling import hard, load_bank, signature
from .new_task_voting import GOLD, full, summarize
from .paired_vote_benchmarks import csv_rows, write_rows


def choose(demos):
    vectors = signature(demos)
    return [g[(vectors[g] @ vectors[g].T).mean(0).argmax()] for g in np.array_split(np.arange(70), 3)]


def pilot_scores(local, probs, chosen):
    scores = local[chosen] + probs[chosen]
    for sl in (slice(0,4), slice(4,None)):
        scores[:, sl] /= scores[:, sl].sum(1, keepdims=True)
    votes = hard(scores)
    weakest = min(np.diff(np.sort(scores[:,sl], axis=1)[:,-2:], axis=1).min() for sl in (slice(0,4), slice(4,None)))
    return votes, weakest


def archive():
    bank = load_bank()
    predictions = np.full((3,19,85,2), 3); calls = np.zeros((3,19,85)); tokens = np.zeros_like(calls)
    fit = json.loads((OUT / "token-calibration.json").read_text())
    base = full(hard(bank["local"] + bank["luna"]).reshape(19,7,10,85,2)); base[:,ref.HW] = 3
    for r in range(19):
        for i in np.flatnonzero(~ref.HW):
            local, p, keys, sizes = (bank[k][r,:,i] for k in ("local", "luna", "hashes", "size"))
            chosen = choose(bank["demos"][r,:,i]); votes, weakest = pilot_scores(local, p, chosen)
            complete_label, path = classify(local, keys, lambda j: p[j], "anchor-order")
            np.testing.assert_array_equal(complete_label, base[r, i])
            for ix, minimum in enumerate((0.,.12,.2)):
                early = np.all(votes == votes[0]) and weakest >= minimum
                asked = chosen if early else chosen + path
                _, pos = np.unique(keys[asked], return_index=True)
                calls[ix,r,i] = len(pos)
                tokens[ix,r,i] = len(pos)*fit["intercept"] + sizes[np.array(asked)[pos]].sum()*fit["tokens_per_byte"]
                predictions[ix,r,i] = votes[0] if early else complete_label
    rows = []
    for ix, margin in enumerate((0.,.12,.2)):
        for name, s in [("development", slice(0,9)), ("verification", slice(9,None))]:
            rows.append(dict(margin=margin, batch=name, usd_per_1000=tokens[ix,s].mean()/10000,
                             **summarize(predictions[ix,s], calls[ix,s], base[s])))
    write_rows(OUT / "three-pilot-archive.csv", rows)


def run():
    cases = {}
    for rep, i in CASES:
        directory = DEST / f"r{rep}" / str(i)
        with np.load(directory / "plan.npz") as f:
            local, demos = f["local"], f["demos"]
        chosen = choose(demos)
        keys = np.array([hashlib.sha256(payload(i, ex)).hexdigest() for ex in demos])
        observed = {h: json.loads((directory / f"{h}.json").read_text()) for h in set(keys)}
        probs = np.array([observed[h]["prob"] for h in keys])
        baseline, complete = classify(local, keys, lambda j: probs[j], "anchor-order")
        votes, weakest = pilot_scores(local, probs, chosen)
        for minimum in (0., .12, .2):
            early = np.all(votes == votes[0]) and weakest >= minimum
            asked = set(keys[chosen] if early else keys[list(chosen) + complete])
            cases[minimum, rep, i] = (votes[0] if early else baseline, len(asked), sum(observed[h]["tokens"] for h in asked), early)
    full = {(int(r["run"]), r["task_id"]): [int(r["interaction"]), int(r["risk"])]
            for r in csv_rows(DEST / "full-results.csv") if r["method"] == "full"}
    output = []
    for minimum in (0., .12, .2):
        pred = np.full((len(CASE_SEEDS),85,2), 3)
        calls = np.zeros((len(CASE_SEEDS),85)); tokens = np.zeros_like(calls); early = np.zeros_like(calls)
        for rep, i in CASES:
            pred[rep,i], calls[rep,i], tokens[rep,i], early[rep,i] = cases[minimum,rep,i]
        base = np.array([[full[r, task] for task in ref.IDS] for r in range(len(CASE_SEEDS))])
        output.append(dict(required_margin=minimum, benchmark_matches=(pred == GOLD).all(-1).sum(),
                           repeat_matches=(pred[0] == pred[1]).all(-1).sum(), full_matches=(pred == base).all(-1).sum(),
                           early_decisions=early.sum(), calls=calls.mean(), tokens=tokens.mean(), usd_per_1000=tokens.mean()/10000))
    write_rows(OUT / "three-pilot-fresh.csv", output)
    print(output, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", action="store_true")
    if parser.parse_args().archive:
        archive()
    else:
        run()
