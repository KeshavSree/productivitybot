"""Measure exact shortcuts for nested higher-tie modes, using only revealed responses."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations

import numpy as np

from tara.rating_model import exact_requests, limits, priority

from .new_task_bank import OUT, ref
from .new_task_sampling import hard, load_bank
from .new_task_voting import full, summarize
from .paired_vote_benchmarks import write_rows


def classify(local, hashes, query, strategy, sizes=None):
    """query(j) returns only the requested Luna probabilities, before local blending."""
    if strategy == "short-medium":
        requests = exact_requests(local, hashes, sizes)
        j = next(requests)
        seen = []
        while True:
            seen.append(j)
            prob = query(j)
            try:
                j = requests.send(prob)
            except StopIteration as finished:
                return np.array(finished.value), seen
    positions = np.arange(70)
    groups = {h: np.flatnonzero(hashes == h) for h in set(hashes)}
    unknown = np.ones(70, dtype=bool)
    remaining = np.full(7, 10)
    counts = [np.zeros((7, width), dtype=int) for width in (4, 3)]
    weights = {"short-light": .25, "short-medium": 1., "short-heavy": 3.}
    penalty = (sizes / np.mean(sizes)) ** weights[strategy] if strategy in weights else 1.
    ranked = priority(local, size_penalty=penalty)
    seen = []
    while True:
        bounds = [limits(c, remaining) for c in counts]
        if all(len(np.flatnonzero(possible)) == 1 for possible, _ in bounds):
            return np.array([possible.argmax() + 1 for possible, _ in bounds]), seen
        relevant = np.zeros(7, dtype=bool)
        for possible, trials in bounds:
            if possible.sum() > 1:
                relevant |= trials
        usable = unknown & np.repeat(relevant, 10)
        if not usable.any():
            # The conservative bounds can include rivals that cannot jointly win.
            usable = unknown.copy()
        assert usable.any()
        score = ranked.copy()
        if strategy == "duplicate-first":
            # One paid response can resolve votes across multiple live trials.
            extra = {h: int(usable[idx].sum()) - 1 for h, idx in groups.items() if len(idx) > 1}
            if extra:
                score -= 20 * np.array([extra.get(h, 0) for h in hashes])
        j = positions[usable][score[usable].argmin()]
        prob = query(j)
        compatible = groups[hashes[j]]
        assert unknown[compatible].all()
        votes = hard(local[compatible] + prob)
        for k in range(2):
            np.add.at(counts[k], (compatible // 10, votes[:, k] - 1), 1)
        np.subtract.at(remaining, compatible // 10, 1)
        unknown[compatible] = False
        seen.append(j)
        if (strategy == "anchor-order" or strategy in weights) and len(seen) == 1:
            ranked = priority(local, anchor=prob, size_penalty=penalty)


def sanity():
    from itertools import product

    # Exhaust every possible completion of two short, partially revealed trials.
    for values in product((-1, 0, 1, 2), repeat=4):
        table = np.array(values).reshape(2, 2)
        counts = np.stack([(table == k).sum(axis=1) for k in range(3)], axis=1)
        possible, _ = limits(counts, (table == -1).sum(axis=1))
        for fills in product(range(3), repeat=values.count(-1)):
            complete = table.copy()
            complete[complete == -1] = fills
            inner = (5 * np.stack([(complete == k).sum(1) for k in range(3)], 1) + np.arange(3)).argmax(1)
            winner = (5 * np.bincount(inner, minlength=3) + np.arange(3)).argmax()
            assert possible[winner]


def necessary_calls(votes, hashes, label):
    """Cold black-box lower bound, using hindsight for the bound only.

    Assign every unobserved prompt the same rival class. If that rival can win
    four trials, it wins the outer mode. Proving the winner requires blocking
    each rival in at least four trials, including duplicate-prompt credit.
    """
    _, keys = np.unique(hashes, return_inverse=True)
    keys = keys.reshape(7, 10)
    strongest = 0
    for head, width in enumerate((4, 3)):
        ballot = votes[:, :, head]
        total = np.stack([(ballot == k + 1).sum(1) for k in range(width)], axis=1)
        for rival in range(1, width + 1):
            if rival == label[head]:
                continue
            required = np.full(7, 11)
            # Known non-rival ballots are the only ones that can block this adversary.
            for k in range(10, 0, -1):
                best = 5 * np.minimum(total, k) + np.arange(1, width + 1)
                best[:, rival - 1] = -1
                ok = (total[:, rival - 1] <= 10 - k) & (best.max(1) > 5 * (10 - k) + rival)
                required[ok] = k
            opts = []
            for subset in combinations(np.flatnonzero(required <= 10), 4):
                chosen = list(subset)
                eligible_keys = keys[chosen][ballot[chosen] != rival]
                gain = np.sort(np.bincount(eligible_keys))[::-1]
                opts.append(1 + np.searchsorted(np.cumsum(gain), required[chosen].sum()))
            assert opts
            strongest = max(strongest, min(opts))
    return strongest


def run(strategies=("local-order", "anchor-order", "duplicate-first"), cost_study=False):
    sanity()
    bank = load_bank()
    base = full(hard(bank["local"] + bank["luna"]).reshape(19, 7, 10, 85, 2))
    base[:, ref.HW] = 3
    fit = json.loads((OUT / "token-calibration.json").read_text())
    records = []
    for strategy in strategies:
        calls = np.zeros((19, 85)); tokens = np.zeros_like(calls)
        for r in range(19):
            for i in np.flatnonzero(~ref.HW):
                result, chosen = classify(bank["local"][r, :, i], bank["hashes"][r, :, i],
                                          lambda j: bank["luna"][r, j, i], strategy, bank["size"][r, :, i])
                np.testing.assert_array_equal(result, base[r, i])
                calls[r, i] = len(chosen)
                tokens[r, i] = (fit["intercept"] * len(chosen) +
                                fit["tokens_per_byte"] * bank["size"][r, chosen, i].sum())
        for name, rows in [("development", slice(0,9)), ("verification", slice(9,None))]:
            records.append(dict(method=strategy, batch=name, input_tokens=tokens[rows].mean(),
                                **summarize(base[rows], calls[rows], base[rows])))
        write_rows(OUT / ("cost-certificates.csv" if cost_study else "certificates.csv"), records)
        print(strategy, records[-1], flush=True)
    if cost_study:
        bounds = np.zeros((19,85), dtype=int)
        for r in range(19):
            for i in np.flatnonzero(~ref.HW):
                raw = hard(bank["local"][r, :, i] + bank["luna"][r, :, i]).reshape(7, 10, 2)
                bounds[r, i] = necessary_calls(raw, bank["hashes"][r, :, i], base[r, i])
        assert (calls >= bounds).all()
        result = {"development": float(bounds[:9].mean()), "verification": float(bounds[9:].mean())}
        (OUT / "certificate-call-lower-bound.json").write_text(json.dumps(result, indent=2) + "\n")
        print("Necessary calls lower bound", result, flush=True)


def verify_new_cases(exhaustive=False):
    """Check the best exact schedule on the same two prospective histories, with metering."""
    from .new_task_bank import b, payload, query
    from .new_task_prospective import CASES, CASE_SEEDS, DEST

    token = ref.g.dotenv_values(b.ROOT / ".env").get("OPENAI_API_KEY")
    if not token:
        raise RuntimeError("Missing configured credential")

    def evaluate(case):
        run_index, task = case
        directory = DEST / f"r{run_index}" / str(task)
        with np.load(directory / "plan.npz") as saved:
            assert saved["input_hash"].item() == ref.INPUT_HASH and saved["seed"].item() == CASE_SEEDS[run_index]
            local, demos = saved["local"], saved["demos"]
        inputs = [payload(task, ex) for ex in demos]
        hashes = np.array([hashlib.sha256(x).hexdigest() for x in inputs])
        used = {}

        def obtain(j):
            digest = hashes[j]
            path = directory / f"{digest}.json"
            if path.exists():
                response = json.loads(path.read_text())
            else:
                answers, usage = query(inputs[j], token, with_usage=True)
                response = dict(prob=b.parse_answers(answers)["prob"], tokens=usage["input_tokens"])
                tmp = path.with_suffix(".partial")
                tmp.write_text(json.dumps(response)); tmp.replace(path)
            used[digest] = response
            return np.array(response["prob"])

        prior = next(x for x in json.loads((directory / "result.json").read_text()) if x["method"] == "exact")
        methods = ["full", "short-light", "short-medium", "short-heavy"] if exhaustive else ["anchor-order"]
        records = []
        for method in methods:
            used.clear()
            if method == "full":
                responses = {}
                for j in range(70):
                    if hashes[j] not in responses:
                        responses[hashes[j]] = obtain(j)
                votes = hard(local + np.array([responses[h] for h in hashes])).reshape(1, 7, 10, 1, 2)
                choice = full(votes)[0, 0]
            else:
                choice, seen = classify(local, hashes, obtain, method, np.array([len(x) for x in inputs]))
                assert len(seen) == len(used)
            np.testing.assert_array_equal(choice, [prior["interaction"], prior["risk"]])
            name = "exact-anchor" if method == "anchor-order" else method
            records.append(dict(run=run_index, task_id=ref.IDS[task], method=name, interaction=choice[0],
                                risk=choice[1], early=False, calls=len(used), tokens=sum(x["tokens"] for x in used.values())))
        return records

    records = []
    with ThreadPoolExecutor(max_workers=20) as pool:
        for result in pool.map(evaluate, CASES):
            records.extend(result)
    names = sorted({x["method"] for x in records})
    for run_index in range(len(CASE_SEEDS)):
        for task in np.flatnonzero(ref.HW):
            for name in names:
                records.append(dict(run=run_index, task_id=ref.IDS[task], method=name, interaction=3,
                                    risk=3, early=False, calls=0, tokens=0))
    write_rows(DEST / ("full-results.csv" if exhaustive else "certified-results.csv"), records)
    print(f"{len(records)} prospective classifications verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prospective", action="store_true")
    parser.add_argument("--prospective-full", action="store_true")
    parser.add_argument("--cost-study", action="store_true")
    args = parser.parse_args()
    if args.prospective or args.prospective_full:
        verify_new_cases(exhaustive=args.prospective_full)
    elif args.cost_study:
        run(("short-light", "short-medium", "short-heavy"), cost_study=True)
    else:
        run()
