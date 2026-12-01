"""Repeat the frozen 7-by-10 benchmark with disjoint folds and a fresh Luna cache."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .consensus_vote_grids import DEST as ARCHIVE, g, predict_split
from .paired_vote_benchmarks import NEW, csv_rows, cumulative_modes, write_rows

OUT = NEW.parent / "repeat-7x10"
SEEDS = np.arange(271111, 271181).reshape(7, 10)
IDS = [r["task_id"] for r in g.rows]
HW = np.array([g.homework(r["task"], r["board_category"]) for r in g.rows])
INPUT_HASH = hashlib.sha256((g.DATA / "tara-interaction-risk-proposed.csv").read_bytes()).hexdigest()


def consensus(votes):
    assert votes.shape == (7, 10, 85, 2)
    assert np.all((votes >= 1) & (votes <= [4, 3])) and np.all(votes[:, :, HW] == 3)
    within_trial = cumulative_modes(votes, 1)[:, -1]
    return cumulative_modes(within_trial, 0)[-1]


def check_reference():
    refs = csv_rows(NEW)
    keys = ("task_id", "task", "board_category")
    assert len(set(IDS)) == 85 and HW.sum() == 9
    assert [[r[k] for k in keys] for r in refs] == [[r[k] for k in keys] for r in g.rows]
    original = np.array([[int(r[k]) for k in ("necessary_human_interaction", "risk")] for r in refs])
    votes = []
    for trial in range(1, 8):
        with np.load(ARCHIVE / f"trial-{trial:02}.npz") as arr:
            assert arr["ids"].tolist() == IDS
            votes.append(arr["predictions"])
    np.testing.assert_array_equal(consensus(np.array(votes)), original)

    archive_seeds = [int(r["new_seed"]) for p in ARCHIVE.glob("trial-*.csv") for r in csv_rows(p)]
    repeat_seeds = SEEDS.ravel().tolist()
    assert set(archive_seeds).isdisjoint(repeat_seeds)
    # Changing a seed must also change the held-out groups, regardless of fold order.
    signatures = {
        tuple(sorted(tuple(sorted(test)) for _, test in g.partitions(str(seed))))
        for seed in archive_seeds + repeat_seeds
    }
    assert len(signatures) == len(archive_seeds) + len(repeat_seeds)
    return original


def read_split(seed, directory=OUT):
    with np.load(directory / f"split-{seed}.npz") as data:
        assert data["ids"].tolist() == IDS and data["seed"].item() == seed
        assert data["input_hash"].item() == INPUT_HASH
        return data["predictions"]


def run_split(seed, directory=OUT):
    path = directory / f"split-{seed}.npz"
    if path.exists():
        read_split(seed, directory)
        return seed
    token = g.dotenv_values(g.ROOT / ".env").get("OPENAI_API_KEY")
    if not token:
        raise RuntimeError("Missing configured Luna credential")
    pred = predict_split(seed, token, HW, cache_dir=directory / "requests")
    tmp = path.with_suffix(".partial.npz")
    np.savez_compressed(tmp, seed=seed, ids=IDS, input_hash=INPUT_HASH, predictions=pred)
    tmp.replace(path)
    return seed


def report(original):
    votes = np.array([[read_split(seed) for seed in trial] for trial in SEEDS])
    repeated = consensus(votes)
    matches = repeated == original
    both = matches.all(axis=1)
    details = [
        dict(number=r["number"], task_id=r["task_id"], task=r["task"],
             first_interaction=int(a[0]), repeat_interaction=int(b[0]),
             first_risk=int(a[1]), repeat_risk=int(b[1]), both_match=bool(match))
        for r, a, b, match in zip(g.rows, original, repeated, both, strict=True)
    ]
    write_rows(OUT / "task-comparison.csv", details)
    metrics = dict(
        tasks=len(IDS), interaction_matches=int(matches[:, 0].sum()), risk_matches=int(matches[:, 1].sum()),
        individual_matches=int(matches.sum()), both_match=int(both.sum()),
        homework_tasks=int(HW.sum()), non_homework_both_match=int(both[~HW].sum()),
        archived_seeds=[int(r["new_seed"]) for t in range(1, 8)
                        for r in csv_rows(ARCHIVE / f"trial-{t:02}.csv")],
        repeat_seeds=SEEDS.tolist(), training_input_sha256=INPUT_HASH,
    )
    (OUT / "agreement.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print({k: v for k, v in metrics.items() if isinstance(v, int)}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["check", "run", "report"])
    command = parser.parse_args().command
    original = check_reference()
    if command == "check":
        print("The archived 70 votes reproduce the frozen labels. All 70 repeat partitions are distinct from the archive.")
    else:
        if command == "run":
            OUT.mkdir(exist_ok=True)
            with ProcessPoolExecutor(max_workers=4) as pool:
                for n, seed in enumerate(pool.map(run_split, SEEDS.ravel().tolist()), 1):
                    print(f"Completed {n}/70 partitions (seed {seed})", flush=True)
        report(original)
