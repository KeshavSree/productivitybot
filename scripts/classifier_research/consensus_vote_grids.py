"""Evaluate cumulative vote counts 1..10 across eleven independent seed sets."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import interaction_consensus as g

DEST = g.DATA / "consensus-vote-grids"
TRIALS = 11
WIDTH = 10


def predict_split(seed, token, hw, cache_dir=None):
    pred = np.zeros((len(g.rows), 2), dtype=int)
    seen = []
    for tr, te in g.partitions(str(seed)):
        luna = g.classify(tr, te, "reverse", token, cache_dir=cache_dir)
        pred[te] = g.decode((luna + g.local(tr, te)) / 2)
        seen.extend(te)
    assert sorted(seen) == list(range(len(pred)))
    pred[hw] = 3
    assert np.all((pred >= 1) & (pred <= [4, 3]))
    return pred


def trial(number):
    DEST.mkdir(exist_ok=True)
    token = g.dotenv_values(g.ROOT / ".env").get("OPENAI_API_KEY")
    assert token
    records = list(csv.DictReader((g.DATA / "tara-interaction-risk-consensus.csv").open()))
    ids = [r["task_id"] for r in records]
    assert ids == [r["task_id"] for r in g.rows] and len(ids) == 85
    gold = np.array([[int(r[k]) for k in ("necessary_human_interaction", "risk")] for r in records])
    hw = np.array([g.homework(r["task"], r["board_category"]) for r in records])
    votes = []
    metrics = []
    for column in range(1, WIDTH + 1):
        seed = str(271000 + (number - 1) * WIDTH + column)
        pred = predict_split(seed, token, hw)
        votes.append(pred)
        final = np.array([[g.mode(v)[0] for v in task.T] for task in np.stack(votes, axis=1)])
        ok = final == gold
        metrics.append((number, column, seed, int(ok.sum()), int(ok.all(1).sum())))
        np.savez_compressed(DEST / f"trial-{number:02}.npz", ids=ids, predictions=np.stack(votes))
        with (DEST / f"trial-{number:02}.csv").open("w") as out:
            writer = csv.writer(out)
            writer.writerow(["trial", "split_runs", "new_seed", "IRM_of_170", "BLM_of_85"])
            writer.writerows(metrics)
        print(f"Trial {number}: {column}/10", flush=True)
    return metrics


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(trial, range(1, TRIALS + 1)))
    for metric, index, denominator in [("IRM", 3, 170), ("BLM", 4, 85)]:
        with (DEST / f"{metric}.csv").open("w") as out:
            writer = csv.writer(out)
            writer.writerow(["trial / split runs", *range(1, WIDTH+1)])
            for i, row in enumerate(results, 1):
                writer.writerow([i, *[f"{100*cell[index]/denominator:.1f}" for cell in row]])
