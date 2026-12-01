"""Count task-level disagreements between ten independent 7-by-10 classifications."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat

import numpy as np

from . import repeat_vote_benchmark as benchmark
from .paired_vote_benchmarks import csv_rows, write_rows


OUTPUT = benchmark.NEW.parent / "ten-classifications"
NEW_SEEDS = np.arange(271181, 271741).reshape(8, 7, 10)
REPEAT_OUTPUT = benchmark.NEW.parent / "ten-classifications-repeat"
REPEAT_SEEDS = np.arange(271741, 272441).reshape(10, 7, 10)


def load_classification(seeds, directory):
    votes = [[benchmark.read_split(seed, directory) for seed in trial] for trial in seeds]
    return benchmark.consensus(np.array(votes))


def check_inputs(extra_seeds=()):
    original = benchmark.check_reference()
    second = load_classification(benchmark.SEEDS, benchmark.OUT)
    previous = csv_rows(benchmark.OUT / "task-comparison.csv")
    assert [r["task_id"] for r in previous] == benchmark.IDS
    for labels, prefix in [(original, "first"), (second, "repeat")]:
        saved = [[int(r[f"{prefix}_interaction"]), int(r[f"{prefix}_risk"])] for r in previous]
        np.testing.assert_array_equal(labels, saved)

    archive_seeds = [
        int(r["new_seed"]) for p in benchmark.ARCHIVE.glob("trial-*.csv") for r in csv_rows(p)
    ]
    all_seeds = archive_seeds + benchmark.SEEDS.ravel().tolist() + NEW_SEEDS.ravel().tolist()
    all_seeds.extend(extra_seeds)
    # Compare each partition as five unordered held-out groups so reordered folds cannot pass as new.
    partitions = {
        tuple(sorted(tuple(sorted(test)) for _, test in benchmark.g.partitions(str(seed))))
        for seed in all_seeds
    }
    assert len(all_seeds) == len(set(all_seeds)) == len(partitions)
    return original, second


def generate(seeds_by_run, output, first_number):
    output.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=5) as pool:
        for number, seeds in enumerate(seeds_by_run, first_number):
            directory = output / f"classification-{number:02}"
            directory.mkdir(exist_ok=True)
            for trial_number, trial in enumerate(seeds, 1):
                # Submit one trial at a time. A provider failure leaves completed calls on disk.
                list(pool.map(benchmark.run_split, trial.tolist(), repeat(directory)))
                print(f"Classification {number}/10: {trial_number}/7 trials complete", flush=True)


def report(prior, seeds_by_run, output):
    labels = np.array([
        *prior,
        *(load_classification(seeds, output / f"classification-{number:02}")
          for number, seeds in enumerate(seeds_by_run, len(prior) + 1)),
    ])
    assert labels.shape == (10, 85, 2)
    records = []
    for task, row in enumerate(benchmark.g.rows):
        record = {"number": row["number"], "task_id": row["task_id"], "task": row["task"]}
        for number, classification in enumerate(labels, 1):
            record[f"interaction_{number}"], record[f"risk_{number}"] = classification[task]
        records.append(record)
    write_rows(output / "task-labels.csv", records)

    matrix = (labels[:, None] != labels[None, :]).any(axis=-1).sum(axis=-1)
    assert np.array_equal(matrix, matrix.T) and not matrix.diagonal().any()
    grid = [
        {"classification": i + 1, **{str(j + 1): int(count) if j < i else "" for j, count in enumerate(row)}}
        for i, row in enumerate(matrix)
    ]
    write_rows(output / "lower-triangle.csv", grid)
    print((output / "lower-triangle.csv").read_text(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["check", "run", "report"])
    parser.add_argument("--repeat", action="store_true", help="Run ten fresh classifications in a separate directory.")
    args = parser.parse_args()
    if args.repeat:
        check_inputs(REPEAT_SEEDS.ravel().tolist())
        prior, seeds_by_run, output = (), REPEAT_SEEDS, REPEAT_OUTPUT
    else:
        prior, seeds_by_run, output = check_inputs(), NEW_SEEDS, OUTPUT
    if args.command == "check":
        print(f"Verified the reference labels and {seeds_by_run.size} distinct five-fold partitions.")
    else:
        if args.command == "run":
            generate(seeds_by_run, output, len(prior) + 1)
        report(prior, seeds_by_run, output)
