"""Collect held-out signals for the new-task cost study. Private results stay under data/."""

import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
from tara.rating_model import local_probabilities
from sklearn.metrics.pairwise import cosine_similarity

from . import repeat_vote_benchmark as ref
from . import benchmark_interaction_risk as b
from .benchmark_interaction_luna_variants import decode, encode_decision
from scripts.benchmark_luna_folds import query


OUT = ref.NEW.parent / "new-task-cost"
SOURCES = [ref.OUT] + [
    ref.NEW.parent / batch / f"classification-{number:02}"
    for batch, start in [("ten-classifications", 3), ("ten-classifications-repeat", 1)]
    for number in range(start, 11)
]
REGULARIZATION = (0.5, 5, 20)
REPEATS = 6
SIZES = (4, 12, 28, "all")
MODES = ["zero"] + [
    f"{hist}-{size}-{order}" for hist in ("full", "sample")
    for size in SIZES for order in ("near-last", "near-first")
] + ["full-random12", "sample-random12"]

FIELDS = [dict(title=t, category=c) for t, c in zip(b.titles, b.cats)]
DEMOS = [dict(**fields, interaction=str(i), risk=str(r)) for fields, (i, r) in zip(FIELDS, b.y)]


def payload(target, examples):
    return encode_decision([DEMOS[i] for i in examples], FIELDS[target])


def logistic(a, z, train, reg):
    return local_probabilities(a, z, b.y[train], reg)


def archive_seed(seed):
    dest = OUT / "archive" / f"{seed}.npz"
    if dest.exists():
        return
    folder = SOURCES[(seed - 271111) // 70]
    luna, local = np.zeros((85, 7)), np.zeros((85, 7))
    demos = np.full((85, 12), -1, dtype=np.int16)
    hashes, size = np.zeros(85, dtype="S64"), np.zeros(85, dtype=int)
    for train, test in b.partitions(str(seed)):
        a, z = b.features(train, test)
        local[test] = logistic(a, z, train, 5)
        indices = np.argsort(-cosine_similarity(z, a), axis=1, kind="stable")[:, :12][:, ::-1]
        demos[test] = train[indices]
        for i in test:
            encoded = payload(i, demos[i])
            digest = hashlib.sha256(encoded).hexdigest()
            luna[i] = json.loads((folder / "requests" / f"{digest}.json").read_text())["prob"]
            hashes[i], size[i] = digest, len(encoded)
    pred = decode((luna + local) / 2)
    pred[ref.HW] = 3
    np.testing.assert_array_equal(pred, ref.read_split(seed, folder))
    tmp = dest.with_suffix(".partial.npz")
    np.savez_compressed(tmp, luna=luna, local=local, demos=demos, hashes=hashes, size=size,
                        seed=seed, ids=ref.IDS, input_hash=ref.INPUT_HASH)
    tmp.replace(dest)


def archive():
    (OUT / "archive").mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for n, _ in enumerate(pool.map(archive_seed, range(271111, 272441), chunksize=3), 1):
            if n % 140 == 0 or n == 1330:
                print(f"Verified {n}/1330 archived split predictions", flush=True)


def new_task_requests(rep):
    local = np.zeros((2, len(REGULARIZATION), 85, 7))
    jobs = []
    for i in np.flatnonzero(~ref.HW):
        rng = np.random.default_rng([11971, rep, int(i)])
        eligible = np.flatnonzero(b.groups != b.groups[i])
        jobs.append(("zero", i, payload(i, [])))
        for h, hist in enumerate(("full", "sample")):
            train = eligible if hist == "full" else np.sort(rng.choice(eligible, round(.8 * len(eligible)), replace=False))
            assert i not in train and b.groups[i] not in set(b.groups[train])
            a, z = b.features(train, [i])
            rank = train[np.argsort(-cosine_similarity(z, a)[0], kind="stable")]
            for c, reg in enumerate(REGULARIZATION):
                local[h, c, i] = logistic(a, z, train, reg)[0]
            for size in SIZES:
                chosen = rank if size == "all" else rank[:size]
                for order in ("near-last", "near-first"):
                    demo = chosen[::-1] if order == "near-last" else chosen
                    jobs.append((f"{hist}-{size}-{order}", i, payload(i, demo)))
            jobs.append((f"{hist}-random12", i, payload(i, rng.choice(train, size=12, replace=False))))
    return local, jobs


def collect():
    token = ref.g.dotenv_values(b.ROOT / ".env").get("OPENAI_API_KEY")
    if not token:
        raise RuntimeError("Missing configured Luna credential")
    for rep in range(REPEATS):
        directory = OUT / f"fresh-{rep}"
        directory.mkdir(parents=True, exist_ok=True)
        dest = directory / "signals.npz"
        if dest.exists():
            continue
        locals_, jobs = new_task_requests(rep)
        assert len(jobs) == len(MODES) * 76
        def fetch(job):
            mode, i, encoded = job
            digest = hashlib.sha256(encoded).hexdigest()
            path = directory / f"{digest}.json"
            if path.exists():
                record = json.loads(path.read_text())
            else:
                answers, usage = query(encoded, token, with_usage=True)
                record = dict(prob=b.parse_answers(answers)["prob"], usage=usage, request_bytes=len(encoded))
                tmp = path.with_suffix(f".{i}-{mode}.tmp")
                tmp.write_text(json.dumps(record))
                os.replace(tmp, path)
            return MODES.index(mode), i, record, digest
        luna = np.zeros((len(MODES), 85, 7))
        ntokens = np.zeros((len(MODES), 85), dtype=int)
        nbytes = np.zeros_like(ntokens)
        hashes = np.zeros(ntokens.shape, dtype="S64")
        with ThreadPoolExecutor(max_workers=12) as pool:
            for start in range(0, len(jobs), 36):
                for m, i, record, digest in pool.map(fetch, jobs[start:start+36]):
                    luna[m, i] = record["prob"]
                    ntokens[m, i] = (record["usage"] or {}).get("input_tokens", -1)
                    nbytes[m, i] = record["request_bytes"]
                    hashes[m, i] = digest
        tmp = dest.with_suffix(".partial.npz")
        np.savez_compressed(tmp, luna=luna, local=locals_, tokens=ntokens, size=nbytes, hashes=hashes,
                            modes=MODES, ids=ref.IDS, input_hash=ref.INPUT_HASH)
        tmp.replace(dest)
        print(f"Fresh repeat {rep+1}/{REPEATS} complete; {len(jobs)} target/prompt observations", flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["archive", "collect"])
    if parser.parse_args().mode == "archive":
        archive()
    else:
        collect()
