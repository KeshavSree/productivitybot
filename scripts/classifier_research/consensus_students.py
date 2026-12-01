"""Evaluate lower-call-count classifiers against the saved four-vote consensus."""

import os
from pathlib import Path
import sys
from types import SimpleNamespace

DATA = Path(__file__).resolve().parents[2] / "data/labeling"
os.environ["TARA_FACTOR_DATASET"] = str(DATA / "tara-interaction-risk-consensus.csv")
os.environ["TARA_FACTOR_RESULTS"] = str(DATA / "consensus-student-evaluation")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from . import benchmark_interaction_risk as bench

SEEDS = ["1049", "8111", "19031"]
WEIGHTS = Path("/tmp/tara-factor-encoder-20261125")
TAB = WEIGHTS / "tabicl-classifier-v2-20260212.ckpt"
HUB = Path.home() / ".cache/huggingface/hub"


def checkpoint(pattern):
    paths = list(HUB.glob(pattern + "/snapshots/*"))
    assert len(paths) == 1
    return paths[0]


def main(mode):
    if mode == "classical":
        from . import (
            benchmark_interaction_baselines,
            benchmark_interaction_classical,
            benchmark_interaction_kernels,
        )

        for seed in SEEDS:
            for m in (
                benchmark_interaction_baselines,
                benchmark_interaction_classical,
                benchmark_interaction_kernels,
            ):
                m.run(seed)
    elif mode == "minilm":
        for seed in SEEDS:
            bench.local(seed, WEIGHTS / "minilm")
    elif mode == "retrieval":
        from .benchmark_interaction_retrieval import run

        run(
            SimpleNamespace(
                seeds=SEEDS, checkpoint=checkpoint("models--thenlper--gte-large")
            )
        )
    elif mode == "signals":
        import hashlib, json, csv, numpy as np
        from .benchmark_interaction_signals import run, HYPOTHESES
        from .benchmark_task_signals import ATTRIBUTES

        path = checkpoint("models--MoritzLaurer--deberta-v3-large-zeroshot-v2.0")
        old = DATA / "interaction-risk-evaluation"
        orig = list(csv.DictReader((old / "original-88.csv").open()))
        oldtext = [
            r["task"] + " [SEP] Category: " + (r["board_category"] or "(none)")
            for r in orig
        ]

        def cachedir(texts):
            digest = hashlib.sha256(
                json.dumps(
                    [str(path), texts, HYPOTHESES + list(ATTRIBUTES.values())]
                ).encode()
            ).hexdigest()[:12]
            return "signals-" + digest + ".npy"

        arr = np.load(old / cachedir(oldtext))
        index = {r["task_id"]: i for i, r in enumerate(orig)}
        ix = [index[r["task_id"]] for r in bench.rows]
        assert [oldtext[i] for i in ix] == bench.texts
        np.save(bench.OUT / cachedir(bench.texts), arr[ix])
        run(SimpleNamespace(seeds=SEEDS, checkpoint=path, tabicl=TAB))
    elif mode == "predicates":
        from . import (
            benchmark_interaction_cached_signals as cached,
            benchmark_interaction_rules as rules,
            benchmark_interaction_specialists as specialists,
            benchmark_interaction_thresholds as thresholds,
        )

        for m in (rules, specialists, thresholds):
            m.run(SEEDS)
        cached.run(str(TAB), SEEDS)
    elif mode == "luna":
        from .benchmark_interaction_luna_variants import run

        for seed in SEEDS:
            bench.hosted(seed, ["zero", "random", "nearest", "reverse"])
            run(
                seed,
                [
                    "four",
                    "twentyeight",
                    "central",
                    "analogies",
                    "prior",
                    "learned",
                    "retrieve_titles",
                    "riskcoverage",
                    "title_only",
                    "category_only",
                    "full_rubric",
                    "full_rubric_zero",
                    "null",
                    "bag1",
                ],
                True,
            )
            from .benchmark_interaction_fusion import run as fusion

            fusion(seed, True)
    elif mode == "chronological_hosted":
        from .benchmark_interaction_chronology import run

        run()
    elif mode == "additional_prompts":
        from .benchmark_interaction_luna_variants import run

        for seed in SEEDS:
            bench.hosted(seed, ["all"])
            run(seed, ["bag1", "bag2"], False)
    elif mode == "qwen":
        import runpy

        sys.argv = ["benchmark_interaction_offline_llm", "--seeds", *SEEDS]
        runpy.run_module(
            "scripts.classifier_research.benchmark_interaction_offline_llm",
            run_name="__main__",
        )
    else:
        raise ValueError(mode)


if __name__ == "__main__":
    main(sys.argv[1])
