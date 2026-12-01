"""Compare shorter single-request prompts using exactly the same 50/50 local blend."""

from .consensus_students import bench, SEEDS
from .benchmark_interaction_luna_variants import classify, decode, local


def run():
    for seed in SEEDS:
        parts = {
            k: []
            for k in (
                "four",
                "title_only",
                "category_only",
                "central",
                "riskcoverage",
                "learned",
                "retrieve_titles",
                "analogies",
                "prior",
                "full_rubric_zero",
            )
        }
        for tr, te in bench.partitions(seed):
            lex = local(tr, te)
            for k in parts:
                p = classify(tr, te, k, None)
                parts[k].append((te, decode((p + lex) / 2)))
        for k, values in parts.items():
            bench.save("luna_" + k + "_half_lexical", seed, values)


if __name__ == "__main__":
    run()
