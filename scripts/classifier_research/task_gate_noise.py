"""Train or score the research-only character-noise filter for the Tara task gate."""

import argparse
from collections import Counter
import csv
import gzip
import json
from pathlib import Path
import random
from tara.task_noise import features, is_noise


FEATURE_NAMES = (
    "min_surprise", "mean_surprise", "max_surprise", "log_token_count",
    "distinct_fraction", "digit_fraction", "letter_fraction", "uppercase_fraction",
    "log_length",
)
FIXTURES = Path(__file__).resolve().parent / "fixtures"
ROOT = Path(__file__).resolve().parents[2]


def character_counts(words):
    uni, bi, tri = Counter(), Counter(), Counter()
    for word in words:
        marked = "^^" + word.lower() + "$"
        for i in range(2, len(marked)):
            uni[marked[i - 1]] += 1
            bi[marked[i - 1:i + 1]] += 1
            tri[marked[i - 2:i + 1]] += 1
    return uni, bi, tri


def train(dictionary, board):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    words = [w for w in dictionary.read_text().splitlines() if w.isascii() and w.isalpha()]
    if len(words) < 80300:
        raise ValueError("This experiment requires at least 80,300 dictionary words")
    random.Random(612).shuffle(words)
    counts = character_counts(words[:80000])
    with (FIXTURES / "task_gate_noise_train.csv").open() as file:
        rows = list(csv.DictReader(file))
    with board.open() as file:
        historical = [row["task"] for row in csv.DictReader(file)]
    texts = [r["title"] for r in rows] + words[80000:80300] + historical
    labels = [int(r["kind"] == "noise") for r in rows] + [0] * (300 + len(historical))
    x = [features(t, counts) for t in texts]
    scaler = StandardScaler().fit(x)
    clf = LogisticRegression(C=.5, class_weight="balanced", max_iter=500).fit(scaler.transform(x), labels)
    weights = clf.coef_[0] / scaler.scale_
    return {"version": 1, "feature_names": FEATURE_NAMES, "counts": counts,
            "intercept": float(clf.intercept_[0] - weights @ scaler.mean_), "weights": weights.tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    build = sub.add_parser("train")
    build.add_argument("--dictionary", type=Path, default=Path("/usr/share/dict/web2"))
    build.add_argument("--board", type=Path, default=ROOT / "data/labeling/task-or-not-review.csv")
    build.add_argument("model", type=Path)
    check = sub.add_parser("check")
    check.add_argument("model", type=Path)
    check.add_argument("titles", nargs="+")
    args = parser.parse_args()
    if args.action == "train":
        model = train(args.dictionary, args.board)
        with gzip.open(args.model, "wt") as file:
            json.dump(model, file, separators=(",", ":"))
        return
    with gzip.open(args.model, "rt") as file:
        model = json.load(file)
    for title in args.titles:
        print("reject as noise" if is_noise(title, model) else "delegate to DeBERTa", title, sep="\t")


if __name__ == "__main__":
    main()
