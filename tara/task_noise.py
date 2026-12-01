"""Character-pattern noise detection for otherwise ambiguous task titles."""

from functools import lru_cache
import gzip
import json
import math
from pathlib import Path
import re
from statistics import mean
import unicodedata


@lru_cache(maxsize=1)
def packaged_model():
    with gzip.open(Path(__file__).with_name("task_gate_noise.json.gz"), "rt") as file:
        return json.load(file)


def features(text, counts):
    uni, bi, tri = counts
    scores = []
    for token in re.findall(r"[a-zA-Z]+", text):
        marked = "^^" + token.lower() + "$"
        surprise = []
        for i in range(2, len(marked)):
            background = (bi.get(marked[i - 1:i + 1], 0) + .01) / (uni.get(marked[i - 1], 0) + .27)
            probability = background
            if i > 2:
                probability = (tri.get(marked[i - 2:i + 1], 0) + 10 * background) / (bi.get(marked[i - 2:i], 0) + 10)
            surprise.append(-math.log(min(1, probability)))
        scores.append(mean(surprise))

    letters = [c for c in text if c.isalpha()]
    length = max(len(text), 1)
    return (
        min(scores, default=12), mean(scores) if scores else 12, max(scores, default=12),
        math.log1p(len(scores)), len(set(text.lower())) / length,
        sum(c.isdigit() for c in text) / length, len(letters) / length,
        sum(c.isupper() for c in text) / max(1, len(letters)), math.log1p(length),
    )


def is_noise(title, model):
    """Use only after rule_decision(title) returns None. False delegates to DeBERTa."""
    # The dictionary used to learn character patterns only covers English words.
    if any(c.isalpha() and not c.isascii() and "LATIN" not in unicodedata.name(c, "") for c in title):
        return False
    values = features(title, model["counts"])
    return model["intercept"] + sum(w * v for w, v in zip(model["weights"], values, strict=True)) >= 0
