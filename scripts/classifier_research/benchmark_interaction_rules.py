"""Exploratory, non-fitted decision lists implementing the user's rubric."""

import re
import numpy as np
from .benchmark_interaction_risk import rows, titles, cats, save, partitions
from .benchmark_task_signals import signals, ATTRIBUTES
from .report_interaction_risk import homework


def matches(text, words):
    return bool(re.search(words, text, re.I))


def lexical_rules(t, c):
    if homework(t, c):
        return 3, 3
    if matches(t, r"\b(pick up|deliver in person|drive|physically|carry|walk to)\b"):
        interaction = 4
    elif matches(t, r"\b(attend|assessment|OA|present|interview|meeting|pitch)\b"):
        interaction = 3
    elif matches(
        t, r"\b(research|read|summarize|look at|cross reference|add|email|ask)\b"
    ):
        interaction = 1
    else:
        interaction = 2
    if matches(t, r"\b(read|research|look at|summarize|ui|cosmetic|readme)\b"):
        risk = 1
    elif matches(
        t,
        r"club\s?recruiter|\b(production|referral|delete|important|recruiter|purchase)\b",
    ):
        risk = 3
    elif matches(
        t, r"\b(invite|schedule|message|send|email|pr|integrate|integration)\b"
    ):
        risk = 2
    else:
        risk = 3
    return interaction, risk


def run(seeds=("42", "17", "91", "family", "category", "731", "2029", "3991")):
    hw = np.array([homework(t, c) for t, c in zip(titles, cats)])
    z = signals(
        [
            {"input": dict(title=r["task"], category=r["board_category"] or None)}
            for r, h in zip(rows, hw)
            if not h
        ]
    )
    raw = np.array([lexical_rules(t, c) for t, c in zip(titles, cats)])
    predicate = np.full_like(raw, 3)
    for i, v in zip(np.where(~hw)[0], z):
        f = dict(zip(ATTRIBUTES, v))
        if f["physical"] >= 0.8:
            interaction = 4
        elif f["live_person"] >= 0.7 or f["personal_voice"] >= 0.8:
            interaction = 3
        elif f["implicit_reference"] >= 0.65 or f["specific_deliverable"] < 0.5:
            interaction = 2
        else:
            interaction = 1
        if f["research"] >= 0.65 and f["external_consequence"] < 0.65:
            risk = 1
        elif f["money_or_commitment"] >= 0.6 or (
            f["career"] >= 0.65 and f["outreach"] >= 0.5
        ):
            risk = 3
        elif f["coordination"] >= 0.65 or f["outreach"] >= 0.7:
            risk = 2
        elif f["external_consequence"] < 0.35 and f["confidential"] < 0.4:
            risk = 1
        else:
            risk = 3
        predicate[i] = [interaction, risk]
    for name, p in [("keyword_rules", raw), ("predicate_rules", predicate)]:
        for seed in seeds:
            save(name, seed, [(te, p[te]) for _, te in partitions(seed)])


if __name__ == "__main__":
    run()
