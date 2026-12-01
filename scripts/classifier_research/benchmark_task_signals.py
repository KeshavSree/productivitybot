"""Extract fixed, label-free task attributes for fold-safe classifier experiments."""
import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
from dotenv import dotenv_values

from scripts.benchmark_luna_folds import DATA, ROOT, query

ATTRIBUTES = {
    "physical": "Does completion involve physical presence, a physical errand, or bodily action?",
    "live_person": "Does success require the user personally attending or participating in a live interaction?",
    "personal_voice": "Does the wording suggest expressing the user's own voice, judgment, or preferences?",
    "coordination": "Is the task primarily scheduling, confirming, reminding, or routine coordination?",
    "outreach": "Is the deliverable a communication to another person?",
    "career": "Does the task concern a professional application, selection, or networking opportunity?",
    "implementation": "Is the task primarily building, changing, or testing a technical artifact?",
    "research": "Does the task primarily involve finding, gathering, or comparing information?",
    "writing": "Does completion primarily mean generating a text document or other digital content?",
    "account_action": "Would the action ordinarily require access to a particular signed-in service or account?",
    "specific_deliverable": "Is a concrete output or verifiable action specified in the evidence?",
    "implicit_reference": "Does the text reference material or prior conversations without supplying the substance?",
    "multiple_steps": "Is the task a broad project requiring several decisions rather than a bounded action?",
    "confidential": "Is there textual evidence that the task involves intimate, confidential, or personally sensitive information?",
    "money_or_commitment": "Does the task involve money, binding commitments, or an important decision?",
    "external_consequence": "Could a mistake have a visible consequence for another person or an important opportunity?",
}


def fields(row):
    return {k: row['input'][k] for k in ('title', 'category')}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def save_json(path, data):
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, prefix=path.stem + '-', delete=False) as out:
        tmp = Path(out.name)
        try:
            json.dump(data, out)
            out.flush()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def signals(rows, live=False):
    path = DATA / 'luna-task-signals.json'
    cache = json.loads(path.read_text()) if path.exists() else {}
    token = dotenv_values(ROOT / '.env').get('OPENAI_API_KEY') if live else None
    result = []
    for i, row in enumerate(rows, 1):
        body = {'model': 'gpt-6-luna', 'input': json.dumps(fields(row)),
                'questions': [{'name': name, 'type': 'predicate', 'instructions': instruction}
                              for name, instruction in ATTRIBUTES.items()]}
        key = digest(body)
        if key not in cache:
            if not token:
                raise SystemExit('Signals are missing. Run this script with --request first.')
            answers = query(json.dumps(body).encode(), token)
            values = {}
            for a in answers:
                if a['type'] == 'refusal':
                    values[a['name']] = None
                elif a['type'] == 'predicate':
                    values[a['name']] = a['probability']
                else:
                    raise ValueError(f"Unknown answer type: {a['type']}")

            if set(values) != set(ATTRIBUTES) or not all(p is None or 0 <= p <= 1 for p in values.values()):
                raise ValueError('Invalid predicate probabilities.')
            cache[key] = values
            save_json(path, cache)
        result.append([0.5 if cache[key][k] is None else cache[key][k] for k in ATTRIBUTES])
        if live and i % 20 == 0:
            print(i, 'signal vectors ready', flush=True)
    return np.array(result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', action='store_true')
    args = parser.parse_args()
    rows = json.loads((DATA / 'tara-factor-evaluation.json').read_text())['examples']
    print('Signal matrix', signals(rows, args.request).shape)
