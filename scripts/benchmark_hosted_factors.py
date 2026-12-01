"""Compare one hosted classifier to local labels. A run sends task titles/categories."""
import argparse
import json
import os
from collections import Counter
from urllib.request import Request, urlopen

PROVIDERS = {
    'jev': ('https://api.typesafe.ai/v1/systemone', 'TYPESAFE_API_KEY', 'jev-latest'),
    'luna': ('https://api.openai.com/v1/decisions', 'OPENAI_API_KEY', 'gpt-6-luna'),
}
QUESTIONS = {
    'capability': 'Can a browser/computer agent complete the task autonomously? Judge execution ability independently of quality. Distinguish missing account authorization, research-only help, and no useful help.',
    'context': 'Is the shown title and category enough for a good result? Choose clarification if asking the user can supply the missing context, otherwise incomplete.',
    'risk': 'Assess consequences of a mistake and privacy. Routine, reversible coordination is low risk. Weigh reputational stakes and importance of personal voice. Reserve Private for highest privacy.',
}


def payload(provider, rubric, fields):
    evidence = json.dumps({k: fields[k] for k in ('title', 'category')})
    questions = {}
    for name, instruction in QUESTIONS.items():
        questions[name] = {'type': 'choice', 'instructions': instruction,
                           'criteria': {label: label for label in rubric[name]}}
    model = PROVIDERS[provider][2]
    if provider == 'jev':
        return {'model': model, 'state': evidence, 'questions': questions}
    return {'model': model, 'input': evidence, 'questions': [
        {'name': name, 'type': 'choice', 'instructions': q['instructions'],
         'choices': [{'value': label, 'description': label} for label in rubric[name]]}
        for name, q in questions.items()]}


def evaluate(data, provider, send, include_private=False):
    scores = Counter()
    for row in data['examples']:
        if row['exclude_from_provider'] and not include_private:
            continue
        answers = send(payload(provider, data['rubric'], row['input']))['answers']
        if provider == 'luna':
            answers = {answer['name']: answer for answer in answers}
        matched = []
        for name, labels in data['rubric'].items():
            selected = answers[name]['choice']
            if selected not in labels:
                raise ValueError('Unexpected provider label')
            matched.append(selected == row['expected'][name])
            scores[name] += matched[-1]
        scores['all_three'] += all(matched)
        scores['tasks'] += 1
    return dict(scores)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('provider', choices=PROVIDERS)
    parser.add_argument('dataset')
    parser.add_argument('--include-private', action='store_true')
    args = parser.parse_args()
    url, key_name, _ = PROVIDERS[args.provider]
    from pathlib import Path
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    token = os.environ.get(key_name)
    if not token:
        parser.error(f'{key_name} is required')

    def call(body):
        req = Request(url, data=json.dumps(body).encode(), headers={
            'Content-Type': 'application/json', 'Authorization': f'Bearer {token}'})
        with urlopen(req, timeout=45) as response:
            return json.load(response)

    with open(args.dataset) as stream:
        print(evaluate(json.load(stream), args.provider, call, args.include_private))
