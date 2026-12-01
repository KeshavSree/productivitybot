"""Build a private, standalone task labeling page from a Notion snapshot.

No network or credentials. Write real snapshots and output only under ignored data/.
"""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]


def build(snapshot, output):
    raw = json.loads(Path(snapshot).read_text())
    tasks, seen = [], set()
    for row in raw['rows']:
        url = row['url']
        parsed = urlparse(url)
        if parsed.scheme != 'https' or parsed.netloc not in ('app.notion.com', 'www.notion.so', 'notion.so'):
            raise ValueError('Invalid Notion source URL')
        identity = parsed.path.rstrip('/').split('/')[-1].replace('-', '')
        if len(identity) != 32 or any(c not in '0123456789abcdef' for c in identity.lower()):
            raise ValueError('Invalid page identity')
        if identity in seen:
            continue
        seen.add(identity)
        content = {'title': row.get('Task') or '', 'context': row.get('Automation context') or ''}
        tasks.append({'id': identity, 'url': url, **content, 'category': row.get('Category'),
                      'done': row.get('Done') == '__YES__',
                      'private': row.get('Automation private') == '__YES__',
                      'due': row.get('date:Date:start'), 'created_at': row.get('createdTime'),
                      'content_hash': hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()})
    dataset = {'source': raw['source'], 'captured_at': raw['captured_at'], 'tasks': tasks}
    dataset['dataset_id'] = hashlib.sha256(json.dumps([raw['source'], tasks], sort_keys=True).encode()).hexdigest()
    ui = ROOT / 'ui' / 'task-labeler'
    # Escape script terminators and HTML syntax, including malicious task titles.
    data = json.dumps(dataset, ensure_ascii=True).replace('<', '\\u003c').replace('>', '\\u003e').replace('&', '\\u0026')
    html = (ui/'index.html').read_text()
    for marker, value in [('/*STYLE*/',(ui/'style.css').read_text()), ('/*CORE*/',(ui/'core.js').read_text()),
                          ('/*APP*/',(ui/'app.js').read_text()), ('/*DATA*/', data)]:
        html = html.replace(marker, value)
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html)
    path.chmod(0o600)
    return dataset


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    result = build(args.snapshot, args.output)
    print(f"Built {len(result['tasks'])} tasks. No task labels assigned.")
