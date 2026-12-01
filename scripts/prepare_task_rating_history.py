"""Export only the five fields needed by the worker to a private CSV."""

import argparse
import csv
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from tara.rating_model import History


def export(source, destination):
    history = History.load(source)
    if Path(source).resolve() == destination.resolve():
        raise ValueError('Choose a separate destination for the worker history')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile('w', dir=destination.parent, encoding='utf-8', newline='', delete=False) as out:
        temp = Path(out.name)
        try:
            writer = csv.writer(out)
            writer.writerow(['task_id', 'task', 'board_category', 'necessary_human_interaction', 'risk'])
            for key, row in zip(history.ids, history.examples):
                writer.writerow([key, row['title'], row['category'], row['interaction'], row['risk']])
            out.flush()
            os.fsync(out.fileno())
            if History.load(temp).digest != history.digest:
                raise ValueError('Export validation failed')
            temp.replace(destination)
        finally:
            temp.unlink(missing_ok=True)
    return len(history.ids)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    print(f'Prepared {export(args.source, args.destination)} labeled examples.')
