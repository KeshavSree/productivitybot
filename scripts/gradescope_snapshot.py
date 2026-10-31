"""Read-only CLI adapter for a separately approved installation of gradescopeapi.

Input: private Netscape-format cookie jar, selected numeric course IDs.
Output: versioned assignment metadata only. No login or submission actions.
"""
import http.cookiejar
import json
import os
from pathlib import Path
import re
import sys
from urllib.parse import urlsplit


def snapshot(account, course_ids):
    courses = []
    for cid in course_ids:
        rows = account.get_assignments(cid)
        if not isinstance(rows, list):
            raise ValueError('Incomplete assignment fetch')
        courses.append({'id': cid, 'assignments': [
            {'id': str(row.assignment_id) if row.assignment_id is not None else '',
             'title': row.name,
             'due_date': row.due_date.isoformat() if row.due_date else None}
            for row in rows]})
    return {'version': 1, 'courses': courses}


def main():
    session_path, *course_ids = sys.argv[1:]
    path = Path(session_path)
    if not path.is_absolute() or not course_ids or any(not re.fullmatch(r'\d+', x) for x in course_ids):
        raise ValueError('Invalid configuration')
    if not path.is_file() or path.stat().st_mode & 0o077:
        raise ValueError('Private session file required')
    # Dependencies must be pinned, inspected and approved before installation.
    import requests
    from gradescopeapi.classes.account import Account

    class ReadOnlySession(requests.Session):
        def request(self, method, url, **kwargs):
            parsed = urlsplit(url)
            if method.upper() != 'GET' or parsed.scheme != 'https' or parsed.netloc != 'www.gradescope.com':
                raise ValueError('Read-only Gradescope origin required')
            kwargs['timeout'] = 20
            kwargs['allow_redirects'] = False
            response = super().request(method, url, **kwargs)
            if response.is_redirect:
                raise ValueError('Reauthentication required')
            if response.status_code == 200 and not any(marker in response.text for marker in ('assignments-student-table', 'AssignmentsTable')):
                raise ValueError('Assignment page not recognized; authentication or layout changed')
            return response

    with ReadOnlySession() as session:
        jar = http.cookiejar.MozillaCookieJar(str(path))
        jar.load(ignore_discard=True, ignore_expires=False)
        session.cookies = jar
        result = snapshot(Account(session), course_ids)
        # Save refreshed cookies privately. Never print session contents.
        tmp = path.with_name(path.name + '.refresh')
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        os.close(fd)
        try:
            jar.save(str(tmp), ignore_discard=True, ignore_expires=False)
            os.replace(tmp, path)
        finally:
            if tmp.exists():
                tmp.unlink()
        print(json.dumps(result))


if __name__ == '__main__':
    try:
        main()
    except Exception:
        print('Gradescope fetch failed; check session, access and adapter', file=sys.stderr)
        sys.exit(1)
