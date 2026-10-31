"""One-time, user-operated login. Never invoke with credentials in arguments."""
import getpass
import http.cookiejar
import os
from pathlib import Path
import sys
import tempfile
from urllib.parse import urljoin

ORIGIN = 'https://www.gradescope.com'


def connect(session, email, password):
    from bs4 import BeautifulSoup
    response = session.get(ORIGIN, timeout=20, allow_redirects=False)
    if response.status_code != 200:
        raise ValueError('Login page unavailable')
    soup = BeautifulSoup(response.text, 'html.parser')
    token = soup.select_one('form[action="/login"] input[name="authenticity_token"]')
    if token is None or not token.get('value'):
        raise ValueError('Login form changed')
    # Body only: never URL parameters. Never forward a password on redirects.
    response = session.post(ORIGIN + '/login', data={
        'session[email]': email, 'session[password]': password,
        'session[remember_me]': '0', 'session[remember_me_sso]': '0',
        'authenticity_token': token['value'], 'commit': 'Log In', 'utf8': '✓',
    }, timeout=20, allow_redirects=False)
    if response.status_code != 302 or urljoin(ORIGIN, response.headers.get('Location', '')) != ORIGIN + '/account':
        raise ValueError('Login requires user attention')
    response = session.get(ORIGIN + '/account', timeout=20, allow_redirects=False)
    soup = BeautifulSoup(response.text, 'html.parser')
    if response.status_code != 200 or not soup.select_one('#account-show') or soup.select_one('form[action="/login"]'):
        raise ValueError('Account not verified')


def save_session(jar, destination):
    destination = Path(destination)
    if not destination.is_absolute() or not destination.parent.is_dir():
        raise ValueError('Private destination required')
    fd, name = tempfile.mkstemp(prefix='.gradescope-', dir=destination.parent)
    os.close(fd)  # mkstemp creates 0600, regardless of caller umask.
    try:
        jar.save(name, ignore_discard=True, ignore_expires=False)
        os.replace(name, destination)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def main():
    if len(sys.argv) != 2 or not sys.stdin.isatty():
        raise ValueError('Use a private interactive terminal and destination path only')
    import requests
    email = getpass.getpass('Gradescope email (hidden): ')
    password = getpass.getpass('Gradescope password (hidden): ')
    try:
        with requests.Session() as session:
            session.trust_env = False  # No ambient proxies or .netrc credentials.
            session.cookies = http.cookiejar.MozillaCookieJar()
            connect(session, email, password)
            save_session(session.cookies, sys.argv[1])
    finally:
        password = email = None
    print('Connection verified; private session saved. Import remains disabled.')


if __name__ == '__main__':
    try:
        main()
    except (Exception, KeyboardInterrupt):
        print('Connection not saved. Check login, MFA or account requirements privately.', file=sys.stderr)
        sys.exit(1)
