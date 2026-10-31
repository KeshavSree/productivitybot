import http.cookiejar
import importlib.util
from types import SimpleNamespace
import pytest

spec = importlib.util.spec_from_file_location('login', 'scripts/gradescope_login.py')
login = importlib.util.module_from_spec(spec)
spec.loader.exec_module(login)


class Session:
    def __init__(self, redirect='/account'):
        self.redirect = redirect
        self.calls = []
    def get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        text = '<div id="account-show"></div>' if url.endswith('/account') else '<form action="/login"><input name="authenticity_token" value="synthetic"></form>'
        return SimpleNamespace(status_code=200, text=text)
    def post(self, url, **kwargs):
        self.calls.append((url, kwargs))
        return SimpleNamespace(status_code=302, headers={'Location': self.redirect})


def test_password_in_body_only_and_no_redirect_forwarding():
    session = Session()
    login.connect(session, 'fixture@example.invalid', 'synthetic-password')
    assert session.calls[1][0] == login.ORIGIN + '/login'
    assert session.calls[1][1]['data']['session[password]'] == 'synthetic-password'
    assert all('params' not in kw and kw['allow_redirects'] is False for _, kw in session.calls)


@pytest.mark.parametrize('redirect', ['https://other.invalid/account', '/mfa', '/terms', '/login'])
def test_unexpected_redirect_stops_without_following(redirect):
    session = Session(redirect)
    with pytest.raises(ValueError): login.connect(session, 'fixture', 'synthetic')
    assert len(session.calls) == 2


def test_private_atomic_session_and_failed_save_preserves_previous(tmp_path):
    destination = tmp_path / 'session'
    jar = http.cookiejar.MozillaCookieJar()
    login.save_session(jar, destination)
    original = destination.read_bytes()
    assert destination.stat().st_mode & 0o777 == 0o600
    class Broken:
        def save(self, *args, **kwargs): raise OSError('synthetic failure')
    with pytest.raises(OSError): login.save_session(Broken(), destination)
    assert destination.read_bytes() == original
    assert list(tmp_path.iterdir()) == [destination]
