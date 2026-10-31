"""Run in the isolated approved gradescopeapi environment; no network/account."""
from types import SimpleNamespace
import importlib.util
import pytest

pytest.importorskip('gradescopeapi')
from gradescopeapi.classes.account import Account


@pytest.mark.parametrize('offset', ['-04:00', '-05:00'])
def test_installed_student_parser_regular_deadline_and_student_fallback(offset):
    html = f'''<table id="assignments-student-table">
      <tr role="row"><th>Name</th></tr>
      <tr role="row"><th><button class="js-submitAssignment"
      data-assignment-id="456">Synthetic assignment</button></th>
      <td>No submission</td><td>
      <time class="submissionTimeChart--dueDate" datetime="2026-11-01T01:30:00{offset}"></time>
      <time class="submissionTimeChart--dueDate" datetime="2026-11-02T01:30:00{offset}"></time>
      </td></tr><tr role="row"><td>Dropzone</td></tr></table>'''
    class Session:
        def __init__(self): self.calls = []
        def get(self, url):
            self.calls.append(url)
            if url.endswith('/assignments'):
                return SimpleNamespace(status_code=401, text='{"error":"You are not authorized to access this page."}')
            return SimpleNamespace(status_code=200, text=html)
    spec = importlib.util.spec_from_file_location('adapter', 'scripts/gradescope_snapshot.py')
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    session = Session()
    result = adapter.snapshot(Account(session), ['123'])
    assert result['courses'][0]['assignments'] == [{
        'id': '456', 'title': 'Synthetic assignment',
        'due_date': f'2026-11-01T01:30:00{offset}'}]
    assert session.calls == ['https://www.gradescope.com/courses/123/assignments',
                             'https://www.gradescope.com/courses/123']
