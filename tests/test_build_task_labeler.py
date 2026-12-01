import json
import pytest
from scripts.build_task_labeler import build


def snapshot(tmp_path, rows):
    p=tmp_path/'snapshot.json'
    p.write_text(json.dumps({'source':'synthetic','captured_at':'2026-11-25T00:00:00Z','rows':rows}))
    return p


def row(title='Synthetic task'):
    return {'url':'https://app.notion.com/'+'a'*32,'Task':title,'Done':'__NO__'}


def test_escape_dedupe_and_no_predictions(tmp_path):
    value=build(snapshot(tmp_path,[row('</script><script>alert(1)</script>'),row()]),tmp_path/'out.html')
    assert len(value['tasks'])==1
    html=(tmp_path/'out.html').read_text()
    assert '</script><script>alert(1)' not in html
    assert '\\u003c/script\\u003e' in html
    assert '/*DATA*/' not in html
    assert 'label' not in value['tasks'][0]
    assert (tmp_path/'out.html').stat().st_mode&0o777==0o600


def test_distinct_ids_not_merged_by_title_and_digest_tracks_context(tmp_path):
    a=row();b={**a,'url':'https://app.notion.com/'+'b'*32}
    initial=build(snapshot(tmp_path,[a,b]),tmp_path/'a.html')
    assert len(initial['tasks'])==2
    changed=build(snapshot(tmp_path,[{**a,'Automation context':'new'},b]),tmp_path/'b.html')
    assert initial['dataset_id']!=changed['dataset_id']
    assert initial['tasks'][0]['content_hash']!=changed['tasks'][0]['content_hash']


@pytest.mark.parametrize('url',['javascript:alert(1)','https://evil.invalid/'+'a'*32,'https://app.notion.com/not-a-page'])
def test_invalid_urls_rejected(tmp_path,url):
    with pytest.raises(ValueError):build(snapshot(tmp_path,[{**row(),'url':url}]),tmp_path/'out.html')
