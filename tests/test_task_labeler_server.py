import json
import pytest
from scripts.task_labeler_server import Labels

D={'dataset_id':'synthetic','tasks':[{'id':'a','title':'Synthetic task','private':False}]}
def request(**kw):
 return dict({'id':'a','factor':'capability','value':'Capable of end to end flow','revision':0,'request_id':'synthetic-1'},**kw)

def test_save_restart_retry_and_private(tmp_path):
 p=tmp_path/'labels.json';a=Labels(D,p);a.save(request())
 b=Labels(D,p);assert b.state['answers']['a']['capability']=='Capable of end to end flow'
 b.save(request());assert b.state['revision']==1
 b.save(request(factor='risk',value='Private',revision=1,request_id='synthetic-2'))
 assert json.loads(p.read_text())['answers']['a']['exclude_from_provider']
 assert p.stat().st_mode&0o777==0o600

def test_stale_or_invalid_answer_preserves_file(tmp_path):
 p=tmp_path/'labels.json';a=Labels(D,p);a.save(request());old=p.read_bytes()
 with pytest.raises(RuntimeError):a.save(request(request_id='other'))
 with pytest.raises(ValueError):a.save(request(revision=1,value='wrong',request_id='other'))
 assert p.read_bytes()==old

def test_disk_failure_keeps_previous_state(tmp_path,monkeypatch):
 a=Labels(D,tmp_path/'labels.json')
 def fail(*args):raise OSError('synthetic disk failure')
 monkeypatch.setattr('scripts.task_labeler_server.os.replace',fail)
 with pytest.raises(OSError):a.save(request())
 assert a.state['revision']==0 and a.state['answers']=={}
