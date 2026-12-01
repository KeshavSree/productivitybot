"""Loopback-only labeler with atomic on-disk saves. No external services."""
import argparse
import json
import os
import re
import secrets
import tempfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from datetime import datetime, timezone

OPTIONS = {
 'capability': ['Capable of end to end flow','capable, but blocked by auth','can gather context only','cannot help'],
 'context': ['current sufficient','sufficient by asking human for more clarification','incomplete context'],
 'risk': ['Low','Medium','High','Private'],
}

class Labels:
 def __init__(self, dataset, path):
  self.dataset, self.path = dataset, Path(path)
  self.ids = {t['id']: t for t in dataset['tasks']}
  self.state = {'version':3,'dataset_id':dataset['dataset_id'],'source':dataset.get('source'),
   'snapshot_at':dataset.get('captured_at'),'tasks':dataset['tasks'],'rubric':OPTIONS,
   'labeler':'human','purpose':'factor_evaluation_only','revision':0,'answers':{}}
  if self.path.exists():
   value=json.loads(self.path.read_text())
   if value.get('version')!=3 or value.get('dataset_id')!=dataset['dataset_id']:
    raise ValueError('Existing file does not match this snapshot; refusing overwrite')
   self.state=value
 def save(self, request):
  if request.get('request_id')==self.state.get('last_request') and request.get('request_id'):
   return self.state
  if request.get('revision')!=self.state['revision']:raise RuntimeError('stale')
  ident, factor, value=request.get('id'), request.get('factor'), request.get('value')
  homework = factor == 'override' and value == 'Homework'
  if ident not in self.ids or (not homework and value not in OPTIONS.get(factor, [])):raise ValueError('invalid')
  state=json.loads(json.dumps(self.state))
  answer=state['answers'].setdefault(ident,{})
  if homework:
   answer.update(dict.fromkeys(OPTIONS))
  else:
   answer.pop('override', None)
  answer[factor]=value;answer['updated_at']=datetime.now(timezone.utc).isoformat()
  answer['exclude_from_provider']=bool(self.ids[ident].get('private') or answer.get('risk')=='Private')
  state['revision']+=1;state['last_request']=request.get('request_id')
  self.path.parent.mkdir(parents=True,exist_ok=True)
  fd,name=tempfile.mkstemp(prefix='.labels-',dir=self.path.parent)
  try:
   with os.fdopen(fd,'w') as f:
    json.dump(state,f,ensure_ascii=False,indent=2);f.flush();os.fsync(f.fileno())
   os.replace(name,self.path)
   directory=os.open(self.path.parent,os.O_RDONLY)
   try:os.fsync(directory)
   finally:os.close(directory)
  finally:
   if os.path.exists(name):os.unlink(name)
  self.state=state
  return state


def make_handler(labels, html, token, origin):
 class Handler(BaseHTTPRequestHandler):
  def log_message(self,*args):pass
  def send(self,status,value,kind='application/json'):
   data=value.encode() if isinstance(value,str) else json.dumps(value).encode()
   self.send_response(status);self.send_header('Content-Type',kind+'; charset=utf-8')
   self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff')
   self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
  def authorized(self):
   return (self.headers.get('Host')==origin.split('//')[1] and
     self.headers.get('Origin',origin)==origin and self.headers.get('X-Labeler-Key')==token)
  def do_GET(self):
   if self.headers.get('Host')!=origin.split('//')[1]:return self.send(403,{'error':'host'})
   if self.path=='/':return self.send(200,html,'text/html')
   if self.path=='/api/labels' and self.authorized():return self.send(200,labels.state)
   return self.send(403,{'error':'unavailable'})
  def do_POST(self):
   if self.path!='/api/labels' or not self.authorized():return self.send(403,{'error':'forbidden'})
   try:
    size=int(self.headers.get('Content-Length','0'))
    if not 0<size<=8192:raise ValueError('size')
    state=labels.save(json.loads(self.rfile.read(size)))
    return self.send(200,state)
   except RuntimeError:return self.send(409,{'error':'Another tab saved changes. Reload to resume safely.'})
   except ValueError:return self.send(400,{'error':'Invalid answer; not saved.'})
   except Exception:return self.send(500,{'error':'Disk save failed; task has not advanced.'})
 return Handler

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--html',required=True);p.add_argument('--labels',required=True);p.add_argument('--port',type=int,default=8768);args=p.parse_args()
 html=Path(args.html).read_text()
 dataset=json.loads(re.search(r'<script id="dataset" type="application/json">(.*?)</script>',html,re.S).group(1))
 labels=Labels(dataset,args.labels);token=secrets.token_urlsafe(32);origin=f'http://127.0.0.1:{args.port}'
 html=html.replace('/*SERVER_KEY*/',token)
 HTTPServer(('127.0.0.1',args.port),make_handler(labels,html,token,origin)).serve_forever()
