const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const core = require('../extensions/outlook-email/capture-core.js');
const profile = {verified:true, origin:'https://outlook.office.com', inboxPath:'^/mail/inbox$',
  messagePath:'^/mail/inbox/id/[^/]+$', account:'.account', row:'.row', link:'.link', subject:'.subject', sender:'.sender', snippet:'.snippet'};
const url = 'https://outlook.office.com/mail/inbox';
const sample = {source:url + '/id/synthetic-1', subject:'Synthetic subject', sender:'sender@example.invalid', body:'Visible snippet'};
function node(text, visible = true, href = null) {
  return {innerText:text, getClientRects:() => visible ? [{}] : [], checkVisibility:() => visible, getAttribute:() => href};
}
function documentFixture({account='ksreekan@purdue.edu', href=sample.source, visible=true}={}) {
  const fields = {'.subject':node(sample.subject), '.sender':node(sample.sender), '.snippet':node(sample.body), '.link':node('Open',true,href)};
  const row = {...node('',visible), querySelector:s => fields[s]};
  return {querySelector:() => node(account), querySelectorAll:() => [row]};
}
test('production adapter is explicitly summary-only using inspected selectors', () => {
  const context = vm.createContext({});
  vm.runInContext(fs.readFileSync('extensions/outlook-email/outlook-profile.js','utf8'),context);
  assert.equal(context.TARA_OUTLOOK_PROFILE.mode,'summary');
  assert.equal(context.TARA_OUTLOOK_PROFILE.origin,'https://outlook.cloud.microsoft');
  assert.equal(context.TARA_OUTLOOK_PROFILE.messagePath,undefined);
  assert.match(core.collect(documentFixture(),url,null,'ksreekan@purdue.edu').blocked,/inspection/);
});
test('synthetic rendered rows captured with explicit incomplete coverage', () => {
  const result = core.collect(documentFixture(),url,profile,'ksreekan@purdue.edu');
  assert.equal(result.messages.length,1);
  assert.equal(result.messages[0].source,sample.source);
  assert.match(result.coverage,/full bodies and unloaded messages not verified/);
});
test('wrong mailbox, folder, hidden rows, token URLs and conversation links cannot pass', () => {
  assert.match(core.collect(documentFixture({account:'other'}),url,profile,'ksreekan@purdue.edu').blocked,/mailbox/);
  assert.match(core.collect(documentFixture(),url.replace('inbox','sent'),profile,'ksreekan@purdue.edu').blocked,/inbox/);
  for (const options of [{visible:false},{href:sample.source+'?token=secret'},{href:url+'/conversation/1'}])
    assert.equal(core.collect(documentFixture(options),url,profile,'ksreekan@purdue.edu').messages.length,0);
});
test('queue survives serialization, deduplicates repeated observation and only advances on acknowledgement', () => {
  let state = core.ingest({},[sample],'destination:mailbox');
  state = JSON.parse(JSON.stringify(state));
  state = core.ingest(state,[sample],'destination:mailbox');
  assert.equal(Object.keys(state.pending).length,1);
  assert.equal(state.lastSuccess,null);
  state = core.acknowledge(state,[sample.source],'2026-10-26T00:00:00Z');
  state = core.ingest(state,[sample],'destination:mailbox');
  assert.equal(Object.keys(state.pending).length,0);
  assert.equal(state.lastSuccess.count,1);
  assert.throws(() => core.ingest(state,[sample],'different:mailbox'),/another mailbox/);
});
test('invalid and excessive observations are rejected without changing previous queue', () => {
  const state = core.ingest({},[sample],'scope');
  assert.throws(() => core.ingest(state,[{...sample,source:'https://evil.invalid/mail/id/1'}],'scope'),/Invalid/);
  assert.throws(() => core.ingest(state,Array.from({length:501},(_,i) => ({...sample,source:sample.source+i})),'scope'),/full/);
  assert.equal(Object.keys(state.pending).length,1);
});
function worker({verified=true, fail=false, adapter=profile, localStore={}, sessionStore={}, faults={}}={}) {
  let listener, alarmListener;
  const local = localStore, session = sessionStore;
  const area = (data, name) => ({setAccessLevel:async()=>{}, get:async key=>structuredClone(Object.fromEntries((Array.isArray(key)?key:[key]).map(k=>[k,data[k]]))), set:async value=>{
    if (faults[name + 'Set'] || (faults.configSet && value.hostedConfig)) throw new Error(name + ' storage unavailable');
    Object.assign(data,structuredClone(value));
  }, remove:async key=>{delete data[key];}});
  let calls = 0; const requests = [];
  const context = vm.createContext({structuredClone, URL, AbortSignal, Date, console, TextEncoder, Uint8Array, crypto:require('node:crypto').webcrypto,
    chrome:{alarms:{create:()=>{},onAlarm:{addListener:fn=>{alarmListener=fn;}}},storage:{local:area(local,'local'),session:area(session,'session')}, runtime:{getURL:path=>'chrome-extension://test/'+path,onMessage:{addListener:fn=>{listener=fn;}}}, action:{onClicked:{addListener:()=>{}}}},
    fetch:async (url,options)=>{calls++; requests.push({url,method:options.method});
      if (faults.fetch) throw new Error('Bridge unavailable');
      const scope={live_enabled:true,mailbox:'ksreekan@purdue.edu',destination:'dc3f962c-b057-457e-91b6-e7b1d94a6db2'};
      return {ok:!fail || !url.endsWith('/summaries'),json:async()=>url.endsWith('/status') ? (faults.status || scope) : url.endsWith('/pair') ? {...scope,device_id:'synthetic-device'} : fail ? {error:'response uncertain'} : {durable:true,accepted:JSON.parse(options.body).messages.map(m=>m.source)}};}});
  context.importScripts = (...names) => names.forEach(name => {
    if(name === 'outlook-profile.js') context.TARA_OUTLOOK_PROFILE = verified ? adapter : null;
    else vm.runInContext(fs.readFileSync('extensions/outlook-email/'+name,'utf8'),context);
  });
  vm.runInContext(fs.readFileSync('extensions/outlook-email/background.js','utf8'),context);
  const page = {url:'chrome-extension://test/automatic.html'};
  const tab = {url,frameId:0,tab:{url}};
  return {local,session,requests,retry:()=>new Promise(resolve=>{alarmListener({name:'email-retry'});setImmediate(resolve);}),get calls(){return calls;},send:(message,sender=page)=>new Promise(resolve=>listener(message,sender,resolve)),tab};
}
test('worker refuses enable until verified; content script cannot configure credentials', async () => {
  const w = worker({verified:false});
  assert.match((await w.send({type:'auto-enable'})).error,/inspection/);
  assert.match((await w.send({type:'auto-enable'},w.tab)).error,/disabled/);
  assert.equal(w.calls,0);
});
test('worker persists before transfer, retains failed transfers in durable state, pauses capture', async () => {
  const w = worker({fail:true});
  await w.send({type:'auto-enable',mode:'notion-sync',confirm:true,mailbox:'ksreekan@purdue.edu',destination:'dc3f962c-b057-457e-91b6-e7b1d94a6db2',token:'local-session'});
  const config = await w.send({type:'capture-config'},w.tab);
  assert.equal(config.token,undefined);
  await w.send({type:'capture-observation',messages:[sample],visibleRows:1},w.tab);
  assert.equal(Object.keys(w.local.captureState.pending).length,1);
  assert.equal(w.local.captureState.lastSuccess,null);
  assert.equal(w.local.captureState.error,'response uncertain');
  await w.send({type:'auto-stop'});
  assert.equal((await w.send({type:'capture-config'},w.tab)).enabled,false);
});
test('worker successful ack deduplicates later observations and exposes coverage', async () => {
  const w = worker();
  await w.send({type:'auto-enable',mode:'notion-sync',confirm:true,mailbox:'ksreekan@purdue.edu',destination:'dc3f962c-b057-457e-91b6-e7b1d94a6db2',token:'session'});
  const msg = {type:'capture-observation',messages:[sample],visibleRows:1};
  await w.send(msg,w.tab); await w.send(msg,w.tab);
  assert.equal(w.calls,5); // pairing, validation, upload, two delivery status reads
  assert.equal(Object.keys(w.local.captureState.pending).length,0);
  assert.equal((await w.send({type:'auto-status'})).lastAccepted.count,1);
  assert.equal((await w.send({type:'auto-status'})).lastSuccess,null);
});

test('observed Outlook cloud domain is accepted without treating missing row links as identity', () => {
  const cloud = {...sample, source:'https://outlook.cloud.microsoft/mail/inbox/id/synthetic'};
  assert.equal(Object.keys(core.ingest({},[cloud],'scope').pending).length,1);
  const p = {...profile,origin:'https://outlook.cloud.microsoft',inboxPath:'^/mail/$'};
  const result = core.collect(documentFixture({href:null}),'https://outlook.cloud.microsoft/mail/',p,'ksreekan@purdue.edu');
  assert.equal(result.messages.length,0);
  assert.match(result.blocked,/no verified message links/);
});

const summaryContext = vm.createContext({});
vm.runInContext(fs.readFileSync('extensions/outlook-email/outlook-profile.js','utf8'), summaryContext);
const summaryProfile = summaryContext.TARA_OUTLOOK_PROFILE;
const summarySample = {kind:'summary',sender:'Synthetic Sender',subject:'Synthetic planning note',visibleTime:'Mon 10:00 AM',timeDetail:'Monday, October 26, 2026 10:00 AM',body:'Synthetic preview only'};
function summaryDocument({mailbox='ksreekan@purdue.edu',folder='Inbox',preview=true,timestamp=true,hidden=false,missingSender=false,ambiguous=false}={}) {
  const folderNode = {...node(folder),querySelector:() => node(folder)};
  const accountNode = node(mailbox);
  const group = {parentElement:null,querySelectorAll:() => [folderNode,accountNode]};
  folderNode.parentElement = group;
  const fields = {[summaryProfile.sender]:missingSender?[]:[node(summarySample.sender)],
    [summaryProfile.subject]:[node(summarySample.subject)],
    [summaryProfile.timestamp]:timestamp?[node(summarySample.visibleTime,true,summarySample.timeDetail)]:[],
    [summaryProfile.snippet]:preview?[node(summarySample.body)]:[]};
  const row = {...node('',!hidden),getAttribute:key=>key==='aria-setsize'?'500':null,querySelectorAll:selector=>fields[selector] || []};
  return {querySelectorAll:selector=>selector===summaryProfile.selectedFolder ? (ambiguous?[folderNode,folderNode]:[folderNode]) : [row]};
}
test('summary adapter extracts available fields and reports unloaded-message hints', () => {
  const result = core.collect(summaryDocument(),'https://outlook.cloud.microsoft/mail/',summaryProfile,'ksreekan@purdue.edu');
  assert.equal(result.messages.length,1);
  assert.equal(result.messages[0].sender,summarySample.sender);
  assert.equal(result.messages[0].timeDetail,summarySample.timeDetail);
  assert.equal(result.messages[0].body,summarySample.body);
  assert.equal(result.listHasMoreHint,true);
  assert.match(result.coverage,/no stable message ID/);
  const sparse = core.collect(summaryDocument({timestamp:false,preview:false}),'https://outlook.cloud.microsoft/mail/',summaryProfile,'ksreekan@purdue.edu');
  assert.equal(sparse.messages[0].visibleTime,'');
  assert.equal(sparse.messages[0].body,'');
});
test('summary adapter fails closed for wrong mailbox/folder, ambiguous selection or changed layout', () => {
  for (const options of [{mailbox:'different@example.invalid'},{folder:'Sent Items'},{ambiguous:true},{missingSender:true}]) {
    const result = core.collect(summaryDocument(options),'https://outlook.cloud.microsoft/mail/',summaryProfile,'ksreekan@purdue.edu');
    assert.equal(result.messages.length,0); assert.ok(result.blocked);
  }
  assert.equal(core.collect(summaryDocument({hidden:true}),'https://outlook.cloud.microsoft/mail/',summaryProfile,'ksreekan@purdue.edu').messages.length,0);
  assert.equal(core.collect(summaryDocument(),'https://outlook.cloud.microsoft/mail/?search=synthetic',summaryProfile,'ksreekan@purdue.edu').messages.length,0);
});
test('summary fingerprints intentionally merge identical summaries but split changed previews; tooltip limits relative-time churn', async () => {
  const subtle = require('node:crypto').webcrypto.subtle;
  const [a,b,c,d] = await core.prepareSummaries([summarySample,{...summarySample},{...summarySample,body:'changed preview'},{...summarySample,visibleTime:'Yesterday'}],subtle);
  assert.equal(a.source,b.source);
  assert.equal(a.source,d.source);
  assert.notEqual(a.source,c.source);
  assert.equal(Object.keys(core.ingest({},[a,b],'scope').pending).length,1);
  const [x,y] = await core.prepareSummaries([{...summarySample,timeDetail:''},{...summarySample,timeDetail:'',visibleTime:'Yesterday'}],subtle);
  assert.notEqual(x.source,y.source); // documented fallback limitation
});
test('local preview collects summaries without bridge calls or credentials and requires explicit enablement', async () => {
  const w = worker({adapter:summaryProfile});
  const tab = {url:'https://outlook.cloud.microsoft/mail/',frameId:0,tab:{url:'https://outlook.cloud.microsoft/mail/'}};
  assert.match((await w.send({type:'capture-observation',messages:[summarySample]},tab)).error,/disabled/);
  const enabled = await w.send({type:'auto-enable',mode:'local-preview',confirm:true,mailbox:'ksreekan@purdue.edu'});
  assert.equal(enabled.enabled,true);
  await w.send({type:'capture-observation',messages:[summarySample],visibleRows:1,listHasMoreHint:true},tab);
  assert.equal(w.calls,0);
  const preview = await w.send({type:'auto-preview'});
  assert.equal(preview.messages[0].kind,'summary');
  assert.equal(preview.messages[0].visibleTime,summarySample.visibleTime);
  assert.equal((await w.send({type:'auto-status'})).lastSuccess,null);
  assert.match((await w.send({type:'auto-preview'},tab)).error,/disabled|authorized/);
});
test('summary mode sync sends summaries to its dedicated endpoint and acknowledges safely', async () => {
  const w = worker({adapter:summaryProfile});
  const tab = {url:'https://outlook.cloud.microsoft/mail/',frameId:0,tab:{url:'https://outlook.cloud.microsoft/mail/'}};
  await w.send({type:'auto-enable',mode:'notion-sync',confirm:true,mailbox:'ksreekan@purdue.edu',destination:'dc3f962c-b057-457e-91b6-e7b1d94a6db2',token:'session'});
  await w.send({type:'capture-observation',messages:[summarySample],visibleRows:1},tab);
  assert.equal(w.calls,4);
  assert.equal((await w.send({type:'auto-status'})).pending,0);
  assert.match((await w.send({type:'auto-status'})).lastAccepted.coverage,/summary/);
});

test('JavaScript and Python share the synthetic fingerprint vector', async () => {
  const fixture = JSON.parse(fs.readFileSync('tests/fixtures/email/summary.json','utf8'));
  const [prepared] = await core.prepareSummaries([fixture],require('node:crypto').webcrypto.subtle);
  assert.equal(prepared.source,fixture.source);
});

const destination = {confirm:true, mailbox:'ksreekan@purdue.edu', destination:'dc3f962c-b057-457e-91b6-e7b1d94a6db2'};
const localScope = 'local-preview:ksreekan@purdue.edu';
const targetScope = 'dc3f962c-b057-457e-91b6-e7b1d94a6db2:ksreekan@purdue.edu';
async function queuedThirteen() {
  const messages = await core.prepareSummaries(Array.from({length:13},(_,i)=>({...summarySample,subject:'Synthetic queued item '+i})),require('node:crypto').webcrypto.subtle);
  return {...core.ingest({},messages,localScope),observation:{at:'2026-10-26T00:00:00Z',visibleRows:10,skipped:0},provenance:{fixture:'synthetic-only',customMetadata:'preserve'}};
}
function transitionInput(type, overrides={}) {
  return {type,mode:'notion-sync',...destination,token:'fake-pairing',...overrides};
}
test('preparation and activation preserve all 13 snapshots and existing provenance byte-for-byte', async () => {
  const original = await queuedThirteen();
  const before = JSON.stringify(original);
  const prepared = core.prepareDestination(original,destination,'t1');
  assert.equal(prepared.scope,localScope);
  assert.equal(prepared.originScope,localScope);
  assert.equal(prepared.destinationTransition.status,'prepared');
  const active = core.activateDestination(prepared,destination,'t2');
  assert.equal(active.scope,targetScope);
  assert.equal(active.originScope,localScope);
  assert.equal(Object.keys(active.pending).length,13);
  for (const key of ['pending','done','observation','provenance','lastSuccess']) assert.deepEqual(active[key],original[key]);
  assert.equal(JSON.stringify(original),before);
  assert.deepEqual(core.prepareDestination(prepared,destination,'later'),prepared);
  assert.deepEqual(core.activateDestination(active,destination,'later'),active);
});
test('transition rejects missing consent, another mailbox, unprepared enable, and destination rebinding without losing data', async () => {
  const original = await queuedThirteen();
  for (const args of [{...destination,confirm:false},{...destination,mailbox:'other@example.invalid'}])
    assert.throws(()=>core.prepareDestination(original,args,'t'),/consent|differs/);
  assert.throws(()=>core.activateDestination(original,destination,'t'),/Prepare/);
  const prepared=core.prepareDestination(original,destination,'t1');
  assert.throws(()=>core.prepareDestination(prepared,{...destination,destination:'another'},'t2'),/Another destination/);
  assert.throws(()=>core.activateDestination(prepared,{...destination,destination:'another'},'t2'),/Prepare/);
  const active=core.activateDestination(prepared,destination,'t3');
  assert.throws(()=>core.prepareDestination(active,{...destination,destination:'another'},'t4'),/differs/);
  assert.throws(()=>core.cancelDestination(active,'t5'),/already activated/);
  assert.equal(Object.keys(original.pending).length,13);
});
test('cancellation is idempotent, leaves original scope and snapshots intact, and permits a new explicit preparation', async () => {
  const original=await queuedThirteen();
  const prepared=core.prepareDestination(original,destination,'t1');
  const cancelled=core.cancelDestination(prepared,'t2');
  assert.equal(cancelled.scope,localScope);
  assert.deepEqual(cancelled.pending,original.pending);
  assert.equal(cancelled.destinationTransition.status,'cancelled');
  assert.deepEqual(core.cancelDestination(cancelled,'t3'),cancelled);
  assert.throws(()=>core.activateDestination(cancelled,destination,'t4'),/Prepare/);
  const changed=core.prepareDestination(cancelled,{...destination,destination:'new-approved-source'},'t5');
  assert.equal(changed.transitionHistory.length,3);
  assert.deepEqual(changed.pending,original.pending);
});
test('worker preparation pauses capture, validates bridge using GET only, and cannot transmit until separately enabled', async () => {
  const original=await queuedThirteen();
  const w=worker({adapter:summaryProfile,localStore:{captureState:original},sessionStore:{autoConfig:{enabled:true,mode:'local-preview',mailbox:destination.mailbox,destination:'local-preview'}}});
  const prepared=await w.send(transitionInput('auto-prepare-destination'));
  assert.equal(prepared.prepared,true);
  assert.equal(prepared.pending,13);
  assert.equal(w.session.autoConfig,undefined);
  assert.deepEqual(w.local.captureState.pending,original.pending);
  const same=JSON.stringify(w.local.captureState);
  await w.send(transitionInput('auto-prepare-destination'));
  assert.equal(JSON.stringify(w.local.captureState),same);
  assert.ok(w.requests.every(r=>(r.url.endsWith('/status')&&r.method==='GET') || r.url.endsWith('/pair')));
  const activated=await w.send(transitionInput('auto-enable'));
  assert.equal(activated.enabled,true);
  assert.equal(w.local.captureState.scope,targetScope);
  assert.equal(Object.keys(w.local.captureState.pending).length,13);
  assert.ok(w.requests.every(r=>r.method==='GET'||r.url.endsWith('/pair'))); // Enable itself never sends queued email.
  const active=JSON.stringify(w.local.captureState);
  await w.send(transitionInput('auto-enable'));
  assert.equal(JSON.stringify(w.local.captureState),active);
});
test('worker cancellation and content-script attempts cannot transfer or discard queued snapshots', async () => {
  const original=await queuedThirteen();
  const w=worker({adapter:summaryProfile,localStore:{captureState:original}});
  assert.match((await w.send(transitionInput('auto-prepare-destination'),w.tab)).error,/disabled|authorized/);
  assert.equal(w.calls,0);
  await w.send(transitionInput('auto-prepare-destination'));
  await w.send({type:'auto-cancel-destination'});
  await w.send({type:'auto-cancel-destination'});
  assert.deepEqual(w.local.captureState.pending,original.pending);
  assert.equal(w.local.captureState.scope,localScope);
  assert.equal(w.session.autoConfig,undefined);
  assert.match((await w.send(transitionInput('auto-enable'))).error,/Prepare/);
  assert.ok(w.requests.every(r=>r.method==='GET'||r.url.endsWith('/pair')));
});
test('bridge failure or mismatched mailbox/destination leaves the queue untouched and never enables sync', async () => {
  for (const faults of [{fetch:true},{status:{live_enabled:true,mailbox:'other@example.invalid',destination:'dc3f962c-b057-457e-91b6-e7b1d94a6db2'}},
    {status:{live_enabled:true,mailbox:destination.mailbox,destination:'wrong'}},{status:{live_enabled:false,mailbox:destination.mailbox,destination:'dc3f962c-b057-457e-91b6-e7b1d94a6db2'}}]) {
    const original=await queuedThirteen();
    const w=worker({adapter:summaryProfile,faults,localStore:{captureState:original}});
    assert.ok((await w.send(transitionInput('auto-prepare-destination'))).error);
    assert.deepEqual(w.local.captureState,original);
    assert.equal(w.session.autoConfig,undefined);
    assert.ok(w.requests.every(r=>r.method==='GET'||r.url.endsWith('/pair')));
  }
});
test('storage failures before/after scope persistence retain all snapshots and activation can resume after restart', async () => {
  const original=await queuedThirteen(),faults={localSet:true};
  const w=worker({adapter:summaryProfile,faults,localStore:{captureState:original}});
  assert.ok((await w.send(transitionInput('auto-prepare-destination'))).error);
  assert.deepEqual(w.local.captureState,original);
  faults.localSet=false;
  await w.send(transitionInput('auto-prepare-destination'));
  faults.configSet=true;
  assert.ok((await w.send(transitionInput('auto-enable'))).error);
  assert.equal(w.local.captureState.scope,targetScope);
  assert.deepEqual(w.local.captureState.pending,original.pending);
  assert.equal(w.session.autoConfig,undefined);
  const restarted=worker({adapter:summaryProfile,localStore:w.local});
  assert.equal((await restarted.send({type:'auto-status'})).enabled,false);
  assert.equal((await restarted.send(transitionInput('auto-enable'))).enabled,true);
  assert.deepEqual(restarted.local.captureState.pending,original.pending);
  assert.equal(restarted.local.captureState.transitionHistory.length,2);
  assert.ok(restarted.requests.every(r=>r.method==='GET'||r.url.endsWith('/pair')));
});

test('hosted enabled state survives restart; offline alarm retries preserve then acknowledge queue', async () => {
  const original=await queuedThirteen();
  const w=worker({adapter:summaryProfile,localStore:{captureState:original}});
  await w.send(transitionInput('auto-prepare-destination'));
  await w.send(transitionInput('auto-enable'));
  const faults={fetch:true};
  const restarted=worker({adapter:summaryProfile,localStore:w.local,faults});
  assert.equal((await restarted.send({type:'auto-status'})).enabled,true);
  await restarted.retry();
  assert.equal(Object.keys(restarted.local.captureState.pending).length,13);
  faults.fetch=false;
  await restarted.retry();
  assert.equal(Object.keys(restarted.local.captureState.pending).length,0);
  assert.equal(restarted.local.captureState.lastAccepted.count,13);
  assert.equal((await restarted.send({type:'auto-status'})).lastSuccess,null);
  await restarted.send({type:'auto-stop'});
  const paused=worker({adapter:summaryProfile,localStore:restarted.local});
  await paused.retry();
  assert.equal(paused.calls,0);
});

test('interrupted pairing retains identity and can recover without a code after server acceptance', async () => {
  const original=await queuedThirteen();
  const local={captureState:original,hostedPair:{token:'a'.repeat(64),paired:false}};
  const w=worker({adapter:summaryProfile,localStore:local});
  assert.equal((await w.send(transitionInput('auto-prepare-destination',{token:''}))).prepared,true);
  assert.equal(local.hostedPair.token,'a'.repeat(64));
  assert.equal(local.hostedPair.paired,true);
  assert.ok(w.requests.every(r=>r.method==='GET'));
  await w.send({type:'auto-reset-pairing'});
  assert.equal(local.hostedPair,undefined);
  assert.deepEqual(local.captureState.pending,original.pending);
});

test('failed pairing keeps snapshots and persisted device identity for a safe retry', async () => {
  const original=await queuedThirteen(), faults={fetch:true};
  const local={captureState:original};
  const w=worker({adapter:summaryProfile,localStore:local,faults});
  assert.ok((await w.send(transitionInput('auto-prepare-destination'))).error);
  const identity=local.hostedPair.token;
  assert.equal(identity.length,64);
  assert.deepEqual(local.captureState,original);
  assert.equal(local.hostedConfig,undefined);
  faults.fetch=false;
  assert.equal((await w.send(transitionInput('auto-prepare-destination'))).prepared,true);
  assert.equal(local.hostedPair.token,identity);
  assert.deepEqual(local.captureState.pending,original.pending);
});


test('Inbox list capture survives selecting a message without reading its body', () => {
  for (const path of ['/mail/', '/mail/inbox', '/mail/inbox/', '/mail/inbox/id/SYNTHETIC%3D']) {
    const result = core.collect(summaryDocument(), 'https://outlook.cloud.microsoft'+path, summaryProfile, 'ksreekan@purdue.edu');
    assert.equal(result.messages.length, 1, path);
    assert.equal(result.messages[0].body, summarySample.body);
    assert.equal(result.blocked, null);
  }
  for (const path of ['/mail/sentitems', '/mail/sentitems/id/SYNTHETIC', '/mail/id/SYNTHETIC', '/mail/inbox/id/SYNTHETIC?search=all', '/mail/inbox/id/SYNTHETIC#body']) {
    assert.equal(core.collect(summaryDocument(), 'https://outlook.cloud.microsoft'+path, summaryProfile, 'ksreekan@purdue.edu').messages.length, 0, path);
  }
  for (const options of [{mailbox:'other@example.invalid'}, {folder:'Sent Items'}, {ambiguous:true}]) {
    assert.equal(core.collect(summaryDocument(options), 'https://outlook.cloud.microsoft/mail/inbox/id/SYNTHETIC', summaryProfile, 'ksreekan@purdue.edu').messages.length, 0);
  }
});
