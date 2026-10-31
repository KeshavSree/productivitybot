// Synthetic DOM harness: no browser installation, credentials, or network.
const {test} = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const fs = require('node:fs');
function harness(live = true) {
  function element() {
    return {value: 'session', checked: false, disabled: false, textContent: '', children: [],
      addEventListener(type, fn) { this[type] = fn; },
      append(...nodes) { this.children.push(...nodes); },
      replaceChildren() { this.children = []; }};
  }
  const elements = Object.fromEntries(['token','files','confirm','sync','messages','status','result','connect','preview'].map(id => [id, element()]));
  elements.files.files = [{name:'synthetic.eml', size:3, async arrayBuffer() { return new Uint8Array([65,66,67]).buffer; }}];
  const calls = [];
  const status = {live_enabled:live, mailbox:'sample@example.invalid', destination:'synthetic-source'};
  const context = vm.createContext({document: {getElementById: id => elements[id], createElement: element},
    Uint8Array, btoa: value => Buffer.from(value, 'binary').toString('base64'),
    fetch: async (url, options) => {
      calls.push({url, options});
      return {ok:true, json:async () => url.endsWith('/preview') ? {status, messages:[{
        subject:'<script>alert(1)</script>', sender:'test@example.invalid', to:'reader@example.invalid',
        body:'<img src=x onerror=alert(1)>', message_id:'<synthetic@example.invalid>', coverage:'selected only'
      }]} : status};
    }});
  vm.runInContext(fs.readFileSync('extensions/outlook-email/review.js','utf8'), context);
  return {elements, calls};
}
test('preview uses text nodes; explicit confirmation binds mailbox and destination', async () => {
  const {elements:e, calls} = harness();
  await e.preview.onclick();
  assert.equal(calls.length,1);
  assert.equal(e.sync.disabled,true);
  assert.equal(e.messages.children[0].children[0].textContent,'<script>alert(1)</script> — test@example.invalid');
  assert.match(e.messages.children[0].children[1].textContent, /<img src=x/);
  e.confirm.checked = true; e.confirm.change();
  assert.equal(e.sync.disabled,false);
  await e.sync.onclick();
  const body = JSON.parse(calls[1].options.body);
  assert.equal(body.confirm_mailbox,'sample@example.invalid');
  assert.equal(body.confirm_destination,'synthetic-source');
  assert.equal(e.sync.disabled,true);
  assert.equal(e.messages.children.length,0);
});
test('preview-only remains disabled; changing selection invalidates review', async () => {
  const {elements:e, calls} = harness(false);
  await e.preview.onclick();
  e.confirm.checked = true; e.confirm.change();
  assert.equal(e.sync.disabled,true);
  e.files.change();
  assert.equal(e.confirm.checked,false);
  assert.equal(e.messages.children.length,0);
  assert.equal(calls.length,1);
});
test('invalid selection is rejected before any request', async () => {
  const {elements:e, calls} = harness();
  e.files.files = [];
  await e.preview.onclick();
  assert.equal(calls.length,0);
  assert.match(e.result.textContent,/Select 1–20/);
});

test('automatic UI explicitly selects local preview and displays queued summaries as text', async () => {
  function element() { return {value:'',checked:false,disabled:false,textContent:'',children:[],append(...nodes){this.children.push(...nodes);},replaceChildren(){this.children=[];}}; }
  const elements = Object.fromEntries(['setup','summary','connect','mailbox','mode','destination','token','confirm','enable','prepare','cancelPrepare','resetPair','stop','confirmClear','clear','refresh','status','result','preview','messages'].map(id=>[id,element()]));
  elements.mode.value='local-preview'; elements.mailbox.value='reader@example.invalid'; elements.confirm.checked=true;
  const calls=[];
  const context=vm.createContext({setInterval:()=>{},document:{getElementById:id=>elements[id],createElement:element},chrome:{runtime:{sendMessage:async msg=>{
    calls.push(msg);
    if(msg.type==='auto-status') return {adapterReady:true};
    if(msg.type==='auto-preview') return {messages:[{subject:'<script>test</script>',sender:'Synthetic',body:'<img onerror=test>',visibleTime:'Today',coverage:'Partial summary'}]};
    return {};
  }}}});
  vm.runInContext(fs.readFileSync('extensions/outlook-email/automatic.js','utf8'),context);
  await elements.enable.onclick();
  assert.equal(calls.find(m=>m.type==='auto-enable').mode,'local-preview');
  assert.equal(calls.find(m=>m.type==='auto-enable').token,'');
  await elements.preview.onclick();
  assert.match(elements.messages.children[0].children[0].textContent,/<script>/);
  assert.match(elements.messages.children[0].children[1].textContent,/<img/);
  await elements.clear.onclick();
  assert.equal(calls.some(m=>m.type==='auto-clear'),false);
});

test('destination preparation is a separate consented action; permission cancellation never enables or migrates', async () => {
  const element = () => ({value:'',checked:false,disabled:false,textContent:'',children:[],append(...nodes){this.children.push(...nodes);},replaceChildren(){this.children=[];}});
  const elements=Object.fromEntries(['setup','summary','connect','mailbox','mode','destination','token','confirm','enable','prepare','cancelPrepare','resetPair','stop','confirmClear','clear','refresh','status','result','preview','messages'].map(id=>[id,element()]));
  elements.mode.value='notion-sync'; elements.mailbox.value='reader@example.invalid'; elements.destination.value='source'; elements.token.value='fake-session';
  let granted=false,permissionCalls=0;
  const calls=[];
  const context=vm.createContext({setInterval:()=>{},document:{getElementById:id=>elements[id],createElement:element},chrome:{permissions:{request:async()=>{permissionCalls++;return granted;}},runtime:{sendMessage:async msg=>{
    calls.push(msg); return msg.type==='auto-status'?{adapterReady:true,destinationTransition:{status:'prepared'}}:{};
  }}}});
  vm.runInContext(fs.readFileSync('extensions/outlook-email/automatic.js','utf8'),context);
  await elements.prepare.onclick();
  assert.equal(permissionCalls,0); // consent was not checked
  assert.equal(calls.some(m=>m.type==='auto-prepare-destination'),false);
  elements.confirm.checked=true;
  await elements.prepare.onclick();
  assert.equal(calls.some(m=>m.type==='auto-prepare-destination'),false); // permission denied
  granted=true;
  await elements.prepare.onclick();
  assert.equal(calls.filter(m=>m.type==='auto-prepare-destination').length,1);
  assert.equal(calls.some(m=>m.type==='auto-enable'),false);
  await elements.cancelPrepare.onclick();
  assert.equal(calls.filter(m=>m.type==='auto-cancel-destination').length,1);
  assert.equal(calls.some(m=>m.type==='auto-clear'),false);
});

for (const failure of [null, 'permission', 'prepare', 'enable']) {
  test(`one-click hosted setup preserves the queue and handles ${failure || 'success'}`, async () => {
    const elements = new Map();
    const get = id => {
      if (!elements.has(id)) elements.set(id, {value:'synthetic-code',textContent:'',disabled:false,hidden:false});
      return elements.get(id);
    };
    const calls = [];
    let enabled = false;
    const context = vm.createContext({setInterval:()=>{},document:{getElementById:get},chrome:{
      permissions:{request:async()=>failure !== 'permission'},runtime:{sendMessage:async message=>{
        calls.push(message);
        if(message.type==='auto-status') return {adapterReady:true,enabled,mode:'notion-sync',pending:13};
        if(message.type===`auto-${failure === 'prepare' ? 'prepare-destination' : failure}`) return {error:'Synthetic failure'};
        if(message.type==='auto-enable') enabled=true;
        return {};
      }}
    }});
    vm.runInContext(fs.readFileSync('extensions/outlook-email/automatic.js','utf8'), context);
    await get('connect').onclick();
    const mutations = calls.filter(m=>m.type!=='auto-status');
    assert.equal(calls.some(m=>m.type==='auto-clear'),false);
    assert.equal(enabled,!failure);
    if(failure==='permission') assert.equal(mutations.length,0);
    else {
      assert.equal(mutations[0].type,'auto-prepare-destination');
      assert.equal(mutations[0].mailbox,'ksreekan@purdue.edu');
      assert.equal(mutations[0].destination,'dc3f962c-b057-457e-91b6-e7b1d94a6db2');
      assert.equal(mutations[0].confirm,true);
      assert.equal(mutations.length,failure==='prepare'?1:2);
    }
    assert.equal(get('setup').hidden,!failure);
    assert.match(get('summary').textContent,/13 waiting/);
    assert.equal(get('token').value,failure?'synthetic-code':'');
  });
}
