let connecting = false;
const $ = id => document.getElementById(id);
async function send(type, extra = {}) {
  const result = await chrome.runtime.sendMessage({type, ...extra});
  if (result.error) throw new Error(result.error);
  return result;
}
async function refresh() {
  const status = await send('auto-status');
  $('status').textContent = JSON.stringify(status, null, 2);
  const active = status.enabled && status.mode === 'notion-sync';
  $('setup').hidden = active;
  $('connect').disabled = !status.adapterReady || connecting;
  $('connect').textContent = connecting ? 'Connecting…' : status.paired ? 'Resume automatic sync' : 'Connect and sync automatically';
  const delivery = status.serverDelivery?.pending_delivery || 0;
  $('summary').textContent = `${active ? 'Automatic sync is on.' : 'Not connected for automatic sync.'} ${status.pending || 0} waiting on this Mac; ${delivery} waiting on Tara. ` +
    (status.lastSuccess?.at ? `Last saved to Notion: ${status.lastSuccess.at}.` : 'No confirmed Notion delivery yet.') +
    (status.error || status.blocked ? ` Attention: ${status.error || status.blocked}` : '');
  $('enable').disabled = !status.adapterReady;
  $('prepare').disabled = !status.adapterReady;
  $('cancelPrepare').disabled = status.destinationTransition?.status !== 'prepared';
}
async function run(action) {
  try { await action(); await refresh(); $('result').textContent = 'Updated.'; }
  catch (error) { $('result').textContent = error.message; }
}
$('refresh').onclick = () => run(refresh);
function settings() {
  if (!$('confirm').checked) throw new Error('Confirm capture/transfer consent first');
  return {mode:$('mode').value, mailbox:$('mailbox').value, destination:$('destination').value, token:$('token').value, confirm:true};
}
async function bridgePermission(input) {
  if (input.mode === 'notion-sync') {
    if (!input.mailbox.trim() || !input.destination.trim()) throw new Error('Enter exact mailbox and destination');
    if (!await chrome.permissions.request({origins:['https://16.58.136.14/*']}))
      throw new Error('Hosted Tara access was not granted; queue unchanged');
  }
}
$('prepare').onclick = () => run(async () => {
  const input = settings();
  if (input.mode !== 'notion-sync') throw new Error('Choose Notion sync mode to prepare a destination');
  await bridgePermission(input);
  await send('auto-prepare-destination', input);
});
$('cancelPrepare').onclick = () => run(() => send('auto-cancel-destination'));
$('enable').onclick = () => run(async () => {
  const input = settings();
  await bridgePermission(input);
  await send('auto-enable', input);
});
$('resetPair').onclick = () => run(() => send('auto-reset-pairing'));
$('stop').onclick = () => run(() => send('auto-stop'));
$('clear').onclick = () => run(async () => { if (!$('confirmClear').checked) throw new Error('Confirm before discarding queued messages'); await send('auto-clear'); $('messages').replaceChildren(); });
$('preview').onclick = () => run(async () => {
  const {messages} = await send('auto-preview');
  $('messages').replaceChildren();
  for (const message of messages) {
    const details = document.createElement('details'), summary = document.createElement('summary'), body = document.createElement('pre');
    summary.textContent = `${message.subject} — ${message.sender}`;
    body.textContent = `Displayed time: ${message.visibleTime || 'not available'}\nTime tooltip: ${message.timeDetail || 'not available'}\nPreview only:\n${message.body}\n\n${message.coverage}`;
    details.append(summary,body); $('messages').append(details);
  }
});
run(refresh);

$('connect').onclick = async () => {
  if (connecting) return;
  connecting = true;
  $('connect').disabled = true;
  try {
    const input = {mode:'notion-sync', mailbox:'ksreekan@purdue.edu',
      destination:'dc3f962c-b057-457e-91b6-e7b1d94a6db2', token:$('token').value, confirm:true};
    // Keep the browser permission request directly within the user's click.
    await bridgePermission(input);
    await send('auto-prepare-destination', input);
    await send('auto-enable', input);
    $('token').value = '';
    $('result').textContent = 'Connected. Open Outlook’s main Inbox; syncing is automatic.';
  } catch (error) { $('result').textContent = error.message; }
  finally { connecting = false; await refresh(); }
};
setInterval(() => refresh().catch(error => { $('result').textContent = error.message; }), 5000);
