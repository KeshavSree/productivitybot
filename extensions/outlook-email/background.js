importScripts('capture-core.js', 'outlook-profile.js');
const ready = Promise.all([
  chrome.storage.local.setAccessLevel({accessLevel:'TRUSTED_CONTEXTS'}),
  chrome.storage.session.setAccessLevel({accessLevel:'TRUSTED_CONTEXTS'})
]);
let serial = Promise.resolve();
const extensionPage = sender => !sender.tab?.url?.startsWith('https://') && sender.url?.startsWith(chrome.runtime.getURL(''));
const outlook = sender => sender.frameId === 0 && ['https://outlook.office.com','https://outlook.office365.com','https://outlook.live.com','https://outlook.cloud.microsoft'].includes(new URL(sender.url || 'https://invalid').origin);
async function bridge(config, path, body) {
  const response = await fetch('https://16.58.136.14/email' + path, {
    method:body ? 'POST' : 'GET', headers:{Authorization:'Bearer ' + config.token, 'Content-Type':'application/json'},
    ...(body ? {body:JSON.stringify(body)} : {}), redirect:'error', signal:AbortSignal.timeout(60000)
  });
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || 'Tara request failed');
  return result;
}
async function handle(message, sender) {
  await ready;
  const {hostedConfig, hostedPair} = await chrome.storage.local.get(['hostedConfig','hostedPair']);
  const {autoConfig: legacy} = await chrome.storage.session.get('autoConfig');
  const config = hostedConfig || (legacy?.mode === 'local-preview' ? legacy : null);
  const {captureError} = await chrome.storage.session.get('captureError');
  let {captureState: state = {}} = await chrome.storage.local.get('captureState');
  if (message.type === 'capture-config' && outlook(sender))
    return config?.enabled ? {enabled:true, mailbox:config.mailbox, profile:TARA_OUTLOOK_PROFILE} : {enabled:false};
  if (extensionPage(sender)) {
    if (message.type === 'auto-status') return {enabled:!!config?.enabled, mode:config?.mode || 'paused', adapterReady:!!TARA_OUTLOOK_PROFILE?.verified,
      blocked:TARA_OUTLOOK_PROFILE?.verified ? null : 'DOM inspection required; no adapter configured',
      pending:Object.keys(state.pending || {}).length, paired:!!hostedPair?.paired, deviceId:hostedPair?.deviceId || null, lastAccepted:state.lastAccepted || null,
      serverDelivery:state.serverDelivery || null, lastSuccess:state.serverDelivery?.last_successful_sync || null,
      queueScope:state.scope || null, originScope:state.originScope || state.scope || null,
      destinationTransition:state.destinationTransition || null,
      observation:state.observation || null, error:captureError || state.error || null, coverage:TARA_OUTLOOK_PROFILE?.mode === 'summary' ? TaraCapture.summaryCoverage : TaraCapture.coverage};
    if (message.type === 'auto-reset-pairing') {
      await chrome.storage.session.remove('autoConfig');
      await chrome.storage.local.remove('hostedConfig');
      await chrome.storage.local.remove('hostedPair');
      return {paired:false}; // Keep snapshots and their destination binding.
    }
    if (message.type === 'auto-preview') return {messages:Object.values(state.pending || {}).slice(0,100)};
    if (message.type === 'auto-stop') { await chrome.storage.session.remove('autoConfig'); await chrome.storage.local.remove('hostedConfig'); return {stopped:true}; }
    if (message.type === 'auto-cancel-destination') {
      const cancelled = TaraCapture.cancelDestination(state, new Date().toISOString());
      await chrome.storage.session.remove('autoConfig'); await chrome.storage.local.remove('hostedConfig');
      await chrome.storage.local.set({captureState:cancelled});
      return {cancelled:true, enabled:false};
    }
    if (message.type === 'auto-clear') {
      await chrome.storage.session.remove('autoConfig'); await chrome.storage.local.remove('hostedConfig');
      await chrome.storage.session.remove('captureError');
      await chrome.storage.local.remove('captureState'); return {cleared:true};
    }
    if (message.type === 'auto-enable' || message.type === 'auto-prepare-destination') {
      if (!TARA_OUTLOOK_PROFILE?.verified) throw new Error('Cannot enable: DOM inspection is incomplete');
      if (message.confirm !== true || typeof message.mailbox !== 'string' || !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(message.mailbox.trim()) || message.mailbox.length > 200)
        throw new Error('Explicit approval and exact mailbox address are required');
      const mode = message.mode || 'local-preview';
      if (!['local-preview','notion-sync'].includes(mode)) throw new Error('Invalid capture mode');
      const preparing = message.type === 'auto-prepare-destination';
      if (preparing && mode !== 'notion-sync') throw new Error('Choose Notion sync mode to prepare a destination');
      const next = {enabled:true, mode, mailbox:message.mailbox.trim().toLowerCase(), destination:'local-preview'};
      if (mode === 'notion-sync') {
        if (message.mailbox.trim().toLowerCase() !== 'ksreekan@purdue.edu' || message.destination !== 'dc3f962c-b057-457e-91b6-e7b1d94a6db2')
          throw new Error('Use the approved mailbox and Outlook Inbox destination');
        next.destination = message.destination;
        // Pause before validation/persistence. Failed preparation or enablement cannot
        // leave an earlier live configuration silently running. Queue data is untouched.
        await chrome.storage.session.remove('autoConfig'); await chrome.storage.local.remove('hostedConfig');
        const details = {mailbox:next.mailbox, destination:next.destination, confirm:message.confirm};
        const transitioned = preparing ? TaraCapture.prepareDestination(state, details, new Date().toISOString()) :
          TaraCapture.activateDestination(state, details, new Date().toISOString());
        let pair = hostedPair;
        if (pair && !pair.paired) {
          try {
            const recovered = await bridge(pair, '/status');
            if (recovered.mailbox === next.mailbox && recovered.destination === next.destination) {
              pair = {...pair, paired:true, deviceId:recovered.device_id};
              await chrome.storage.local.set({hostedPair:pair});
            }
          } catch { /* Retry the original claim below; never replace the persisted identity. */ }
        }
        if (!pair?.paired) {
          if (!message.token?.trim()) throw new Error('Enter your one-time pairing code');
          if (!pair) {
            pair = {token:Array.from(crypto.getRandomValues(new Uint8Array(32)), b=>b.toString(16).padStart(2,'0')).join(''), paired:false};
            await chrome.storage.local.set({hostedPair:pair}); // Persist before claiming: lost responses retry the same identity.
          }
          const result = await bridge({}, '/pair', {code:message.token.trim(), credential:pair.token});
          if (result.mailbox !== next.mailbox || result.destination !== next.destination) throw new Error('Pairing scope mismatch');
          pair = {...pair, paired:true, deviceId:result.device_id};
          await chrome.storage.local.set({hostedPair:pair});
        }
        next.token = pair.token;
        const status = await bridge(next, '/status');
        if (!status.live_enabled || next.mailbox !== status.mailbox || next.destination !== status.destination) throw new Error('Tara mailbox/destination does not match approved configuration');
        // Commit queue scope/provenance before session enablement. Both writes can
        // be retried; neither sends email. A crash here leaves the queue preserved.
        await chrome.storage.local.set({captureState:transitioned});
        if (preparing) return {prepared:true, enabled:false, pending:Object.keys(transitioned.pending).length};
      } else {
        TaraCapture.ingest(state, [], next.destination + ':' + next.mailbox);
        if (state.destinationTransition?.status === 'prepared') throw new Error('Cancel the prepared destination before resuming local preview');
      }
      await chrome.storage.local.set({hostedConfig:next}); return {enabled:true};
    }
  }
  if (message.type !== 'capture-observation' || !outlook(sender) || !config?.enabled || !TARA_OUTLOOK_PROFILE?.verified)
    throw new Error('Capture is disabled or sender is not authorized');
  if (new URL(sender.url).origin !== TARA_OUTLOOK_PROFILE.origin) throw new Error('Unexpected Outlook origin');
  const scope = config.destination + ':' + config.mailbox;
  if (!Array.isArray(message.messages) || message.messages.length > 100) throw new Error('Invalid observation');
  const observations = TARA_OUTLOOK_PROFILE.mode === 'summary' ? await TaraCapture.prepareSummaries(message.messages) : message.messages;
  state = TaraCapture.ingest(state, observations, scope);
  state.observation = {at:new Date().toISOString(), visibleRows:message.visibleRows || 0, skipped:message.skipped || 0,
    listHasMoreHint:!!message.listHasMoreHint, blocked:message.blocked || null};
  await chrome.storage.local.set({captureState:state}); // Durable before any transfer.
  await chrome.storage.session.remove('captureError');
  if (config.mode === 'notion-sync' && !message.blocked) await flush(config, state);
  return {queued:Object.keys(state.pending).length};
}
async function flush(config, state) {
  try {
    const batch = Object.values(state.pending || {}).slice(0,20);
    if (batch.length) {
      const result = await bridge(config, '/summaries', {messages:batch, confirm_mailbox:config.mailbox, confirm_destination:config.destination});
      const expected = batch.map(m=>m.source);
      if (result.durable !== true || !Array.isArray(result.accepted) || result.accepted.length !== expected.length || expected.some(id=>!result.accepted.includes(id)))
        throw new Error('Server did not acknowledge this batch; queue retained');
      const previousSuccess = state.lastSuccess;
      state = TaraCapture.acknowledge(state, expected, new Date().toISOString());
      state.lastAccepted = state.lastSuccess;
      state.lastSuccess = previousSuccess; // Durable upload is not Notion delivery.
      await chrome.storage.local.set({captureState:state});
    }
    state.serverDelivery = await bridge(config, '/status');
    state.error = null;
  } catch (error) { state.error = error.message; }
  await chrome.storage.local.set({captureState:state});
}
async function retryHosted() {
  await ready;
  const {hostedConfig, captureState = {}} = await chrome.storage.local.get(['hostedConfig','captureState']);
  if (hostedConfig?.enabled && hostedConfig.mode === 'notion-sync') await flush(hostedConfig, captureState);
}
chrome.alarms.create('email-retry', {periodInMinutes:1});
chrome.alarms.onAlarm.addListener(alarm => {
  if (alarm.name !== 'email-retry') return;
  serial = serial.then(retryHosted).catch(()=>{});
});
chrome.runtime.onMessage.addListener((message, sender, reply) => {
  const operation = serial.then(() => handle(message, sender));
  serial = operation.catch(() => {});
  operation.then(reply, async error => {
    if (message.type === 'capture-observation') {
      try { await chrome.storage.session.set({captureError:error.message}); } catch { /* Storage unavailable. */ }
    }
    reply({error:error.message});
  });
  return true;
});
chrome.action.onClicked.addListener(() => chrome.tabs.create({url:chrome.runtime.getURL('automatic.html')}));
