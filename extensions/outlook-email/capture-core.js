/* Shared pure capture/queue logic. No Outlook internal state or network access. */
(function(root) {
  const coverage = 'Rendered message rows only; visible text/snippets; full bodies and unloaded messages not verified';
  const summaryCoverage = 'Partial inbox-summary snapshots from rendered rows in the current view; heuristic deduplication, no stable message ID; no full bodies or unloaded messages';
  const visible = node => node && node.getClientRects().length > 0 && node.checkVisibility({checkOpacity:true, checkVisibilityCSS:true});
  const text = node => visible(node) ? node.innerText.trim() : '';
  function collectSummary(doc, url, profile, mailbox) {
    const page = new URL(url);
    if (page.origin !== profile.origin || !new RegExp(profile.inboxPath).test(page.pathname) || page.search || page.hash)
      return {messages:[], blocked:'Not the inspected inbox view'};
    const selected = [...doc.querySelectorAll(profile.selectedFolder)].filter(visible);
    if (selected.length !== 1 || text(selected[0].querySelector(profile.folderName)) !== 'Inbox')
      return {messages:[], blocked:'Selected Inbox folder cannot be verified'};
    // Associate the selected folder with its nearest rendered account group.
    let accountEmails = [];
    for (let parent = selected[0].parentElement, depth = 0; parent && depth < 8; parent = parent.parentElement, depth++) {
      accountEmails = [...new Set([...parent.querySelectorAll('[role="treeitem"]')].filter(visible)
        .flatMap(e => text(e).match(/[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}/ig) || []).map(v => v.toLowerCase()))];
      if (accountEmails.length) break;
    }
    if (accountEmails.length !== 1 || accountEmails[0] !== mailbox.toLowerCase())
      return {messages:[], blocked:'Selected folder mailbox is missing, ambiguous, or different'};
    const rows = [...doc.querySelectorAll(profile.row)].filter(visible);
    const messages = [];
    let skipped = 0;
    for (const row of rows.slice(0,100)) {
      const senders = [...row.querySelectorAll(profile.sender)].filter(visible);
      const subjects = [...row.querySelectorAll(profile.subject)].filter(visible);
      const times = [...row.querySelectorAll(profile.timestamp)].filter(visible);
      const previews = [...row.querySelectorAll(profile.snippet)].filter(visible);
      if (senders.length !== 1 || subjects.length !== 1 || times.length > 1 || previews.length > 1) { skipped++; continue; }
      const item = {kind:'summary', sender:text(senders[0]), subject:text(subjects[0]), body:text(previews[0]),
        visibleTime:text(times[0]), timeDetail:times[0]?.getAttribute('title')?.trim() || '', coverage:summaryCoverage};
      try { validateSummary(item); } catch { skipped++; continue; }
      messages.push(item);
    }
    return {messages, coverage:summaryCoverage, visibleRows:rows.length,
      skipped:skipped + Math.max(0,rows.length-100),
      listHasMoreHint:rows.some(row => Number(row.getAttribute('aria-setsize')) > rows.length),
      blocked:rows.length && !messages.length ? 'Summary layout changed or required fields missing' : null};
  }
  function validateSummary(item) {
    for (const [key,limit] of Object.entries({sender:2000,subject:2000,body:10000,visibleTime:500,timeDetail:500}))
      if (typeof item[key] !== 'string' || item[key].length > limit) throw new Error('Invalid summary field');
    if (!item.sender || !item.subject) throw new Error('Sender and subject are required');
  }
  function canonicalSummary(item) {
    validateSummary(item);
    // Raw timestamp tooltip (when available) avoids relative display-label churn.
    // Not a message identifier: identical summaries collide; changed content splits.
    return JSON.stringify([item.sender,item.subject,item.timeDetail || item.visibleTime,item.body]);
  }
  async function prepareSummaries(items, subtle = root.crypto.subtle) {
    return Promise.all(items.map(async item => {
      const bytes = new TextEncoder().encode(canonicalSummary(item));
      const digest = [...new Uint8Array(await subtle.digest('SHA-256',bytes))].map(v=>v.toString(16).padStart(2,'0')).join('');
      return {kind:'summary', sender:item.sender, subject:item.subject, body:item.body,
        visibleTime:item.visibleTime, timeDetail:item.timeDetail, coverage:summaryCoverage, source:'summary:'+digest};
    }));
  }
  function collect(doc, url, profile, mailbox) {
    if (!profile?.verified) return {messages: [], blocked: 'Outlook adapter requires approved read-only inspection'};
    if (profile.mode === 'summary') return collectSummary(doc,url,profile,mailbox);
    if (new URL(url).origin !== profile.origin || !new RegExp(profile.inboxPath).test(new URL(url).pathname))
      return {messages: [], blocked: 'Not the verified inbox view'};
    const visible = node => node && node.getClientRects().length > 0 && node.checkVisibility({checkOpacity:true, checkVisibilityCSS:true});
    const text = node => visible(node) ? node.innerText.trim() : '';
    if (text(doc.querySelector(profile.account)).toLowerCase() !== mailbox.toLowerCase())
      return {messages: [], blocked: 'Active mailbox cannot be verified'};
    const rows = [...doc.querySelectorAll(profile.row)].filter(visible);
    const messages = [];
    let skipped = 0;
    for (const row of rows.slice(0, 100)) {
      const link = row.querySelector(profile.link);
      const href = visible(link) ? link.getAttribute('href') : null;
      let source;
      try { source = new URL(href || '', url); } catch { skipped++; continue; }
      // Require an inspected per-message visible link. No internal data attributes,
      // React state, request interception, query tokens, or conversation fallback.
      if (!href || source.origin !== profile.origin || source.search || source.hash ||
          !new RegExp(profile.messagePath).test(source.pathname)) { skipped++; continue; }
      const subject = text(row.querySelector(profile.subject));
      const sender = text(row.querySelector(profile.sender));
      const body = text(row.querySelector(profile.snippet));
      if (!subject || !sender || subject.length > 2000 || sender.length > 2000 || body.length > 10000) { skipped++; continue; }
      messages.push({source: source.href, subject, sender, body, coverage});
    }
    return {messages, coverage, visibleRows: rows.length, skipped: skipped + Math.max(0, rows.length - 100),
      blocked: rows.length && !messages.length ? 'Rows found but no verified message links/text' : null};
  }
  function ingest(state, messages, scope) {
    if (state.scope && state.scope !== scope) throw new Error('Pending queue belongs to another mailbox/destination; prepare a same-mailbox destination transition without clearing data');
    const next = structuredClone(state.scope ? state : {scope, pending: {}, done: {}, lastSuccess: null});
    for (const message of messages) {
      if (message.kind === 'summary') {
        validateSummary(message);
        if (!/^summary:[a-f0-9]{64}$/.test(message.source)) throw new Error('Invalid summary fingerprint');
      } else {
      const source = new URL(message.source);
      if (source.protocol !== 'https:' || !['outlook.office.com','outlook.office365.com','outlook.live.com','outlook.cloud.microsoft'].includes(source.host) ||
          !source.pathname.startsWith('/mail/') || source.search || source.hash || message.source.length > 4000 ||
          ['subject','sender','body'].some(key => typeof message[key] !== 'string' || message[key].length > (key === 'body' ? 10000 : 2000)))
        throw new Error('Invalid visible-message observation');
      }
      if (!next.done[message.source] && !next.pending[message.source]) next.pending[message.source] = message;
    }
    if (Object.keys(next.pending).length > 500 || JSON.stringify(next).length > 2_000_000)
      throw new Error('Local capture queue is full; sync or clear it before capturing more');
    return next;
  }
  function acknowledge(state, sources, at) {
    const next = structuredClone(state);
    for (const source of sources) { delete next.pending[source]; next.done[source] = true; }
    // Successful batch is not a mailbox-completeness watermark.
    next.lastSuccess = {at, count: sources.length, coverage: sources.some(s=>s.startsWith('summary:')) ? summaryCoverage : coverage};
    return next;
  }
  function destinationScopes({mailbox, destination, confirm}) {
    if (confirm !== true || typeof mailbox !== 'string' || !mailbox || mailbox !== mailbox.trim().toLowerCase() ||
        typeof destination !== 'string' || !destination.trim() || destination !== destination.trim() ||
        destination.includes(':') || destination === 'local-preview')
      throw new Error('Explicit transfer consent and exact mailbox/destination are required');
    return {from:'local-preview:' + mailbox, to:destination + ':' + mailbox};
  }
  function prepareDestination(state, details, at) {
    const {from, to} = destinationScopes(details);
    if (state.scope === to) return structuredClone(state); // Already bound; never rebind to a different destination.
    if (state.scope && state.scope !== from) throw new Error('Queue mailbox/destination differs; existing data was preserved');
    const next = ingest(state, [], from);
    const prior = next.destinationTransition;
    if (prior?.status === 'prepared') {
      if (prior.toScope !== to) throw new Error('Another destination is prepared; cancel that preparation first');
      return next;
    }
    next.originScope ??= from;
    next.destinationTransition = {status:'prepared', fromScope:from, toScope:to,
      mailbox:details.mailbox, destination:details.destination, preparedAt:at,
      pendingAtPreparation:Object.keys(next.pending).length};
    next.transitionHistory = [...(next.transitionHistory || []), {...next.destinationTransition}];
    return next;
  }
  function activateDestination(state, details, at) {
    const {from, to} = destinationScopes(details);
    if (!state.scope) return {...ingest(state, [], to), originScope:to};
    if (state.scope === to) return structuredClone(state); // Retry after a local/session storage interruption.
    const plan = state.destinationTransition;
    if (state.scope !== from || plan?.status !== 'prepared' || plan.fromScope !== from || plan.toScope !== to ||
        plan.mailbox !== details.mailbox || plan.destination !== details.destination)
      throw new Error('Prepare this exact mailbox/destination first; queue remains preserved and paused');
    const next = structuredClone(state);
    next.scope = to;
    next.originScope ??= from;
    next.destinationTransition = {...plan, status:'activated', activatedAt:at};
    next.transitionHistory = [...(next.transitionHistory || []), {...next.destinationTransition}];
    return next;
  }
  function cancelDestination(state, at) {
    const next = structuredClone(state);
    if (!next.destinationTransition || next.destinationTransition.status === 'cancelled') return next;
    if (next.destinationTransition.status !== 'prepared')
      throw new Error('Destination already activated; use Pause capture. Queue stays bound to its destination');
    next.destinationTransition = {...next.destinationTransition, status:'cancelled', cancelledAt:at};
    next.transitionHistory = [...(next.transitionHistory || []), {...next.destinationTransition}];
    return next; // Scope, snapshots, observation, and existing acknowledgements are untouched.
  }
  const api = {collect, collectSummary, canonicalSummary, prepareSummaries, ingest, acknowledge,
    prepareDestination, activateDestination, cancelDestination, coverage, summaryCoverage};
  if (typeof module !== 'undefined') module.exports = api;
  root.TaraCapture = api;
})(globalThis);
