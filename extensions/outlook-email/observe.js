(() => {
  let running = false;
  async function observe() {
    if (running || document.visibilityState !== 'visible') return;
    running = true;
    try {
      const config = await chrome.runtime.sendMessage({type: 'capture-config'});
      if (!config?.enabled) return;
      const result = TaraCapture.collect(document, location.href, config.profile, config.mailbox);
      await chrome.runtime.sendMessage({type: 'capture-observation', ...result});
    } catch { /* No email or tokens in logs. Worker/UI expose status and retry. */ }
    finally { running = false; }
  }
  let timer;
  new MutationObserver(() => { clearTimeout(timer); timer = setTimeout(observe, 750); })
    .observe(document.documentElement, {subtree:true, childList:true, characterData:true, attributes:true});
  document.addEventListener('visibilitychange', observe);
  setInterval(observe, 15000); // Also retries after network downtime / worker suspension.
  observe();
})();
