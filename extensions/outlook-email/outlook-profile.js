// Summary-only selectors observed read-only on 2026-10-26. No stable message ID
// or full-body capture is asserted. Generated classes may change: fail closed.
// Pairing and enabled state persist across browser restarts.
// Inbox list remains visible when Outlook selects a message; folder/account guards
// still determine capture scope. The message reading pane is never inspected.
globalThis.TARA_OUTLOOK_PROFILE = {
  verified: true,
  mode: 'summary',
  origin: 'https://outlook.cloud.microsoft',
  inboxPath: '^/mail/(?:inbox(?:/id/[A-Za-z0-9%=_+-]+)?/?)?$',
  selectedFolder: '[role="treeitem"][aria-selected="true"]',
  folderName: '.gtcPn',
  row: '[role="listbox"] [role="option"]',
  sender: '.ESO13 > span[title], .JBWmn > span[title]',
  subject: '.TtcXM',
  timestamp: '.qq2gS',
  snippet: '.ASFJj'
};
