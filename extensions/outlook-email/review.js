const $ = id => document.getElementById(id);
let reviewed = null;
let busy = false;
const invalidate = () => { reviewed = null; $("confirm").checked = false; $("sync").disabled = true; $("messages").replaceChildren(); };
["files", "token"].forEach(id => $(id).addEventListener("change", invalidate));
$("confirm").addEventListener("change", () => { $("sync").disabled = busy || !reviewed?.status.live_enabled || !$("confirm").checked; });
async function api(path, body) {
  const response = await fetch(`http://127.0.0.1:8766${path}`, {
    method: body ? "POST" : "GET",
    headers: {Authorization: `Bearer ${$("token").value.trim()}`, "Content-Type": "application/json"},
    ...(body ? {body: JSON.stringify(body)} : {})
  });
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || `Bridge HTTP ${response.status}`);
  return result;
}
function showStatus(status) { $("status").textContent = JSON.stringify(status, null, 2); }
async function run(action) {
  if (busy) return;
  busy = true;
  ["connect", "preview", "sync", "files", "token", "confirm"].forEach(id => $(id).disabled = true);
  $("result").textContent = "Working…";
  try { await action(); } catch (error) {
    $("result").textContent = error.message + " No automatic retry. Keep or reselect the same exports to resume.";
  } finally {
    busy = false;
    ["connect", "preview", "files", "token", "confirm"].forEach(id => $(id).disabled = false);
    $("sync").disabled = !reviewed?.status.live_enabled || !$("confirm").checked;
  }
}
$("connect").onclick = () => run(async () => { invalidate(); if (!await chrome.permissions.request({origins:["http://127.0.0.1/*"]})) throw new Error("Local bridge access was not granted"); showStatus(await api("/status")); $("result").textContent = "Connected. Preview files before syncing."; });
$("preview").onclick = () => run(async () => {
  invalidate();
  const files = Array.from($("files").files);
  if (!files.length || files.length > 20 || files.some(f => !f.name.toLowerCase().endsWith(".eml") || !f.size || f.size > 5 * 1024 ** 2) || files.reduce((n, f) => n + f.size, 0) > 5 * 1024 ** 2) throw new Error("Select 1–20 EML files, at most 5 MiB total");
  const encoded = [];
  for (const file of files) {
    const bytes = new Uint8Array(await file.arrayBuffer());
    let binary = "";
    for (let i = 0; i < bytes.length; i += 8192) binary += String.fromCharCode(...bytes.subarray(i, i + 8192));
    encoded.push(btoa(binary));
  }
  const data = await api("/preview", {files: encoded});
  reviewed = {files: encoded, status: data.status};
  showStatus(data.status);
  for (const msg of data.messages) {
    const details = document.createElement("details"), summary = document.createElement("summary"), text = document.createElement("pre");
    summary.textContent = `${msg.subject || "(No subject)"} — ${msg.sender}`;
    text.textContent = `To: ${msg.to}\nSent: ${msg.sent || "unknown"}\nMessage-ID: ${msg.message_id}\n${msg.coverage}\n\n${msg.body}`;
    details.append(summary, text); $("messages").append(details);
  }
  $("result").textContent = `${data.messages.length} unique messages reviewed. ${data.status.live_enabled ? "Confirm below to enable sync." : "Preview-only mode: no Notion writes enabled."}`;
});
$("sync").onclick = () => run(async () => {
  if (!reviewed || !$("confirm").checked) throw new Error("Preview and confirmation required");
  const status = await api("/sync", {files: reviewed.files, confirm_mailbox: reviewed.status.mailbox, confirm_destination: reviewed.status.destination});
  showStatus(status); invalidate(); $("result").textContent = "Selected exports synced successfully. Inbox-wide coverage remains unknown.";
});
