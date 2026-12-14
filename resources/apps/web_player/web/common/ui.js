const $ = (id) => document.getElementById(id);
const video = $("video"),
  compare = $("compare-video");
const stageShell = $("stage-shell"),
  transport = $("transport");
const icon = (name) => '<svg aria-hidden="true"><use href="#i-' + name + '"/></svg>';
function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}
// Keep notifications in the open top-layer surface, where they take up space
// instead of covering the player or disappearing behind a modal.
function syncToastHost() {
  const host =
    document.querySelector("dialog[open] form") ||
    document.querySelector(".playback-settings:popover-open") ||
    document.body;
  const stack = $("toasts");
  if (stack.parentElement !== host) {
    if (host === document.body) host.append(stack);
    else host.prepend(stack);
  }
}
for (const surface of document.querySelectorAll("dialog, .playback-settings")) {
  surface.addEventListener("toggle", syncToastHost);
  surface.addEventListener("close", syncToastHost);
}
function toast(message, error = false) {
  syncToastHost();
  const t = el("div", "toast" + (error ? " error" : ""), message);
  if (!error)
    $("toasts")
      .querySelectorAll(".toast:not(.error)")
      .forEach((previous) => previous.remove());
  $("toasts").append(t);
  setTimeout(() => t.remove(), error ? 6000 : 2500);
}
function formatTime(t) {
  if (!Number.isFinite(t)) return "00:00";
  const s = Math.max(0, Math.floor(t));
  return (
    (s >= 3600 ? String(Math.floor(s / 3600)).padStart(2, "0") + ":" : "") +
    String(Math.floor((s % 3600) / 60)).padStart(2, "0") +
    ":" +
    String(s % 60).padStart(2, "0")
  );
}
function bytes(n) {
  return n >= 1048576 ? (n / 1048576).toFixed(1) + " MB" : Math.max(1, Math.round(n / 1024)) + " KB";
}

export { $, bytes, compare, el, formatTime, icon, stageShell, toast, transport, video };
