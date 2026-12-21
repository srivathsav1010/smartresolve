// Shared building blocks: DOM helper, icons, API client, session, formatting, toasts, dialogs, theme.
// Everything that reaches the page goes through textContent, never innerHTML, so user text can never run as code.

export const $ = (sel, root = document) => root.querySelector(sel);

export function h(tag, attrs, ...kids) {
  if (attrs instanceof Node || typeof attrs === "string" || typeof attrs === "number" || Array.isArray(attrs)) { kids.unshift(attrs); attrs = null; }
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === undefined || v === null || v === false) continue;
    if (k === "class") el.className = v;
    else if (k === "text") el.textContent = v;
    else if (k === "dataset") Object.assign(el.dataset, v);
    else if (k === "style" && typeof v === "object") Object.assign(el.style, v);
    else if (k.startsWith("on") && typeof v === "function") el.addEventListener(k.slice(2).toLowerCase(), v);
    else if (v === true) el.setAttribute(k, "");
    else el.setAttribute(k, String(v));
  }
  const add = (kid) => {
    if (kid === null || kid === undefined || kid === false) return;
    if (Array.isArray(kid)) kid.forEach(add);
    else el.appendChild(kid instanceof Node ? kid : document.createTextNode(String(kid)));
  };
  kids.forEach(add);
  return el;
}

export function writingCounter(input, alwaysVisible = false) {
  const el = h("span", { class: "counter", id: input.id + "-count" });
  const update = () => {
    const remaining = input.maxLength - input.value.length;
    el.hidden = !alwaysVisible && remaining > 500;
    el.dataset.limit = remaining < 0 ? "over" : remaining <= 100 ? "near" : "ok";
    const unit = Math.abs(remaining) === 1 ? " character" : " characters";
    el.textContent = remaining < 0 ? "Remove " + -remaining + unit :
      remaining <= 100 ? remaining + unit + " left" : input.value.length + " / " + input.maxLength;
  };
  input.addEventListener("input", update);
  update();
  return { el, update };
}

// Decorative paper tickets share the portal colours.
export function ticketFan() {
  return h("div", { class: "ticket-fan", "aria-hidden": "true" },
    ...["reply", "heart", "check"].map(symbol => h("span", icon(symbol, 32))));
}

const ICONS = {
  search: "M11 19a8 8 0 1 1 0-16 8 8 0 0 1 0 16zM21 21l-4.3-4.3",
  bell: "M6 8a6 6 0 1 1 12 0c0 7 3 8 3 8H3s3-1 3-8zM10.3 21a1.9 1.9 0 0 0 3.4 0",
  sun: "M12 17a5 5 0 1 0 0-10 5 5 0 0 0 0 10zM12 1v2M12 21v2M4.2 4.2l1.4 1.4M18.4 18.4l1.4 1.4M1 12h2M21 12h2M4.2 19.8l1.4-1.4M18.4 5.6l1.4-1.4",
  moon: "M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z",
  user: "M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2M12 11a4 4 0 1 0 0-8 4 4 0 0 0 0 8z",
  users: "M17 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2M9 11a4 4 0 1 0 0-8 4 4 0 0 0 0 8zM23 21v-2a4 4 0 0 0-3-3.9M16 3.1a4 4 0 0 1 0 7.8",
  check: "M20 6L9 17l-5-5",
  checkCircle: "M22 11.1V12a10 10 0 1 1-5.9-9.1M22 4L12 14l-3-3",
  clock: "M12 22a10 10 0 1 0 0-20 10 10 0 0 0 0 20zM12 6v6l4 2",
  alert: "M10.3 3.9L1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0zM12 9v4M12 17h.01",
  info: "M12 22a10 10 0 1 0 0-20 10 10 0 0 0 0 20zM12 16v-4M12 8h.01",
  sparkle: "M12 3l1.9 5.1L19 10l-5.1 1.9L12 17l-1.9-5.1L5 10l5.1-1.9zM19 16l.8 2.2L22 19l-2.2.8L19 22l-.8-2.2L16 19l2.2-.8z",
  chevron: "M9 18l6-6-6-6",
  chevronDown: "M6 9l6 6 6-6",
  left: "M19 12H5M12 19l-7-7 7-7",
  plus: "M12 5v14M5 12h14",
  x: "M18 6L6 18M6 6l12 12",
  send: "M22 2L11 13M22 2l-7 20-4-9-9-4z",
  download: "M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4M7 10l5 5 5-5M12 15V3",
  refresh: "M23 4v6h-6M1 20v-6h6M3.5 9a9 9 0 0 1 14.8-3.4L23 10M1 14l4.7 4.4A9 9 0 0 0 20.5 15",
  book: "M4 19.5A2.5 2.5 0 0 1 6.5 17H20V3H6.5A2.5 2.5 0 0 0 4 5.5zM4 19.5A2.5 2.5 0 0 0 6.5 22H20v-5",
  chart: "M18 20V10M12 20V4M6 20v-6",
  inbox: "M22 12h-6l-2 3h-4l-2-3H2M5.5 5.1L2 12v6a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2v-6l-3.5-6.9A2 2 0 0 0 16.7 4H7.3a2 2 0 0 0-1.8 1.1z",
  logout: "M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4M16 17l5-5-5-5M21 12H9",
  eye: "M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8zM12 15a3 3 0 1 0 0-6 3 3 0 0 0 0 6z",
  eyeOff: "M17.9 17.9A10.1 10.1 0 0 1 12 20c-7 0-11-8-11-8a18.5 18.5 0 0 1 5.1-5.9M9.9 4.2A9.1 9.1 0 0 1 12 4c7 0 11 8 11 8a18.5 18.5 0 0 1-2.2 3.2M14.1 14.1a3 3 0 1 1-4.2-4.2M1 1l22 22",
  pencil: "M12 20h9M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4z",
  trash: "M3 6h18M8 6V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6",
  reply: "M9 17l-5-5 5-5M20 18v-2a4 4 0 0 0-4-4H4",
  heart: "M20.8 4.6a5.5 5.5 0 0 0-7.8 0L12 5.7l-1-1.1a5.5 5.5 0 0 0-7.8 7.8l1 1.1L12 21l7.8-7.5 1-1.1a5.5 5.5 0 0 0 0-7.8z",
  list: "M8 6h13M8 12h13M8 18h13M3 6h.01M3 12h.01M3 18h.01",
  lock: "M19 11H5a2 2 0 0 0-2 2v7a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2v-7a2 2 0 0 0-2-2zM7 11V7a5 5 0 0 1 10 0v4",
  mark: "M9 16.5l4.5 4.5L23 11",
};
export function icon(name, size = 16) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 24 24"); svg.setAttribute("width", size); svg.setAttribute("height", size);
  svg.setAttribute("fill", "none"); svg.setAttribute("stroke", "currentColor"); svg.setAttribute("stroke-width", "1.9");
  svg.setAttribute("stroke-linecap", "round"); svg.setAttribute("stroke-linejoin", "round"); svg.setAttribute("aria-hidden", "true"); svg.setAttribute("class", "ico");
  const p = document.createElementNS("http://www.w3.org/2000/svg", "path"); p.setAttribute("d", ICONS[name] || ICONS.info); svg.appendChild(p);
  return svg;
}

// ---------- session and API ----------
const TOKEN_KEY = "smartresolve_token";
export const session = { token: null, me: null };
export function saveToken(t) { try { if (t) sessionStorage.setItem(TOKEN_KEY, t); else sessionStorage.removeItem(TOKEN_KEY); } catch (e) { /* storage blocked: the login just will not survive a refresh */ } }
export function savedToken() { try { return sessionStorage.getItem(TOKEN_KEY); } catch (e) { return null; } }
export function endSession() { session.token = null; session.me = null; saveToken(null); location.hash = ""; location.reload(); }

export async function api(path, options = {}) {
  const headers = { "Content-Type": "application/json", ...options.headers };
  if (session.token) headers["Authorization"] = "Bearer " + session.token;
  let res;
  try { res = await fetch(path, { ...options, headers }); }
  catch (e) { throw new Error("Cannot reach the server. Check that it is running, then try again."); }
  let body = null;
  try { body = await res.json(); } catch (e) { /* no body */ }
  if (res.status === 401 && session.token && path !== "/auth/login") { endSession(); throw new Error("Your session ended. Please sign in again."); }
  if (!res.ok) {
    let detail = body && body.detail;
    if (Array.isArray(detail)) detail = detail.map((d) => (d.loc ? friendlyField(d.loc[d.loc.length - 1]) + ": " : "") + d.msg).join("; ");
    const err = new Error(detail || "Something went wrong (error " + res.status + "). Please try again.");
    err.status = res.status; throw err;
  }
  return body;
}
function friendlyField(f) { return ({ subject: "Subject", description: "Description", email: "Email", password: "Password", name: "Name", text: "Reply", title: "Title", body: "Text", content: "Content" })[f] || String(f); }

// ---------- formatting ----------
export function parseTime(s) { if (!s) return null; return new Date(/[zZ]$|[+-]\d\d:?\d\d$/.test(s) ? s : s + "Z"); }
export function timeAgo(s) {
  const d = parseTime(s); if (!d) return ""; const sec = Math.round((Date.now() - d.getTime()) / 1000);
  if (sec < 45) return "just now"; const min = Math.round(sec / 60); if (min < 60) return min + " min ago";
  const hr = Math.round(min / 60); if (hr < 24) return hr + (hr === 1 ? " hour ago" : " hours ago");
  const day = Math.round(hr / 24); if (day < 7) return day + (day === 1 ? " day ago" : " days ago");
  return d.toLocaleDateString(undefined, { day: "numeric", month: "short", year: d.getFullYear() === new Date().getFullYear() ? undefined : "numeric" });
}
export function fullTime(s) { const d = parseTime(s); return d ? d.toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" }) : ""; }
export function minsText(x) { if (x === null || x === undefined) return "none yet"; const a = Math.abs(Math.round(x)); if (a >= 120) return (a / 60).toFixed(1) + " h"; return a + " min"; }
export const pct = (x) => (x === null || x === undefined ? "none yet" : Math.round(x * 100) + "%");
export const scorePercent = (x) => x == null ? "none" : Number((x * 100).toFixed(2)) + "%";
export const num = (x) => (x === null || x === undefined ? "none yet" : String(x));
export function initials(name) { return (name || "?").split(/\s+/).filter(Boolean).slice(0, 2).map((p) => p[0].toUpperCase()).join(""); }
export function plural(n, one, many) { return n + " " + (n === 1 ? one : (many || one + "s")); }
export function debounce(fn, ms) { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; }
export const PRIORITY_RANK = { Critical: 0, High: 1, Medium: 2, Low: 3 };

export const STATUS = {
  open: { staff: "Being processed", customer: "Being read", tone: "" },
  processing: { staff: "Being processed", customer: "Being read", tone: "" },
  resolved_by_ai: { staff: "Answered by AI", customer: "Answered by the assistant", tone: "ai" },
  escalated: { staff: "Needs a person", customer: "With a support agent", tone: "warn" },
  resolved: { staff: "Resolved", customer: "Resolved", tone: "good" },
};
export function statusLabel(status) { const s = STATUS[status]; return s ? s[session.me && session.me.role === "customer" ? "customer" : "staff"] : status; }
export function statusTag(status) { const s = STATUS[status] || { tone: "" }; return h("span", { class: "tag " + s.tone }, statusLabel(status)); }
export function priorityChip(p) { return p ? h("span", { class: "chip " + p }, p) : h("span", { class: "muted small" }, "Priority pending"); }
export function slaText(t) {
  if (!t.sla_state) return null;
  const word = { running: "On track", at_risk: "Near deadline", breached: "Past deadline", met: "Met", met_late: "Met late" }[t.sla_state] || t.sla_state;
  const left = t.sla_minutes_left;
  const extra = left === null || left === undefined || t.sla_state === "met" || t.sla_state === "met_late" ? "" : (left >= 0 ? minsText(left) + " left" : minsText(left) + " over");
  return { word, extra, cls: "sla-" + t.sla_state };
}

// Keep a single readable value. The temporary reels are purely visual.
export function rollFigures(host) {
  if (!host.querySelectorAll || window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  const previous = host.figureValues || [];
  host.figureValues = Array.from(host.querySelectorAll(".fig b"), (el, i) => {
    const value = el.textContent;
    if (previous[i] === value || !/\d/.test(value)) return value;
    const old = (previous[i] || "").padStart(value.length, "0");
    const reels = h("span", { class: "reels", "aria-hidden": "true" });
    [...value].forEach((digit, j) => {
      if (!/\d/.test(digit) || (previous[i] && old[j] === digit)) return reels.append(digit);
      const start = /\d/.test(old[j]) ? Number(old[j]) : 0;
      const steps = (Number(digit) - start + 10) % 10 || 10;
      const sequence = Array.from({ length: steps + 1 }, (_, n) => (start + n) % 10);
      reels.append(h("span", { class: "digit" }, h("span", { style: { animationDelay: Math.min(j, 6) * 24 + "ms" } }, sequence.join("\n"))));
    });
    el.replaceChildren(h("span", { class: "metric-text" }, value), reels);
    setTimeout(() => el.replaceChildren(value), 700);
    return value;
  });
}

// ---------- toasts ----------
export function toast(text, kind) {
  const box = $("#toasts"); if (!box) return;
  const t = h("div", { class: "toast " + (kind || "") }, icon(kind === "err" ? "alert" : kind === "success" ? "checkCircle" : "info", 18), h("span", text), h("button", { "aria-label": "Dismiss", onclick: () => t.remove() }, icon("x", 14)));
  box.appendChild(t); while (box.children.length > 4) box.firstChild.remove();
  const dismiss = () => {
    if (!t.isConnected) return;
    if (box.matches(":hover, :focus-within")) setTimeout(dismiss, 1500);
    else t.remove();
  };
  setTimeout(dismiss, kind === "err" ? 9000 : 5500);
}

// ---------- dialogs ----------
export function openDialog({ title, body, actions = [], wide = false, onClose }) {
  const dlg = h("dialog", { class: "dlg" + (wide ? " wide" : ""), "aria-labelledby": "dlg-title" });
  const err = h("div", { class: "err-text", role: "alert", hidden: true });
  const close = () => { if (dlg.open) dlg.close(); };
  dlg.appendChild(h("div", { class: "dlg-head" }, h("h2", { id: "dlg-title" }, title), h("button", { class: "icon-btn", "aria-label": "Close", onclick: close }, icon("x"))));
  dlg.appendChild(h("div", { class: "dlg-body" }, body, err));
  const foot = h("div", { class: "dlg-foot" });
  for (const a of actions) {
    const b = h("button", { class: "btn " + (a.kind || ""), type: "button" }, a.label);
    if (a.kind === "danger") enableHold(b);
    b.addEventListener("click", async event => {
      if (event.defaultPrevented) return;
      err.hidden = true; b.disabled = true; b.setAttribute("aria-busy", "true");
      try { await a.run({ close, fail: (m) => { err.textContent = m; err.hidden = false; } }); }
      catch (e) { err.textContent = e.message; err.hidden = false; }
      finally { b.disabled = false; b.removeAttribute("aria-busy"); }
    });
    foot.appendChild(b);
  }
  dlg.appendChild(foot);
  dlg.addEventListener("close", () => { dlg.remove(); if (onClose) onClose(); });
  dlg.addEventListener("click", (e) => { if (e.target === dlg) close(); });
  document.body.appendChild(dlg); dlg.showModal();
  const first = dlg.querySelector("input:not([type=hidden]), textarea, select"); if (first) first.focus();
  return { close, dlg };
}
// A short pointer press offers a second click. Keyboard and assistive clicks
// can confirm immediately inside the existing confirmation dialog.
function enableHold(button) {
  const label = button.textContent;
  button.textContent = "Hold to " + label.toLowerCase();
  button.setAttribute("aria-label", label);
  let started = null, armed = false;
  button.addEventListener("pointerdown", event => {
    if (event.button === 0 && event.isPrimary) started = performance.now();
  });
  const cancel = () => { started = null; };
  button.addEventListener("pointercancel", cancel);
  button.addEventListener("pointerleave", cancel);
  button.addEventListener("click", event => {
    if (event.detail && !armed && (started === null || performance.now() - started < 650)) {
      event.preventDefault();
      armed = true;
      button.textContent = "Click again to confirm";
      button.setAttribute("aria-label", button.textContent);
    }
    cancel();
  });
}

export function confirmDialog({ title, message, confirmLabel = "Confirm", danger = false }) {
  return new Promise((resolve) => {
    let done = false; const finish = (v) => { if (!done) { done = true; resolve(v); } };
    openDialog({ title, body: h("p", message), onClose: () => finish(false),
      actions: [{ label: "Cancel", kind: "outline", run: ({ close }) => close() },
        { label: confirmLabel, kind: danger ? "danger" : "", run: ({ close }) => { finish(true); close(); } }] });
  });
}

// ---------- popovers (menus under a button) ----------
export function popover(button, build) {
  const wrap = h("div", { style: { position: "relative" } });
  const pop = h("div", { class: "pop", hidden: true, style: { right: "0", top: "calc(100% + 6px)" } });
  wrap.append(button, pop);
  const close = () => { pop.hidden = true; button.setAttribute("aria-expanded", "false"); };
  const open = async () => { pop.replaceChildren(); await build(pop, close); pop.hidden = false; button.setAttribute("aria-expanded", "true"); };
  button.setAttribute("aria-expanded", "false");
  button.addEventListener("click", (e) => { e.stopPropagation(); if (pop.hidden) open(); else close(); });
  document.addEventListener("pointerdown", (e) => { if (!pop.hidden && !wrap.contains(e.target)) close(); });
  wrap.addEventListener("focusout", (e) => {
    if (e.relatedTarget && !wrap.contains(e.relatedTarget)) close();
  });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !pop.hidden) { close(); button.focus(); } });
  wrap.refresh = () => { if (!pop.hidden) open(); };
  return wrap;
}

// ---------- theme ----------
export function themePref() { try { return localStorage.getItem("sr_theme") || "system"; } catch (e) { return "system"; } }
export function setTheme(pref) {
  try { localStorage.setItem("sr_theme", pref); } catch (e) { /* ignore */ }
  applyTheme();
}
export function applyTheme() {
  const pref = themePref();
  const dark = pref === "dark" || (pref === "system" && window.matchMedia("(prefers-color-scheme: dark)").matches);
  document.documentElement.dataset.theme = dark ? "dark" : "light";
}
if (window.matchMedia) window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { if (themePref() === "system") applyTheme(); });

// ---------- small shared pieces ----------
export function field(label, control, hint) { return h("label", { class: "field" }, h("span", { class: "lab" }, label), control, hint ? h("span", { class: "hint" }, hint) : null); }
export function emptyState(title, text, action) { return h("div", { class: "empty" }, h("h3", title), h("p", text), action || null); }
export function loadingBlock(lines = 3) { return h("div", { class: "stack", "aria-busy": "true", "aria-label": "Loading" }, Array.from({ length: lines }, (_, i) => h("div", { class: "skel", style: { width: (92 - i * 14) + "%", height: "16px" } }))); }
export function banner(kind, iconName, ...kids) { return h("div", { class: "banner " + (kind || ""), role: kind === "err" ? "alert" : null }, icon(iconName || "info"), h("div", ...kids)); }
