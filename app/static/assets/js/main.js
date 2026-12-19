import { $, h, icon, api, session, saveToken, savedToken, endSession, toast, popover, initials, timeAgo, themePref, setTheme, applyTheme } from "./core.js";
import { authView } from "./views/auth.js";
import { deskView, customerTicketsView, ticketPageView } from "./views/tickets.js";
import { homeView } from "./views/home.js";
import { insightsView } from "./views/insights.js";
import { kbView, satisfactionView, teamView, repliesView, activityView, notificationsView } from "./views/admin.js";

const ROLE_NAME = { customer: "Customer", agent: "Support agent", admin: "Administrator" };
const NAV = {
  customer: [["home", "Home"], ["tickets", "My tickets"]],
  agent: [["queue", "Queue"], ["insights", "Insights"], ["kb", "Knowledge base"], ["satisfaction", "Satisfaction"]],
  admin: [["queue", "Queue"], ["insights", "Insights"], ["kb", "Knowledge base"], ["satisfaction", "Satisfaction"], ["team", "Team"], ["replies", "Saved replies"], ["activity", "Activity"]],
};
const ROUTES = {
  customer: { home: homeView, tickets: (c) => (c.parts[1] ? ticketPageView(c) : customerTicketsView(c)), notifications: notificationsView },
  staff: { queue: deskView, insights: insightsView, kb: kbView, satisfaction: satisfactionView, notifications: notificationsView },
  admin: { team: teamView, replies: repliesView, activity: activityView },
};

let current = null, currentName = "", bell = null, refreshing = false;

function route() {
  const hash = location.hash.replace(/^#\/?/, "");
  const parts = hash.split("/").filter(Boolean);
  return { name: parts[0] || "", parts };
}
export function go(path) { location.hash = "#/" + path; }

async function render() {
  if (!session.me) return;
  const role = session.me.role, { name, parts } = route();
  const table = { ...(role === "customer" ? ROUTES.customer : ROUTES.staff), ...(role === "admin" ? ROUTES.admin : {}) };
  const fallback = role === "customer" ? "home" : "queue";
  if (!table[name]) { location.replace("#/" + fallback); return; }
  if (current && current.onRoute && currentName === name) { current.onRoute(parts); return; }  // same page, another ticket: no rebuild
  if (current && current.destroy) current.destroy();
  currentName = name;
  const view = $("#view"); view.replaceChildren(); view.scrollTop = 0;
  document.querySelectorAll(".nav a").forEach((a) => { if (a.dataset.route === name) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current"); });
  document.title = (NAV[role].find((n) => n[0] === name) || [0, "SmartResolve"])[1] + " | SmartResolve";
  try { current = (await table[name]({ root: view, parts, go, session })) || null; }
  catch (e) { view.replaceChildren(h("div", { class: "page" }, h("div", { class: "banner err" }, icon("alert"), h("div", e.message)))); current = null; }
}

async function refreshAll(info) {
  if (refreshing) return; refreshing = true;
  try { if (current && current.refresh) await current.refresh(info || {}); await refreshBell(); } catch (e) { /* the next tick tries again */ }
  finally { refreshing = false; }
}

// ---------- top bar ----------
let unread = 0, badge = null;
async function refreshBell() {
  try { const notes = await api("/notifications"); unread = notes.filter((n) => !n.read_at).length; } catch (e) { return; }
  if (badge) { badge.textContent = unread > 9 ? "9+" : String(unread); badge.hidden = unread === 0; }
  if (bell) bell.refresh();
}
function noteTarget(n) { return n.ticket_id ? (session.me.role === "customer" ? "tickets/" + n.ticket_id : "queue/" + n.ticket_id) : null; }

function buildBell() {
  badge = h("span", { class: "dot-badge", hidden: true }, "0");
  const btn = h("button", { class: "icon-btn", "aria-label": "Notifications" }, icon("bell", 20), badge);
  bell = popover(btn, async (pop, close) => {
    const notes = await api("/notifications");
    pop.appendChild(h("div", { class: "pop-head row between" }, h("b", "Notifications"), h("button", { class: "btn quiet sm", onclick: async () => { await api("/notifications/read-all", { method: "POST" }); refreshBell(); } }, "Mark all read")));
    const list = h("div", { class: "note-list" });
    if (!notes.length) list.appendChild(h("p", { class: "muted", style: { padding: "20px 14px" } }, "Nothing yet. Updates on your tickets will show up here."));
    for (const n of notes.slice(0, 8)) {
      list.appendChild(h("button", { class: "note" + (n.read_at ? "" : " unread"), onclick: async () => {
        close(); if (!n.read_at) { try { await api("/notifications/" + n.id + "/read", { method: "POST" }); } catch (e) { /* ignore */ } refreshBell(); }
        const t = noteTarget(n); if (t) go(t);
      } }, h("div", n.text), h("div", { class: "when" }, timeAgo(n.created_at))));
    }
    pop.appendChild(list);
    pop.appendChild(h("div", { class: "menu-sep" }));
    pop.appendChild(h("button", { class: "menu-item", onclick: () => { close(); go("notifications"); } }, "See all notifications"));
  });
  return bell;
}
function buildAccount() {
  const me = session.me;
  const btn = h("button", { class: "who-btn", "aria-label": "Account menu" }, h("span", { class: "avatar" }, initials(me.name)), h("span", { class: "name" }, me.name), icon("chevronDown", 14));
  return popover(btn, (pop, close) => {
    pop.appendChild(h("div", { class: "pop-head" }, h("b", me.name), h("div", { class: "muted small" }, me.email), h("div", { class: "muted small" }, ROLE_NAME[me.role])));
    const cur = themePref();
    for (const [v, label] of [["system", "Match my device"], ["light", "Light"], ["dark", "Dark"]]) {
      pop.appendChild(h("button", { class: "menu-item", role: "menuitemradio", "aria-checked": cur === v ? "true" : "false", onclick: () => { setTheme(v); close(); toast("Theme: " + label.toLowerCase()); if (current && current.refresh) current.refresh({ redraw: true }); } }, icon(v === "dark" ? "moon" : "sun"), label));
    }
    pop.appendChild(h("div", { class: "menu-sep" }));
    pop.appendChild(h("button", { class: "menu-item", onclick: () => endSession() }, icon("logout"), "Sign out"));
  });
}

function buildShell() {
  const app = $("#app"); app.replaceChildren();
  const links = NAV[session.me.role].map(([r, label]) => h("a", { href: "#/" + r, "data-route": r }, label));
  app.appendChild(h("header", { class: "topbar" },
    h("a", { class: "brand", href: "#/", "aria-label": "SmartResolve home" }, h("span", { class: "brand-mark" }, icon("mark", 16)), h("span", { class: "word" }, "SmartResolve")),
    h("nav", { class: "nav", "aria-label": "Main" }, links),
    h("div", { class: "bar-actions" }, buildBell(), buildAccount())));
  app.appendChild(h("main", { id: "view", tabindex: "-1" }));
}

// ---------- live notifications (server-sent events over fetch, so the login header can be sent) ----------
let lastNoteId = null, streaming = false;
function onBlock(block) {
  let event = "", data = "";
  for (const line of block.split("\n")) { if (line.startsWith("event:")) event = line.slice(6).trim(); else if (line.startsWith("data:")) data += line.slice(5).trim(); }
  if (event !== "notification" || !data) return;
  try {
    const n = JSON.parse(data); lastNoteId = n.id; toast(n.text);
    clearTimeout(onBlock.t); onBlock.t = setTimeout(() => refreshAll({ ticketId: n.ticket_id }), 300);  // a burst causes one refresh
  } catch (e) { /* ignore a bad block */ }
}
async function startStream() {
  if (streaming) return; streaming = true;
  while (session.token) {
    try {
      const url = "/notifications/stream" + (lastNoteId !== null ? "?last_id=" + lastNoteId : "");
      const res = await fetch(url, { headers: { Authorization: "Bearer " + session.token } });
      if (res.status === 401) { endSession(); return; }
      if (!res.ok || !res.body) throw new Error("stream " + res.status);
      const reader = res.body.getReader(), dec = new TextDecoder(); let buf = "";
      for (;;) {
        const { value, done } = await reader.read(); if (done) break;
        buf += dec.decode(value, { stream: true });
        let i; while ((i = buf.indexOf("\n\n")) >= 0) { onBlock(buf.slice(0, i)); buf = buf.slice(i + 2); }
      }
    } catch (e) { /* the server stopped or the network dropped: reconnect below */ }
    await new Promise((r) => setTimeout(r, 3000));
  }
}

async function enter() {
  buildShell();
  try { const notes = await api("/notifications"); lastNoteId = notes.length ? notes[0].id : 0; } catch (e) { lastNoteId = 0; }
  await refreshBell();
  await render();
  startStream();
  setInterval(() => { if (!document.hidden) refreshAll(); }, 15000);  // safety net; live events normally refresh at once
}
window.addEventListener("hashchange", render);

async function boot() {
  applyTheme();
  const t = savedToken();
  if (t) {
    session.token = t;
    try { session.me = await api("/auth/me"); enter(); return; }
    catch (e) {
      if (!session.token) return;
      if (!e.status) {  // the server could not be reached: keep the login and let the person retry
        $("#app").replaceChildren(h("div", { class: "page narrow" }, h("div", { class: "banner err" }, icon("alert"), h("div", h("b", "Cannot reach the server."), h("div", { class: "small" }, "Check that SmartResolve is running, then try again."))), h("p", { style: { marginTop: "14px" } }, h("button", { class: "btn", onclick: () => location.reload() }, "Try again"))));
        return;
      }
      session.token = null; saveToken(null);
    }
  }
  authView($("#app"), async (token) => {
    session.token = token; session.me = await api("/auth/me"); saveToken(token);
    if (!location.hash || location.hash === "#/") location.hash = session.me.role === "customer" ? "#/home" : "#/queue";
    enter();
  });
}
boot();
