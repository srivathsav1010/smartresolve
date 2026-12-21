import { $, h, icon, api, session, saveToken, savedToken, endSession, toast, popover, initials, timeAgo, themePref, setTheme, applyTheme } from "./core.js";
import { openDialog } from "./core.js";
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

// Fragment navigation belongs to the router. Skip within the current screen.
$(".skip").addEventListener("click", (event) => {
  event.preventDefault();
  const target = $("#view") || $("#au-email");
  target?.focus();
});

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
  const previous = $(".nav a[aria-current]");
  document.querySelectorAll(".nav a").forEach((a) => { if (a.dataset.route === name) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current"); });
  const active = $(".nav a[aria-current]");
  if (role === "customer" && active && previous && active !== previous && active.offsetWidth && !matchMedia("(prefers-reduced-motion: reduce)").matches) {
    const dx = previous.offsetLeft - active.offsetLeft;
    active.style.setProperty("--slide", dx + "px");
    active.style.setProperty("--scale", previous.offsetWidth / active.offsetWidth);
  }
  if (role !== "customer" && previous && active && previous !== active &&
      matchMedia("(min-width:1161px) and (prefers-reduced-motion: no-preference)").matches) {
    active.style.setProperty("--nav-offset", (previous.offsetTop - active.offsetTop) + "px");
    active.classList.remove("nav-glide");
    requestAnimationFrame(() => active.classList.add("nav-glide"));
  }
  const title = NAV[role].find(([key]) => key === name)?.[1] || "Notifications";
  document.title = title + " | SmartResolve";
  $(".nav-current").textContent = title;
  $(".workspace-page").textContent = title;
  window.scrollTo(0, 0);
  view.focus({ preventScroll: true });
  try { current = (await table[name]({ root: view, parts, go, session, refreshBell })) || null; }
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
  if (bell) bell.querySelector("button").setAttribute("aria-label", unread ? "Notifications, " + unread + " unread" : "Notifications");
  if (bell) bell.refresh();
}
function noteTarget(n) { return n.ticket_id ? (session.me.role === "customer" ? "tickets/" + n.ticket_id : "queue/" + n.ticket_id) : null; }

function buildBell() {
  badge = h("span", { class: "dot-badge", hidden: true }, "0");
  const btn = h("button", { class: "icon-btn", "aria-label": "Notifications" }, icon("bell", 20), badge);
  bell = popover(btn, async (pop, close) => {
    const notes = await api("/notifications");
    const mark = h("button", { class: "btn quiet sm", onclick: async () => {
      mark.disabled = true;
      try { await api("/notifications/read-all", { method: "POST" }); close(); await refreshAll(); }
      catch (e) { toast(e.message, "err"); mark.disabled = false; }
    } }, "Mark all read");
    pop.appendChild(h("div", { class: "pop-head row between" }, h("b", "Notifications"), mark));
    const list = h("div", { class: "note-list" });
    if (!notes.length) list.appendChild(h("p", { class: "muted", style: { padding: "20px 14px" } }, "Nothing yet. Updates on your tickets will show up here."));
    const byRead = notes.filter(n => !n.read_at).concat(notes.filter(n => n.read_at)).slice(0, 8);
    let group;
    for (const n of byRead) {
      const label = n.read_at ? "Read" : "Unread";
      if (group !== label) {
        list.appendChild(h("h3", { class: "note-group" }, label));
        group = label;
      }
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
function changeTheme(value, origin) {
  const rect = origin.getBoundingClientRect();
  const root = document.documentElement;
  if (!document.startViewTransition || matchMedia("(prefers-reduced-motion: reduce)").matches) {
    setTheme(value);
    return;
  }
  root.style.setProperty("--wipe-x", rect.left + rect.width / 2 + "px");
  root.style.setProperty("--wipe-y", rect.top + rect.height / 2 + "px");
  document.startViewTransition(() => setTheme(value));
}

function buildAccount() {
  const me = session.me;
  const btn = h("button", { class: "who-btn", "aria-label": "Account menu" }, h("span", { class: "avatar" }, initials(me.name)), h("span", { class: "name" }, me.name), icon("chevronDown", 14));
  return popover(btn, (pop, close) => {
    pop.appendChild(h("div", { class: "pop-head" }, h("b", me.name), h("div", { class: "muted small" }, me.email), h("div", { class: "muted small" }, ROLE_NAME[me.role])));
    const cur = themePref();
    for (const [v, label] of [["system", "Match my device"], ["light", "Light"], ["dark", "Dark"]]) {
      pop.appendChild(h("button", { class: "menu-item", "aria-pressed": String(cur === v), onclick: (event) => {
        changeTheme(v, event.currentTarget);
        close(); btn.focus(); toast("Theme: " + label.toLowerCase());
      } }, icon(v === "dark" ? "moon" : "sun"), label));
    }
    pop.appendChild(h("div", { class: "menu-sep" }));
    pop.appendChild(h("button", { class: "menu-item", onclick: () => endSession() }, icon("logout"), "Sign out"));
  });
}

const destinations = {
  home: ["plus", "Start a new support request"],
  tickets: ["inbox", "View replies, rate answers or reopen tickets"],
  queue: ["inbox", "Search tickets, check deadlines and reply"],
  insights: ["chart", "Review workload and response times"],
  kb: ["book", "Find articles or test a question"],
  satisfaction: ["heart", "Explore customer ratings"],
  team: ["users", "Manage agents, skills and capacity"],
  replies: ["reply", "Manage reusable response templates"],
  activity: ["list", "Review sign-ins and changes"],
  notifications: ["bell", "Read ticket updates and alerts"],
};

function openPalette() {
  if (!session.me || $("dialog[open]")) return;
  const input = h("input", { class: "input", type: "search", placeholder: "Search pages and features", "aria-label": "Search pages and features" });
  const results = h("div", { class: "destinations" });
  const count = h("div", { class: "small muted", role: "status" });
  const { close, dlg } = openDialog({ title: "Go to", body: h("div", { class: "palette" }, input, count, results) });
  const pages = [...NAV[session.me.role], ["notifications", "Notifications"]];
  function filter() {
    const terms = input.value.toLowerCase().trim().split(/\s+/);
    results.replaceChildren();
    const groups = new Map();
    for (const [path, title] of pages) {
      const [symbol, description] = destinations[path];
      if (!terms.every(term => (title + " " + description).toLowerCase().includes(term))) continue;
      const group = ["team","replies","activity"].includes(path) ? "Administration" :
        ["insights","satisfaction"].includes(path) ? "Reporting" : "Workspace";
      if (!groups.has(group)) groups.set(group, h("div", { role: "group", "aria-label": group },
        h("div", { class: "palette-label", "aria-hidden": "true" }, group)));
      groups.get(group).append(h("button", { class: "destination", onclick: () => {
        close(); go(path); $("#view").focus({ preventScroll: true });
      } }, icon(symbol, 19), h("span", h("b", title), h("small", description))));
    }
    results.append(...groups.values());
    const n = results.querySelectorAll(".destination").length;
    count.textContent = n ? n + (n === 1 ? " destination" : " destinations") : "No matches. Try another word.";
  }
  input.oninput = filter;
  dlg.addEventListener("keydown", e => {
    if (e.isComposing) return;
    if (e.key === "Escape") { e.preventDefault(); close(); return; }
    if (e.key === "Enter" && e.target === input) { e.preventDefault(); results.querySelector(".destination")?.click(); }
    if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
    e.preventDefault();
    const items = [input, ...results.querySelectorAll(".destination")];
    const index = items.indexOf(document.activeElement);
    items[(index + items.length + (e.key === "ArrowDown" ? 1 : -1)) % items.length].focus();
  });
  filter();
}
document.addEventListener("keydown", e => {
  if (session.me && (e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
    e.preventDefault(); openPalette();
  }
});

function buildShell() {
  const app = $("#app"); app.replaceChildren();
  const links = NAV[session.me.role].map(([r, label]) => h("a", { href: "#/" + r, "data-route": r, title: label, "aria-label": label }, icon(destinations[r][0], 19), h("span", label)));
  const jump = h("button", { class: "jump icon-btn", title: "Go to a page (Ctrl or ⌘ + K)", "aria-label": "Find a feature", "aria-keyshortcuts": "Control+k Meta+k", onclick: openPalette }, icon("search", 19), h("span", "Find a feature"), h("kbd", "Ctrl K"));
  app.dataset.role = session.me.role;
  const roleTitle = h("span", { class: "workspace-title" }, ROLE_NAME[session.me.role] + " workspace", h("span", { class: "workspace-page" }));
  const collapse = h("button", { class: "rail-toggle", type: "button", "aria-controls": "main-nav" }, icon("left", 18), h("span", "Collapse"));
  const setRail = compact => {
    app.dataset.compact = String(compact);
    collapse.setAttribute("aria-expanded", String(!compact));
    collapse.title = compact ? "Expand navigation" : "Collapse navigation";
    collapse.setAttribute("aria-label", collapse.title);
  };
  setRail(matchMedia("(max-width: 1439px)").matches);
  collapse.onclick = () => { app.classList.add("rail-ready"); setRail(app.dataset.compact !== "true"); };
  const nav = h("nav", { class: "nav", id: "main-nav", "aria-label": "Main" }, links, collapse);
  const toggle = h("button", { class: "nav-toggle", "aria-expanded": "false", "aria-controls": nav.id },
    h("span", { class: "menu-lines", "aria-hidden": "true" }), h("span", "Menu"), h("span", { class: "nav-current" }), icon("chevronDown", 16));
  const closeNav = () => toggle.setAttribute("aria-expanded", "false");
  toggle.onclick = () => toggle.setAttribute("aria-expanded", String(toggle.getAttribute("aria-expanded") !== "true"));
  nav.onclick = (e) => { if (collapse.contains(e.target)) return; closeNav(); $("#view").focus({ preventScroll: true }); };
  const header = h("header", { class: "topbar" + (session.me.role === "customer" ? "" : " staff") },
    h("a", { class: "brand", href: "#/", "aria-label": "SmartResolve home" }, h("span", { class: "brand-mark" }, icon("check", 20)), h("span", { class: "word" }, "SmartResolve")),
    toggle, nav, roleTitle, h("div", { class: "bar-actions" }, jump, buildBell(), buildAccount()));
  header.onkeydown = (event) => {
    if (event.key === "Escape" && toggle.getAttribute("aria-expanded") === "true") {
      closeNav(); toggle.focus();
    }
  };
  document.addEventListener("pointerdown", (event) => {
    if (!nav.contains(event.target) && !toggle.contains(event.target)) closeNav();
  });
  header.onfocusout = (event) => {
    if (!nav.contains(event.relatedTarget) && !toggle.contains(event.relatedTarget)) closeNav();
  };
  app.appendChild(header);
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
  authView($("#app"), async (token, role) => {
    const me = await api("/auth/me", { headers: { Authorization: "Bearer " + token } });
    if (me.role !== role) {
      throw new Error("This account belongs to the " + ROLE_NAME[me.role] + " workspace. Select it and sign in again.");
    }
    session.token = token; session.me = me; saveToken(token);
    if (!location.hash || location.hash === "#/") location.hash = session.me.role === "customer" ? "#/home" : "#/queue";
    enter();
    toast("Signed in to the " + ROLE_NAME[role] + " workspace.", "success");
  });
}
boot();
