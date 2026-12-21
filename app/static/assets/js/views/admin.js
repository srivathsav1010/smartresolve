import { scorePercent, h, icon, api, session, toast, openDialog, confirmDialog, field, emptyState, loadingBlock, banner, timeAgo, fullTime, pct, num, plural, debounce } from "../core.js";

import { rollFigures, writingCounter, initials } from "../core.js";

const pageIcon = { Team: "users", "Saved replies": "reply", Activity: "list", "Knowledge base": "book", Satisfaction: "heart", Notifications: "bell" };
const page = (root, title, lede, actions, ...kids) => { const el = h("div", { class: "page" }, h("div", { class: "page-head" }, h("div", {}, h("h1", icon(pageIcon[title] || "inbox", 22), title), lede ? h("p", { class: "lede" }, lede) : null), actions ? h("div", { class: "row wrap" }, actions) : null), ...kids); root.replaceChildren(el); return el; };
const table = (head, rows) => h("div", { class: "tbl-wrap" }, h("table", { class: "tbl" }, h("thead", {}, h("tr", head.map((x) => h("th", x)))), h("tbody", rows)));

/* ---------------- Knowledge base ---------------- */
export async function kbView({ root }) {
  const admin = session.me.role === "admin";
  let articles = [], filter = "", revision = 0;
  const host = h("div", { style: { marginTop: "16px" } }, loadingBlock(4));
  let category = "", cards = false, previewId = null;
  const preview = h("aside", { class: "article-preview", hidden: true, tabindex: "-1", "aria-label": "Article preview" });
  const picker = h("select", { class: "select", "aria-label": "Filter by category" });
  const layout = h("button", { class: "btn outline sm", type: "button", onclick: () => {
    cards = !cards;
    layout.textContent = cards ? "List view" : "Card view";
    draw();
  } }, "Card view");
  const tools = h("div", { class: "kb-tools" }, picker, layout);
  picker.addEventListener("change", () => { category = picker.value; filterArticles(); });
  const found = h("div", { "aria-live": "polite" });
  const q = h("input", { class: "input", type: "search", maxlength: 2000, placeholder: "Filter by title or category, or enter a question", "aria-label": "Filter articles or test a question" });
  const test = h("button", { class: "btn outline", type: "submit" }, icon("search", 16), "Test a question");
  const reset = h("button", { class: "btn quiet", type: "button", onclick: () => {
    q.value = ""; picker.value = category = ""; filterArticles(); q.focus();
  } }, "Show all articles");
  reset.disabled = true;
  function filterArticles() {
    // Ignore outstanding searches even if the user retypes the same question.
    revision++;
    filter = q.value.trim();
    reset.disabled = !q.value && !category;
    tools.hidden = false; closePreview();
    test.disabled = false;
    found.replaceChildren();
    host.hidden = false;
    draw();
  }
  async function search(event) {
    event.preventDefault();
    const query = q.value.trim();
    if (test.disabled) return;
    if (query.length < 2) { toast("Enter at least two characters to test a question.", "err"); q.focus(); return; }
    const request = ++revision;
    closePreview(); tools.hidden = true;
    test.disabled = true; host.hidden = true; found.replaceChildren(loadingBlock(2));
    try {
      const hits = await api("/kb/search", { method: "POST", body: JSON.stringify({ query, top_k: 4 }) });
      if (request !== revision) return;
      found.replaceChildren(h("section", { class: "section", style: { marginTop: "10px" } }, h("h2", "Best matches for this question"), h("p", { class: "sub" }, "This is what the assistant would look at. A higher score means a closer match."),
        hits.length ? h("div", hits.map((x) => h("div", { style: { padding: "9px 0", borderBottom: "1px solid var(--rule-2)" } },
          h("div", { class: "row between" }, h("button", { class: "btn quiet", style: { padding: 0, textAlign: "left", whiteSpace: "normal" }, onclick: () => view(x) }, x.title), h("span", { class: "tag relevance", style: { backgroundSize: Math.max(0, Math.min(100, x.score * 100)) + "% 3px" } }, "match " + scorePercent(x.score))),
          h("div", { class: "muted small" }, x.snippet + (x.snippet.length === 160 ? "..." : ""))))) : h("p", { class: "muted" }, "No article matched. Try rephrasing the question.")));
    } catch (e) {
      if (request === revision) found.replaceChildren(banner("err", "alert", e.message));
    } finally {
      if (request === revision) test.disabled = false;
    }
  }
  const add = admin ? h("button", { class: "btn", onclick: () => articleDialog() }, icon("plus", 16), "Add article") : null;
  page(root, "Knowledge base", "The articles the assistant may answer from. If the answer is not here, a person takes over.", add,
    h("form", { class: "row wrap", onsubmit: search }, h("div", { class: "search grow", style: { minWidth: "240px" } }, icon("search", 16), q), test, reset), tools, h("div", { class: "kb-layout" }, h("div", {}, found, host), preview));

  function highlight(text) {
    const i = filter ? text.toLowerCase().indexOf(filter.toLowerCase()) : -1;
    return i < 0 ? text : [text.slice(0, i), h("mark", text.slice(i, i + filter.length)), text.slice(i + filter.length)];
  }
  function closePreview() {
    previewId = null;
    preview.hidden = true;
    preview.replaceChildren();
  }

  function draw() {
    const f = filter.toLowerCase(), list = articles.filter(a => !category || a.category === category).filter((a) => !f || a.title.toLowerCase().includes(f) || (a.category || "").toLowerCase().includes(f));
    if (!articles.length) { host.replaceChildren(emptyState("No articles yet", admin ? "Add the first article. The assistant can only answer from articles it can find here." : "Ask an administrator to add articles.", admin ? h("button", { class: "btn", onclick: () => articleDialog() }, "Add article") : null)); return; }
    if (!list.length) { host.replaceChildren(emptyState("No matching title or category", "Choose Test a question to search by meaning.")); return; }
    host.className = cards ? "kb-cards" : "";
    host.replaceChildren(table(["Title", "Category", "Added", ""], list.map((a) => h("tr", {},
      h("td", {}, h("button", { class: "btn quiet", style: { padding: 0, fontWeight: 600, textAlign: "left", whiteSpace: "normal" }, onclick: () => view(a) }, highlight(a.title))), h("td", {}, highlight(a.category || "None")), h("td", { class: "nowrap muted" }, timeAgo(a.created_at)),
      h("td", { class: "nowrap", style: { textAlign: "right" } }, h("button", { class: "btn quiet sm", onclick: () => view(a) }, "Read"), admin ? h("button", { class: "btn quiet sm", style: { color: "var(--bad)" }, onclick: e => remove(a, e.currentTarget.closest("tr")) }, "Delete") : null)))));
  }
  async function view(a) {
    const origin = document.activeElement;
    const body = h("div", {}, loadingBlock(3));
    const close = () => { closePreview(); (origin.isConnected ? origin : q).focus(); };
    previewId = a.id;
    preview.hidden = false;
    preview.replaceChildren(h("div", { class: "row between" }, h("h2", a.title),
      h("button", { class: "icon-btn", "aria-label": "Close article", onclick: close }, icon("x", 18))), body);
    preview.onkeydown = event => { if (event.key === "Escape") close(); };
    preview.focus();
    try {
      const full = await api("/kb/" + a.id);
      body.replaceChildren(h("p", { class: "small muted" }, (full.category || "Uncategorized") + " · #" + full.id),
        h("div", { class: "msg-body" }, full.content));
    } catch (e) { body.replaceChildren(banner("err", "alert", e.message)); }
  }
  async function remove(a, row) {
    if (!(await confirmDialog({ title: "Delete this article?", message: "\"" + a.title + "\" will no longer be used to answer customers. This cannot be undone.", confirmLabel: "Delete article", danger: true }))) return;
    try { await api("/kb/" + a.id, { method: "DELETE" }); if (previewId === a.id) closePreview();
      if (row.isConnected && !matchMedia("(prefers-reduced-motion: reduce)").matches) {
        await row.animate([{ opacity: 1 }, { opacity: 0, transform: "scaleY(.4)" }], 180).finished.catch(() => {});
      }
      toast("Article deleted."); load(); } catch (e) { toast(e.message, "err"); }
  }
  function articleDialog() {
    const title = h("input", { class: "input", maxlength: 300 }), cat = h("input", { class: "input", maxlength: 100, placeholder: "For example: Billing" }), content = h("textarea", { class: "textarea", maxlength: 4000, style: { minHeight: "160px" } });
    content.id = "kb-body";
    const counter = writingCounter(content, true);
    openDialog({ title: "Add article", wide: true, body: h("div", {}, field("Title", title, "Write it like the customer's question."), field("Category", cat, "Agents' skills are matched to this."), field("Content", content, "At least 20 characters. State the facts plainly: the assistant repeats what is written here."), counter.el),
      actions: [{ label: "Cancel", kind: "outline", run: ({ close }) => close() }, { label: "Add article", run: async ({ close }) => {
        await api("/kb", { method: "POST", body: JSON.stringify({ title: title.value.trim(), category: cat.value.trim(), content: content.value.trim() }) });
        close(); toast("Article added. The assistant can use it now.");
        q.value = ""; picker.value = category = ""; filterArticles(); load(); } }] });
  }
  async function load() { try { articles = await api("/kb?limit=200");
    const categories = [...new Set(articles.map(a => a.category).filter(Boolean))].sort();
    if (!categories.includes(category)) category = "";
    picker.replaceChildren(h("option", { value: "" }, "All categories"), ...categories.map(c => h("option", { value: c }, c)));
    picker.value = category;
    draw(); } catch (e) { host.replaceChildren(banner("err", "alert", e.message)); } }
  q.addEventListener("input", filterArticles);
  await load(); return { refresh: load };
}

/* ---------------- Satisfaction ---------------- */
export async function satisfactionView({ root }) {
  let showShare = false;
  const host = h("div", {}, loadingBlock(3)); page(root, "Satisfaction", "Ratings customers give after a ticket is answered or resolved.", null, host);
  async function load() {
    try {
      const c = await api("/csat/summary"), fig = (l, v) => h("div", { class: "fig" }, h("b", String(v)), h("span", l));
      const out = h("div");
      if (!c.responses) out.appendChild(banner("", "info", h("b", "No ratings yet."), h("div", { class: "small" }, "Customers can rate an answer once their ticket is resolved. Ratings will appear here.")));
      out.appendChild(h("div", { class: "figures", style: { marginTop: "14px" } }, fig("average rating (1 to 5)", num(c.average)), fig("ratings received", c.responses), fig("share of answers rated", pct(c.response_rate)),
        fig("AI answers · " + plural(c.ai_responses, "rating"), c.ai_average === null ? "none yet" : c.ai_average + " / 5"),
        fig("Agent and admin replies · " + plural(c.human_responses, "rating"), c.human_average === null ? "none yet" : c.human_average + " / 5")));
      const max = Math.max(1, ...[1, 2, 3, 4, 5].map((n) => c.distribution[n]));
      const distribution = h("div", { class: "chart" });
      const units = h("button", { type: "button", class: "btn outline sm", onclick: () => {
        showShare = !showShare;
        drawRatings();
      } });
      function drawRatings() {
        units.textContent = showShare ? "Show counts" : "Show percentages";
        distribution.replaceChildren(...[5, 4, 3, 2, 1].map(n => {
          const count = c.distribution[n], share = c.responses ? count / c.responses : 0;
          return h("div", { class: "brow", title: n + " out of 5: " + count + " (" + pct(share) + ")" },
            h("span", n + " out of 5"), h("div", { class: "bar" },
              h("div", { class: "fill", style: { width: (showShare ? share : count / max) * 80 + "%",
                background: n >= 4 ? "var(--s3)" : n === 3 ? "var(--s1)" : "var(--s2)" } }),
              h("span", { class: "val" }, showShare ? pct(share) : String(count))));
        }));
      }
      drawRatings();
      out.appendChild(h("section", { class: "section" },
        h("div", { class: "row between" }, h("h2", "How the ratings are spread"), units), distribution));
      if (c.per_agent.length) out.appendChild(h("section", { class: "section" }, h("h2", "By agent"), table(["Agent", "Average", "Ratings"], c.per_agent.map((a) => h("tr", {}, h("td", a.name), h("td", a.average === null ? "none yet" : String(a.average)), h("td", String(a.responses)))))));
      host.replaceChildren(out);
      rollFigures(host);
    } catch (e) { host.replaceChildren(banner("err", "alert", e.message)); }
  }
  await load(); return { refresh: load };
}

/* ---------------- Team ---------------- */
export async function teamView({ root }) {
  const host = h("div", {}, loadingBlock(3));
  let agents = [];
  const faces = h("div", { class: "team-faces", "aria-hidden": "true" });
  const search = h("input", { class: "input", type: "search", "aria-label": "Search agents", placeholder: "Name, email or skill" });
  const status = h("select", { class: "select", "aria-label": "Agent availability" },
    h("option", { value: "" }, "All agents"), h("option", { value: "available" }, "Available"),
    h("option", { value: "full" }, "At capacity"), h("option", { value: "paused" }, "Paused"));
  const count = h("span", { class: "small muted", role: "status" });
  page(root, "Team", "Manage skills, availability and ticket capacity.", h("button", { class: "btn", onclick: () => memberDialog() }, icon("plus", 16), "Add team member"),
    h("div", { class: "team-tools" }, h("div", { class: "search" }, icon("search"), search), status, faces, count), host);
  search.addEventListener("input", draw);
  status.addEventListener("change", draw);
  async function load() {
    try {
      agents = await api("/admin/agents");
      draw();
    } catch (e) { host.replaceChildren(banner("err", "alert", e.message)); }
  }
  function draw() {
      const q = search.value.trim().toLowerCase();
      const list = agents.filter(a => {
        const state = !a.active ? "paused" : a.open_tickets >= a.max_open ? "full" : "available";
        return (!status.value || status.value === state) && [a.name, a.email, ...(a.skills.length ? a.skills : ["Generalist"])].join(" ").toLowerCase().includes(q);
      });
      faces.replaceChildren(...list.slice(0, 5).map(agent =>
        h("span", { class: "avatar", title: agent.name }, initials(agent.name))));
      count.textContent = list.length + " of " + plural(agents.length, "agent");
      if (!list.length) {
        host.replaceChildren(agents.length ? emptyState("No matching agents", "Try a different skill or availability.",
          h("button", { class: "btn outline", onclick: () => { search.value = ""; status.value = ""; draw(); search.focus(); } }, "Clear filters"))
          : emptyState("No agents yet", "Add a team member to start assigning tickets."));
        return;
      }
      host.replaceChildren(table(["Agent", "Skills", "Open tickets", "Status", ""], list.map((a) => h("tr", {},
        h("td", {}, h("b", a.name), h("div", { class: "muted small" }, a.email)),
        h("td", a.skills.length ? a.skills.map((s) => h("span", { class: "skill" }, s)) : h("span", { class: "muted" }, "Generalist (any topic)")),
        h("td", {}, h("div", { class: "cap" }, h("div", { class: "meter" }, h("i", { style: { width: Math.min(100, (a.open_tickets / a.max_open) * 100) + "%", background: a.open_tickets >= a.max_open ? "var(--c-crit)" : "var(--brand)" } })), h("span", { class: "small nowrap" }, a.open_tickets + " of " + a.max_open))),
        h("td", {}, h("span", { class: "tag " + (a.active ? "good" : "") }, a.active ? "Takes new tickets" : "Paused")),
        h("td", { style: { textAlign: "right" } }, h("button", { class: "btn quiet sm", "aria-label": "Edit " + a.name, onclick: () => editDialog(a) }, icon("pencil", 14), "Edit"))))));
  }
  function editDialog(a) {
    const skills = h("input", { class: "input", value: a.skills.join(", "), placeholder: "Billing, Refunds, Login" }), max = h("input", { class: "input", type: "number", min: 1, max: 50, value: a.max_open }), active = h("input", { type: "checkbox", checked: a.active });
    openDialog({ title: "Edit " + a.name, body: h("div", {}, field("Skills", skills, "Match these to knowledge-base categories. Leave empty for a generalist."), field("Most tickets at once", max, "A number from 1 to 50."), h("label", { class: "check" }, active, "Takes new tickets"), h("p", { class: "muted small", style: { marginTop: "8px" } }, "Pausing an agent hands their open tickets to someone else.")),
      actions: [{ label: "Cancel", kind: "outline", run: ({ close }) => close() }, { label: "Save changes", run: async ({ close, fail }) => {
        const n = parseInt(max.value, 10); if (!(n >= 1 && n <= 50)) return fail("Enter a number from 1 to 50.");
        await api("/admin/agents/" + a.user_id, { method: "PUT", body: JSON.stringify({ skills: skills.value.split(",").map((x) => x.trim()).filter(Boolean), max_open: n, active: active.checked }) });
        close(); toast("Saved " + a.name + "."); load(); } }] });
  }
  function memberDialog() {
    const name = h("input", { class: "input", maxlength: 100 }), email = h("input", { class: "input", type: "email" }), pw = h("input", { class: "input", type: "password", autocomplete: "new-password" }), role = h("select", { class: "select" }, h("option", { value: "agent" }, "Support agent"), h("option", { value: "admin" }, "Administrator"));
    openDialog({ title: "Add team member", body: h("div", {}, field("Name", name), field("Email", email), field("Role", role), field("Starting password", pw, "At least 8 characters. Ask them to change it after signing in.")),
      actions: [{ label: "Cancel", kind: "outline", run: ({ close }) => close() }, { label: "Add member", run: async ({ close, fail }) => {
        if (pw.value.length < 8) return fail("The password needs at least 8 characters.");
        try { await api("/admin/users", { method: "POST", body: JSON.stringify({ name: name.value.trim(), email: email.value.trim(), password: pw.value, role: role.value }) }); }
        catch (e) { return fail(e.status === 409 ? "Someone already uses this email." : e.message); }
        close(); toast(name.value.trim() + " added."); load(); } }] });
  }
  await load(); return { refresh: load };
}

/* ---------------- Saved replies ---------------- */
export async function repliesView({ root }) {
  const host = h("div", {}, loadingBlock(3));
  page(root, "Saved replies", "Ready-made answers agents can insert into a reply. These placeholders are filled in automatically: {customer_name}, {ticket_id}, {agent_name}, {subject}.", h("button", { class: "btn", onclick: () => replyDialog(null) }, icon("plus", 16), "New saved reply"), host);
  async function load() {
    try {
      const list = await api("/admin/canned");
      if (!list.length) { host.replaceChildren(emptyState("No saved replies", "Write the answers your team gives most often, so agents can insert them in one click.", h("button", { class: "btn", onclick: () => replyDialog(null) }, "New saved reply"))); return; }
      host.replaceChildren(table(["Title", "Category", "Status", ""], list.map((c) => h("tr", {}, h("td", {}, h("b", c.title), h("div", { class: "muted small", style: { maxWidth: "60ch", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" } }, c.body)), h("td", c.category), h("td", {}, h("span", { class: "tag " + (c.active ? "good" : "") }, c.active ? "In use" : "Hidden")),
        h("td", { style: { textAlign: "right" } }, h("button", { class: "btn quiet sm", onclick: () => replyDialog(c) }, icon("pencil", 14), "Edit"))))));
    } catch (e) { host.replaceChildren(banner("err", "alert", e.message)); }
  }
  function replyDialog(c) {
    const title = h("input", { class: "input", maxlength: 120, value: c ? c.title : "" }), cat = h("input", { class: "input", maxlength: 50, value: c ? c.category : "General" }), body = h("textarea", { class: "textarea text", maxlength: 2000, style: { minHeight: "150px" } }), active = h("input", { type: "checkbox", checked: c ? c.active : true });
    body.value = c ? c.body : ""; const preview = h("div", { class: "muted small", style: { marginTop: "6px", whiteSpace: "pre-wrap" } });
    const fill = () => { preview.textContent = body.value.trim() ? "Preview: " + body.value.replace(/\{customer_name\}/g, "Sam").replace(/\{ticket_id\}/g, "123").replace(/\{agent_name\}/g, "Priya").replace(/\{subject\}/g, "Refund request") : ""; };
    body.addEventListener("input", fill); fill();
    openDialog({ title: c ? "Edit saved reply" : "New saved reply", wide: true, body: h("div", {}, field("Title", title), field("Category", cat), field("Text", body), preview, h("label", { class: "check", style: { marginTop: "10px" } }, active, "Agents can use this reply")),
      actions: [{ label: "Cancel", kind: "outline", run: ({ close }) => close() }, { label: "Save", run: async ({ close }) => {
        await api(c ? "/admin/canned/" + c.id : "/admin/canned", { method: c ? "PUT" : "POST", body: JSON.stringify({ title: title.value.trim(), category: cat.value.trim() || "General", body: body.value.trim(), active: active.checked }) });
        close(); toast("Saved reply saved."); load(); } }] });
  }
  await load(); return { refresh: load };
}

/* ---------------- Activity log ---------------- */
const ACTIONS = { login_ok: "Signed in", login_failed: "Failed sign-in", user_registered: "Account created", user_created_by_admin: "Team member added", ticket_created: "Ticket created", ticket_triaged: "Ticket classified", triage_failed: "Classification failed",
  duplicate_detected: "Duplicate spotted", duplicate_check_failed: "Duplicate check failed", gate_decision: "Assistant decided", gate_rerun: "Ticket re-run", draft_created: "Draft written", draft_failed: "Draft failed", ticket_assigned: "Ticket assigned", tickets_released: "Tickets released",
  customer_replied: "Customer replied", ticket_confirmed: "Customer confirmed solution", agent_replied: "Agent replied", ticket_reopened: "Customer reopened", csat_submitted: "Rating received", sla_started: "Deadline started", sla_breached: "Deadline missed", routing_failed: "Routing failed", agent_profile_updated: "Agent settings changed",
  canned_created: "Saved reply added", canned_updated: "Saved reply changed", kb_article_created: "Article added", kb_article_deleted: "Article deleted", tickets_exported: "Tickets exported", password_changed_cli: "Password changed" };
// Older entries use key=value pairs. Keep raw details available for every summary.
export function auditSummary({ action, detail }, who) {
  if (!detail) return "—";
  let d;
  try { d = JSON.parse(detail); }
  catch {
    if (!/^[a-z_]+=/.test(detail)) return detail;
    d = Object.fromEntries(Array.from(detail.matchAll(/(\w+)=([^\s]+)/g), m => [m[1], m[2]]));
  }
  if (!d || typeof d !== "object") return detail;
  const ticket = d.ticket_id ? "Ticket #" + d.ticket_id : "";
  const join = (...parts) => parts.filter(Boolean).join(" · ") || detail;
  switch (action) {
    case "csat_submitted": return d.rating ? ticket + " received a rating of " + d.rating + "/5." : detail;
    case "customer_replied": return ticket;
    case "ticket_confirmed": return ticket;
    case "ticket_reopened": return join(ticket, d.reason || "No reason provided");
    case "ticket_assigned": return join(ticket, d.agent_id && who(d.agent_id), d.reason);
    case "agent_replied": return join(ticket, d.resolved ? "Resolved" : "Still open", d.sla && String(d.sla).replaceAll("_", " "));
    case "ticket_triaged": return join(ticket, d.final_priority, d.sentiment);
    case "duplicate_detected": return join(ticket, d.duplicate_of_id && "Possible match with #" + d.duplicate_of_id);
    case "sla_started": return join(ticket, d.priority, d.due_at && "First reply due " + fullTime(d.due_at));
    case "sla_breached": return join(ticket, d.priority);
    case "draft_created": return join(ticket, d.no_answer ? "No usable draft" : "Draft #" + d.draft_id);
    case "gate_decision": return join(ticket, d.decision === "auto_resolve" ? "Answered by AI" : "Passed to staff", d.reason);
    case "agent_profile_updated": return join(who(d.agent_id), d.active ? "Taking tickets" : "Paused", "Capacity " + d.max_open);
    case "tickets_released": return join(who(d.agent_id), Array.isArray(d.tickets) && plural(d.tickets.length, "ticket"), d.why);
    case "canned_created":
    case "canned_updated": return join(d.title, d.active === false && "Disabled");
    case "kb_article_created":
    case "kb_article_deleted": return d.article_id ? "Article #" + d.article_id : detail;
    case "tickets_exported": return d.days == null ? detail : Number(d.days) === 0 ? "All time" : "Last " + d.days + " days";
    case "user_created_by_admin": return join(who(d.user_id), d.role);
    case "login_ok": return d.role || detail;
    case "login_failed":
    case "user_registered": return d.email || detail;
    default: return ticket || detail;
  }
}

export async function activityView({ root }) {
  let rows = [], users = {}, filter = "";
  const host = h("div", {}, loadingBlock(5)), q = h("input", { class: "input", type: "search", placeholder: "Filter by action, person or detail", "aria-label": "Filter activity" });
  page(root, "Activity", "A record of sign-ins, decisions and changes. It cannot be edited.", h("button", { class: "btn outline", onclick: () => load() }, icon("refresh", 16), "Refresh"), h("div", { class: "search", style: { maxWidth: "420px", marginBottom: "14px" } }, icon("search", 16), q), host);
  const who = (id) => (id === null || id === undefined ? "The system" : users[id] || "User " + id);
  function draw() {
    const f = filter.toLowerCase(), list = rows.filter(r => !f || [ACTIONS[r.action], r.action, who(r.actor_id), r.summary, r.detail].join(" ").toLowerCase().includes(f));
    if (!list.length) { host.replaceChildren(emptyState("Nothing to show", rows.length ? "No entry matches that filter." : "Activity will appear here as people use the system.")); return; }
    host.replaceChildren(table(["When", "Who", "What happened", "Details"], list.slice(0, 200).map(r =>
      h("tr", {}, h("td", { class: "nowrap muted", title: fullTime(r.created_at) }, timeAgo(r.created_at)),
        h("td", who(r.actor_id)), h("td", { class: "nowrap" }, ACTIONS[r.action] || r.action),
        h("td", {}, h("div", { class: "mono-detail" }, r.summary,
          r.detail && r.summary !== r.detail ? h("details", {}, h("summary", "Original details"), h("code", r.detail)) : null))))),
      h("p", { class: "muted small", style: { marginTop: "10px" } }, "Showing the latest " + Math.min(200, list.length) + " of " + plural(list.length, "entry", "entries") + "."));
  }
  async function load() {
    try {
      const [log, us] = await Promise.all([api("/admin/audit-log?limit=500"), api("/admin/users")]);
      users = Object.fromEntries(us.map(u => [u.id, u.name]));
      rows = log.map(r => ({ ...r, summary: auditSummary(r, who) }));
      draw();
    }
    catch (e) { host.replaceChildren(banner("err", "alert", e.message)); }
  }
  q.addEventListener("input", debounce(() => { filter = q.value.trim(); draw(); }, 120));
  await load(); return { refresh: load };
}

/* ---------------- All notifications ---------------- */
export async function notificationsView({ root, go, refreshBell }) {
  const host = h("div", { class: "updates" }, loadingBlock(4));
  const filters = h("div", { class: "seg", role: "group", "aria-label": "Filter notifications" });
  let notes = [], filter = "All", revision = 0;
  const mark = h("button", { class: "btn outline", disabled: true, onclick: async () => {
    mark.disabled = true;
    try {
      await api("/notifications/read-all", { method: "POST" });
      toast("All marked as read.", "success");
      await Promise.all([load(), refreshBell()]);
    } catch (e) { mark.disabled = false; toast(e.message, "err"); }
  } }, icon("check", 16), "Mark all read");
  page(root, "Notifications", "Updates on your tickets.", mark, filters, host);
  for (const label of ["All", "Unread", "Read"]) {
    filters.appendChild(h("button", { type: "button", dataset: { label }, onclick: () => { filter = label; draw(); } }, label));
  }
  async function follow(n) {
    if (!n.read_at) {
      try {
        await api("/notifications/" + n.id + "/read", { method: "POST" });
        refreshBell();
      } catch { toast("Could not mark the notification as read.", "err"); }
    }
    if (n.ticket_id) go((session.me.role === "customer" ? "tickets/" : "queue/") + n.ticket_id);
    else load();
  }
  function draw() {
    const focused = document.activeElement?.dataset?.note;
    const groups = { Unread: notes.filter(n => !n.read_at), Read: notes.filter(n => n.read_at) };
    mark.disabled = !groups.Unread.length;
    for (const button of filters.children) {
      const label = button.dataset.label;
      button.setAttribute("aria-pressed", String(filter === label));
      button.textContent = label + " (" + (label === "All" ? notes.length : groups[label].length) + ")";
    }
    host.replaceChildren();
    for (const [label, rows] of Object.entries(groups)) {
      if (!rows.length || (filter !== "All" && filter !== label)) continue;
      host.appendChild(h("section", {}, h("h2", label), rows.map(n =>
        h("button", { class: "t-row", dataset: { note: String(n.id) }, onclick: () => follow(n) },
          icon(n.read_at ? "check" : "bell", 17), h("span", n.text),
          h("time", { class: "muted small", title: fullTime(n.created_at) }, timeAgo(n.created_at))))));
    }
    if (!host.children.length) host.appendChild(emptyState(filter === "Read" ? "No read notifications" : "You are all caught up",
      notes.length ? "Select All to see your other notifications." : "Updates on your tickets will appear here."));
    if (focused) (Array.from(host.querySelectorAll("button")).find(b => b.dataset.note === focused)
      || filters.querySelector('[aria-pressed="true"]')).focus({ preventScroll: true });
  }
  async function load() {
    const request = ++revision;
    try {
      const next = await api("/notifications");
      if (request !== revision) return;
      notes = next;
      draw();
    } catch (e) {
      if (request === revision) host.replaceChildren(banner("err", "alert", e.message));
    }
  }
  await load();
  return { refresh: load };
}
