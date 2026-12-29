import { caseGuide, replyGuide } from "./copilot.js";
import { writingCounter, ticketFan, scorePercent, h, icon, api, session, toast, openDialog, confirmDialog, field, emptyState, loadingBlock, banner, timeAgo, fullTime, statusTag, statusLabel, priorityChip, slaText, minsText, initials, plural, debounce, PRIORITY_RANK } from "../core.js";

// Only number consecutive instructions. Keep qualifications and policy text separate.
export function formatSteps(text) {
  if (/\n|^\s*\d+[.)]/.test(text)) return text;
  const sentences = text.split(/(?<=[.!?])\s+(?=[A-Z])/);
  let count = 0;
  while (/^(Go to|Open|Select|Click|Choose|Enter|Confirm|Tap|Sign in|Sign out|Type|Change|Visit|Follow|Check|Then)\b/i.test(sentences[count] || "")) count++;
  if (count < 2) return text;
  const steps = sentences.slice(0, count).map((s, i) => (i + 1) + ". " + s).join("\n");
  return count === sentences.length ? steps : steps + "\n\n" + sentences.slice(count).join(" ");
}

const REASON = {
  no_draft: "The assistant could not produce a complete automatic answer from the knowledge base.",
  ungrounded: "The assistant's reply was not fully backed by the article, so it was not sent.",
  priority: "Critical tickets always go to a person.",
  ai_unavailable: "The AI model could not be reached at the time.",
  pipeline_error: "Something went wrong while processing the ticket.",
};
const CITE = /\s*[\[(]\s*KB[-\s]?\d+(?:\s*[,;]\s*(?:KB[-\s]?)?\d+)*\s*[\])]/gi;

/* =====================================================================
   One ticket: conversation, facts, assistant decision, reply box.
   Used by the staff desk (beside the queue) and by the customer ticket page.
   ===================================================================== */
// Keep private inputs outside the customer thread and the public reply form.
function staffWorkspace(id, guide, onTags) {
  const url = "/tickets/" + id + "/workspace";
  const summary = h("summary", "Staff workspace");
  const requests = h("div");
  const history = h("div", { class: "case-history" });
  const brief = h("div", { class: "brief" });
  const notes = h("div", { class: "private-notes" });
  const tags = h("div", { class: "row wrap" });
  const links = h("div", { class: "row wrap" });
  const notice = h("div", { role: "status", class: "small" });
  const forms = [];
  let version = 0, editable = false, busy = false;
  const remove = (action, value, label) => editable ? h("button", { class: "icon-btn",
    "aria-label": label, onclick: () => save(action, String(value)) }, icon("x", 14)) : null;
  function editor(action, label, placeholder) {
    const input = h(action === "note" ? "textarea" : "input", {
      class: action === "note" ? "textarea" : "input", placeholder, "aria-label": label,
      maxlength: action === "note" ? 2000 : action === "tag" ? 30 : 18, required: true });
    const form = h("form", { class: "staff-form", onsubmit: e => {
      e.preventDefault();
      if (input.value.trim()) save(action, input.value.trim(), input);
      else input.focus();
    } }, input, h("button", { class: "btn outline sm", type: "submit" }, label));
    forms.push(form);
    return form;
  }
  const panel = h("details", { class: "staff-work" }, summary,
    h("div", { class: "staff-body" }, h("p", { class: "small muted" }, "Staff only. Excerpts come from the conversation and may be shortened."),
      guide.panel, requests, brief, history, notice, h("h3", "Tags"), tags, editor("tag", "Add tag", "e.g. billing review"),
      h("h3", "Related tickets"), links, editor("link", "Link ticket", "Same customer, e.g. #52"),
      h("h3", "Private notes"), editor("note", "Save note", "Visible to staff only. Leave out sensitive details."), notes));
  function show(data) {
    summary.textContent = "Staff workspace · " + plural(data.notes.length, "note") + " · " + plural(data.links.length, "link");
    const labels = data.requests?.labels || [];
    requests.hidden = !labels.length;
    requests.replaceChildren(h("h3", "Original request topics"),
      h("div", { class: "row wrap" }, labels.map(label => h("span", { class: "tag" }, label))),
      data.requests?.multiple ? h("p", { class: "small" }, "Check each request before resolving this ticket.") : "");
    brief.replaceChildren(...data.brief.map(item => h("div", {}, h("b", item.label), h("p", item.text))));
    const mood = data.sentiment_path;
    const examples = data.resolutions || [];
    history.replaceChildren();
    if (mood) history.append(h("h3", "Customer mood"),
      h("div", { class: "row wrap" }, h("b", mood.direction),
        mood.labels.map((label, index) => h("span", { class: "tag" }, (index ? "+" + index : "Start") + " " + label))),
      h("p", { class: "small muted" }, "The starting mood comes from ticket triage. Later moods are estimated from the customer's words. Priority stays unchanged."));
    history.append(h("h3", "Past resolutions"),
      h("p", { class: "small muted" }, examples.length
        ? "Similar cases for this customer. Check the original before using any advice."
        : "No close agent resolutions for this customer."));
    for (const item of examples) {
      history.append(h("details", {}, h("summary", "Ticket #" + item.id + " · " + scorePercent(item.score)
        + " match · " + (item.rating ? item.rating + "/5" : "Unrated")),
        h("p", item.reply), h("a", { href: "#/queue/" + item.id, target: "_blank", rel: "noopener" }, "Open case in a new tab")));
    }
    tags.replaceChildren(...data.tags.map(tag => h("span", { class: "tag" }, tag, remove("untag", tag, "Remove " + tag))));
    links.replaceChildren(...data.links.map(t => h("span", { class: "tag" },
      h("a", { href: "#/queue/" + t.id, title: t.subject }, "#" + t.id + " " + t.subject),
      remove("unlink", t.id, "Unlink ticket " + t.id))));
    notes.replaceChildren(...data.notes.map(n => h("div", {}, h("b", n.author), " · ",
      h("time", { title: fullTime(n.created_at) }, timeAgo(n.created_at)), h("p", n.text))));
    for (const el of [tags, links, notes]) if (!el.children.length) el.append(h("span", { class: "muted small" }, "None yet"));
  }
  async function refresh() {
    if (!panel.open || busy) return;
    const request = ++version;
    try {
      const data = await api(url);
      if (request === version) show(data);
    } catch (e) { if (request === version) notice.textContent = e.message; }
  }
  async function save(action, value, input) {
    if (busy || !editable) return;
    busy = true; version++;
    notice.textContent = "Saving…";
    if (input) input.readOnly = true;
    try {
      const data = await api(url, { method: "POST", body: JSON.stringify({ action, value }) });
      if (input) input.value = "";
      show(data);
      onTags(data.tags);
      notice.textContent = "Saved for staff only.";
    } catch (e) { notice.textContent = e.message; }
    finally { busy = false; if (input) input.readOnly = false; }
  }
  panel.addEventListener("toggle", refresh);
  return { panel, update(canEdit) {
    editable = canEdit;
    forms.forEach(form => { form.hidden = !editable; });
    refresh();
  } };
}

export function ticketDetail({ container, id, onChanged, back }) {
  const me = session.me, staff = me.role !== "customer";
  let ticket = null, alive = true, pollTimer = null, composerKey = "", latestTurnId = null, draftNote = null;
  const headEl = h("div", { class: "ticket-head" }), mainEl = h("div"), sideEl = h("aside", { class: "side", "aria-label": "Ticket details" });
  const threadEl = h("div", { class: "thread", "aria-live": "polite" }), actionEl = h("div"), composerHost = h("div");
  const guide = staff ? caseGuide(id) : null;
  const workspace = staff ? staffWorkspace(id, guide, tags => {
    if (alive && ticket) { ticket.tags = tags; onChanged?.(ticket); }
  }) : null;
  if (workspace) mainEl.appendChild(workspace.panel);
  mainEl.append(threadEl, actionEl, composerHost);
  const wrap = h("article", { class: "ticket" + (staff ? "" : " solo") }, headEl, mainEl, staff ? sideEl : null);
  const detailsToggle = h("button", { class: "btn outline sm", "aria-expanded": "true", onclick: () => {
    sideEl.hidden = !sideEl.hidden;
    wrap.classList.toggle("reading", sideEl.hidden);
    detailsToggle.textContent = sideEl.hidden ? "Show details" : "Hide details";
    detailsToggle.setAttribute("aria-expanded", String(!sideEl.hidden));
  } }, "Hide details");
  let previousMessages = null;
  container.replaceChildren(wrap);

  async function load(first) {
    try {
      const [t, msgs] = await Promise.all([api("/tickets/" + id), api("/tickets/" + id + "/messages")]);
      if (!alive) return; ticket = t; paint(msgs);
    } catch (e) {
      if (!alive) return;
      if (first) container.replaceChildren(h("div", { class: "detail-empty" }, emptyState("We cannot open this ticket", e.status === 404 || e.status === 403 ? "It may not exist, or it belongs to someone else." : e.message, back || null)));
    }
    schedulePoll();
  }
  function schedulePoll() {  // while the assistant is still working, look again every few seconds
    clearTimeout(pollTimer);
    if (alive && ticket && (ticket.status === "open" || ticket.status === "processing")) pollTimer = setTimeout(() => load(false), 3000);
  }

  function msgNode(kind, who, when, text, avatarEl) {
    if (kind === "system") return h("div", { class: "msg system" }, h("div", { class: "msg-body" }, text));
    return h("div", { class: "msg " + kind }, h("div", { class: "msg-head" }, avatarEl, h("b", who), h("time", { title: fullTime(when) }, timeAgo(when))), h("div", { class: "msg-body" }, text));
  }
  function paint(msgs) {
    const t = ticket;
    headEl.replaceChildren(
      ...(back ? [back] : []), ...(staff ? [detailsToggle] : []),
      h("div", { class: "muted small" }, "Ticket #" + t.id + " opened " + timeAgo(t.created_at)),
      h("h1", t.subject),
      h("div", { class: "facts-inline" }, statusTag(t.status), staff ? priorityChip(t.priority) : null,
        staff && t.sentiment ? h("span", { class: "small sent-" + t.sentiment }, "Opening mood: " + t.sentiment.toLowerCase()) : null));
    threadEl.replaceChildren(msgNode("customer", staff ? "Customer" : "You", t.created_at, t.description, h("span", { class: "avatar" }, staff ? "C" : initials(me.name))));
    for (const m of msgs) {
      if (!staff && (m.system_event === "handoff" || m.system_event === "confirmed")) continue;
      if (m.author_type === "ai") threadEl.appendChild(msgNode("ai", "Assistant", m.created_at, formatSteps(m.text), h("span", { class: "avatar ai" }, icon("sparkle", 15))));
      else if (m.author_type === "customer") threadEl.appendChild(msgNode("customer", staff ? "Customer" : "You", m.created_at, m.text, h("span", { class: "avatar" }, staff ? "C" : initials(me.name))));
      else if (m.author_type === "agent") threadEl.appendChild(msgNode("agent", "Support agent", m.created_at, m.text, h("span", { class: "avatar" }, icon("user", 15))));
      else if (staff && m.reopen_reason != null) {
        threadEl.appendChild(banner("warn", "alert", h("b", "Customer reopened this ticket"),
          h("div", { class: "msg-body" }, m.reopen_reason || "No reason provided.")));
      } else threadEl.appendChild(msgNode("system", "", m.created_at, m.text));
    }
    if (previousMessages) {
      const incoming = msgs.filter(m => !previousMessages.has(m.id) && m.author_type === (staff ? "customer" : "agent"));
      const nodes = threadEl.querySelectorAll(staff ? ".msg.customer" : ".msg.agent");
      for (const node of Array.from(nodes).slice(nodes.length - incoming.length)) node.classList.add("arrived");
    }
    previousMessages = new Set(msgs.map(m => m.id));
    paintActions(msgs);
    if (staff) {
      guide.update(t, msgs);
      workspace.update(me.role === "admin" || t.assigned_agent_id === me.id);
      paintSide(); paintComposer(msgs);
    }
    else paintCustomerReply(t);
    if (onChanged) onChanged(t);
  }

  // ---------- customer: waiting banners, rating, "not solved" ----------
  function paintActions(msgs) {
    const t = ticket; actionEl.replaceChildren();
    if (t.status === "open" || t.status === "processing") actionEl.appendChild(h("div", { style: { marginTop: "18px" } }, banner("", "clock", h("b", "The assistant is reading your ticket."), h("div", { class: "small" }, "This page updates by itself. It usually takes under a minute."))));
    else if (t.status === "escalated") actionEl.appendChild(h("div", { style: { marginTop: "18px" } }, staff
      ? (t.assigned_agent_name ? null : banner("warn", "alert", h("b", "Nobody is assigned yet."), h("div", { class: "small" }, "It will be assigned automatically when an agent has room.")))
      : banner("", "users", h("b", "A support agent will reply here."), h("div", { class: "small" }, "We will notify you as soon as they do."))));
    if (!staff && (t.status === "resolved_by_ai" || t.status === "resolved")) actionEl.appendChild(feedback(t, msgs.at(-1)?.system_event === "confirmed"));
  }
  function paintCustomerReply(t) {
    if (t.status !== "escalated") { composerHost.replaceChildren(); return; }
    if (composerHost.firstChild) return; // Keep unsent text and focus across live refreshes.
    const input = h("textarea", { class: "textarea text", id: "customer-reply", maxlength: 5000,
      placeholder: "Add details or ask a follow-up question", "aria-describedby": "reply-hint" });
    const count = writingCounter(input);
    input.setAttribute("aria-describedby", "reply-hint " + count.el.id);
    const notice = h("span", { role: "status", class: "small err-text" });
    const send = h("button", { class: "btn", type: "submit" }, "Send reply");
    async function submit(event) {
      event.preventDefault();
      if (send.disabled) return;
      const text = input.value.trim();
      if (text.length < 2) { notice.textContent = "Enter at least two characters."; input.focus(); return; }
      notice.textContent = "";
      input.readOnly = send.disabled = true;
      send.setAttribute("aria-busy", "true");
      send.textContent = "Sending...";
      try {
        await api("/tickets/" + t.id + "/messages", { method: "POST", body: JSON.stringify({ text }) });
        input.value = ""; count.update();
        toast("Your reply was sent.");
        await load(false);
      } catch (e) { notice.textContent = e.message; }
      finally { input.readOnly = send.disabled = false; send.removeAttribute("aria-busy"); send.textContent = "Send reply"; }
    }
    composerHost.appendChild(h("form", { class: "composer", onsubmit: submit },
      h("label", { for: "customer-reply" }, h("b", "Reply to support")),
      h("p", { id: "reply-hint", class: "small muted" }, "Leave out passwords, verification codes and full card numbers."),
      input, count.el, h("div", { class: "bar" }, notice, send)));
  }
  function feedback(t, confirmed) {
    const box = h("section", { style: { marginTop: "26px" }, "aria-label": "Your feedback" });
    const title = h("h2", { style: { fontSize: "17px", marginBottom: "4px" }, "aria-live": "polite" }, "Did this solve your problem?");
    box.appendChild(title);
    const rateHost = h("div", { style: { marginTop: "10px" } }, loadingBlock(1));
    const solved = h("button", { class: "btn outline", onclick: () => reopenDialog(t) }, icon("users", 16),
      t.status === "resolved_by_ai" ? "No, send it to a person" : "No, reopen this ticket");
    const yes = h("button", { class: "btn", onclick: async () => {
      yes.disabled = solved.disabled = true;
      try {
        await api("/tickets/" + t.id + "/confirm", { method: "POST" });
        showConfirmed();
      } catch (e) { toast(e.message, "err"); }
      finally { yes.disabled = solved.disabled = false; }
    } }, "Yes, this solved my problem");
    function showConfirmed() {
      title.textContent = "Thanks for confirming this is solved.";
      yes.hidden = true;
      solved.textContent = "Reopen ticket";
    }
    if (confirmed) showConfirmed();
    box.append(h("div", { class: "row wrap", style: { margin: "8px 0 18px" } }, yes, solved), rateHost);
    (async () => {
      let rating = 0, comment = "";
      try { const old = await api("/tickets/" + t.id + "/csat"); rating = old.rating; comment = old.comment; } catch (e) { /* 404 = not rated yet */ }
      if (!alive) return;
      const msg = h("span", { class: "small", role: "status" });
      const ta = h("textarea", { class: "textarea", maxlength: 1000, placeholder: "Anything we could do better? (optional)", style: { minHeight: "72px" } }); ta.value = comment;
      const radios = [1, 2, 3, 4, 5].map((n) => h("label", {}, h("input", { type: "radio", name: "rate", value: n, checked: n === rating, "aria-label": n + " out of 5" }), h("span", n)));
      const send = h("button", { class: "btn", onclick: async () => {
        const chosen = radios.map((l) => l.querySelector("input")).find((i) => i.checked);
        if (!chosen) { msg.className = "small err-text"; msg.textContent = "Pick a rating from 1 to 5 first."; return; }
        send.disabled = true;
        try { await api("/tickets/" + t.id + "/csat", { method: "POST", body: JSON.stringify({ rating: Number(chosen.value), comment: ta.value.trim() }) });
              msg.className = "small"; msg.textContent = ""; toast("Thanks. Your rating of " + chosen.value + " out of 5 was saved."); send.textContent = "Update rating"; }
        catch (e) { msg.className = "small err-text"; msg.textContent = e.message; }
        finally { send.disabled = false; }
      } }, rating ? "Update rating" : "Send rating");
      rateHost.replaceChildren(h("div", { class: "muted small", style: { marginBottom: "6px" } }, "How would you rate this answer? 1 is poor, 5 is excellent."),
        h("div", { class: "rate", role: "radiogroup", "aria-label": "Rating from 1 to 5" }, radios), h("div", { class: "rate-scale" }, h("span", "Poor"), h("span", "Excellent")),
        h("div", { style: { margin: "10px 0", maxWidth: "520px" } }, ta), h("div", { class: "row" }, send, msg));
    })();
    return box;
  }
  function reopenDialog(t) {
    const reason = h("textarea", { class: "textarea", maxlength: 500, placeholder: "What was missing or wrong? (optional)" });
    const ai = t.status === "resolved_by_ai";
    openDialog({ title: ai ? "Send this to a person" : "Reopen this ticket", body: h("div", {}, h("p", { class: "muted", style: { marginBottom: "12px" } }, "A support agent will read the conversation and reply here. Reopening removes any rating you gave this answer."), field("Tell us what went wrong", reason)),
      actions: [{ label: "Cancel", kind: "outline", run: ({ close }) => close() },
        { label: ai ? "Send to a person" : "Reopen ticket", run: async ({ close }) => { await api("/tickets/" + t.id + "/reopen", { method: "POST", body: JSON.stringify({ reason: reason.value.trim() }) }); close(); toast("Ticket reopened. We will notify you when a support agent replies."); load(false); } }] });
  }

  // ---------- staff: side panel ----------
  let decisionOpen = false, evidenceOpen;
  function paintSide() {
    const t = ticket, s = slaText(t);
    sideEl.replaceChildren();
    const dl = h("dl", { class: "facts" });
    const row = (k, v) => { dl.append(h("dt", k), h("dd", v)); };
    row("Priority", priorityChip(t.priority)); row("Opening mood", t.sentiment ? h("span", { class: "sent-" + t.sentiment }, t.sentiment) : "Pending");
    row("Topic", t.category || "Not set"); row("Assigned to", t.assigned_agent_name || (t.status === "escalated" ? "Nobody yet" : "Not needed"));
    row("Opened", fullTime(t.created_at));
    sideEl.appendChild(h("div", { class: "block" }, h("h2", "Details"), dl));
    if (me.role === "admin" && t.status === "escalated") sideEl.lastChild.appendChild(h("button", { class: "btn outline sm", style: { marginTop: "12px" }, onclick: () => assignDialog(t) }, icon("users", 15), t.assigned_agent_id ? "Reassign" : "Assign an agent"));
    if (t.assignment_reason && t.status === "escalated") sideEl.lastChild.appendChild(h("p", { class: "muted tiny", style: { marginTop: "8px" } }, "Why: " + t.assignment_reason));
    if (s) {
      sideEl.appendChild(h("div", { class: "block" }, h("h2", "First reply deadline"),
        h("div", { class: s.cls, style: { fontWeight: 650 } }, s.word + (s.extra ? ", " + s.extra : "")),
        t.sla_due_at ? h("div", { class: "muted small" }, "Due " + fullTime(t.sla_due_at)) : null));
    }
    const dup = h("div", { class: "block" }, h("h2", "Similar tickets"));
    if (t.possible_duplicate && t.duplicate_of_id) dup.appendChild(h("p", { class: "small", style: { marginBottom: "6px" } }, icon("alert", 14), " Likely the same issue as ", h("a", { href: "#/queue/" + t.duplicate_of_id }, "#" + t.duplicate_of_id), " (match " + scorePercent(t.duplicate_score) + ")."));
    const sim = h("div", { class: "small muted" }, "Looking...");
    dup.appendChild(sim); sideEl.appendChild(dup);
    api("/tickets/" + t.id + "/similar").then((list) => {
      if (!alive) return; sim.replaceChildren();
      if (!list.length) { sim.textContent = "No similar tickets found."; return; }
      for (const x of list.slice(0, 4)) {
        const label = "#" + x.ticket_id;
        sim.appendChild(h("div", { class: "similar-row" },
          h("a", { href: "#/queue/" + x.ticket_id }, label),
          h("button", { type: "button", class: "compare-link", title: "Compare " + label + " with this ticket",
            "aria-label": "Compare ticket " + label + " with this ticket", onclick: () => compareTicket(t, x) }, x.subject),
          h("span", { class: "muted" }, scorePercent(x.score))));
      }
    }).catch(() => { sim.textContent = ""; });
    sideEl.appendChild(decisionFold(t));
  }

  async function compareTicket(current, match) {
    const panel = (t, label) => h("section", {}, h("p", { class: "small muted" }, label + " · #" + t.id),
      h("h3", t.subject), h("div", { class: "row wrap" }, statusTag(t.status), priorityChip(t.priority)),
      h("div", { class: "msg-body" }, t.description));
    const other = h("div", { role: "status" }, loadingBlock(3));
    openDialog({ title: "Compare tickets", wide: true, body: h("div", {},
      h("p", { class: "small muted" }, "Similarity " + scorePercent(match.score) + ". Check both requests before treating them as duplicates."),
      h("div", { class: "ticket-compare" }, panel(current, "Current"), other)) });
    try {
      const t = await api("/tickets/" + match.ticket_id);
      other.replaceChildren(panel(t, "Similar"));
    } catch (e) {
      other.replaceChildren(banner("err", "alert", e.status === 403 ? "You do not have access to this ticket." : e.message));
    }
  }

  function decisionFold(t) {
    const body = h("div", { style: { paddingBottom: "12px" } });
    const d = h("details", { class: "fold" }, h("summary", icon("chevron", 14), "How the assistant decided"), body);
    d.open = decisionOpen;
    let loaded = false;
    d.addEventListener("toggle", async () => {
      if (!d.isConnected) return;
      decisionOpen = d.open;
      if (!d.open || loaded) return; loaded = true; body.replaceChildren(loadingBlock(2));
      try {
        const g = await api("/tickets/" + t.id + "/gate"), sg = g.signals || {};
        if (sg.score_skipped) {
          body.replaceChildren(h("p", { class: "small decision-reason" }, g.reason),
            h("p", { class: "small muted" }, "Sent directly to support. No automatic reply score was needed."));
          return;
        }
        const pctW = Math.min(100, Math.round(g.score * 100)), thr = Math.min(100, Math.round(g.threshold * 100));
        const evidence = sg.sentence_support || [];
        const supported = evidence.filter(x => x.supported).length;
        const checks = h("details", { class: "evidence", open: evidenceOpen ?? (supported < evidence.length) },
          h("summary", supported + " of " + evidence.length + " statements backed by articles"),
          evidence.map(x => h("div", { class: "support-line" + (x.supported ? "" : " no") },
            icon(x.supported ? "check" : "x", 14), h("span", h("b", x.supported ? "Backed" :
              x.durations_supported === false ? "Time period differs from article" : "Unsupported"), " ", x.sentence))));
        checks.addEventListener("toggle", () => {
          if (checks.isConnected) evidenceOpen = checks.open;
        });
        body.replaceChildren(
          h("div", { class: "row", style: { marginBottom: "6px" } }, h("span", { class: "tag " + (g.decision === "auto_resolve" ? "ai" : "warn") }, g.decision === "auto_resolve" ? "Answered automatically" : "Passed to a person")),
          h("div", { class: "decision-values" },
            h("div", {}, "Confidence", h("b", scorePercent(g.score))),
            h("div", {}, "Threshold", h("b", scorePercent(g.threshold)))),
          h("div", { class: "meter decision-score", role: "img", "aria-label": "Confidence " + scorePercent(g.score) + " against a threshold of " + scorePercent(g.threshold) }, h("i", { style: { width: pctW + "%" } }), h("u", { style: { left: thr + "%" } })),
          g.override ? h("p", { class: "small decision-reason" }, REASON[g.override] || g.reason) : h("p", { class: "small muted", style: { marginTop: "8px" } }, g.decision === "auto_resolve" ? "Confidence reached the threshold." : "Confidence was below the threshold."),
          h("dl", { class: "facts", style: { marginTop: "10px", fontSize: "13px" } },
            h("dt", "Article match"), h("dd", scorePercent(sg.top_similarity)),
            ...(sg.classifier == null ? [] : [h("dt", "Priority confidence"), h("dd", scorePercent(sg.classifier))]),
            h("dt", "Reply backed by article"), h("dd", Math.round((sg.grounding || 0) * 100) + "%"),
            h("dt", "Mood penalty"), h("dd", scorePercent(sg.sentiment_penalty || 0))),
          ...(sg.weights ? [h("p", { class: "small muted" },
            "The score combines the scaled article match (" + scorePercent(sg.weights.retrieval) +
            "), priority confidence (" + scorePercent(sg.weights.classifier) + ") and article support (" +
            scorePercent(sg.weights.grounding) + "), then subtracts the mood penalty. Safety rules can still require a person.")] : []),
          ...(evidence.length ? [checks] : []));
      } catch (e) { body.replaceChildren(h("p", { class: "small muted" }, e.status === 404 ? "No decision was recorded for this ticket (an agent or admin may have handled it directly)." : e.message)); }
    });
    return d;
  }

  async function assignDialog(t) {
    let agents; try { agents = await api("/admin/agents"); } catch (e) { toast(e.message, "err"); return; }
    const chosen = { id: t.assigned_agent_id };
    const list = h("div", { class: "stack", role: "radiogroup", "aria-label": "Agent" });
    for (const a of agents) {
      list.appendChild(h("label", { class: "check", style: { alignItems: "flex-start", opacity: a.active ? 1 : .55 } },
        h("input", { type: "radio", name: "agent", value: a.user_id, checked: a.user_id === chosen.id, onchange: () => { chosen.id = a.user_id; } }),
        h("span", {}, h("b", a.name), a.active ? "" : " (not taking tickets)", h("div", { class: "muted small" }, (a.skills.join(", ") || "Generalist") + ". " + a.open_tickets + " of " + a.max_open + " open."))));
    }
    openDialog({ title: "Assign ticket #" + t.id, body: list, actions: [{ label: "Cancel", kind: "outline", run: ({ close }) => close() }, { label: "Assign", run: async ({ close, fail }) => {
      if (!chosen.id) return fail("Choose an agent.");
      const call = (force) => api("/tickets/" + t.id + "/assign", { method: "POST", body: JSON.stringify({ agent_id: chosen.id, force }) });
      try { await call(false); }
      catch (e) { if (e.status !== 409) throw e; if (!(await confirmDialog({ title: "This agent is at capacity", message: e.message + " Assign anyway?", confirmLabel: "Assign anyway" }))) return; await call(true); }
      close(); toast("Ticket #" + t.id + " assigned."); load(false);
    } }] });
  }

  // ---------- staff: reply box ----------
  function paintComposer(msgs) {
    const t = ticket, mine = t.assigned_agent_id === me.id, can = t.status === "escalated" && (me.role === "admin" || mine);
    const reopened = msgs.findLast(m => m.reopen_reason != null);
    const key = [t.id, can, reopened?.id].join(":");
    const turn = msgs.findLast(m => m.author_type === "customer" || m.author_type === "agent" || m.reopen_reason != null);
    const changed = turn?.id !== latestTurnId;
    latestTurnId = turn?.id;
    if (key === composerKey) {
      if (changed && draftNote) draftNote.textContent = turn?.author_type === "agent"
        ? "Agent reply recorded. Review the conversation before sending another reply."
        : "New customer reply. Review it before sending.";
      return;
    }
    draftNote = null;
    composerKey = key; composerHost.replaceChildren();
    if (t.status === "escalated" && !can) composerHost.appendChild(h("div", { style: { marginTop: "22px" } }, banner("", "lock", h("b", (t.assigned_agent_name || "Another agent") + " owns this ticket."), h("div", { class: "small" }, "Only the assigned agent or an administrator can reply."))));
    if (!can) return;
    const ta = h("textarea", { class: "textarea text", id: "reply-text", maxlength: 5000, placeholder: "Write your reply to the customer", "aria-label": "Your reply" });
    const note = h("span", { class: "small muted", role: "status" });
    draftNote = note;
    const checks = replyGuide(ta, guide);
    const count = writingCounter(ta);
    function resizeReply(event) {
      checks.refresh();
      if (!event) count.update();
      ta.style.height = "auto";
      ta.style.height = ta.scrollHeight + "px";
    }
    ta.addEventListener("input", resizeReply);
    const send = (resolve) => async (ev) => {
      const text = ta.value.trim(); if (text.length < 2) { note.className = "small err-text"; note.textContent = "Write a reply first."; ta.focus(); return; }
      // Inserting a saved reply can exceed the native typing limit.
      if (ta.value.length > ta.maxLength) { ta.focus(); return; }
      const btn = ev.currentTarget;
      if (!await checks.approve(resolve) || !ta.isConnected || btn.disabled) return;
      const controls = [...composerHost.querySelectorAll("button, select, textarea")].filter(el => !el.disabled);
      controls.forEach(el => { el.disabled = true; });
      btn.setAttribute("aria-busy", "true");
      note.textContent = resolve ? "Sending and resolving…" : "Sending reply…";
      try { await api("/tickets/" + t.id + "/reply", { method: "POST", body: JSON.stringify({ text, resolve }) });
            ta.value = ""; resizeReply(); note.textContent = ""; toast(resolve ? "Reply sent and ticket #" + t.id + " resolved." : "Reply sent on ticket #" + t.id + "."); await load(false); }
      catch (e) { note.className = "small err-text"; note.textContent = e.message; toast("Reply not sent: " + e.message, "err"); }
      finally { controls.forEach(el => { el.disabled = false; }); checks.refresh(); btn.removeAttribute("aria-busy"); }
    };
    const useDraft = (d, from) => { if (d && !d.no_answer && d.text) { ta.value = formatSteps((d.agent_text || d.text).replace(CITE, "").trim()); resizeReply(); note.className = "small muted"; note.textContent = from + " Edit it before sending."; return true; } return false; };
    const gen = h("button", { class: "btn outline sm", type: "button", onclick: async () => {
      const before = ta.value, requestedFor = latestTurnId;
      if (before.trim() && !(await confirmDialog({ title: "Replace your reply?", message: "A new draft will replace the text in the reply box.", confirmLabel: "Draft replacement" }))) return;
      gen.disabled = true; gen.setAttribute("aria-busy", "true"); note.className = "small muted"; note.replaceChildren(h("span", { class: "spinner" }), " Drafting. The local model can take up to a minute.");
      try {
        const d = await api("/tickets/" + t.id + "/draft", { method: "POST" });
        if (requestedFor !== latestTurnId) { note.textContent = "The conversation changed. Draft again to include the latest reply."; return; }
        if (ta.value !== before) { note.textContent = "Your edits were kept."; return; }
        if (!useDraft(d, "New draft from the assistant.")) note.textContent = d.reason || "The assistant found no answer in the knowledge base.";
      }
      catch (e) {
        note.className = "small err-text";
        note.textContent = e.status === 503
          ? "The local assistant is unavailable. Your text is unchanged. Insert a saved reply or write a reply here."
          : e.message;
      } finally { gen.disabled = false; gen.removeAttribute("aria-busy"); }
    } }, icon("sparkle", 15), "Draft with assistant");
    const sel = h("select", { class: "select", style: { width: "auto", minHeight: "32px", fontSize: "14px" }, "aria-label": "Insert a saved reply" }, h("option", { value: "" }, "Insert a saved reply"));
    const byId = {};
    api("/canned?ticket_id=" + t.id).then((list) => { for (const c of list) { byId[c.id] = c; sel.appendChild(h("option", { value: c.id }, c.category + ": " + c.title)); } if (!list.length) sel.firstChild.textContent = "No saved replies yet"; }).catch(() => {});
    sel.addEventListener("change", () => { const c = byId[sel.value]; if (!c) return; ta.value = ta.value.trim() ? ta.value.replace(/\s+$/, "") + "\n\n" + c.body : c.body; note.className = "small muted"; note.textContent = "Saved reply inserted. Edit it before sending."; sel.value = ""; resizeReply(); ta.focus(); });
    note.id = "reply-help";
    ta.setAttribute("aria-describedby", note.id + " " + count.el.id);
    const pin = h("button", { type: "button", class: "btn quiet sm", "aria-pressed": "false",
      title: "Keep the reply visible while reading the conversation", onclick: () => {
        const pinned = composerHost.classList.toggle("pinned");
        pin.setAttribute("aria-pressed", String(pinned));
        pin.textContent = pinned ? "Unpin" : "Pin reply";
      } }, "Pin reply");
    const expand = h("button", { type: "button", class: "btn quiet sm", "aria-expanded": "false", onclick: () => {
      const expanded = ta.classList.toggle("large-editor");
      expand.setAttribute("aria-expanded", String(expanded));
      expand.textContent = expanded ? "Compact" : "Expand";
      resizeReply();
      ta.focus();
    } }, "Expand");
    composerHost.classList.remove("pinned");
    composerHost.appendChild(h("section", { class: "composer", "aria-label": "Reply to customer" },
      h("div", { class: "editor-heading" }, h("label", { for: ta.id, class: "reply-label" }, "Reply to customer"), pin, expand), ta, count.el,
      h("div", { class: "bar reply-tools" }, sel, gen), checks.panel, note, h("div", { class: "reply-actions" },
      h("button", { class: "btn outline", onclick: send(false) }, icon("send", 15), "Send reply"), h("button", { class: "btn", onclick: send(true) }, icon("check", 15), "Send and resolve"))));
    if (turn?.author_type === "agent") {
      note.textContent = "Review the previous agent reply before drafting another.";
      return;
    }
    if (turn?.author_type === "customer") {
      note.textContent = "Review the latest customer reply before drafting.";
      return;
    }
    if (reopened) {
      note.textContent = "Review the earlier reply before drafting a new one.";
      return;
    }
    api("/tickets/" + t.id + "/drafts").then((list) => {
      if (alive && ta.isConnected && latestTurnId == null && !ta.value)
        useDraft(list[0], "The assistant's latest draft is filled in.");
    }).catch(() => {});
  }

  load(true);
  return { refresh: () => load(false), destroy: () => { alive = false; clearTimeout(pollTimer); } };
}

/* =====================================================================
   Staff desk: queue on the left, the open ticket on the right.
   ===================================================================== */
const SCOPES = [["needs", "Needs a person"], ["ai", "Answered by AI"], ["done", "Resolved"], ["all", "Everything"]];
function inScope(t, scope) {
  if (scope === "needs") return t.status === "escalated" || t.status === "open" || t.status === "processing";
  if (scope === "ai") return t.status === "resolved_by_ai"; if (scope === "done") return t.status === "resolved"; return true;
}
export async function deskView({ root, parts, go }) {
  const me = session.me;
  const state = { scope: "needs", q: "", priority: "", mine: me.role === "agent", sort: "urgent", tickets: [], selected: parts[1] ? Number(parts[1]) : null, shown: 40 };
  let detail = null, detailId = null;
  const listHost = h("div", { class: "queue", role: "group", "aria-label": "Tickets" }), summary = h("p", { class: "summary", "aria-live": "polite" });
  const results = h("span", { role: "status", class: "small muted" });
  const search = h("input", { class: "input", type: "search", placeholder: "Subject, #ID or tag", "aria-label": "Search tickets", id: "queue-search", "aria-keyshortcuts": "/" });
  const segHost = h("div", { class: "seg", role: "group", "aria-label": "Show" });
  const prio = h("select", { class: "select", "aria-label": "Priority" }, h("option", { value: "" }, "Any priority"), ...["Critical", "High", "Medium", "Low"].map((p) => h("option", { value: p }, p)));
  const sort = h("select", { class: "select", "aria-label": "Sort" }, h("option", { value: "urgent" }, "Most urgent first"), h("option", { value: "newest" }, "Newest first"));
  const mine = h("input", { type: "checkbox", checked: state.mine }); const mineLab = h("label", { class: "check small" }, mine, "Assigned to me");
  const detailHost = h("section", { class: "pane pane-detail", "aria-label": "Ticket", tabindex: "-1" });
  const desk = h("div", { class: "desk", "data-open": String(!!state.selected) },
    h("section", { class: "pane pane-list", "aria-label": "Queue" },
      h("div", { class: "list-head" }, h("div", { class: "row between" }, h("h1", "Queue"), h("button", { class: "btn quiet sm", onclick: () => load(true), "aria-label": "Refresh" }, icon("refresh", 15))), summary,
        h("div", { class: "tools" }, h("div", { class: "search" }, icon("search", 16), search, h("kbd", { "aria-hidden": "true" }, "/")), segHost, h("div", { class: "row wrap" }, prio, sort, me.role === "agent" ? mineLab : null))),
      h("div", { class: "queue-results" }, results), listHost), detailHost);
  const divider = h("div", { class: "queue-divider", role: "separator", tabindex: "0",
    "aria-label": "Queue width", "aria-orientation": "vertical", "aria-valuemin": "300",
    "aria-valuemax": "460", "aria-valuenow": "340", title: "Drag or use arrow keys. Double-click to reset." });
  desk.appendChild(divider);
  function resize(width) {
    const value = Math.round(Math.max(300, Math.min(460, width)));
    desk.style.setProperty("--queue-width", value + "px");
    divider.setAttribute("aria-valuenow", String(value));
  }
  divider.onpointerdown = e => { if (!e.button) divider.setPointerCapture(e.pointerId); };
  divider.onpointermove = e => {
    if (divider.hasPointerCapture(e.pointerId)) resize(e.clientX - desk.getBoundingClientRect().left);
  };
  divider.ondblclick = () => {
    desk.style.removeProperty("--queue-width");
    divider.setAttribute("aria-valuenow", String(desk.firstChild.offsetWidth));
  };
  divider.onkeydown = e => {
    const width = desk.firstChild.offsetWidth;
    const sizes = { ArrowLeft: width - 12, ArrowRight: width + 12, Home: 300, End: 460 };
    if (Object.hasOwn(sizes, e.key)) { e.preventDefault(); resize(sizes[e.key]); }
  };
  divider.onfocus = () => divider.setAttribute("aria-valuenow", String(desk.firstChild.offsetWidth));
  root.replaceChildren(desk);

  function counts() {
    const waiting = state.tickets.filter((t) => t.status === "escalated");
    const unassigned = waiting.filter((t) => !t.assigned_agent_id).length, risk = waiting.filter((t) => t.sla_state === "at_risk" || t.sla_state === "breached").length;
    summary.replaceChildren();
    if (!waiting.length) { summary.append("Nothing is waiting for a person. The assistant is handling new tickets."); return; }
    if (me.role === "agent") {
      const owned = waiting.filter(t => t.assigned_agent_id === me.id).length;
      summary.append(h("b", String(owned)), " assigned to you", h("br"));
    }
    summary.append(h("b", String(waiting.length)), " waiting across the team");
    if (risk) summary.append(", ", h("b", String(risk)), risk === 1 ? " near or past its deadline" : " near or past their deadline");
    if (unassigned) summary.append(", ", h("b", String(unassigned)), " not assigned yet");
    summary.append(".");
  }
  function visible() {
    const q = state.q.trim().toLowerCase();
    let list = state.tickets.filter((t) => inScope(t, state.scope) && (!state.priority || t.priority === state.priority) && (!state.mine || t.assigned_agent_id === me.id)
      && (!q || (t.tags || []).some(tag => tag.includes(q)) || t.subject.toLowerCase().includes(q) || ("#" + t.id) === q || String(t.id) === q));
    const rank = (t) => (PRIORITY_RANK[t.priority] ?? 4);
    if (state.sort === "newest") list.sort((a, b) => b.id - a.id);
    else list.sort((a, b) => (a.status === "escalated" ? 0 : 1) - (b.status === "escalated" ? 0 : 1) || rank(a) - rank(b) || (a.sla_minutes_left ?? 1e9) - (b.sla_minutes_left ?? 1e9) || b.id - a.id);
    return list;
  }
  function drawSeg() {
    segHost.replaceChildren(...SCOPES.map(([k, label]) => { const n = state.tickets.filter((t) => inScope(t, k) && (!state.mine || t.assigned_agent_id === me.id)).length;
      return h("button", { type: "button", "aria-pressed": String(state.scope === k), onclick: () => { state.scope = k; state.shown = 40; draw(); } }, label, k === "needs" || k === "ai" ? h("span", { class: "count" }, String(n)) : null); }));
  }
  function rowFor(t) {
    const s = slaText(t);
    return h("a", { class: "q-row", href: "#/queue/" + t.id, "data-priority": t.priority || "", "aria-current": state.selected === t.id ? "true" : null },
      h("div", { class: "q-line" }, h("span", { class: "q-title" }, t.subject), s && t.status === "escalated" ? h("span", { class: "tiny nowrap " + s.cls }, s.word) : null),
      h("div", { class: "q-meta" }, h("span", "#" + t.id), priorityChip(t.priority), statusTag(t.status),
        t.sentiment === "Negative" ? h("span", { class: "sent-Negative" }, "Upset") : null,
        t.status === "escalated" ? h("span", t.assigned_agent_name || "Unassigned") : null,
        (t.tags || []).map(tag => h("span", { class: "tag" }, tag)),
        t.possible_duplicate ? h("span", { class: "tag warn" }, "Possible duplicate") : null, h("span", timeAgo(t.created_at))));
  }
  function draw() {
    const active = document.activeElement;
    const scopeIndex = Array.from(segHost.children).indexOf(active);
    const ticketLink = active?.parentElement === listHost && active.getAttribute("href");
    counts(); drawSeg();
    if (scopeIndex >= 0) segHost.children[scopeIndex].focus({ preventScroll: true });
    const list = visible(), part = list.slice(0, state.shown); listHost.replaceChildren();
    const count = (part.length < list.length ? part.length + " of " : "") + list.length + (list.length === 1 ? " ticket" : " tickets");
    if (results.textContent !== count) results.textContent = count;
    if (!list.length) listHost.appendChild(emptyState(state.tickets.length ? "No tickets match" : "No tickets yet", state.tickets.length ? "Try another filter or clear the search." : "New tickets will appear here as soon as customers send them.",
      state.q || state.priority || state.mine ? h("button", { class: "btn outline sm", onclick: () => { state.q = ""; search.value = ""; state.priority = ""; prio.value = ""; state.mine = false; mine.checked = false; draw(); } }, "Clear filters") : null));
    for (const t of part) listHost.appendChild(rowFor(t));
    if (ticketLink) (Array.from(listHost.children).find(el => el.getAttribute("href") === ticketLink) || search).focus({ preventScroll: true });
    if (list.length > part.length) listHost.appendChild(h("div", { style: { padding: "14px", textAlign: "center" } }, h("button", { class: "btn outline sm", onclick: () => { state.shown += 40; draw(); } }, "Show " + Math.min(40, list.length - part.length) + " more")));
  }
  function showDetail() {
    desk.dataset.open = String(!!state.selected);
    if (!state.selected) {
      if (detail) { detail.destroy(); detailHost.replaceChildren(); }
      detail = null;
      detailId = null;
      if (!detailHost.firstChild) {
        detailHost.replaceChildren(h("div", { class: "detail-empty fan-empty" }, ticketFan(),
          emptyState("Pick a ticket", "Choose one from the queue to read the conversation and reply.")));
      }
      return;
    }
    if (detailId === state.selected) return;
    if (detail) detail.destroy(); detailId = state.selected;
    const backBtn = h("a", { class: "btn quiet sm back-link", href: "#/queue", style: { marginLeft: "-8px" } }, icon("left", 15), "Back to queue");
    detail = ticketDetail({ container: detailHost, id: state.selected, back: backBtn, onChanged: (t) => { const i = state.tickets.findIndex((x) => x.id === t.id); if (i >= 0) { state.tickets[i] = { ...state.tickets[i], ...t }; draw(); } } });
  }
  async function load(manual) {
    try { state.tickets = await api("/tickets"); draw(); showDetail(); if (manual) toast("Queue refreshed."); }
    catch (e) { listHost.replaceChildren(banner("err", "alert", e.message)); }
  }
  search.addEventListener("input", debounce(() => { state.q = search.value; state.shown = 40; draw(); }, 150));
  prio.addEventListener("change", () => { state.priority = prio.value; draw(); }); sort.addEventListener("change", () => { state.sort = sort.value; draw(); });
  mine.addEventListener("change", () => { state.mine = mine.checked; draw(); });
  const onKey = (e) => {
    if (document.activeElement?.parentElement === listHost && ["ArrowDown", "ArrowUp"].includes(e.key)) {
      e.preventDefault();
      const target = e.key === "ArrowDown" ? document.activeElement.nextElementSibling : document.activeElement.previousElementSibling;
      if (target?.matches(".q-row")) target.focus();
      return;
    }
    if (e.key !== "/" || e.defaultPrevented || e.ctrlKey || e.metaKey || e.altKey || e.isComposing) return;
    if (document.activeElement.isContentEditable || /INPUT|TEXTAREA|SELECT/.test(document.activeElement.tagName)) return;
    if (document.querySelector("dialog[open]") || !search.getClientRects().length) return;
    e.preventDefault();
    search.focus();
  };
  document.addEventListener("keydown", onKey);
  showDetail(); await load(false);
  return {
    refresh: async (info) => {
      await load(false); if (detail && !(info && info.redraw)) await detail.refresh();
    },
    onRoute: (p) => {
      const previous = state.selected;
      state.selected = p[1] ? Number(p[1]) : null;
      draw(); showDetail();
      if (state.selected) {
        detailHost.scrollTop = 0;
        if (matchMedia("(max-width: 980px)").matches) window.scrollTo(0, 0);
        detailHost.focus({ preventScroll: true });
      } else {
        (listHost.querySelector('[href="#/queue/' + previous + '"]') || search).focus();
      }
    },
    destroy: () => { document.removeEventListener("keydown", onKey); if (detail) detail.destroy(); },
  };
}
/* =====================================================================
   Customer: all my tickets, and one ticket.
   ===================================================================== */
export async function customerTicketsView({ root, go }) {
  const state = { filter: "all", tickets: [] };
  const seg = h("div", { class: "seg", role: "group", "aria-label": "Show" }), host = h("div");
  root.replaceChildren(h("div", { class: "page narrow" }, h("div", { class: "page-head" }, h("div", {}, h("h1", icon("inbox", 22), "My tickets"), h("p", { class: "lede" }, "Everything you have asked us, with the latest status.")), h("a", { class: "btn", href: "#/home" }, icon("plus", 16), "New ticket")), seg, h("div", { style: { marginTop: "14px", borderTop: "1px solid var(--rule)" } }, host)));
  function draw() {
    const focusedFilter = Array.from(seg.children).indexOf(document.activeElement);
    const focusedTicket = document.activeElement?.parentElement === host && document.activeElement.getAttribute("href");
    const query = search.value.trim().toLowerCase();
    const matches = state.tickets.filter(t => !query || t.subject.toLowerCase().includes(query) || String(t.id) === query.replace(/^#/, ""));
    const answered = t => t.status === "resolved" || t.status === "resolved_by_ai";
    const open = matches.filter(t => !answered(t));
    const list = state.filter === "open" ? open : state.filter === "done" ? matches.filter(answered) : matches;
    const label = plural(list.length, "ticket");
    if (resultCount.textContent !== label) resultCount.textContent = label;
    seg.replaceChildren(...[["all", "All", matches.length], ["open", "Waiting", open.length], ["done", "Answered", matches.length - open.length]].map(([k, l, n]) => h("button", { type: "button", "aria-pressed": String(state.filter === k), onclick: () => { state.filter = k; draw(); } }, l, h("span", { class: "count" }, String(n)))));
    if (focusedFilter >= 0) seg.children[focusedFilter].focus({ preventScroll: true });
    host.replaceChildren();
    if (!list.length) { host.appendChild(emptyState(state.tickets.length ? "Nothing here" : "No tickets yet", state.tickets.length ? "Try another filter." : "When you need help, tell us what is wrong and we will take it from there.", h("a", { class: "btn", href: "#/home" }, "Ask for help"))); return; }
    for (const t of list) host.appendChild(h("a", { class: "t-row", href: "#/tickets/" + t.id },
      h("div", { class: "row between", style: { alignItems: "baseline" } }, h("b", t.subject), statusTag(t.status)), h("div", { class: "muted small", style: { marginTop: "3px" } }, "Ticket #" + t.id + ", sent " + timeAgo(t.created_at))));
    if (focusedTicket) (Array.from(host.children).find(el => el.getAttribute("href") === focusedTicket) || seg.firstChild).focus({ preventScroll: true });
  }
  const resultCount = h("span", { class: "small muted", role: "status" });
  const search = h("input", { class: "input", type: "search", placeholder: "Search by subject or ticket number", "aria-label": "Search my tickets" });
  search.addEventListener("input", draw);
  seg.before(h("div", { class: "ticket-search" }, h("div", { class: "search" }, icon("search", 16), search), resultCount));
  async function load() { try { state.tickets = await api("/tickets/mine"); draw(); } catch (e) { host.replaceChildren(banner("err", "alert", e.message)); } }
  await load(); return { refresh: load };
}
export async function ticketPageView({ root, parts }) {
  const host = h("div"); root.replaceChildren(host);
  const back = h("a", { class: "btn quiet sm", href: "#/tickets", style: { marginLeft: "-8px" } }, icon("left", 15), "All tickets");
  const d = ticketDetail({ container: host, id: Number(parts[1]), back });
  return { refresh: () => d.refresh(), destroy: d.destroy };
}
