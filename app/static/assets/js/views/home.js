import { writingCounter, ticketFan, h, icon, api, session, toast, field, timeAgo, statusTag, plural, minsText, emptyState, banner } from "../core.js";

// Optional prompts run in the browser. No draft text leaves the form while typing.
export function clarification(subject, description) {
  const text = (subject + " " + description).toLowerCase().replace(/\s+/g, " ");
  if (/\b(?:hacked|stolen|fraud|unauthori[sz]ed|compromised)\b/.test(text)) return "";
  if (/\b(?:charged twice|double charge|duplicate (?:payment|charge)|billed twice)\b/.test(text)) {
    if (!/\b(?:pending|posted|complete[d]?|settled|reversed)\b/.test(text))
      return "Do both charges show as completed, or is one still pending?";
  } else if (/\b(?:crash(?:es|ed|ing)?|app (?:freezes|closes))\b/.test(text)) {
    if (!/\b(?:android|iphone|ios|windows|macos|linux|ipad)\b/.test(text))
      return "Which device and operating system are you using?";
  } else if (/\b(?:delivery|shipping|ship|deliver)\b/.test(text)
             && !/\b(?:order|late|delayed|missing|to [a-z]+|from [a-z]+)\b/.test(text)) {
    return "Which country or region are you asking about? Leave out your street address.";
  }
  return "";
}

export async function homeView({ root, go }) {
  const first = (session.me.name || "").split(/\s+/)[0];
  const subject = h("input", { class: "input", id: "t-subject", maxlength: 200, autocomplete: "off", placeholder: "For example: I was charged twice" });
  const desc = h("textarea", { class: "textarea text", id: "t-desc", maxlength: 5000, style: { minHeight: "150px" }, placeholder: "Tell us what happened and what you expected. Include order numbers or error messages if you have them." });
  const counter = writingCounter(desc, true).el;
  const hint = h("div", { id: "request-hint", role: "status", class: "small muted", hidden: true });
  desc.setAttribute("aria-describedby", counter.id + " request-hint");
  for (const input of [subject, desc]) input.addEventListener("input", () => {
    const question = clarification(subject.value, desc.value);
    const text = question ? "Optional detail — " + question : "";
    if (hint.textContent !== text) hint.textContent = text;
    hint.hidden = !question;
  });
  const err = h("div", { class: "err-text", id: "request-error", role: "alert", hidden: true });
  const submit = h("button", { class: "btn lg", type: "submit" }, icon("send", 17), "Send to support");
  function clearValidation() {
    for (const input of [subject, desc]) {
      input.removeAttribute("aria-invalid");
      input.removeAttribute("aria-errormessage");
    }
    err.hidden = true;
  }
  for (const [input, min] of [[subject, 3], [desc, 10]]) {
    input.addEventListener("input", () => {
      if (input.hasAttribute("aria-invalid") && input.value.trim().length >= min) clearValidation();
    });
  }
  const hour = new Date().getHours();
  const greeting = hour < 12 ? "Good morning" : hour < 18 ? "Good afternoon" : "Good evening";
  let active = "All";
  const filters = h("div", { class: "home-filters", role: "group", "aria-label": "Filter recent tickets" });
  const summary = h("p", { class: "lede", style: { marginTop: "6px" } });
  const recent = h("div", { class: "recent" }, h("div", { role: "status" }, "Loading tickets…", h("div", { class: "skel" })));
  const prompt = h("div");

  const form = h("form", { class: "ask", novalidate: true, onsubmit: async (e) => {
    e.preventDefault(); clearValidation();
    const s = subject.value.trim(), d = desc.value.trim();
    const bad = (m, el) => {
      err.textContent = m; err.hidden = false;
      el.setAttribute("aria-invalid", "true");
      el.setAttribute("aria-errormessage", err.id);
      el.focus();
    };
    if (s.length < 3) return bad("Give your request a short title (at least 3 characters).", subject);
    if (d.length < 10) return bad("Describe the problem in a sentence or two (at least 10 characters).", desc);
    submit.disabled = true; submit.setAttribute("aria-busy", "true"); submit.textContent = "Sending…";
    try {
      const t = await api("/tickets", { method: "POST", body: JSON.stringify({ subject: s, description: d }) });
      toast("Ticket #" + t.id + " sent." + (t.possible_duplicate ? " It looks similar to one you sent earlier, so we will link them." : ""), "success");
      go("tickets/" + t.id);
    } catch (ex) { err.textContent = ex.message; err.hidden = false; submit.disabled = false; submit.removeAttribute("aria-busy"); submit.replaceChildren(icon("send", 17), "Send to support"); }
  } },
    h("h2", icon("pencil", 18), "New request"), field("What is this about?", subject), field("What happened?", desc), counter, hint, err,
    h("div", { class: "row between wrap", style: { marginTop: "10px" } }, h("span", { class: "muted small" }, "Leave out passwords, verification codes and full card numbers."), submit));

  root.replaceChildren(h("div", { class: "page support-home" },
    h("section", { class: "hero" }, h("p", { class: "greeting" }, greeting + (first ? ", " + first : "")), h("h1", "How can we ", h("em", "help?")), h("p", { class: "lede" }, "Ask a question here. If the assistant needs help, a support agent will take over."), ticketFan()), form,
    h("section", { class: "section" }, h("div", { class: "row between wrap" }, h("h2", "Recent tickets"), h("a", { href: "#/tickets" }, "See all tickets")), summary, filters, prompt, recent)));

  async function load() {
    try {
      const [list, mine] = await Promise.all([api("/tickets/mine"), api("/analytics/mine").catch(() => null)]);
      const done = list.filter(t => ["resolved", "resolved_by_ai"].includes(t.status));
      const sets = { All: list, Open: list.filter(t => !["resolved", "resolved_by_ai"].includes(t.status)), Answered: done };
      const renderRecent = () => {
        for (const button of filters.children) button.setAttribute("aria-pressed", String(active === button.dataset.filter));
        recent.replaceChildren();
        if (!sets[active].length) recent.appendChild(emptyState(list.length ? "No " + active.toLowerCase() + " tickets" : "No tickets yet",
          list.length ? "Select All to see your other requests." : "Your first request will appear here after you send it."));
        for (const t of sets[active].slice(0, 5)) recent.appendChild(h("a", { class: "t-row", href: "#/tickets/" + t.id, title: t.description?.slice(0, 240) }, h("div", { class: "row between", style: { alignItems: "baseline" } }, h("b", t.subject), statusTag(t.status)), h("div", { class: "muted small", style: { marginTop: "3px" } }, "Ticket #" + t.id + ", sent " + timeAgo(t.created_at))));
      };
      const focused = filters.contains(document.activeElement);
      const previous = document.activeElement?.dataset?.filter;
      filters.replaceChildren(...Object.entries(sets).map(([name, tickets]) =>
        h("button", { type: "button", dataset: { filter: name }, onclick: () => { active = name; renderRecent(); } },
          name, h("b", String(tickets.length)))));
      if (focused) Array.from(filters.children).find(b => b.dataset.filter === previous)?.focus({ preventScroll: true });
      renderRecent();
      summary.textContent = "";
      if (mine && mine.tickets) {
        const bits = [];
        if (mine.answered_by_ai) bits.push(mine.answered_by_ai + " answered by the assistant");
        if (mine.resolved_by_agent) bits.push(mine.resolved_by_agent + " resolved by an agent");
        if (mine.waiting_for_agent) bits.push(mine.waiting_for_agent + " waiting for an agent");
        summary.textContent = "You have " + plural(mine.tickets, "ticket") + (bits.length ? ": " + bits.join(", ") : "") + "." + (mine.avg_first_reply_min !== null && mine.avg_first_reply_min !== undefined ? (mine.avg_first_reply_min < 1 ? " Agents usually reply in under a minute." : " Agents usually reply in about " + minsText(mine.avg_first_reply_min) + ".") : "");
        prompt.replaceChildren(mine.awaiting_your_rating ? h("div", { style: { marginTop: "14px" } }, banner("", "heart", h("b", plural(mine.awaiting_your_rating, "answer") + " waiting for your rating."), h("div", { class: "small" }, "Open a resolved ticket and tell us how we did. It takes ten seconds."))) : "");
      }
    } catch (e) { recent.replaceChildren(banner("err", "alert", e.message)); }
  }
  await load();
  return { refresh: load };
}
