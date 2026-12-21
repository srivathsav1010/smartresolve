import { ticketFan, h, icon, api, session, toast, field, timeAgo, statusTag, plural, minsText, emptyState, banner } from "../core.js";

export async function homeView({ root, go }) {
  const first = (session.me.name || "").split(/\s+/)[0];
  const subject = h("input", { class: "input", id: "t-subject", maxlength: 200, autocomplete: "off", placeholder: "For example: I was charged twice" });
  const desc = h("textarea", { class: "textarea text", id: "t-desc", maxlength: 5000, style: { minHeight: "150px" }, placeholder: "Tell us what happened and what you expected. Include order numbers or error messages if you have them." });
  const counter = h("div", { class: "counter" }, "0 / 5000");
  const err = h("div", { class: "err-text", role: "alert", hidden: true });
  const submit = h("button", { class: "btn lg", type: "submit" }, icon("send", 17), "Send to support");
  desc.addEventListener("input", () => { counter.textContent = desc.value.length + " / 5000"; });
  const summary = h("p", { class: "lede", style: { marginTop: "6px" } });
  const recent = h("div", { class: "recent" }, h("div", { role: "status" }, "Loading tickets…", h("div", { class: "skel" })));
  const prompt = h("div");

  const form = h("form", { class: "ask", novalidate: true, onsubmit: async (e) => {
    e.preventDefault(); err.hidden = true;
    const s = subject.value.trim(), d = desc.value.trim();
    const bad = (m, el) => { err.textContent = m; err.hidden = false; el.focus(); };
    if (s.length < 3) return bad("Give your request a short title (at least 3 characters).", subject);
    if (d.length < 10) return bad("Describe the problem in a sentence or two (at least 10 characters).", desc);
    submit.disabled = true; submit.setAttribute("aria-busy", "true"); submit.textContent = "Sending…";
    try {
      const t = await api("/tickets", { method: "POST", body: JSON.stringify({ subject: s, description: d }) });
      toast("Ticket #" + t.id + " sent." + (t.possible_duplicate ? " It looks similar to one you sent earlier, so we will link them." : ""));
      go("tickets/" + t.id);
    } catch (ex) { bad(ex.message, subject); submit.disabled = false; submit.removeAttribute("aria-busy"); submit.replaceChildren(icon("send", 17), "Send to support"); }
  } },
    h("h2", icon("pencil", 18), "New request"), field("What is this about?", subject), field("What happened?", desc), counter, err,
    h("div", { class: "row between wrap", style: { marginTop: "10px" } }, h("span", { class: "muted small" }, "Leave out passwords, verification codes and full card numbers."), submit));

  root.replaceChildren(h("div", { class: "page support-home" },
    h("section", { class: "hero" }, h("h1", "How can we ", h("em", "help" + (first ? ", " + first : "") + "?")), h("p", { class: "lede" }, "Ask a question here. If the assistant needs help, a support agent will take over."), ticketFan()), form,
    h("section", { class: "section" }, h("div", { class: "row between wrap" }, h("h2", "Recent tickets"), h("a", { href: "#/tickets" }, "See all tickets")), summary, prompt, recent)));

  async function load() {
    try {
      const [list, mine] = await Promise.all([api("/tickets/mine"), api("/analytics/mine").catch(() => null)]);
      recent.replaceChildren();
      if (!list.length) recent.appendChild(emptyState("No tickets yet", "Your tickets and the answers to them will show up here."));
      for (const t of list.slice(0, 5)) recent.appendChild(h("a", { class: "t-row", href: "#/tickets/" + t.id }, h("div", { class: "row between", style: { alignItems: "baseline" } }, h("b", t.subject), statusTag(t.status)), h("div", { class: "muted small", style: { marginTop: "3px" } }, "Ticket #" + t.id + ", sent " + timeAgo(t.created_at))));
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
