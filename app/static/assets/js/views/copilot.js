import { h, api, fullTime, confirmDialog, openDialog } from "../core.js";

const coverage = {
  "Account security": /secur|fraud|unauthori|compromis|password/i,
  "Duplicate payment": /charg|transaction|payment|billing/i,
  "Payment failure": /payment|declin|checkout|card/i,
  "Account access": /access|password|sign in|log in/i,
  "Subscription cancellation": /cancel|subscription|membership/i,
  "Email change": /e-?mail/i, Invoice: /invoice|receipt/i,
  "Order delivery": /track|deliver|shipment|parcel/i,
  "Product return": /return|exchange/i, Refund: /refund|reimburs|money back/i,
  "Delivery enquiry": /deliver|ship/i
};

const correction = "Remove sensitive values or requests for credentials, codes or full card numbers.";
// Immediate editor feedback. The agent reply API independently enforces this rule.
export function sensitiveReply(text) {
  const s = text.trim().replace(/\s+/g, " ").replace(/\u2019/g, "'");
  if (/\b(?:\d[ -]?){12,18}\d\b/.test(s) ||
      /\b(?:passwords?|passcodes?|otps?|pin|cvv|cvc|verification codes?|one[ -]time (?:codes?|passwords?)|security codes?)\s*(?:(?:is\b|[:=])\s*\S+|\d{3,10}\b)/i.test(s)) return true;
  const request = /\b(?:send|share|provide|tell|reply with|give|confirm|what is|what's|forward|paste|disclose|supply|need)\b[^.!?]{0,50}?\b(?:passwords?|passcodes?|otps?|pin|cvv|cvc|verification codes?|one[ -]time (?:codes?|passwords?)|security codes?|(?:full )?card number)\b(?![ -]reset\b)/gi;
  for (const match of s.matchAll(request)) {
    if (/\b(?:never|don't|do not|avoid|should not|shouldn't|won't|will not)(?: please| ever)? $/i.test(s.slice(0, match.index))) continue;
    if (/\blast (?:four|4) digits\b[^.!?]*card number$/i.test(match[0])) continue;
    return true;
  }
  return false;
}

function summaryRows(items) {
  return items.map(m => h("div", {}, h("b", m.label), h("p", m.text)));
}

export function reviewReply(text, context) {
  const warnings = [], open = [];
  const s = text.trim().replace(/\s+/g, " ").replace(/’/g, "'");
  if (!s) return { warnings, open };
  if (sensitiveReply(s)) warnings.push(correction);
  if (/\b(?:(?:we|i)(?:'ll| will) (?:issue|process|give|refund)|you(?:'ll| will) (?:receive|get) (?:a |your |the )?(?:refund|money)|refund (?:is|was|has been|will be) (?:approved|issued|processed|credited|sent|guaranteed)|(?:we |i )?guarantee(?:d)? (?:a |the )?(?:refund|resolution|delivery)|(?:resolved|fixed|refunded|delivered) (?:by|within|today|tomorrow))\b/i.test(s))
    warnings.push("Verify the promised outcome or deadline against your records.");
  if (context?.has_order && /\b(?:send|share|provide|confirm|reply with)\b[^.!?]{0,40}\border (?:number|id|reference)\b/i.test(s))
    warnings.push("An order reference is already in the conversation.");
  if (s.length < 20 || /\b(?:TODO|TBD|insert here)\b|\{\{.+?\}\}/i.test(s))
    warnings.push("Check for an unfinished reply or missing next step.");
  if (/\b(?:your fault|obviously|as i already said|you should have)\b/i.test(s))
    warnings.push("Consider replacing language that may sound dismissive.");
  if (!context) open.push("Case context unavailable. Check the conversation.");
  for (const topic of context?.topics || [])
    if (coverage[topic] && !coverage[topic].test(s)) open.push("Check coverage of " + topic.toLowerCase() + ".");
  if (context?.missing?.length) open.push("Check missing details — " + context.missing.join(", ") + ".");
  if (/\?|\b(?:investigat\w*|pending|under review|will review|needs? to review|please (?:send|reply|share|provide)|waiting for|follow up)\b/i.test(s))
    open.push("The draft suggests follow-up. Consider keeping the ticket open.");
  return { warnings, open };
}

// Edit phrasing locally. Keep the original available until the agent accepts a preview.
export function adjustTone(text, tone) {
  const body = text.trim();
  if (tone === "Empathetic") return /\b(sorry|understand|apologi[sz]e)\b/i.test(body) ? body :
    "I'm sorry for the trouble. Thank you for explaining what happened.\n\n" + body;
  if (tone === "Concise") return body.replace(/^(?:hello|hi|dear customer)[,!]?\s+/i, "")
    .replace(/^(?:thank you for (?:reaching out|contacting us)|thanks for your message)[.!]\s*/i, "")
    .replace(/\bin order to\b/gi, "to").replace(/\bat this point in time\b/gi, "now")
    .replace(/\b[Pp]lease be advised that\s+/g, "").replace(/\b[Cc]ould you please\b/g, "Please").trim() || body;
  if (tone === "Detailed") {
    const points = body.split(/(?<=[.!?])\s+(?=[A-Z])/);
    if (points.length < 2) return body;
    return points.map((p, i) => i === 0 ? p :
      (/\?$/.test(p) ? "A question for you\n" : /^(Please|Open|Select|Click|Check|Go to)\b/i.test(p) ?
        "Next step\n" : "") + p).join("\n\n");
  }
  const formal = body.replace(/\bI'm\b/g, "I am").replace(/\bcan't\b/gi, "cannot")
    .replace(/\bwe'll\b/gi, m => m[0] + "e will").replace(/^Hi\b/i, "Hello");
  return /^(hello|thank|dear)\b/i.test(formal) ? formal : "Thank you for contacting us.\n\n" + formal;
}

export function caseGuide(id) {
  const url = "/tickets/" + id + "/copilot";
  const panel = h("section", { class: "case-guide" });
  let context, version = 0, key, listener;
  async function update(ticket, messages) {
    const next = [ticket.status, ticket.assigned_agent_id, messages.at(-1)?.id].join("/");
    if (key === next) return;
    key = next;
    const request = ++version;
    context = null;
    listener?.();
    panel.replaceChildren(h("p", { class: "small muted" }, "Checking conversation…"));
    try {
      const data = await api(url);
      if (request !== version) return;
      context = data;
      listener?.();
      const result = h("div", { class: "brief", role: "status" });
      const summarize = h("button", { type: "button", class: "btn sm outline", onclick: async () => {
        summarize.disabled = true;
        result.textContent = "Selecting key messages…";
        try {
          const info = await api(url + "/summary", { method: "POST" });
          result.replaceChildren(h("p", { class: "small muted" }, info.source),
            ...summaryRows(info.items));
        } catch (e) { result.textContent = e.message; }
        finally { summarize.disabled = false; }
      } }, "Summarize conversation");
      panel.replaceChildren(h("strong", data.closed ? "Resolution summary" : "Agent copilot"), h("p", data.summary),
        h("div", { class: "row wrap" }, data.facts.map(f => h("span", { class: "tag" }, f))),
        data.closed ? h("div", { class: "brief" }, summaryRows(data.summary_items)) : h("div", {},
          h("h3", "Suggested next steps"), h("ul", data.actions.map(a => h("li", a))),
          data.question ? h("p", {}, h("b", "Suggested follow-up "), data.question) : "",
          summarize, result
        ), h("details", {}, h("summary", "Timeline (" + data.timeline.length + ")"),
          h("ol", data.timeline.map(e => h("li", {}, h("time", fullTime(e.at)), e.label)))));
    } catch (e) {
      if (request === version) { key = null; panel.textContent = "Copilot unavailable. " + e.message; }
    }
  }
  return { panel, update, get: () => context, listen(fn) { listener = fn; } };
}

export function replyGuide(ta, guide) {
  const status = h("div", { class: "draft-check small", role: "status" });
  const tone = h("select", { class: "select", "aria-label": "Reply tone" },
    ["Professional", "Empathetic", "Concise", "Detailed"].map(t => h("option", t)));
  const preview = h("button", { class: "btn outline sm", type: "button", onclick: () => {
    const original = ta.value;
    const revised = adjustTone(original, tone.value);
    openDialog({ title: tone.value + " preview", body: h("div", {},
      h("p", { class: "small muted" }, revised === original.trim() ? "No wording changes suggested." :
        "Check the wording before applying. This only edits your draft."),
      h("p", { class: "tone-preview" }, revised)),
      actions: [{ label: "Cancel", kind: "outline", run: ({ close }) => close() },
        { label: "Apply to draft", run: ({ close, fail }) => {
          if (!ta.isConnected || ta.value !== original) return fail("The draft changed. Preview it again.");
          if (revised.length > ta.maxLength) return fail("Shorten the draft first.");
          ta.value = revised; ta.dispatchEvent(new Event("input")); close(); ta.focus();
        } }] });
  } }, "Preview tone");
  const follow = h("button", { class: "btn outline sm", type: "button", onclick: () => {
    const q = guide.get()?.question;
    if (!q || ta.value.includes(q)) return;
    ta.value = [ta.value.trimEnd(), q].filter(Boolean).join("\n\n");
    ta.dispatchEvent(new Event("input")); ta.focus();
  } }, "Add follow-up");
  function refresh() {
    const context = guide.get(), q = context?.question;
    follow.hidden = !q || ta.value.includes(q);
    follow.title = q || "";
    preview.disabled = !ta.value.trim();
    const { warnings, open } = reviewReply(ta.value, context);
    status.replaceChildren();
    if (!ta.value.trim()) return;
    if (warnings.length) status.append(h("strong", warnings.includes(correction) ? "Correction required" : "Before sending"), h("ul", warnings.map(w => h("li", w))));
    if (open.length) status.append(h("strong", "Before resolving"), h("ul", open.map(w => h("li", w))));
    if (!warnings.length && !open.length) status.append("No issues flagged by local checks. Verify the details before sending.");
  }
  guide.listen(refresh);
  refresh();
  const panel = h("div", { class: "reply-guide" }, h("div", { class: "row wrap" }, tone, preview, follow), status);
  async function approve(resolve) {
    const original = ta.value, context = guide.get();
    const { warnings, open } = reviewReply(original, context);
    if (warnings.includes(correction)) {
      openDialog({ title: "Correction required", body: h("p", correction),
        actions: [{ label: "Edit reply", run: ({ close }) => close() }],
        onClose: () => ta.focus() });
      return false;
    }
    const concerns = resolve ? [...warnings, ...open] : warnings;
    if (!concerns.length) return true;
    const ok = await confirmDialog({ title: resolve ? "Review before resolving" : "Review before sending",
      message: concerns.join(" "), confirmLabel: resolve ? "Send and resolve anyway" : "Send anyway" });
    return ok && ta.isConnected && original === ta.value && context === guide.get();
  }
  return { panel, refresh, approve };
}
