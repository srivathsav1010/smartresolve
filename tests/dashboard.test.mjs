// Run with node --test tests/dashboard.test.mjs. No browser, network or database.
import test from "node:test";
import assert from "node:assert/strict";

class Element {
  children = [];
  style = {};
  dataset = {};
  append(...items) { this.children.push(...items); }
  appendChild(item) { this.append(item); return item; }
  replaceChildren(...items) { this.children = items; }
  setAttribute(k, v) { this[k] = v; }
  events = {};
  addEventListener(name, fn) { this.events[name] = fn; }
  focus() {}
  get visibleText() { return this.hidden ? "" : this.children.map(c => c.visibleText ?? c).join(""); }
  get lastChild() { return this.children.at(-1); }
  get textContent() { return this.children.map(c => c.textContent ?? c).join(""); }
  set textContent(value) { this.replaceChildren(value); }
  all() { return [this, ...this.children.flatMap(c => c instanceof Element ? c.all() : [])]; }
}
globalThis.window = { addEventListener() {}, removeEventListener() {} };
globalThis.Node = Element;
globalThis.document = {
  createElement: () => new Element(), createElementNS: () => new Element(),
  createTextNode: text => text, addEventListener() {}, removeEventListener() {},
};
globalThis.requestAnimationFrame = () => {};
const { clarification } = await import("../app/static/assets/js/views/home.js");
const { session, scorePercent, api } = await import("../app/static/assets/js/core.js");

test("workspace check can read the authenticated role before persisting a session", async () => {
  const original = globalThis.fetch;
  try {
    globalThis.fetch = async (path, options) => {
      assert.equal(path, "/auth/me");
      assert.equal(options.headers.Authorization, "Bearer test-login");
      return { ok: true, json: async () => ({ role: "agent" }) };
    };
    const profile = await api("/auth/me", { headers: { Authorization: "Bearer test-login" } });
    assert.equal(profile.role, "agent");
    assert.equal(session.token, null);
  } finally {
    globalThis.fetch = original;
  }
});
const { kbView, satisfactionView, auditSummary } = await import("../app/static/assets/js/views/admin.js");
const { insightsView } = await import("../app/static/assets/js/views/insights.js");
const { deskView, formatSteps } = await import("../app/static/assets/js/views/tickets.js");

test("number only leading steps and preserve policy details", () => {
  const text = "Open your profile. Enter the new address. Your history stays attached.";
  const formatted = "1. Open your profile.\n2. Enter the new address.\n\nYour history stays attached.";
  assert.equal(formatSteps(text), formatted);
  assert.equal(formatSteps(formatted), formatted);
  assert.equal(formatSteps("Refunds take 5 days. Check your email."), "Refunds take 5 days. Check your email.");
});

test("decision scores retain precision and distinguish zero from missing", () => {
  assert.deepEqual([.9111, .7, 1, 0, null].map(scorePercent), ["91.11%", "70%", "100%", "0%", "none"]);
});

async function render(view, data, role = "admin") {
  const root = new Element();
  session.me = { role, id: 2 };
  globalThis.fetch = async () => ({ ok: true, json: async () => data });
  await view({ root, parts: ["queue"] });
  return root;
}

async function knowledgeBase() {
  const root = await render(kbView, [{ id: 1, title: "Billing help", created_at: "2026-01-01" }], "agent");
  const field = root.all().find(n => n.type === "search");
  const form = root.all().find(n => n.events.submit);
  const reset = root.all().find(n => n.textContent === "Show all articles");
  return { root, reset, type(value) { field.value = value; field.events.input(); },
    submit() { return form.events.submit({ preventDefault() {} }); } };
}

test("question matches replace the title filter and clear on reset", async () => {
  const { root, reset, type, submit } = await knowledgeBase();
  type("How do I activate my membership?");
  assert.match(root.visibleText, /No matching title/);
  globalThis.fetch = async () => ({ ok: true, json: async () => [
    { id: 2, title: "Student membership", score: 0.7068, snippet: "Open settings." }
  ] });
  await submit();
  assert.match(root.visibleText, /Student membership/);
  assert.match(root.visibleText, /match 70.68%/);
  assert.doesNotMatch(root.visibleText, /No matching title/);
  reset.events.click();
  assert.match(root.visibleText, /Billing help/);
  assert.doesNotMatch(root.visibleText, /Best matches/);
});

test("a delayed response cannot overwrite newer results or a cleared search", async () => {
  const { root, type, submit } = await knowledgeBase();
  let finish;
  globalThis.fetch = () => new Promise(resolve => { finish = resolve; });
  type("old question");
  const pending = submit();
  type("new question");
  globalThis.fetch = async () => ({ ok: true, json: async () => [] });
  await submit();
  finish({ ok: true, json: async () => [{ title: "Old result", snippet: "Old" }] });
  await pending;
  assert.match(root.visibleText, /No article matched/);
  assert.doesNotMatch(root.visibleText, /Old result/);
  type("");
  assert.match(root.visibleText, /Billing help/);
  assert.doesNotMatch(root.visibleText, /No article matched/);
});

test("personal queue and team counts stay distinct", async () => {
  const tickets = [2, 3, 3].map((assigned_agent_id, id) =>
    ({ id, status: "escalated", assigned_agent_id, subject: "Demo", priority: "High" }));
  const root = await render(deskView, tickets, "agent");
  assert.match(root.textContent, /1 assigned to you/);
  assert.match(root.textContent, /3 waiting across the team/);
  assert.ok(root.all().some(el => el.role === "status" && el.textContent === "1 ticket"));
  const link = root.all().find(el => el.href === "#/queue/0");
  assert.ok(link);
  assert.equal(link.role, undefined, "Keep the ticket's native link semantics");
});

test("human ratings include administrators and empty bars have no width", async () => {
  const root = await render(satisfactionView, {
    responses: 2, average: 4, ai_average: null, ai_responses: 0, human_average: 4,
    human_responses: 2, distribution: [0, 0, 0, 1, 0, 1], per_agent: [],
  });
  assert.match(root.textContent, /Agent and admin replies · 2 ratings/);
  assert.deepEqual(root.all().filter(n => n.className === "fill").map(n => n.style.width),
    ["80%", "0%", "80%", "0%", "0%"]);
  const toggle = root.all().find(n => n.textContent === "Show percentages");
  toggle.events.click();
  const values = () => root.all().filter(n => n.className === "val").map(n => n.textContent);
  assert.deepEqual(values(), ["50%", "0%", "50%", "0%", "0%"]);
  toggle.events.click();
  assert.deepEqual(values(), ["1", "0", "1", "0", "0"]);
});

test("switching article layouts preserves a filtered title", async () => {
  const { root, type } = await knowledgeBase();
  type("bill");
  const toggle = root.all().find(n => n.textContent === "Card view");
  toggle.events.click();
  assert.match(root.visibleText, /Billing help/);
  assert.ok(root.all().some(n => n.className === "kb-cards"));
  toggle.events.click();
  assert.match(root.visibleText, /Card view/);
});

test("initial AI answers, reopenings and current resolutions use explicit denominators", async () => {
  const data = {
    agents: [], snapshot: {}, totals: { tickets: 50, answered_by_ai: 10, with_an_agent: 37, resolved_by_agent: 3, being_processed: 0 },
    gate: { auto_resolved: 12, reopened_after_ai_answer: 2, ai_answer_rejected_rate: 2 / 12, escalation_reasons: [] },
    sla: { states: {} }, csat: {}, by_status: [], by_priority: [], by_category: [], by_sentiment: [],
  };
  const { textContent } = await render(insightsView, data);
  assert.match(textContent, /24%initially answered by AI \(12 of 50 tickets\)/);
  assert.match(textContent, /17%reopened by customers \(2 of 12 AI answers\)/);
  assert.match(textContent, /20%still resolved by AI \(10 of 50 tickets\)/);
});

test("audit summaries support JSON, older entries and unknown formats", () => {
  const summary = (action, detail) => auditSummary({ action, detail }, id => "Agent " + id);
  assert.equal(summary("csat_submitted", '{"ticket_id":49,"rating":3}'), "Ticket #49 received a rating of 3/5.");
  assert.equal(summary("tickets_exported", "days=0"), "All time");
  assert.equal(summary("ticket_created", "ticket_id=50"), "Ticket #50");
  assert.equal(summary("unknown", "older note"), "older note");
});

test("optional prompts stop after details are provided and skip urgent requests", () => {
  assert.match(clarification("Charged twice", ""), /pending/);
  assert.equal(clarification("Duplicate payment", "Both completed"), "");
  assert.equal(clarification("Charged twice", "Account hacked"), "");
  assert.match(clarification("App crashes", ""), /device/);
  assert.equal(clarification("App crashes", "Android"), "");
  assert.match(clarification("Shipping fees", ""), /region/);
  assert.equal(clarification("Delivery to Mars", ""), "");
});
