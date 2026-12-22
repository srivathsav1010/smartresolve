import { h, icon, api, session, toast, minsText, pct, num, emptyState, banner, loadingBlock, rollFigures } from "../core.js";

const NS = "http://www.w3.org/2000/svg";
function sv(tag, attrs, parent) { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); if (parent) parent.appendChild(e); return e; }
const STATUS_LABEL = { open: "Being processed", processing: "Being processed", resolved_by_ai: "Answered by the AI", escalated: "With an agent", resolved: "Resolved by an agent" };
const REASON_LABEL = { multiple_requests: "Multiple requests", no_draft: "No usable automatic reply", follow_up: "Follow-up needed", incomplete: "Missing information", ungrounded: "Reply not fully backed by the article", priority: "Critical priority (always a person)",
  ai_unavailable: "AI model not reachable", pipeline_error: "Processing error", "score below threshold": "Confidence below the threshold" };
const SLA_LABEL = { met: ["Met on time", "var(--c-good)"], met_late: ["Met late", "var(--c-warn)"], at_risk: ["Near deadline", "var(--c-serious)"], breached: ["Past deadline", "var(--c-crit)"], running: ["On track", "var(--axis)"] };
const openTables = new Set();

const fig = (label, value, alert) => h("div", { class: "fig" + (alert ? " alert" : "") }, h("b", String(value)), h("span", label));
const figures = (...items) => h("div", { class: "figures" }, items);
function chartBox(title, sub) {
  const box = h("div", { class: "chart" });
  const expand = h("button", { class: "btn quiet sm chart-expand", "aria-label": "Expand " + title,
    onclick: async () => {
      try {
        if (document.fullscreenElement === box) await document.exitFullscreen();
        else await box.requestFullscreen();
      } catch { toast("Your browser could not expand this chart.", "err"); }
    } }, "Expand");
  expand.hidden = !document.fullscreenEnabled;
  box.addEventListener("fullscreenchange", () => {
    const action = document.fullscreenElement === box ? "Exit full screen" : "Expand";
    expand.textContent = action;
    expand.setAttribute("aria-label", action + " " + title);
  });
  box.append(h("div", { class: "row between" }, h("h3", title), expand));
  if (sub) box.appendChild(h("div", { class: "sub" }, sub));
  return box;
}
function tableView(box, id, head, rows) {
  const d = h("details", {}, h("summary", "Show as a table"));
  d.open = openTables.has(id); d.addEventListener("toggle", () => { if (d.open) openTables.add(id); else openTables.delete(id); });
  d.appendChild(h("table", {}, h("thead", {}, h("tr", head.map((x) => h("th", x)))), h("tbody", rows.map((r) => h("tr", r.map(c => h("td", String(c))))))));
  box.appendChild(d);
}
function barList(box, id, items, label, colorOf) {
  if (!items.length || items.every((i) => !i.count)) { box.appendChild(h("div", { class: "muted small" }, "No tickets in this period.")); return; }
  const max = Math.max(...items.map((i) => i.count));
  for (const i of items) {
    const lab = label(i), f = h("div", { class: "fill", style: { width: (i.count ? Math.max(1, (i.count / max) * 80) : 0) + "%", background: colorOf(i) } });
    box.appendChild(h("div", { class: "brow", title: lab + ": " + i.count }, h("span", lab), h("div", { class: "bar" }, f, h("span", { class: "val" }, String(i.count)))));
  }
  tableView(box, id, ["Item", "Tickets"], items.map((i) => [label(i), i.count]));
}
function segBar(box, id, parts) {
  const total = parts.reduce((a, p) => a + p.count, 0);
  if (!total) { box.appendChild(h("div", { class: "muted small" }, "No tickets in this period.")); return; }
  const bar = h("div", { class: "segbar", role: "img", "aria-label": parts.map((p) => p.name + " " + p.count).join(", ") }), legend = h("div", { class: "legend" });
  for (const p of parts) {
    const share = p.count / total;
    if (p.count) bar.appendChild(h("div", { class: p.darkText ? "dark-text" : "", title: p.name + ": " + p.count + " (" + Math.round(share * 100) + "%)", style: { flex: String(p.count), background: p.color } }, share >= 0.1 ? Math.round(share * 100) + "%" : ""));
    legend.appendChild(h("span", {}, h("span", { class: "sw", style: { background: p.color } }), p.name + " (" + p.count + ")"));
  }
  box.append(bar, legend); tableView(box, id, ["Outcome", "Tickets", "Share"], parts.map((p) => [p.name, p.count, Math.round((p.count / total) * 100) + "%"]));
}
function niceStep(maxV) { for (const m of [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000]) if (m * 4 >= maxV) return m; return Math.ceil(maxV / 4); }
function lineChart(box, width, days) {
  const W = Math.max(320, Math.min(880, width || 880)), narrow = W < 560, H = narrow ? 220 : 250, L = 34, R = narrow ? 14 : 78, T = 12, B = 28, iw = W - L - R, ih = H - T - B;
  const maxV = Math.max(1, ...days.map((d) => Math.max(d.created, d.resolved))), step = niceStep(maxV), top = step * 4;
  const X = (i) => L + (days.length === 1 ? iw / 2 : (i / (days.length - 1)) * iw), Y = (v) => T + ih - (v / top) * ih;
  const series = [{ key: "created", name: "Created", color: "var(--s1)" }, { key: "resolved", name: "Resolved", color: "var(--s2)" }];
  box.appendChild(h("div", { class: "legend" }, series.map((s) => h("span", {}, h("span", { class: "sw", style: { background: s.color } }), s.name))));
  const wrap = h("div", { class: "linewrap" }), svg = sv("svg", { viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": "Tickets created and resolved per day" }); wrap.appendChild(svg);
  for (let k = 0; k <= 4; k++) { const y = Y(k * step); sv("line", { x1: L, x2: W - R, y1: y, y2: y, stroke: k === 0 ? "var(--axis)" : "var(--grid)", "stroke-width": 1 }, svg); sv("text", { x: L - 6, y: y + 4, "text-anchor": "end", "font-size": 11, fill: "var(--ink-3)" }, svg).textContent = String(k * step); }
  const every = Math.max(1, Math.ceil(days.length / (narrow ? 4 : 7)));
  days.forEach((d, i) => { if (i % every === 0 || i === days.length - 1) sv("text", { x: X(i), y: H - 8, "text-anchor": "middle", "font-size": 11, fill: "var(--ink-3)" }, svg).textContent = d.date.slice(5); });
  const ends = [];
  for (const s of series) {
    sv("polyline", { points: days.map((d, i) => X(i) + "," + Y(d[s.key])).join(" "), fill: "none", stroke: s.color, "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }, svg);
    const last = days[days.length - 1]; ends.push({ s, y: Y(last[s.key]), v: last[s.key] });
    sv("circle", { cx: X(days.length - 1), cy: Y(last[s.key]), r: 4, fill: s.color, stroke: "var(--panel)", "stroke-width": 2 }, svg);
  }
  if (!narrow && Math.abs(ends[0].y - ends[1].y) >= 15) for (const e of ends) sv("text", { x: W - R + 10, y: e.y + 4, "font-size": 12, fill: "var(--ink)" }, svg).textContent = e.s.name + " " + e.v;
  const cross = sv("line", { y1: T, y2: T + ih, stroke: "var(--axis)", "stroke-width": 1, visibility: "hidden" }, svg), tip = h("div", { class: "tip", style: { display: "none" } }); wrap.appendChild(tip);
  const hit = sv("rect", { x: L, y: T, width: iw, height: ih, fill: "transparent" }, svg);
  hit.addEventListener("mousemove", (evt) => {
    const r = svg.getBoundingClientRect(), px = ((evt.clientX - r.left) / r.width) * W, i = Math.max(0, Math.min(days.length - 1, Math.round(((px - L) / iw) * (days.length - 1)))), d = days[i];
    cross.setAttribute("x1", X(i)); cross.setAttribute("x2", X(i)); cross.setAttribute("visibility", "visible");
    tip.replaceChildren(h("b", d.date), ...series.map((s) => h("div", {}, h("span", { class: "sw", style: { background: s.color } }), s.name + ": " + d[s.key])));
    tip.style.display = "block"; tip.style.left = Math.min((X(i) / W) * r.width + 12, r.width - 130) + "px"; tip.style.top = "6px";
  });
  hit.addEventListener("mouseleave", () => { cross.setAttribute("visibility", "hidden"); tip.style.display = "none"; });
  box.appendChild(wrap); tableView(box, "trend", ["Date", "Created", "Resolved"], days.map((d) => [d.date, d.created, d.resolved]));
}

function reviewPanel(review) {
  const card = (title, help, rows) => h("section", { class: "review-card" },
    h("h3", title, h("span", { class: "tag" }, String(rows.length))),
    h("p", { class: "small muted" }, help),
    h("div", { class: "review-list" }, rows.length ? rows : h("p", { class: "small" }, "No matching tickets.")));
  const link = (t, reason) => h("a", { href: "#/queue/" + t.id },
    h("b", "#" + t.id + " " + t.subject), reason ? h("span", { class: "small muted" }, reason) : null);
  const deadlines = review.deadlines.map(t => link(t, t.state === "breached"
    ? minsText(Math.ceil(Math.abs(t.minutes_left))) + " overdue" : minsText(Math.ceil(t.minutes_left)) + " left"));
  const topics = review.coverage.map(group => h("details", {},
    h("summary", group.topic + " (" + group.count + ")"), group.samples.map(t => link(t))));
  return h("section", { class: "section" }, h("h2", "Tickets to review"),
    h("div", { class: "review-grid" },
      card("First replies", "Live across the team. Overdue and approaching deadlines, earliest first.", deadlines),
      card("AI follow-up", "Selected period. Reopened or rated 1–2. Review the answer before drawing conclusions.",
        review.quality.map(t => link(t, t.reason))),
      card("Article coverage", "Selected period. Topics with at least two missing or unsupported drafts. Expand for recent examples.", topics)));
}

function feedbackPanel(data) {
  const reasons = data.reasons.map(r => h("li", h("span", r.label), h("b", String(r.count))));
  const rows = data.bands.map(b => h("tr", h("td", b.band), h("td", String(b.total)),
    h("td", String(b.observed)), h("td", pct(b.confidence)), h("td", pct(b.acceptance))));
  return h("section", { class: "section" }, h("h2", "AI answer feedback"),
    h("p", { class: "sub" }, "Tickets created in the selected period. Reopened answers and ratings of 1 or 2 count as rejected. Confirmations and ratings of 4 or 5 count as accepted unless rejected."),
    h("div", { class: "feedback-grid" },
      h("section", { class: "review-card" }, h("h3", "Why customers rejected answers"),
        h("p", { class: "small muted" }, "One estimated theme per rejected answer, based on the reopen reason or rating comment."),
        reasons.length ? h("ul", { class: "feedback-reasons" }, reasons) : h("p", "No rejected answers recorded.")),
      h("section", { class: "review-card" }, h("h3", "Confidence and acceptance"),
        h("p", { class: "small" }, data.observed + " of " + data.total + " AI answers have a clear outcome. "
          + (data.gap == null ? "Waiting for feedback." : "Weighted gap " + (data.gap * 100).toFixed(1) + " percentage points.")),
        h("div", { class: "tbl-wrap" }, h("table", { class: "tbl" },
          h("thead", {}, h("tr", ["Score band", "Answers", "Judged", "Mean score", "Accepted"].map(s => h("th", s)))),
          h("tbody", rows))),
        h("p", { class: "small muted" }, "Both percentages use judged answers only. The gap averages absolute differences by band, weighted by judged count. Customer acceptance alone cannot verify factual accuracy."))));
}

export async function insightsView({ root }) {
  const me = session.me, admin = me.role === "admin";
  const period = h("select", { class: "select", style: { width: "auto" }, "aria-label": "Period" }, ...[["7", "Last 7 days"], ["30", "Last 30 days"], ["90", "Last 90 days"], ["0", "All time"]].map(([v, l]) => h("option", { value: v, selected: v === "30" }, l)));
  const exp = admin ? h("button", { class: "btn outline", onclick: async () => {
    try {
      const res = await fetch("/admin/export/tickets.csv?days=" + period.value, { headers: { Authorization: "Bearer " + session.token } });
      if (!res.ok) throw new Error("The export failed (error " + res.status + ").");
      const url = URL.createObjectURL(await res.blob()), a = h("a", { href: url, download: "smartresolve_tickets.csv" }); document.body.appendChild(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(url), 1000); toast("Tickets exported as a CSV file.");
    } catch (e) { toast(e.message, "err"); }
  } }, icon("download", 16), "Export tickets") : null;
  const body = h("div", {}, loadingBlock(4));
  root.replaceChildren(h("div", { class: "page" }, h("div", { class: "page-head" }, h("div", {}, h("h1", icon("chart", 22), "Insights"), h("p", { class: "lede" }, "How the assistant and the team are doing.")), h("div", { class: "row wrap" }, period, exp)), body));
  let busy = false, pending = false;
  async function load() {
    if (document.fullscreenElement) return;
    if (busy) { pending = true; return; }
    busy = true;
    body.setAttribute("aria-busy", "true");
    try {
      const d = await api("/analytics/overview?days=" + period.value + "&tz=" + (-new Date().getTimezoneOffset()));
      const out = h("div"), mine = d.agents.length === 1 && me.role === "agent" ? d.agents[0] : null;
      if (mine) out.appendChild(h("section", { class: "section", style: { borderTop: 0, marginTop: 0 } }, h("h2", "Your queue right now"),
        figures(fig("open tickets assigned to you", mine.open_now), fig("near deadline", mine.at_risk_now), fig("past deadline", mine.breached_now, mine.breached_now > 0), fig("resolved by you in this period", mine.resolved), fig("your average first reply", minsText(mine.avg_first_response_min)), fig("your satisfaction average", num(mine.csat_average)))));
      out.appendChild(h("section", { class: "section", style: mine ? {} : { borderTop: 0, marginTop: 0 } }, h("h2", "Team queue right now"), h("p", { class: "sub" }, "Includes all open tickets regardless of the selected period."),
        figures(fig("waiting for a person", d.snapshot.waiting_for_a_person), fig("not assigned yet", d.snapshot.unassigned, d.snapshot.unassigned > 0), fig("near deadline", d.snapshot.at_risk_now), fig("past deadline", d.snapshot.breached_now, d.snapshot.breached_now > 0), fig("being processed by the AI", d.snapshot.being_processed))));
      out.appendChild(h("section", { class: "section" }, h("h2", "The whole team in this period"), h("p", { class: "sub" }, "Tickets created in the period you picked."),
        figures(fig("tickets", d.totals.tickets), fig("average first reply by agents", minsText(d.sla.avg_first_response_min)), fig("replied within the deadline", pct(d.sla.compliance_rate)), fig("average satisfaction (1 to 5)", num(d.csat.average)))));
      const { tickets, answered_by_ai } = d.totals;
      const { auto_resolved, reopened_after_ai_answer } = d.gate;
      out.appendChild(h("section", { class: "section" }, h("h2", "AI resolutions"),
        h("p", { class: "sub" }, "For tickets created in the selected period. Reopened tickets count toward the initial rate only."),
        figures(
          fig("initially answered by AI (" + auto_resolved + " of " + tickets + " tickets)", pct(tickets ? auto_resolved / tickets : null)),
          fig("reopened by customers (" + reopened_after_ai_answer + " of " + auto_resolved + " AI answers)", pct(d.gate.ai_answer_rejected_rate)),
          fig("still resolved by AI (" + answered_by_ai + " of " + tickets + " tickets)", pct(tickets ? answered_by_ai / tickets : null)))));
      if (d.review) out.appendChild(reviewPanel(d.review));
      if (d.feedback) out.appendChild(feedbackPanel(d.feedback));
      const trend = chartBox("Tickets created and resolved per day", "Days follow your own time zone. Resolved means answered by the AI or closed by an agent.");
      out.appendChild(h("section", { class: "section" }, trend));
      requestAnimationFrame(() => lineChart(trend, trend.clientWidth, d.per_day));
      const g = h("div", { class: "grid2" });
      const merged = {}; for (const i of d.by_status) { const l = STATUS_LABEL[i.label] || i.label; merged[l] = (merged[l] || 0) + i.count; }
      const c1 = chartBox("Where tickets stand", "By status"); barList(c1, "status", Object.entries(merged).map(([label, count]) => ({ label, count })), (i) => i.label, () => "var(--s1)");
      const c2 = chartBox("Priority", "Critical first"); barList(c2, "priority", d.by_priority, (i) => i.label, () => "var(--s1)");
      const c3 = chartBox("How tickets were handled", "The whole period in one bar");
      segBar(c3, "mix", [{ name: "Answered by the AI", count: d.totals.answered_by_ai, color: "var(--s1)" }, { name: "Resolved by an agent", count: d.totals.resolved_by_agent, color: "var(--s2)" }, { name: "With an agent", count: d.totals.with_an_agent, color: "var(--s3)" }, { name: "Being processed", count: d.totals.being_processed, color: "var(--s4)", darkText: true }]);
      const c4 = chartBox("Why the AI passed tickets to a person", "Each escalation has exactly one reason"); barList(c4, "reasons", d.gate.escalation_reasons, (i) => REASON_LABEL[i.label] || i.label, () => "var(--s1)");
      const slaItems = ["met", "met_late", "at_risk", "breached", "running"].filter((x) => d.sla.states[x]).map((x) => ({ label: x, count: d.sla.states[x] }));
      const c5 = chartBox("First reply deadline", "Tickets that needed a person"); barList(c5, "sla", slaItems, (i) => SLA_LABEL[i.label][0], (i) => SLA_LABEL[i.label][1]);
      const c6 = chartBox("Topics that needed a person", "Closest knowledge-base category"); barList(c6, "category", d.by_category, (i) => i.label, () => "var(--s1)");
      const c7 = chartBox("Customer mood", "As detected when the ticket arrived"); barList(c7, "sentiment", d.by_sentiment, (i) => i.label, () => "var(--s1)");
      g.append(c1, c2, c3, c4, c5, c6, c7); out.appendChild(h("section", { class: "section" }, g));
      if (admin) {
        const mostResolved = Math.max(1, ...d.agents.map(agent => agent.resolved));
        const rows = d.agents.map((r) => [r.name, r.open_now, r.at_risk_now, r.breached_now, r.resolved, minsText(r.avg_first_response_min), minsText(r.median_reply_min) + " (" + r.reply_samples + ")", r.csat_average === null ? "none yet" : r.csat_average + " (" + r.csat_responses + ")"]);
        out.appendChild(h("section", { class: "section" }, h("h2", "Agents"), h("p", { class: "sub" }, "Open and past-deadline counts are live. The rest cover the period."),
          h("div", { class: "tbl-wrap" }, h("table", { class: "tbl" }, h("thead", {}, h("tr", ["Agent", "Open now", "Near deadline", "Past deadline", "Resolved", "Average first reply", "Median (replies)", "Satisfaction"].map((x) => h("th", x)))), h("tbody", rows.map((r) => h("tr", r.map((c, i) => i === 4 ?
            h("td", {}, h("span", { class: "resolved-volume", style: { backgroundSize: (c / mostResolved * 100) + "% 4px" },
              title: "Resolved tickets in this period, relative to the team maximum" }, String(c))) :
            h("td", String(c))))))))));
      }
      body.replaceChildren(out);
      rollFigures(body);
    } catch (e) { body.replaceChildren(banner("err", "alert", e.message)); }
    finally {
      busy = false;
      body.setAttribute("aria-busy", "false");
      if (pending) { pending = false; load(); }
    }
  }
  period.addEventListener("change", load);
  let lastW = window.innerWidth, t = null; const onResize = () => { clearTimeout(t); t = setTimeout(() => { if (!document.fullscreenElement && window.innerWidth !== lastW) { lastW = window.innerWidth; load(); } }, 250); };
  window.addEventListener("resize", onResize);
  await load();
  return { refresh: load, destroy: () => window.removeEventListener("resize", onResize) };
}
