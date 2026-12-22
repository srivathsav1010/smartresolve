"""Evaluate SmartResolve on ANY labelled ticket file.

    python -m app.eval.run                         (uses eval/tickets_labelled.csv)
    python -m app.eval.run --csv my_tickets.csv    (your own tickets)
    python -m app.eval.run --skip-gate             (priority, sentiment, duplicates only; no model needed)
    python -m app.eval.run --gate-limit 10         (only the first 10 gate tickets; each takes up to a minute)

CSV columns: id, subject, description, priority (Low/Medium/High/Critical), sentiment (Positive/Neutral/Negative),
dup_group (same text = same problem; leave blank for unique), gate_expect ("answer" = the KB should answer it,
"escalate" = a human must handle it; blank = skip). Any column may be blank; that part is then skipped.
Output: data/eval/report.md, results.json, gate_replies.csv. Nothing here changes your tickets or database."""
import argparse
import csv
import itertools
import json
import os
import time
from pathlib import Path

import numpy as np

from app.ai.intents import analyze
from app.ai.labels import PRIORITIES, SENTIMENTS
from app.eval import metrics as M

ROOT = Path(__file__).resolve().parents[2]
SWEEP = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85]


def load(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = [{k.strip(): (v or "").strip() for k, v in r.items() if k} for r in csv.DictReader(f)]
    for r in rows:
        r["priority"] = r.get("priority", "").capitalize()
        r["sentiment"] = r.get("sentiment", "").capitalize()
        r["gate_expect"] = r.get("gate_expect", "").lower()
    bad = [r for r in rows if r["priority"] and r["priority"] not in PRIORITIES or r["sentiment"] and r["sentiment"] not in SENTIMENTS
           or r["gate_expect"] not in ("", "answer", "escalate")]
    if bad:
        raise SystemExit(f"Row id={bad[0].get('id')}: unknown priority/sentiment/gate_expect value. Allowed: {PRIORITIES}, {SENTIMENTS}, answer|escalate")
    return rows


def eval_triage(rows):
    from app.ai.priority import RulePriority
    from app.ai.triage import triage_ticket

    res = []
    rules = RulePriority()
    high_review = []
    for r in rows:
        t = triage_ticket(r["subject"], r["description"])
        if r["priority"] and t.final_priority == "High":
            # The hybrid engine reports "model" even when rules independently agree.
            text = f"{r['subject'].strip()}. {r['description'].strip()}"
            high_review.append({
                "id": r["id"], "expected": r["priority"],
                "source": "sentiment" if t.priority_raised else t.priority_decided_by,
                "base_confidence": round(float(t.priority_confidence), 4),
                "high_rule": rules.predict(text)[0] == "High",
            })
        res.append({"id": r["id"], "subject": r["subject"], "true_priority": r["priority"], "pred_priority": t.final_priority,
                    "base_priority": t.base_priority, "decided_by": t.priority_decided_by, "true_sentiment": r["sentiment"],
                    "pred_sentiment": t.sentiment, "sent_conf": float(t.sentiment_confidence), "engines": (t.priority_engine, t.sentiment_engine)})
    out = {"engines": {"priority": res[0]["engines"][0], "sentiment": res[0]["engines"][1]} if res else {}}
    pr = [x for x in res if x["true_priority"]]
    if pr:
        yt, yp = [x["true_priority"] for x in pr], [x["pred_priority"] for x in pr]
        st = M.per_class(yt, yp, PRIORITIES)
        ok = sum(a == b for a, b in zip(yt, yp))
        out["priority"] = {"n": len(pr), "accuracy": ok / len(pr), "ci95": M.wilson(ok, len(pr)), "macro_f1": M.macro_f1(st),
                           "high_review": high_review,
                           "within_one_level": M.within_one(yt, yp, PRIORITIES), "per_class": st,
                           "confusion": M.confusion(yt, yp, PRIORITIES),
                           "critical_missed": sum(t == "Critical" and p != "Critical" for t, p in zip(yt, yp)),
                           "critical_total": yt.count("Critical"),
                           "wrong": [x for x in pr if x["true_priority"] != x["pred_priority"]]}
    se = [x for x in res if x["true_sentiment"]]
    if se:
        yt, yp = [x["true_sentiment"] for x in se], [x["pred_sentiment"] for x in se]
        st = M.per_class(yt, yp, SENTIMENTS)
        ok = sum(a == b for a, b in zip(yt, yp))
        out["sentiment"] = {"n": len(se), "accuracy": ok / len(se), "ci95": M.wilson(ok, len(se)), "macro_f1": M.macro_f1(st),
                            "per_class": st, "confusion": M.confusion(yt, yp, SENTIMENTS),
                            "wrong": [x for x in se if x["true_sentiment"] != x["pred_sentiment"]]}
    labelled = [x for x in res if x["true_sentiment"] and x["true_priority"]]
    if len(labelled) >= 10:
        out["sentiment_cutoff"] = sentiment_cutoff_analysis(labelled)
    return out


CUTOFFS = [0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98]


def _with_cutoff(x, c):
    from app.ai.labels import raise_priority
    from app.config import NEGATIVE_RAISE_CAP

    neg = x["pred_sentiment"] == "Negative" and x["sent_conf"] >= c
    sent = "Negative" if neg else ("Neutral" if x["pred_sentiment"] == "Negative" else x["pred_sentiment"])
    prio = raise_priority(x["base_priority"], cap=NEGATIVE_RAISE_CAP) if neg else x["base_priority"]
    return sent, prio


def _score(items, c):
    sent_ok = prio_ok = 0
    for x in items:
        sent, prio = _with_cutoff(x, c)
        sent_ok += sent == x["true_sentiment"]
        prio_ok += prio == x["true_priority"]
    n = len(items) or 1
    return {"cutoff": c, "sentiment_accuracy": sent_ok / n, "priority_accuracy": prio_ok / n}


def sentiment_cutoff_analysis(items):
    """DIAGNOSTIC ONLY (nothing is changed). 'What if a ticket counted as Negative only when the sentiment model is at
    least c sure?' The cutoff is chosen on one half of the tickets and checked on the other half, so a lucky pick on a small
    file is not mistaken for an improvement. Cutoff 0.0 = today's behaviour."""
    train, test = items[0::2], items[1::2]
    table = [_score(items, c) for c in CUTOFFS]
    best = max(CUTOFFS, key=lambda c: (_score(train, c)["priority_accuracy"], -c))
    neg_true = [x["sent_conf"] for x in items if x["true_sentiment"] == "Negative" and x["pred_sentiment"] == "Negative"]
    neg_false = [x["sent_conf"] for x in items if x["true_sentiment"] != "Negative" and x["pred_sentiment"] == "Negative"]
    avg = lambda v: sum(v) / len(v) if v else None  # noqa: E731
    return {"table": table, "chosen_on_first_half": best, "n_train": len(train), "n_test": len(test),
            "test_at_today": _score(test, 0.0), "test_at_chosen": _score(test, best),
            "avg_conf_true_negative": avg(neg_true), "avg_conf_false_negative": avg(neg_false),
            "n_false_negative": len(neg_false)}


def eval_duplicates(rows):
    from app.ai.duplicates import threshold_for, ticket_text
    from app.ai.embeddings import get_embedder

    grouped = [r for r in rows]
    if not any(r.get("dup_group") for r in grouped) or len(grouped) < 3:
        return None
    emb = get_embedder()
    vecs = emb.encode([ticket_text(r["subject"], r["description"]) for r in grouped])
    scores, truth, pairs = [], [], []
    for i, j in itertools.combinations(range(len(grouped)), 2):
        s = float(np.dot(vecs[i], vecs[j]))
        d = bool(grouped[i].get("dup_group")) and grouped[i]["dup_group"] == grouped[j]["dup_group"]
        scores.append(s), truth.append(d), pairs.append((grouped[i], grouped[j], s, d))
    thr = threshold_for(emb)
    at = M.pair_metrics(scores, truth, thr)
    sweep = [M.pair_metrics(scores, truth, t) for t in SWEEP]
    return {"engine": emb.kind, "configured_threshold": thr, "n_pairs": len(scores), "n_true_duplicate_pairs": sum(truth),
            "at_threshold": at, "sweep": sweep,
            "missed": [(a["id"], b["id"], round(s, 3)) for a, b, s, d in pairs if d and s < thr],
            "false_alarms": [(a["id"], b["id"], round(s, 3)) for a, b, s, d in pairs if not d and s >= thr]}


def eval_gate(rows, limit, kb_path):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from app import models  # noqa: F401
    from app.ai.llm import get_llm
    from app.database import Base

    status = get_llm().status()
    if not (status["reachable"] and status["installed"]):
        return {"skipped": f"The model is not available ({status}). Start Ollama and run again."}
    todo = [r for r in rows if r["gate_expect"]][: limit or None]
    if not todo:
        return None
    eng = create_engine("sqlite://")
    try:
        Base.metadata.create_all(eng)
        with sessionmaker(bind=eng)() as db:
            return _evaluate_replies(db, todo, kb_path)
    finally:
        eng.dispose()


def _evaluate_replies(db, todo, kb_path):
    from app import models
    from app.ai import gate
    from app.ai.embeddings import get_embedder
    from app.ai.grounding import groundedness
    from app.ai.llm import LLMUnavailable, get_llm
    from app.ai.rag import draft_reply
    from app.ai.triage import triage_ticket
    from app.kb import store

    articles = json.loads(Path(kb_path).read_text(encoding="utf-8"))
    store.add_articles(db, articles, source="eval")
    emb = get_embedder()
    out = []
    for n, r in enumerate(todo, 1):
        t0 = time.time()
        tri = triage_ticket(r["subject"], r["description"])
        try:
            draft = draft_reply(db, r["subject"], r["description"])
        except LLMUnavailable as exc:
            return {"skipped": f"The model stopped answering after {n - 1} tickets: {exc}"}
        g, details, arts = 0.0, [], []
        if draft.text:
            arts = [a for a in (db.get(models.KBArticle, s["id"]) for s in draft.sources) if a is not None]
            g, details = groundedness(draft.text, arts, emb, ticket_text=f"{r['subject']} {r['description']}")
        d = gate.decide(top_score=draft.top_score, embedder_kind=emb.kind, priority_confidence=tri.priority_confidence,
                        final_priority=tri.final_priority, sentiment=tri.raw_sentiment, sentiment_confidence=tri.raw_sentiment_confidence,
                        grounding=g, has_draft=bool(draft.text and not draft.no_answer), draft_reason=draft.reason,
                        multiple_requests=analyze(r["subject"], r["description"])["multiple"],
                        reply=draft.text, primary_article=arts[0].content if arts else "")
        out.append({"id": r["id"], "subject": r["subject"], "expect": r["gate_expect"], "decision": d.decision,
                    "override": d.override, "score": round(d.score, 3), "grounding": round(g, 3), "priority": tri.final_priority,
                    "reply": draft.text if d.decision == gate.AUTO_RESOLVE else "", "seconds": round(time.time() - t0, 1)})
        print(f"  gate {n}/{len(todo)}  #{r['id']}  expected {r['gate_expect']:<8} -> {d.decision} {d.override}", flush=True)
    return {"model": get_llm().model, "kb_articles": len(articles), "kb_file": str(kb_path), "metrics": M.gate_metrics(out), "rows": out}


def fallback_engines(tri, dup) -> list[str]:
    eng, out = tri.get("engines", {}), []
    if eng.get("priority") in ("rules", "keyword-rules"):
        out.append("priority = rules only (no trained model found)")
    if eng.get("sentiment") == "lexicon":
        out.append("sentiment = word list (transformer not loaded)")
    if dup and dup.get("engine") == "hashing":
        out.append("duplicate embeddings = hashing (sentence model not loaded)")
    return out


def pct(x):
    return "n/a" if x is None else f"{x * 100:.1f}%"


def table(cm, labels):
    lines = ["| true \\ predicted | " + " | ".join(labels) + " |", "|---|" + "---|" * len(labels)]
    lines += [f"| **{l}** | " + " | ".join(str(v) for v in row) + " |" for l, row in zip(labels, cm)]
    return "\n".join(lines)


def class_table(st):
    lines = ["| class | tickets | precision | recall | F1 |", "|---|---|---|---|---|"]
    for l, s in st.items():
        if s["support"]:
            lines.append(f"| {l} | {s['support']} | {pct(s['precision'])} | {pct(s['recall'])} | {pct(s['f1'])} |")
    return "\n".join(lines)


def report(csv_path, rows, tri, dup, gate_res):
    L = [f"# SmartResolve evaluation report", "",
         f"- Data file: `{csv_path}` ({len(rows)} tickets). Generated {time.strftime('%Y-%m-%d %H:%M')}.",
         "- **Read this first:** the numbers describe ONLY the tickets in that file. A small file gives a rough estimate "
         "(see the 95% intervals); it is not proof the system works on every ticket.",
         "- The starter file `eval/tickets_labelled.csv` was written for this project (not real customer data) and labelled by its author. "
         "Check the labels yourself; where you disagree, change the CSV and re-run.", ""]
    eng = tri.get("engines", {})
    fallback = fallback_engines(tri, dup)
    if fallback:
        L[2:2] = ["", "> **WARNING: THESE NUMBERS ARE NOT FROM THE REAL MODELS.** Fallback engines ran instead: "
                  + "; ".join(fallback) + ". Install the AI packages / train the priority model, then run again before quoting any number.", ""]
    L += [f"- Engines used: priority = `{eng.get('priority')}`, sentiment = `{eng.get('sentiment')}`"
          + (f", duplicate embeddings = `{dup['engine']}`" if dup else ""),
          "- If an engine says `lexicon` or `hashing`, a fallback ran instead of the real model and the numbers are NOT the real system's.", ""]
    if "priority" in tri:
        p = tri["priority"]
        lo, hi = p["ci95"]
        L += ["## Priority (final priority after the negative-sentiment rule)", "",
              f"- Accuracy **{pct(p['accuracy'])}** on {p['n']} tickets (95% interval {pct(lo)} to {pct(hi)}); macro-F1 {pct(p['macro_f1'])}; "
              f"within one level {pct(p['within_one_level'])}.",
              f"- Critical tickets caught: {p['critical_total'] - p['critical_missed']} of {p['critical_total']}.", "",
              table(p["confusion"], PRIORITIES), "", class_table(p["per_class"]), ""]
        if p.get("high_review"):
            L += ["### Tickets assigned High", "",
                  "The score belongs to the base prediction before any sentiment increase. "
                  "A missing rule match alone does not justify lowering priority.", "",
                  "| ID | Expected | Decision source | Base confidence | High rule matched |",
                  "|---|---|---|---|---|"]
            L += [f"| {x['id']} | {x['expected']} | {x['source']} | {x['base_confidence']:.4f} | "
                  f"{'yes' if x['high_rule'] else 'no'} |" for x in p["high_review"]]
            L += [""]
        if p["wrong"]:
            L += ["Mistakes:", ""] + [f"- #{w['id']} {w['subject']!r}: expected {w['true_priority']}, got {w['pred_priority']} (base {w['base_priority']}, {w['decided_by']})" for w in p["wrong"]] + [""]
    if "sentiment" in tri:
        s = tri["sentiment"]
        lo, hi = s["ci95"]
        L += ["## Sentiment", "", f"- Accuracy **{pct(s['accuracy'])}** on {s['n']} tickets (95% interval {pct(lo)} to {pct(hi)}); macro-F1 {pct(s['macro_f1'])}.", "",
              table(s["confusion"], SENTIMENTS), "", class_table(s["per_class"]), ""]
        if s["wrong"]:
            L += ["Mistakes:", ""] + [f"- #{w['id']} {w['subject']!r}: expected {w['true_sentiment']}, got {w['pred_sentiment']}" for w in s["wrong"]] + [""]
    if "sentiment_cutoff" in tri:
        c = tri["sentiment_cutoff"]
        L += ["## Diagnostic: should 'Negative' need a minimum confidence? (nothing is changed)", "",
              f"- Tickets the model called Negative although they were not: {c['n_false_negative']}. "
              f"Its average confidence on those: {pct(c['avg_conf_false_negative'])}; on tickets that really were Negative: {pct(c['avg_conf_true_negative'])}. "
              "If the two are close, a confidence cutoff cannot separate them.", "",
              "| Negative only if confidence >= | sentiment accuracy | priority accuracy |", "|---|---|---|"]
        L += [f"| {r['cutoff']:.2f}{' (today)' if r['cutoff'] == 0 else ''} | {pct(r['sentiment_accuracy'])} | {pct(r['priority_accuracy'])} |" for r in c["table"]]
        t0, t1 = c["test_at_today"], c["test_at_chosen"]
        L += ["", f"- Honest check: the cutoff chosen on the first {c['n_train']} tickets was {c['chosen_on_first_half']}. "
              f"On the other {c['n_test']} tickets priority accuracy went from {pct(t0['priority_accuracy'])} (today) to {pct(t1['priority_accuracy'])}. "
              "A gain that does not show on the held-out half is noise. These tables are for deciding, not for quoting as results.", ""]
    if dup:
        a = dup["at_threshold"]
        L += ["## Duplicate detection", "",
              f"- {dup['n_pairs']} ticket pairs, {dup['n_true_duplicate_pairs']} of them true duplicates (same `dup_group`).",
              f"- At the configured threshold **{dup['configured_threshold']}**: precision {pct(a['precision'])}, recall {pct(a['recall'])}, F1 {pct(a['f1'])} "
              f"({a['tp']} found, {a['fp']} false alarms, {a['fn']} missed).",
              "- The row for 0.60 is the same cosine rule at the 0.6 threshold used by the earlier Ticket Triage Agent; "
              "it is the same rule on this data, not a re-run of that project.", "",
              "| threshold | precision | recall | F1 | found | false alarms | missed |", "|---|---|---|---|---|---|---|"]
        L += [f"| {m['threshold']:.2f} | {pct(m['precision'])} | {pct(m['recall'])} | {pct(m['f1'])} | {m['tp']} | {m['fp']} | {m['fn']} |" for m in dup["sweep"]]
        L += ["", f"Missed duplicate pairs (ticket ids, score): {dup['missed'] or 'none'}", f"False alarms: {dup['false_alarms'] or 'none'}", ""]
    if gate_res:
        L += ["## Confidence gate (draft + grounding check + gate)", ""]
        if "skipped" in gate_res:
            L += [f"**Not run:** {gate_res['skipped']}", ""]
        else:
            g = gate_res["metrics"]
            L += [f"- Model `{gate_res['model']}`; knowledge base `{gate_res['kb_file']}` ({gate_res['kb_articles']} articles; demo content unless you replaced it).",
                  f"- **Unsafe auto-resolves: {g['unsafe_auto_resolved']} of {g['n_should_escalate']}** tickets that should go to a human "
                  f"({pct(g['unsafe_auto_resolve_rate'])}). This is the error that matters.",
                  f"- AI resolved {g['answerable_resolved']} of {g['n_answerable']} answerable tickets ({pct(g['ai_resolution_rate'])}). "
                  "A miss here only means a human answers it (slower, never harmful).",
                  "- 'Resolved' does not mean 'correct'. Read each reply in `gate_replies.csv` and mark whether it is right.", "",
                  "| ticket | expected | decision | why | score | grounding |", "|---|---|---|---|---|---|"]
            L += [f"| #{r['id']} {r['subject'][:34]} | {r['expect']} | {r['decision']} | {r['override'] or '-'} | {r['score']} | {r['grounding']} |" for r in gate_res["rows"]]
            L += [""]
    L += ["## Limits", "",
          "- Labels are one person's judgement; priority in particular is subjective.",
          "- The gate threshold (0.70), grounding rule and duplicate threshold were tuned on small hand-picked samples.",
          "- Duration checks cover common unit mismatches but cannot verify every claim. Replies are different on every run, so gate numbers vary a little between runs.",
          "- Passing here does not guarantee correct behaviour on tickets unlike these. Re-run on your own tickets before trusting it."]
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Evaluate SmartResolve on a labelled CSV")
    ap.add_argument("--csv", default=str(ROOT / "eval" / "tickets_labelled.csv"))
    ap.add_argument("--kb", default=str(ROOT / "kb" / "sample_articles.json"))
    ap.add_argument("--out", default=str(ROOT / "data" / "eval"))
    ap.add_argument("--skip-gate", action="store_true")
    ap.add_argument("--gate-limit", type=int, default=0)
    a = ap.parse_args(argv)
    rows = load(Path(a.csv))
    print(f"Loaded {len(rows)} tickets from {a.csv}")
    print("Priority and sentiment...")
    tri = eval_triage(rows)
    print("Duplicates...")
    dup = eval_duplicates(rows)
    gate_res = None
    if not a.skip_gate:
        print("Gate (uses the local model; up to a minute per ticket)...")
        gate_res = eval_gate(rows, a.gate_limit, a.kb)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text(report(a.csv, rows, tri, dup, gate_res), encoding="utf-8")
    (out / "results.json").write_text(json.dumps({"triage": tri, "duplicates": dup, "gate": gate_res}, indent=2, default=str), encoding="utf-8")
    if gate_res and "rows" in gate_res:
        with open(out / "gate_replies.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["id", "subject", "expected", "decision", "override", "ai_reply", "human_says_correct (fill in y/n)"])
            for r in gate_res["rows"]:
                w.writerow([r["id"], r["subject"], r["expect"], r["decision"], r["override"], r["reply"], ""])
    fb = fallback_engines(tri, dup)
    if fb:
        print("WARNING: fallback engines were used (" + "; ".join(fb) + "). These numbers are NOT the real system's.")
    print(f"Done. Open {out / 'report.md'}")


if __name__ == "__main__":
    main()
