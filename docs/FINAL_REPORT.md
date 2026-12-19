# SmartResolve: Intelligent AI-Based Customer Support System, final report

CMR College of Engineering & Technology, Major Project Phase-I, Batch 79. Everything runs free and locally (FastAPI, SQLite, local models, Ollama `qwen2.5:3b`). No paid service, no data leaves the laptop.

## 1. What was built
A complete ticket-triage and support system with a web interface for three roles (Customer, Agent, Admin):
- Ticket submission, **priority** (Low/Medium/High/Critical) and **sentiment** (Positive/Neutral/Negative) classification. Negative sentiment raises priority one level, capped at High; Critical comes only from the model or explicit rule phrases.
- **Duplicate detection** (sentence embeddings, cosine threshold 0.65); a hint for agents, never auto-closes.
- **RAG replies** drafted by the local model from the knowledge base only, with a **grounding check** on every sentence.
- One explicit **confidence gate**: auto-resolve or escalate to a human. Every decision is logged with its score and reason ("Why?" view). Critical tickets, ungrounded drafts, missing drafts and model outages always escalate.
- **Auto-assignment** of escalated tickets by skill and workload, with capacity limits.
- **SLA timers** by priority (first response), at-risk and breach alerts.
- **Canned responses**, **CSAT** surveys, **real-time notifications**, role-based **dashboards and analytics** with CSV export, and an **audit log**.
- Tooling: evaluation tool (`python -m app.eval.run`), password tool (`python -m app.set_password`), re-run tool for tickets escalated by an AI outage (`python -m app.services.rerun`).

Automated tests: 252 pass, 1 skipped (development sandbox, using fake models). The real models were checked on the team laptop.

## 2. Measured results (evaluation run 1, 18 Dec 2026)
Real engines on the team laptop. Data: 62 tickets written for this project and labelled by one person; **not real customer data**. Knowledge base: 12 invented demo articles.

| Component | Result |
|---|---|
| Priority (final) | 51.6% accurate (95% interval 39.4 to 63.6%); within one level 90.3%; Critical caught 6 of 7 |
| Sentiment | 71.0% accurate (58.7 to 80.8%); Negative recall 100%, Neutral recall 43.8% |
| Duplicate detection @0.65 | precision 76.9%, recall 55.6%, F1 64.5% (18 true duplicate pairs) |
| Gate, tickets needing a human | **0 of 14** wrongly auto-resolved |
| Gate, answerable tickets | AI resolved 7 of 12 (58.3%) |

Reading the 7 auto-resolved replies against the knowledge base: 5 correct, 1 incomplete (#4 skipped the 3 to 5 day wait the article requires), 1 partly wrong (#46 invented that a reset link is sent after 5 failed attempts). Both flawed replies passed the grounding check.

## 3. Known limits (stated plainly)
- **Sentiment over-reads problems as Negative.** 17 of 32 neutral problem reports were called Negative (the model was trained on tweets). Because Negative raises priority, priorities are inflated. A confidence cutoff does not fix it (the model is about as sure when wrong, 78%, as when right, 84%; no gain on held-out tickets), so the behaviour was left unchanged.
- **Priority accuracy is modest** (51.6% here; 57.5% on the earlier synthetic test set). The model over-rates Low tickets. Priority labels are subjective.
- **Grounding checks words, not meaning.** It cannot catch facts combined wrongly or a wrong unit (weeks vs days). Remaining safety nets: the customer's "Not solved" button, CSAT, the Why? view, agent review.
- Replies differ from run to run; a correct paraphrase can still be escalated (a deliberate safety trade-off).
- Duplicate detection missed 8 of 18 true pairs at 0.65. At 0.60 it finds more (recall 77.8%) with more false alarms (F1 70.0%); with 18 pairs the difference is not significant.
- Thresholds (gate 0.70, duplicates 0.65, grounding overlap 0.5) were tuned on small hand-picked samples and not retuned to the evaluation file.
- SLA covers first response only, with no business hours. Login lockout, assignment lock and live notifications work within one server process.
- Demo data: SLA, CSAT and "AI answers rejected" figures from old test tickets are test clicks, not results.
- Not confirmed by the team on the laptop (checked only in the sandbox): reopen-after-CSAT flow, admin-resolved CSAT card, agent deactivation hand-off.

## 4. Before real use
1. Change all four demo passwords: `python -m app.set_password <email>`.
2. Optionally set `SMARTRESOLVE_SECRET`; otherwise a key is generated in `data/secret.key` (keep it private).
3. Replace the demo knowledge base with real articles, then re-run the evaluation on your own labelled tickets (`python -m app.eval.run --csv mine.csv`).
4. Keep Ollama running; the app tries to restart it once if it is down.

## 5. Possible future work
A sentiment model trained on support tickets; a priority model trained on real labelled tickets; a stronger meaning-level check of replies; business-hours SLA; a vector database for larger knowledge bases.
