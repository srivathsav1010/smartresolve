# SmartResolve demo checklist

Before the demo: start Ollama (`ollama list` shows qwen2.5:3b), then `uvicorn app.main:app --reload`. Open `/health/llm`: it must say `reachable: true, installed: true`.
Use fresh tickets for the demo. Old test tickets carry old SLA clocks and breach alerts; do not show their numbers as results.

| # | Feature (from the project PPT) | Do this | You should see |
|---|---|---|---|
| 1 | Customer login, role-based screens | Log in as customer, agent, admin in turn | Each role sees a different dashboard |
| 2 | Ticket submission + priority + sentiment | Customer submits "Charged twice" with an angry message | Priority High, sentiment Negative (negative tone raised it one level) |
| 3 | Duplicate detection | Submit the same problem again with other words | "Possible duplicate of #N" with a score, shown to agents only |
| 4 | RAG reply + confidence gate (auto-resolve) | Submit "How do I change the email address on my account?" | Status `resolved_by_ai`, answer cites the knowledge base; agent opens the ticket and expands **How the assistant decided** to see the score |
| 5 | Confidence gate (escalate, logged) | Submit "Do you ship to the moon?" | Status `escalated`; **How the assistant decided** shows override `no_draft` |
| 6 | Critical always goes to a human | Submit "Someone hacked my account and used my card" | Priority Critical, escalated whatever the AI drafted |
| 7 | Auto-assignment by skill and workload | Look at the escalated tickets as admin | Each has an agent and a reason ("skill match ...; load 1/5") |
| 8 | SLA timers and breach alerts | Start the server with `SMARTRESOLVE_SLA_SCALE=0.05` and submit a High ticket | Timer shows "at risk", then "BREACHED", and the agent and admin get a notification |
| 9 | Canned responses | Agent opens a ticket, picks a template in the Reply box | Placeholders filled with the customer's name and ticket number |
| 10 | Real-time notifications | Customer and agent in two browsers; agent replies | Toast appears in the customer's browser within a few seconds, no refresh |
| 11 | CSAT survey | Customer rates a resolved ticket 5 stars | Admin dashboard CSAT tile updates; a 1 or 2 raises an admin alert |
| 12 | Analytics and CSV export | Admin dashboard, change the period, **Export CSV** | Charts change; CSV opens in Excel |
| 13 | Audit log | Admin opens the audit log | Logins, gate decisions, assignments, password changes are listed |
| 14 | Evaluation | `python -m app.eval.run` | `data/eval/report.md` with accuracy, confusion tables, unsafe-resolve count |

## Before anyone else uses it (not optional)
1. Change all four demo passwords: `python -m app.set_password admin@smartresolve.local` (repeat for agent1, agent2, customer). The published demo passwords are refused.
2. Optionally set your own signing key: `$env:SMARTRESOLVE_SECRET = "a long random sentence"` before starting. Otherwise one is generated in `data/secret.key` (keep that file private).
3. The knowledge base is invented demo content. Replace it with your real articles before real use.

## What to say honestly in the report
- Priority accuracy was measured on synthetic data (57.5% on the earlier test set); read the new numbers from `data/eval/report.md`, not from this file.
- The demo data and the starter evaluation tickets were written for the project, not collected from customers.
- Replies are drafted by a small local model and can be wrong; the gate is a safety net, not a guarantee.
