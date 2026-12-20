# SmartResolve demo checklist

## Before presenting

Start Ollama. In PowerShell, run these commands from the project folder. Skip the last command if SmartResolve is already running.

```powershell
ollama list
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

1. Open [app health](http://127.0.0.1:8000/health) and check that the status is `ok`. In [model health](http://127.0.0.1:8000/health/llm), verify that `qwen2.5:3b` is installed and reachable. If either check fails, address it before demonstrating automatic answers.
2. Open [SmartResolve](http://127.0.0.1:8000/) in three separate browser profiles or sessions for the customer, admin and agent. Use the existing local accounts. Keep credentials off screen.
3. As admin, check **Team** for available agents and **Knowledge base** for the email change article. Test the question below, open the first match, then select **Show all articles**. The matches should disappear.
4. Use fresh demo tickets and note their numbers. Existing tickets affect queue totals, deadline alerts and reports. Use synthetic details only. Live actions save tickets and ratings in the database you start the app with.

## Short walkthrough

**Opening** — “SmartResolve answers routine questions from approved articles. When the answer needs follow-up, a support agent takes over with the conversation and a deadline.”

1. **Customer** — Submit **How to change my email address** with the message “How do I change the email address on my account? Please explain the steps.” Allow time for the local model. Check that the answer includes entering the new address and confirming it with the verification code. In the admin queue, find the ticket by number and expand **How the assistant decided**.
2. **Customer** — If the AI answered, rate it 2/5 for this test. Select **No, send it to a person** and enter “Where do I enter my new address and how do I confirm it?” Reopening removes the earlier rating. If the original reply already went to an agent, explain the decision and continue with that agent.
3. **Assigned agent** — Find the ticket in **Queue**. Point out the assignment reason, first reply deadline and, if reopened, the highlighted customer feedback. Try **Draft with assistant**. If it repeats the rejected reply, write a focused answer manually. Check the wording before choosing **Send and resolve**.
4. **Customer** — Check the agent reply in **My tickets** and submit a 5/5 test rating. **Admin** — Check **Satisfaction**, then filter **Activity** by ticket number. Expand **Original details** to show the underlying record where available.
5. **Admin** — Open **Insights** and choose **All time**. Compare initial AI answers with those still resolved by AI. The reopened percentage uses initial AI answers as its denominator. The other two percentages use all tickets in the selected period. Use **Export tickets** to download the CSV.

**Closing** — “The initial answer rate tells us how often the assistant responded. Checking how many answers customers reopened helps us see where the team still needed to step in.”

## Reference rehearsal

This API rehearsal used the sample articles, a temporary SQLite database and local `qwen2.5:3b`. These scores describe one run. The model and the contents of the knowledge base can change the results.

| Ticket | Priority | Gate score | Observed outcome |
|---|---|---|---|
| How to change my email address | Medium | 0.9119 | AI answered with the entry and verification steps. The customer then reopened it. |
| Charged twice for the same order | High | 0.7124 | Follow-up required. The score exceeded 0.70 and the ticket still went to an agent. |
| Delivery to the moon | Low | 0.1928 | No usable draft. Assigned to an agent. |
| My account has been hacked | Critical | 0.7732 | Critical priority required an agent regardless of score. |

The reopened email ticket lost its initial 2/5 rating. After the agent resolved it, the new rating was 5/5. The final overview contained four tickets, one resolved by an agent and three with agents. The CSV included the lunar delivery ticket.

A separate Chrome test used three sessions and a synthetic ticket with a prefilled AI answer. The agent saw the reopening reason and an empty reply box. The customer received the resolution notification without refreshing, 886 ms after the test initiated the send action. This is one observation, not a timing guarantee. The test also checked rating submission, Satisfaction, Activity, Insights and knowledge base search, article opening and reset. The customer ticket, agent queue and knowledge base had no page-level horizontal overflow at 390 px and 1440 px. Check spacing, readability and appearance on the presentation screen before signing off.

## Additional checks

| # | Feature (from the project PPT) | Do this | You should see |
|---|---|---|---|
| 1 | Customer login, role-based screens | Log in as customer, agent, admin in turn | Each role sees a different dashboard |
| 2 | Ticket submission + priority + sentiment | Submit "Charged twice for the same order" with an angry request for a refund | Check priority, mood and human follow-up. The agent must investigate the charge before closing the dispute. |
| 3 | Duplicate detection | Submit the same problem again with other words | "Possible duplicate of #N" with a score, shown to agents only |
| 4 | Knowledge-based reply | Use the email question above | Staff can inspect the score and supporting evidence. Incomplete replies should go to a person. |
| 5 | Confidence gate (escalate, logged) | Submit "Do you ship to the moon?" | Status `escalated`; **How the assistant decided** shows override `no_draft` |
| 6 | Critical always goes to a human | Submit "Someone hacked my account and used my card" | Priority Critical, escalated whatever the AI drafted |
| 7 | Auto-assignment by skill and workload | Look at the escalated tickets as admin | Each has an agent and a reason ("skill match ...; load 1/5") |
| 8 | SLA timers and breach alerts | Start the server with `SMARTRESOLVE_SLA_SCALE=0.05` and submit a High ticket | Timer shows "at risk", then "BREACHED", and the agent and admin get a notification |
| 9 | Canned responses | Agent opens a ticket, picks a template in the Reply box | Placeholders filled with the customer's name and ticket number |
| 10 | Two-way conversation | With an assigned test ticket, choose **Send reply** as the agent. Use **Reply to support** as the customer and send a fictional order reference. | Both messages appear in the same thread without refreshing. The assigned agent gets a notification. The first-reply deadline stays unchanged. **Send and resolve** replaces the customer reply form with feedback controls. |
| 11 | CSAT survey | Customer rates a resolved ticket 5 stars | Admin dashboard CSAT tile updates; a 1 or 2 raises an admin alert |
| 12 | Analytics and CSV export | Admin opens **Insights**, changes the period and selects **Export tickets** | Check the selected period and the exported rows. The live team queue stays independent of the period. |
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
