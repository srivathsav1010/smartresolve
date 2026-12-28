# SmartResolve

**Version 1.1.0** · Local support desk for Windows laptops

**A local AI support desk that shows agents why a ticket was answered or escalated.**

SmartResolve helps a support team decide which requests need a person. It retrieves approved articles, drafts a response and checks whether the articles support the answer. When a request needs human judgment, the agent gets the conversation, any available draft and a first-reply deadline.

[Architecture](#architecture) · [Evaluation](#evaluation) · [Run locally](#run-locally) · [Demo walkthrough](docs/DEMO_CHECKLIST.md) · [MIT license](LICENSE)

## How SmartResolve handles three support requests

| Customer request | Expected behavior | Why |
| --- | --- | --- |
| “How do I change and verify my email?” | Answer automatically when the checks pass | The sample article covers the steps, including verification. |
| “Both charges have settled. Can you refund one?” | Send to billing for review | A relevant article can help draft a reply, but a refund decision needs follow-up. |
| “Someone is making purchases with my account.” | Route to a person as Critical | Critical priority overrides the model's confidence. |

These examples illustrate the routing policy. Actual responses depend on the installed models and available articles.

## Staff workspace and review tools

Open a ticket in **Queue** and expand **Staff workspace**. The brief shows short excerpts from the original request, latest customer update and most recent reply. Read the thread for full context. Agent drafts can use up to six earlier customer updates since the last answer alongside the newest feedback.

- Agents and admins can read internal notes. Only the assigned agent or an admin can add notes or change tags and links. Keep sensitive information out of notes. They stay outside the customer conversation and draft prompts.
- Add a tag such as `billing review` and search for it in the queue. Existing queue filters still apply.
- Link two tickets from the same customer. Agents must own both tickets. The link appears on both sides and can be removed without changing either conversation.

Open **Insights** to review first replies approaching or past their deadlines across the team. The period filter applies to reopened or poorly rated AI answers and recurring topics with missing or unsupported drafts. A topic appears after two such cases. These lists flag tickets for human review. The agent table shows median first reply time alongside the sample size.

These tools use the local database. Restart the app after updating to create the additional tables. The brief and review lists work without a language model.

## Request triage and clarification

The customer form suggests optional details for duplicate charges, app crashes and delivery enquiries. These prompts run in the browser without sending partial text or delaying submission.

The staff workspace labels the original request using English phrase rules. For example, a duplicate charge, a login problem and a subscription cancellation appear as three topics for one ticket. The system keeps a single owner and sends recognized multi-request tickets for human review. A refund request for the same duplicate payment counts as one issue. Unrecognized requests retain article-based routing.

Explicit destination enquiries route to General. Late or missing orders can still go to Returns and Exchanges. Routing applies to new assignments and leaves existing ticket history unchanged. The labels are suggestions, and the rules can miss paraphrases.

The assistant checks for explicit order-reference corrections in recent customer updates. Automated answer checks compare policy negations and percentages with the closest source sentence. These checks cannot establish that a refund or cancellation occurred.

## Reviewing support quality locally

- In **Queue**, expand **Staff workspace** to compare the customer's opening mood with later messages and inspect up to three past resolutions. Examples come from the same customer's similar agent-resolved tickets with a rating of 4 or 5 or no rating. Review the excerpt before reusing any advice.
- **Possible duplicate** is a suggestion. If either ticket mentions a recognized order reference, both must have the same references. Conflicting destinations or issue types also rule out a match. The queue and Insights filter older flags using these rules. Similar tickets remain visible for context and the audit history stays intact.
- In **Insights**, use **AI answer feedback** to explore rejection themes and compare confidence with observed acceptance. A reopen or a rating of 1 or 2 counts as rejection. Otherwise, explicit confirmation or a rating of 4 or 5 counts as acceptance. Unjudged answers are excluded from the gap. Check the sample size before interpreting it.
- Mood and feedback are local indicators. They do not change priority, retrain the model or adjust the automatic answer threshold.

## Agent copilot

Open **Queue**, select a ticket and expand **Staff workspace**. The copilot reads customer messages and reopen reasons to identify topics, order references, reported charge status and missing details. The timeline also includes handoffs and recorded assignments. These are conversation signals. Billing and account records still require human verification.

Resolved tickets show a **Resolution summary** with the recorded outcome and any pending work mentioned in the last reply. On open tickets, **Summarize conversation** shows key excerpts. For longer threads the configured Ollama model can select one middle excerpt from the opening request and up to 15 recent messages. Short conversations and failed selections use a structured summary covering the issue, latest customer update, support activity and outstanding concerns. Private staff notes are excluded. Masking covers common patterns only. Use synthetic data for demonstrations.

In the reply editor, **Add follow-up** appends suggested questions when details are missing. **Preview tone** shows local phrasing or formatting changes before applying them. English pattern checks flag possible sensitive details, commitments and unresolved requests. Detected credential requests and sensitive values require correction in both the editor and the staff reply API. Other warnings remain advisory. Pattern checks can miss unfamiliar wording or flag benign text.

## Architecture

A single FastAPI application serves the browser interface and API. The ticket pipeline runs locally, with Ollama providing optional text generation.

```mermaid
flowchart TD
    UI["Customer · Agent · Admin"] --> API["FastAPI · Role-based access"]
    API --> DB[("SQLite via SQLAlchemy")]
    API --> T["Ticket triage"]
    T --> P["Priority and sentiment"]
    T --> D["Similar ticket detection"]
    T --> K["Knowledge base retrieval"]
    K --> L["Local draft via Ollama"]
    L --> G["Check claims against articles"]
    P --> R{"Reply decision"}
    D --> R
    G --> R
    L -. Model unavailable .-> H["Agent queue · Assignment and deadlines"]
    R -->|Checks pass| A["Automatic answer"]
    R -->|Human review| H
    A -->|Customer reopens| H
    A --> DB
    H --> DB
```

### Engineering decisions

| Area | Implementation |
| --- | --- |
| [Triage](app/ai/triage.py) | Combines a TF-IDF and logistic regression priority classifier with incident rules. Sentiment uses RoBERTa when available, with a word-list fallback. |
| [Retrieval](app/ai/rag.py) | Uses embeddings to find relevant articles. A [separate similarity check](app/ai/duplicates.py) flags possible duplicate tickets. |
| [Reply decisions](app/ai/gate.py) | Weighs confidence and [article support](app/ai/grounding.py). The [pipeline](app/services/pipeline.py) preserves tickets and routes model outages to agents. |
| [Assignment](app/services/assignment.py) | Considers agent skills and workload. [Deadline tracking](app/services/sla.py) monitors first replies. |
| [Interface](app/static/assets/js/main.js) | Plain JavaScript modules and CSS provide role-specific navigation, keyboard shortcuts, responsive layouts and light or dark themes. |

## Evaluation

The final evaluation used **24 synthetic tickets**, six per priority level. The labels were prepared before the final changes. The cases use familiar topics and have no independent human review.

| Measure | Recorded result |
| --- | ---: |
| Priority classification | 20/24 (83.3%) |
| Sentiment classification | 22/24 (91.7%) |
| Critical cases identified | 6/6, with zero false Critical alerts |
| Required handoffs completed | 12/12 |

**Where it struggled.** The system assigned High priority to two routine questions and ranked two Medium requests as Low. Priority accuracy fell short of the 90% project target. Only 13 cases had reply-decision labels, and just one called for an automatic answer. This sample cannot establish general answer quality or production accuracy.

[Inspect the evaluation cases](eval/block10_final.csv) · [Read the results and limitations](docs/FINAL_REPORT.md#block-10-final-validation)

## Run locally

Use Python 3.12 and Windows PowerShell. The basic setup supports ticket workflows without downloading a language model. The bundled priority model requires scikit-learn 1.9.1.

```powershell
git clone https://github.com/srivathsav1010/smartresolve.git
cd smartresolve
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m app.seed
.\.venv\Scripts\python.exe -m app.kb.cli import-json kb\sample_articles.json
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

To use the bundled Block 18 classifier, replace the Uvicorn command above with
`.\.venv\Scripts\python.exe -m scripts.run_local --model improved`.
It needs no training data or retraining. The original classifier remains the default.
The improved model is distributed under [CC BY-NC 4.0](models/priority-improved.LICENSE) for noncommercial use with attribution.

Open [SmartResolve](http://127.0.0.1:8000/) and select the workspace matching a [demo account](app/seed.py#L13-L18). Use separate browser profiles to try multiple roles at once.

> **Local demo only.** The seed credentials are public. Use synthetic tickets and keep the demo bound to localhost. Review the [deployment considerations](docs/FINAL_REPORT.md) before handling real customer data.

### Try the workflow

1. **Customer** — Ask how to change an email address. Read the answer or follow the handoff. If an answer is incomplete, reopen the ticket with a follow-up.
2. **Agent** — Open an assigned ticket, expand **How the assistant decided**, review the evidence and edit the draft before replying.
3. **Admin** — Inspect assignments in **Team**, compare outcomes in **Insights** and trace ticket events in **Activity**.

### Enable local AI

For the full demo, install and start Ollama. Stop the app with Ctrl+C, then run the following from the repository root. The first run downloads model files.

```powershell
ollama pull qwen2.5:3b
.\.venv\Scripts\python.exe -m pip install -r requirements-ai.txt
.\.venv\Scripts\python.exe -m app.ai.warmup
.\.venv\Scripts\python.exe -m app.kb.cli reindex
.\.venv\Scripts\python.exe -m app.ai.reindex
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Check [active engines](http://127.0.0.1:8000/health), [model availability](http://127.0.0.1:8000/health/llm) and the [interactive API reference](http://127.0.0.1:8000/docs).

### Local API

The running server provides [interactive API docs](http://127.0.0.1:8000/docs) and the [OpenAPI schema](http://127.0.0.1:8000/openapi.json). Sign in through POST /auth/login with a demo email and password. Use the returned access token in the Authorize dialog. Keep it out of screenshots and version control.

| Endpoint | Access | Purpose |
| --- | --- | --- |
| GET /health | Public | Version and active inference engines |
| GET /tickets | Staff | Team queue |
| GET /tickets/mine | Customer | Personal tickets |
| GET /analytics/mine | Customer | Personal ticket statistics |
| GET /analytics/overview | Staff | Team metrics and feedback |
| GET /tickets/{ticket_id}/copilot | Staff | Case summary and timeline |
| POST /tickets/{ticket_id}/reply | Assigned agent or admin | Reply to an escalated ticket and optionally resolve it |
| GET /admin/export/tickets.csv | Admin | Download team ticket metadata |

## Tests and reproducibility

Run these commands in a second PowerShell window from the project root. The dashboard tests require Node.js. For comparable evaluation results, enable the local models and load the sample articles first.

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests
node --test tests/dashboard.test.mjs tests/copilot.test.mjs
.\.venv\Scripts\python.exe -m app.eval.block15
.\.venv\Scripts\python.exe -m app.eval.run --csv eval/block10_final.csv --out data/eval/block10_final
```

Inspect the generated report for fallback engines or skipped checks. Review generated answers against the source articles even when the routing decision matches the label.

See the [development notes](docs/DEVELOPMENT.md) for training commands, experiment history and troubleshooting.

## GitHub Actions and local checks

Run the smoke test from the project root. It seeds a temporary database, imports the sample knowledge base and checks the web page, API schema, priority model, sign-in and role permissions. It leaves your working database alone.

~~~powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe scripts\smoke.py
~~~

The [SmartResolve checks workflow](.github/workflows/ci.yml) runs on branch pushes, pull requests and manual runs. It uses Windows, Python 3.12 and Node.js 24. It checks dependencies, runs Python and JavaScript tests, verifies the offline AI benchmark and runs the smoke test. No deployment or packaging step runs.

Open [Actions](https://github.com/srivathsav1010/smartresolve/actions) to inspect each check. The optional PyTorch test and live Ollama evaluation belong to the full local setup.

## License

SmartResolve is released under the [MIT License](LICENSE). The bundled [Newsreader](app/static/assets/fonts/LICENSE-newsreader.txt) and [Schibsted Grotesk](app/static/assets/fonts/LICENSE-schibsted-grotesk.txt) fonts retain their own licenses. Separately downloaded models are subject to their respective terms.
