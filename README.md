# SmartResolve

**A local AI support desk that shows agents why a ticket was answered or escalated.**

SmartResolve ranks incoming tickets, searches approved articles and checks the evidence behind a proposed answer. Customers can reopen an AI answer. Agents see the conversation, the decision behind the handoff and a first-reply deadline. Administrators manage team capacity and review which answers need attention.

**Windows · Python 3.12 · FastAPI · SQLite · scikit-learn · JavaScript · Optional Ollama**

[Run locally](#run-locally) · [Priority models](#priority-models) · [Architecture](#architecture) · [Evaluation](#evaluation) · [Tests](#tests-and-reproducibility) · [License](#license)

## Priority models

All four [trained classifiers](models/) ship with the repository. Choose one with `--model`. The [quick start](#run-locally) uses **coverage** to demonstrate the latest changes. Omitting the flag selects **original**. Switching classifiers requires a restart and leaves previously saved priorities unchanged.

| Launcher option | File | How it ranks a request |
| --- | --- | --- |
| `original` | [priority.joblib](models/priority.joblib) | Baseline TF-IDF features and logistic regression. |
| `improved` | [priority-improved.joblib](models/priority-improved.joblib) | Weighted classifier trained on filtered English support tickets and project examples. |
| `neighbors` | [priority-neighbors.joblib](models/priority-neighbors.joblib) | Blends the classifier's scores with votes from up to three similar training examples. Short requests and Critical predictions keep the classifier's scores. |
| `coverage` | [priority-coverage.joblib](models/priority-coverage.joblib) | Adds a second, broader index when the first index finds no close match. It only reconsiders Low or Medium predictions on requests of at least 12 words. |

The [neighbor search](app/ai/neighbor_priority.py) uses bundled training vectors. The [similar tickets panel](app/ai/duplicates.py) searches the local ticket history separately. A new installation can classify tickets before any customer history exists.

The same [triage rules](app/ai/triage.py) apply across models. They consider active incidents, [business impact](app/ai/impact.py), deadlines and sentiment. A positive thank-you message can receive Low priority. Adding a report of unauthorized access prevents that adjustment. Neighbor votes cannot raise the confidence used to authorize an automatic reply.

## How SmartResolve handles three support requests

| Customer request | Expected behavior | Why |
| --- | --- | --- |
| “How do I change and verify my email?” | Answer automatically when the checks pass | The sample article covers the steps, including verification. |
| “Both charges have settled. Can you refund one?” | Check the payment details before deciding eligibility | A draft can explain the policy. A person must verify the transaction records. |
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

### Try an order correction

1. Report a duplicate charge and provide `Order FINAL-71234.` in a customer reply.
2. Send `Order FINAL-71235.` as another update. **Draft with assistant** asks for clarification because two orders are now possible.
3. Send `Correction, order FINAL-71235. Both transactions are completed. Neither transaction is pending.` Refresh the agent view and draft again. The copilot should show the corrected order and the customer's reported charge status.

The assistant carries order and payment facts across agent replies. Changing the order clears the previous order's charge status until the customer confirms it again. Automated answer checks compare policy negations and percentages with the closest source sentence. These checks cannot establish that a refund or cancellation occurred.

## Reviewing support quality locally

- In **Queue**, expand **Staff workspace** to compare the customer's opening mood with later messages and inspect up to three past resolutions. Examples come from the same customer's similar agent-resolved tickets with a rating of 4 or 5 or no rating. Review the excerpt before reusing any advice.
- **Possible duplicate** is a suggestion. Recognized order references must match. Conflicting destinations, issue types or known charge states rule out a duplicate. A security training question and a reported account takeover can appear under **Similar tickets** without receiving a duplicate flag. The queue and Insights recheck older flags while preserving the audit history.
- In **Insights**, use **AI answer feedback** to explore rejection themes and compare confidence with observed acceptance. A reopen or a rating of 1 or 2 counts as rejection. Otherwise, explicit confirmation or a rating of 4 or 5 counts as acceptance. Unjudged answers are excluded from the gap. Check the sample size before interpreting it.
- The mood timeline starts with the opening sentiment saved during triage. Later updates use word-based estimates from customer replies and reopening reasons. These updates and feedback do not change the saved priority, retrain the model or adjust the automatic answer threshold.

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
    API --> T["Priority model · Sentiment · Impact rules"]
    API --> D["Similar tickets and duplicate checks"]
    D -. Staff context .-> C["Agent copilot · Reply safety · Resolution review"]
    T --> M{"Critical or multiple requests?"}
    M -->|Yes| H["Agent queue · Assignment and deadlines"]
    M -->|No| K["Retrieve approved articles"]
    K --> L["Direct article procedure or Ollama draft"]
    L --> G["Check claims against articles"]
    G --> R{"Confidence and policy checks"}
    L -. No usable draft .-> H
    R -->|Checks pass| A["Automatic answer"]
    R -->|Human review| H
    A -->|Customer reopens| H
    H --> C
    A --> DB
    H --> DB
```

### Engineering decisions

| Area | Implementation |
| --- | --- |
| [Triage](app/ai/triage.py) | Combines a selectable priority classifier with incident rules. Sentiment uses RoBERTa when available, with a word-list fallback. |
| [Retrieval](app/ai/rag.py) | Searches articles using MiniLM embeddings or a local hashing fallback. A close match for a supported procedure can supply the answer directly. It still passes through the reply checks. |
| [Reply decisions](app/ai/gate.py) | Weighs confidence and [article support](app/ai/grounding.py). For Critical and recognized multi-request tickets, the [pipeline](app/services/pipeline.py) starts the handoff before attempting a draft. |
| [Assignment](app/services/assignment.py) | Considers agent skills and workload. [Deadline tracking](app/services/sla.py) monitors first replies. |
| [Interface](app/static/assets/js/main.js) | Plain JavaScript modules and CSS provide role-specific navigation, keyboard shortcuts, responsive layouts and light or dark themes. |

## Evaluation

The [model comparison](scripts/evaluate_priority.py) runs all four classifiers on the same [40 synthetic support scenarios](eval/support_scenarios.csv). The first 20 are development cases and the remaining 20 form the reserved group. Each score counts exact priority matches. **Raw** uses the classifier alone. **Triage** adds the shared rules and transformer sentiment model.

| Model | Development triage | Reserved raw | Reserved triage | Reserved triage macro F1 |
| --- | ---: | ---: | ---: | ---: |
| Original | 15/20 | 3/20 | 12/20 (60%) | 0.528 |
| Improved | 19/20 | 11/20 | 13/20 (65%) | 0.615 |
| Neighbors | 19/20 | 10/20 | 12/20 (60%) | 0.565 |
| Coverage | 19/20 | 10/20 | 12/20 (60%) | 0.565 |

**Improved** led the reserved group by one ticket. The broader coverage index produced no additional correct matches on this sample. Each ticket changes the score by five percentage points. These small synthetic groups cannot establish performance on real support traffic.

To reproduce the comparison, complete [Enable local AI](#enable-local-ai) first. The evaluator requires the transformer sentiment model and runs without Ollama. It prints `baseline` for original and `selected` for improved.

```powershell
.\.venv\Scripts\python.exe -m scripts.evaluate_priority --split scenarios --neighbors --coverage
```

The [earlier 24-ticket evaluation](docs/FINAL_REPORT.md#block-10-final-validation) used a [different case set](eval/block10_final.csv). Its scores are historical and cannot be compared directly with this table.

## Run locally

Use Windows PowerShell, Git and Python 3.12. The basic setup installs scikit-learn 1.9.1 and imports 40 sample articles. You can try the queue and classification without downloading a language model or retraining a classifier.

```powershell
git clone https://github.com/srivathsav1010/smartresolve.git
cd smartresolve
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m app.seed
.\.venv\Scripts\python.exe -m app.kb.cli import-json kb\sample_articles.json
.\.venv\Scripts\python.exe -m scripts.run_local --model coverage --offline
```

The launcher should print `Active priority model: coverage (priority-coverage.joblib)`. Add `--check` to test model loading without starting the server. The `--offline` flag limits Hugging Face model loading to the local cache. Without the optional models, the app uses word-based sentiment and hashing for retrieval. Requests that need generation go to staff if Ollama is unavailable.

Open [SmartResolve](http://127.0.0.1:8000/) and select the workspace matching a [demo account](app/seed.py#L13-L18). Use separate browser profiles to try multiple roles at once.

> **Local demo only.** The seed credentials are public. Use synthetic tickets and keep the demo bound to localhost. Review the [deployment considerations](docs/FINAL_REPORT.md) before handling real customer data.

### Try the workflow

1. **Customer** — Ask how to change an email address. Read the answer or follow the handoff. If an answer is incomplete, reopen the ticket with a follow-up.
2. **Agent** — Open an assigned ticket, expand **How the assistant decided**, review the evidence and edit the draft before replying.
3. **Admin** — Inspect assignments in **Team**, compare outcomes in **Insights** and trace ticket events in **Activity**.

### Enable local AI

For the full demo, install and start Ollama. Stop the app with Ctrl+C, then run the following from the repository root with internet access. The first run downloads Qwen 2.5 3B for generation, RoBERTa for sentiment and MiniLM for semantic search. Reindexing updates the article and ticket vectors for the active embedding engine.

```powershell
ollama pull qwen2.5:3b
.\.venv\Scripts\python.exe -m pip install -r requirements-ai.txt
.\.venv\Scripts\python.exe -m app.ai.warmup
.\.venv\Scripts\python.exe -m app.kb.cli reindex
.\.venv\Scripts\python.exe -m app.ai.reindex
.\.venv\Scripts\python.exe -m scripts.run_local --model coverage --offline
```

Check [active engines](http://127.0.0.1:8000/health) for `tfidf-logreg-coverage+rules`, `transformer` and `all-MiniLM-L6-v2`. Check [Ollama availability](http://127.0.0.1:8000/health/llm) separately. Once the weights are cached, use just the last command to start the app again.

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

The latest local regression run passed **624 Python tests**, **24 JavaScript tests** and **123 offline benchmark cases**. The benchmark covers duplicate compatibility, mood, topics, routing, priority, reply decisions and policy checks. These counts measure expected behavior on specific cases. See [Evaluation](#evaluation) for classification accuracy.

Run these commands in a second PowerShell window from the project root. The JavaScript tests use Node.js 24 in CI.

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests
node --test tests/dashboard.test.mjs tests/copilot.test.mjs
.\.venv\Scripts\python.exe -m app.eval.block18
.\.venv\Scripts\python.exe -m scripts.run_local --model coverage --offline --check
```

For model experiments, see the [calibration check](scripts/check_calibration.py), [training data expansion](scripts/expand_priority.py) and [neighbor training script](scripts/train_neighbors.py). The `calibrated` and `expanded` launcher options require locally generated files in `data/phase18/`. Neither is needed for the four bundled models.

## GitHub Actions and local checks

Run the smoke test from the project root. It seeds a temporary database, imports the sample knowledge base and checks startup, the web page, API schema, sign-in and role permissions using the original, neighbors and coverage configurations. It leaves your working database alone.

~~~powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe scripts\smoke.py
~~~

The [SmartResolve checks workflow](.github/workflows/ci.yml) runs on branch pushes, pull requests and manual runs. It uses Windows, Python 3.12 and Node.js 24. It checks dependencies, runs Python and JavaScript tests, verifies the offline AI benchmark and runs the smoke test. No deployment or packaging step runs.

Open [Actions](https://github.com/srivathsav1010/smartresolve/actions) to inspect each check. The optional PyTorch test and live Ollama evaluation belong to the full local setup.

## License

The SmartResolve source code uses the [MIT License](LICENSE).

The **improved, neighbors and coverage** classifiers use **CC BY-NC 4.0** for noncommercial use with attribution. They incorporate training data from Tobi-Bueck's *Customer Support Tickets*. Each notice records the source revision and processing steps. See the [improved](models/priority-improved.LICENSE), [neighbors](models/priority-neighbors.LICENSE) and [coverage](models/priority-coverage.LICENSE) notices.

The bundled [Newsreader](app/static/assets/fonts/LICENSE-newsreader.txt) and [Schibsted Grotesk](app/static/assets/fonts/LICENSE-schibsted-grotesk.txt) fonts retain their own licenses. Separately downloaded models are subject to their respective terms.
