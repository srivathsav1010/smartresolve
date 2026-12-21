# SmartResolve development notes

These historical notes record setup commands, experiments and fixes by module. Start with the [current README](../README.md) for installation and project highlights. Run commands from the repository root.

## Everyday commands (PowerShell, inside D:\smartresolve)

```powershell
.\.venv\Scripts\Activate.ps1
python -m pytest -q                        # all tests (194 at Module 6d; 1 may be skipped where torch is missing)
python -m uvicorn app.main:app --reload    # start the server, then open http://127.0.0.1:8000  (web page) or /docs (API)
```

## Module 1: backend, login, roles (done)

Customers, agents and admins; tickets; audit log. Demo logins are created with `python -m app.seed`.

## Module 2: priority and sentiment

When a customer submits a ticket, the AI now sets:
- **sentiment**: Positive / Neutral / Negative
- **priority**: Low / Medium / High / Critical, then raised by one level if sentiment is Negative

Every decision is written to the audit log (`ticket_triaged`, with the scores and which engine was used).
If the AI step fails, the ticket is still saved and `triage_failed` is logged.

Reports of an entire history disappearing can trigger Critical. An insecure login page can trigger High. Short administrative requests such as plan cancellations can be treated as Neutral when the transformer predicts Negative, the base priority is Low or Medium and no distress cues are detected. The corrected score of 0.5 is a heuristic. The audit log retains the original prediction and confidence, which the automatic reply gate still uses.

### Engines
| Part | Best engine | Fallback |
|---|---|---|
| Sentiment | RoBERTa (`cardiffnlp/twitter-roberta-base-sentiment-latest`) | small word-list engine |
| Priority | TF-IDF + Logistic Regression, trained by you on a dataset | keyword rules (low confidence) |

`GET /health` shows which engines are active.

### Install the AI libraries and download the sentiment model (once)
```powershell
python -m pip install -r requirements.txt        # adds scikit-learn, pandas, joblib
python -m pip install -r requirements-ai.txt     # torch + transformers (large, can take a while)
python -m app.ai.warmup                          # downloads the model (about 500 MB) and tests it
```

### Look inside a dataset, then train the priority model
```powershell
python -m app.ai.inspect_csv data\datasets\yourfile.csv
python -m app.ai.train_priority --csv data\datasets\yourfile.csv --text-cols "Subject column" "Text column" --label-col "Priority column"
```
Add `--label-map "p0:Critical,trivial:Low"` for label names the tool does not know.

The training report includes accuracy, macro F1, the confusion matrix, the majority baseline, missed and false High predictions, and exact text overlap between splits. Training warns if Critical labels are missing. Beating the majority baseline alone does not establish that a candidate is safer than the current model.

Default training writes `reports\priority_metrics.json` and, if the baseline check passes, `models\priority.joblib`. Restart the server to load a replacement. A nondefault `--c` sets the inverse regularization strength and uses separate filenames by default. For data containing High tickets, the JSON compares it with C=1 on the same split. Reproduce the Block 10G experiment without replacing the active model:

```powershell
python -m app.ai.train_priority --csv data/datasets/tickets_en.csv --text-cols subject body --label-col priority --c 4 --out data/eval/10g/candidate.joblib --report data/eval/10g/candidate.json
```

### Block 10H training data checks

`--clean-duplicates` removes every group with conflicting labels and keeps one copy of other repeated tickets before splitting. It compares text after normalizing case, punctuation and whitespace. Source CSVs stay unchanged. The report records the number of excluded rows and the overlap between training and test data.

`--critical-csv` adds a separate Critical-only source to a dataset lacking that class. The trainer checks columns, labels and normalized text overlap, then splits that source separately to preserve the original test rows. Both options use separate output filenames by default. The included [40 examples](../training/critical_examples.csv) are synthetic and intended for experiments. The [Block 10H results](FINAL_REPORT.md#block-10h-four-class-training-trial) explain why the active model was retained.

```powershell
python -m app.ai.train_priority --csv data/datasets/tickets_en.csv --text-cols subject body --label-col priority --clean-duplicates --critical-csv training/critical_examples.csv --out data/eval/10h/four.joblib --report data/eval/10h/four.json
```

### Block 10I balanced priority trial

The [domain dataset](../training/domain_priority.csv) contains 200 synthetic support tickets. Access, billing, orders, data and service each have ten tickets per priority level. Only subject and body enter the model. The [40 reserved cases](../eval/domain_holdout.csv) use separate wording and have priority labels only. See [results and limitations](FINAL_REPORT.md#block-10i-balanced-domain-training).

Run these commands from the project root with the virtual environment active. The temporary model setting affects only the child process launched for the last evaluation. The app and its saved model stay unchanged.

```powershell
python -m app.ai.train_priority --csv training/domain_priority.csv --text-cols subject body --label-col priority --clean-duplicates --out data/eval/10i/domain.joblib --report data/eval/10i/metrics.json
python -m app.eval.run --csv eval/domain_holdout.csv --skip-gate --out data/eval/10i/current
python -c "import os; os.environ['SMARTRESOLVE_PRIORITY_MODEL']='data/eval/10i/domain.joblib'; from app.eval.run import main; main()" --csv eval/domain_holdout.csv --skip-gate --out data/eval/10i/candidate
```

Check that both reports show the trained priority model and transformer. Use the other scenario CSVs with distinct output folders to repeat the regression checks.

### Block 10J combined training

`--domain-csv` adds tickets from all four priority classes. Both files must use the same text and label columns. The trainer rejects missing classes, unrecognized labels, empty examples, duplicate domain tickets and normalized text shared with the base data. It splits each source independently with the same seed, then combines the training rows. The report separates `data_quality.base_test` and `data_quality.supplement_test` so results on the larger source do not obscure performance on the smaller one.

```powershell
python -m app.ai.train_priority --csv data/datasets/tickets_en.csv --text-cols subject body --label-col priority --clean-duplicates --domain-csv training/domain_priority.csv --out data/eval/10j/combined.joblib --report data/eval/10j/metrics.json
python -c "import os; os.environ['SMARTRESOLVE_PRIORITY_MODEL']='data/eval/10j/combined.joblib'; from app.eval.run import main; main()" --csv eval/domain_holdout.csv --skip-gate --out data/eval/10j/scenarios
```

The combined candidate remains experimental. See the [comparison with the earlier models](FINAL_REPORT.md#block-10j-combined-training).

### Block 10K exposure checks and training weights

The priority rules check for reports of private data available to signed-out visitors and records visible across organizations. Matched Critical cases require a human reply. The patterns cover specific English wording and can miss other reports.

For a separate training experiment, add `--balance-sources` to `--domain-csv`. Each observed combination of source and priority gets equal total training weight. The trainer leaves test rows unweighted. The active model remains unchanged. See [the trade-offs](FINAL_REPORT.md#block-10k-exposure-and-false-alerts).

```powershell
python -m app.ai.train_priority --csv data/datasets/tickets_en.csv --text-cols subject body --label-col priority --clean-duplicates --domain-csv training/domain_priority.csv --balance-sources --out data/eval/10k/combined.joblib --report data/eval/10k/metrics.json
```

### Block 10L incident routing

Critical routing also checks for an unfamiliar session acting on an account, reported account takeover, payments the customer denies making, widespread service or dispatch failures and destruction of entire datasets. These checks use short English phrases and skip some hypothetical reports. They apply to both the rules-only fallback and the hybrid classifier. Restart the local server to use the new rules on new tickets. Existing tickets keep their recorded priority.

Run `python -m pytest tests/test_module2.py -k "active_incidents or general_questions"` to check the handoff and routine-case examples. See [Block 10L results](FINAL_REPORT.md#block-10l-critical-incident-routing) for coverage limits.

### Block 10M fresh scenario check

The [48 labelled tickets](../eval/block10m.csv) include twelve routine controls, twelve mixed messages, twelve urgent requests and twelve active incidents. Labels were assigned before the run. The group column is for analysis only. The handoff check covers the 24 urgent requests and active incidents. All 24 were labelled for escalation, so the run cannot measure how often the assistant correctly answers routine requests.

With the local models and Ollama available, run the following from the project root. Use `--skip-gate` for classification only. The evaluation uses the sample knowledge base in a temporary database.

```powershell
python -m app.eval.run --csv eval/block10m.csv --out data/eval/10m/rerun
```

See [Block 10M results](FINAL_REPORT.md#block-10m-fresh-scenario-check) for the distinction between classification and final handoff.

### Block 10 final validation

The [final set](../eval/block10_final.csv) has six synthetic examples per priority.
All 24 have sentiment labels. Thirteen also test the reply decision.
Use the trained priority model, transformer sentiment, local embeddings and
Ollama with the sample articles to reproduce the [final checks](FINAL_REPORT.md#block-10-final-validation).

```powershell
python -m pytest -q tests
node --test tests/dashboard.test.mjs
python -m app.eval.run --csv eval/block10_final.csv --out data/eval/block10_final
```

Check the report for fallback engines or a skipped gate before comparing results.
Generated replies can vary. Review the wording against the article even when the
decision matches the label.

### New files
```
app/ai/labels.py          label sets and the "raise one level" rule
app/ai/sentiment.py       sentiment engines
app/ai/priority.py        priority engines
app/ai/triage.py          combines both, applies the negative-sentiment rule
app/ai/train_priority.py  training script
app/ai/inspect_csv.py     dataset viewer
app/ai/warmup.py          model download and check
app/routers/triage.py     POST /triage/preview (agents and admins): try the AI without making a ticket
```

## Module 2c: hybrid priority
The trained model decides priority, but keyword rules may RAISE it for clear danger phrases
(fraud, hacked, outage, data breach -> Critical; charged twice, locked out -> at least High).
The hybrid engine only escalates. Triage then checks short requests where the model chose Medium with confidence below 0.60. Routine profile updates, receipt requests and clear praise can move to Low if the original sentiment was not Negative and no warning cues are found. Matched cancellation and data deletion requests get at least Medium. The rules-only fallback is unchanged.

The audit log stores the hybrid result as `original_priority` and retains the engine's confidence. The `priority_decided_by` field records `model`, `rules-escalation`, `praise`, `self-service`, `opening-hours`, `prevention` or `account-action`. The negative sentiment increase still applies after this step.

Block 10E adds Critical rules for reports of other customers' records, public exposure of private files, account takeover, encryption with ransom demands and widespread server errors. A narrow whole-ticket match exempts prevention questions from keyword escalation. Additional incident text disables that exception. High and Critical model predictions are preserved. These English phrase checks can miss unfamiliar descriptions.

## Module 3: duplicate ticket detection
Each new ticket is turned into a vector (all-MiniLM-L6-v2, or a no-download word-hashing fallback)
and compared with earlier tickets by cosine similarity. At or above the threshold (0.65 for the
embedding model, 0.60 for the fallback) it is flagged as a possible duplicate. Nothing is closed or
merged automatically; the flag is a hint for agents and is written to the audit log.

- Duplicate information (the flag, the matched ticket, the score) is for agents/admins only. It is computed across all customers, so showing it to a customer would reveal that somebody else wrote something similar.
- `GET /tickets/{id}/similar` (agents/admins) lists the most similar tickets with scores.
- Change the threshold with the environment variable `SMARTRESOLVE_DUPLICATE_THRESHOLD`.
- After changing the embedding engine run `python -m app.ai.reindex`.
- `python -m app.ai.warmup` also downloads the embedding model and prints example scores.
- A simple web page (login, submit ticket, ticket table) is served at `/`.

## Module 4: knowledge base and draft replies (RAG)
Agents can ask for a reply drafted from the organisation's own knowledge base (KB).

1. **Retrieve:** the ticket is compared (by meaning) with KB articles; the best ones above a
   minimum similarity are selected. If none is similar enough, the model is NOT called.
2. **Generate:** a local model (Ollama, default `qwen2.5:3b`) is told to answer ONLY from those
   articles, or to reply `NO_ANSWER`. It cites articles like `[KB-3]`.
3. **Record:** every draft stores its sources, similarity scores, model and time, and is audit-logged.

Nothing is sent to the customer automatically yet (that is the confidence gate, Module 5).

Setup: install Ollama (ollama.com), then `ollama pull qwen2.5:3b`. Check: `GET /health/llm`.

```
python -m app.kb.cli import-json kb\sample_articles.json      # 12 demo articles (invented demo policies)
python -m app.kb.cli import-csv data\datasets\tickets_en.csv --title-col subject --content-col answer --category-col queue --limit 300
python -m app.kb.cli search "I was charged twice"              # shows scores, to tune the cut-off
python -m app.kb.cli reindex                                   # after changing the embedding engine
```
API: `POST /tickets/{id}/draft`, `GET /tickets/{id}/drafts` (agents/admins);
`GET /kb`, `POST /kb/search` (agents/admins); `POST /kb`, `DELETE /kb/{id}` (admins).
Settings (environment variables): `SMARTRESOLVE_LLM_MODEL`, `SMARTRESOLVE_OLLAMA_URL`,
`SMARTRESOLVE_LLM_TIMEOUT`, `SMARTRESOLVE_KB_MIN_SCORE`.

## Module 5: confidence gate (auto-resolve or escalate)
After a ticket is submitted and triaged, a background step drafts a reply and the gate decides:

    score = 0.45*retrieval + 0.10*classifier + 0.45*grounding - 0.15*sentiment_confidence (if Negative)

- retrieval = similarity of the best knowledge-base article (scaled 0..1)
- classifier = the priority model's confidence
- grounding = share of reply sentences supported by the articles (similarity check, see `app/ai/grounding.py`)

Safety overrides always escalate: no usable draft, model unavailable, pipeline error, or final priority Critical.
Otherwise score >= threshold (0.70, env `SMARTRESOLVE_GATE_THRESHOLD`) -> `resolved_by_ai`, else `escalated`.
The customer sees the AI reply (without internal [KB-n] markers) and can press "Not solved" to reach a person.
Every decision stores its score, signals and reason (table `gate_decisions` and the audit log).

API: `GET /tickets/{id}/messages`, `POST /tickets/{id}/reopen` (customer), `GET /tickets/{id}/gate`,
`GET /gate/stats` (agents/admins). Set `SMARTRESOLVE_PIPELINE=off` to disable the background step.
The weights and thresholds in `app/config.py` are starting values, not tuned results.

Grounding (hybrid): a sentence is supported if it is similar enough to an article sentence/clause, or
slightly less similar while its content words are found in the articles; any number that is in neither the
articles nor the ticket makes it unsupported. Check the rule with the real model: `python -m app.ai.calibrate_grounding`.
Grounding compares each reply sentence with the article's sentences AND their clauses (short steps come from long sentences).
If Ollama is not running when a ticket arrives, the ticket is escalated to a human (override `ai_unavailable`); it is not left open.
Tickets still `open` (made before Module 5) can be processed with
`python -m app.services.reprocess` (options: `--ids 3 5`, `--limit 5`).
A ticket is claimed atomically (`open` -> `processing`), so two workers can never decide the same ticket. A ticket that stays
`open`/`processing` for more than 10 minutes (server restarted or crashed) is picked up again by the background check.

## Common problems
- `py` not found: install Python from python.org and tick "Add to PATH".
- Scripts disabled: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.
- Do not press Ctrl+C during the large installs; the first run can be quiet for minutes.

### Module 5e - negative sentiment no longer creates Critical tickets
Negative sentiment still raises priority by one level, but never above High (`NEGATIVE_RAISE_CAP` in `app/config.py`). Critical now comes only from the model or the rules (hacked, fraud, outage, breach...). Reason: with stacking, an ordinary complaint ("my reset email has not arrived for 20 minutes") became Critical and could never be auto-resolved. Angry customers are still protected by the confidence penalty in the gate and by the grounding check. Limitation: this cap was chosen from a handful of test tickets, not from a labelled evaluation.

### Module 6 - auto-assignment and SLA timers
- **Category**: when a ticket goes to a human, its category is the category of the best-matching knowledge-base article (`General` if no article is similar enough).
- **Assignment** (`app/services/assignment.py`): active agents with free capacity only; agents whose skills (KB categories) include the ticket's category are preferred, otherwise any free agent; lowest load (open/capacity) wins, ties go to fewer tickets then lower id. If everyone is full the ticket waits and is assigned (most urgent first) when someone frees up, resolves a ticket, or an admin changes skills/capacity. Agents without a profile are generalists with capacity 5.
- **SLA** (`app/services/sla.py`): first-response target by priority (Critical 15 min, High 60, Medium 240, Low 480; `SMARTRESOLVE_SLA_SCALE` multiplies these for demos). The clock starts when the ticket is escalated (also when a customer presses "Not solved"). States: running, at_risk (75 % elapsed), breached, met, met_late. Warnings and breach alerts are created once each, for the assigned agent and all admins, by a check that runs every 60 s inside the server (`SMARTRESOLVE_SLA_INTERVAL`, 0 = off) or on demand (`POST /admin/sla/scan`).
- **Agent reply** `POST /tickets/{id}/reply` (assigned agent or admin): stops the SLA clock; `resolve: true` closes the ticket (status `resolved`).
- **Notifications** (in-app bell, refreshed every 8 s): assigned, SLA warning, SLA breach. Endpoints: `GET /notifications`, `POST /notifications/{id}/read`, `POST /notifications/read-all`.
- **Admin**: `GET/PUT /admin/agents`, `POST /tickets/{id}/assign`, `GET /sla/overview`; CLI `python -m app.agents`, back-fill of older escalated tickets `python -m app.services.backfill`.
- Limitations: only a first-response SLA (no resolution SLA, no business hours or holidays); category comes from the nearest KB article, so it is only as good as the KB; skill names must match KB category names.

### Module 6b
- Agent skills/capacity are edited in an inline form (Save/Cancel, validation, confirmation message) instead of pop-up prompts.
- A manual assignment that would exceed the agent's capacity is refused with a message; the admin can confirm to assign anyway (`force: true`). Automatic assignment never exceeds capacity.

### Module 6c
- Fixed: the Agents table could show every agent twice when two refreshes overlapped (for example right after Save). The rows are now built first and swapped in once.
- Lowering an agent's capacity below the number of tickets they already hold does not take tickets away; the table then shows e.g. 8 / 5 until tickets are resolved or reassigned.


### Module 6d - full audit of modules 1-6 (what was found and fixed)
Found by an independent read of the code plus attack-style tests; every item has a regression test in `tests/test_audit.py`.
- **Gate**: a high retrieval/classifier score could auto-resolve a reply in which some sentences were unsupported. Now ANY unsupported sentence escalates (override `ungrounded`, `GATE_MIN_GROUNDING`).
- **Grounding**: the polite-filler filter matched word prefixes ("Hi" in "Higher fees...") and dropped every sentence under 4 words, so invented claims and numbers skipped the check. Filler must now be a whole short sentence without numbers; every other sentence is checked.
- **Privacy**: customers no longer see the duplicate flag (computed across all customers) or the assigned agent's id.
- **Input**: whitespace-only subjects/descriptions/replies/names are rejected; login fields are length-limited.
- **Login**: no hard-coded default signing key any more (random key kept in `data/secret.key`, or set `SMARTRESOLVE_SECRET`); 5 failed logins per account and address lock that pair for 10 minutes (429); the same hashing work is done for unknown emails.
- **Priority rules**: whole-word matching (no "how to" inside "show tomorrow"), curly apostrophes, and more danger phrases (compromised, stolen, phishing, without my permission ...).
- **Pipeline**: tickets could stay `open` forever after a restart (now recovered), two workers could decide one ticket (now an atomic claim), a failed triage left the priority empty so a Critical ticket got the Medium SLA (now saved).
- **Assignment**: deactivating an agent now hands their tickets on; manual assignment to an inactive agent is refused; the previous agent is notified of a reassignment; one assignment decision at a time (lock); an escalated ticket whose routing failed is routed by the next pass; routing twice no longer restarts the SLA clock.
- **Customers** can reopen a ticket an agent resolved (not only one the AI answered).
- Smaller: internal `[KB-n]` markers are stripped in all their variants; duplicate sign-up race returns 409; drafts of a missing ticket return 404; the Reply box reuses the existing AI draft instead of calling the model each time.

Known limits that remain (by design or not fixable here):
- Grounding checks similarity, word overlap and explicit time periods. Customer-provided numbers such as order references can be repeated. A customer's message alone cannot establish a policy duration.
- `/health/llm`, `/docs` and `/openapi.json` are open (handy for a local project; restrict them before any real deployment).
- Login throttling and the assignment lock live in the server process (fine for one server, not for several).
- The priority model is 57.5% accurate on synthetic data and the knowledge base is demo content; thresholds were tuned on small samples.

## Module 7: canned responses, CSAT and live notifications

- **Canned responses.** Eight generic demo templates are added the first time the server starts (and never again, even if you deactivate them). Admins add, edit and deactivate templates in the *Canned responses* card. Agents pick one from the *Reply* box; `{customer_name}`, `{ticket_id}`, `{agent_name}` and `{subject}` are filled in for that ticket, and the agent can edit the text before sending. Other braces are left as written. Routes: `GET /canned?ticket_id=`, `GET/POST /admin/canned`, `PUT /admin/canned/{id}`.
- **CSAT.** After a ticket is answered by the AI or resolved by an agent, the customer can rate it 1 to 5 with an optional comment (`POST /tickets/{id}/csat`; rating again replaces the earlier rating). A rating of 1 or 2 alerts the admins. `GET /csat/summary` gives the average, distribution, response rate, AI vs agent averages and per-agent averages (agents see only their own row). The ticket is credited to the agent assigned when the customer rated it.
- **Live notifications.** `GET /notifications/stream` is a server-sent-events stream. The page keeps it open and shows a pop-up and refreshes the ticket list the moment something happens, so the 8-second polling is now only a 15-second safety net. Customers are now notified too: ticket escalated, answered by the AI, agent replied, resolved. The stream ends after 300 s and the page reconnects from the last id it saw, so nothing is missed.
- **Known limits.** The stream checks the database once per second (near-real-time, not instant push); it works within one server process. Templates are demo text, not real company policy. CSAT numbers in a demo are from test clicks, not real customers.
- Tests: see Module 7c below.

### Module 7b (UI fixes)
- The login now survives a page refresh. It is kept in the browser tab's session storage, so each tab keeps its own user (you can have customer, agent and admin open in different tabs), it is gone when the tab is closed, and Log out clears it. An expired or invalid login returns to the login form.
- The Reply, Draft, Why? and Replies panels are scrolled into view when opened (they open above the ticket list, so they were easy to miss when the list was scrolled down). Sending a reply now also shows a pop-up, either "Reply sent" or the error.

### Module 7c (re-check of Module 7: bugs found and fixed)
- **Ctrl+C hung the server** while any page was open (the live stream kept the connection busy). The stream now ends on Ctrl+C/SIGTERM, and streams are limited to 60 s (the page reconnects from the last id it saw, so nothing is missed). Measured: server stops in about 0.5 s with two open streams.
- **CSAT credit.** A rating is credited to whoever sent the last agent message (an admin resolving a ticket is no longer counted as the AI).
- **Reopening** a ticket removes the earlier rating (it was for the answer the customer rejected); the response rate can never exceed 100%.
- A **double click** on the first rating no longer returns an error; editing a low rating no longer sends the admins repeat alerts.
- The stream rejects absurd `last_id` / `Last-Event-ID` values and a too-fast `interval` instead of crashing or hammering the database.
- **Page:** pop-ups stack (max 4) instead of covering each other; a burst of notifications causes one refresh; an open Replies panel updates by itself when the agent replies (unless the customer is typing); a slow answer for a ticket you already left can no longer appear under another ticket; a short network error on refresh no longer logs you out.
- **New command** `python -m app.sla_reset` restarts the SLA clock on unanswered escalated tickets (for old demo data that shows thousands of minutes overdue).
- Tests: 226 expected on your laptop (225 passed here + the torch test).

## Module 8: dashboards and analytics

Every role now opens on its own dashboard (Hide/Show button, period selector 7 / 30 / 90 days / all time):

- **Customer:** "My summary": own tickets, answered by the AI, resolved by an agent, waiting for an agent, waiting for your rating, average time to first reply. Customers only ever see their own numbers (`GET /analytics/mine`).
- **Agent:** "Your queue right now" (open, at risk, breached, resolved, your average first response, your CSAT) plus the team charts. An agent never sees a colleague's row.
- **Admin:** everything, plus the Agents table and **Export tickets (CSV)** (`GET /admin/export/tickets.csv`, opens in Excel; subjects that start with = + - @ are neutralised so they cannot run as spreadsheet formulas).

Charts are drawn with plain SVG/HTML (no library, works offline), use a colour-blind-checked palette, work in dark mode and on a phone, and every chart has a **Table view** with the exact numbers. `GET /analytics/overview?days=30&tz=330` (tz = your UTC offset in minutes, so "per day" uses your own midnight).

How each number is defined (use these wording in the report):

- **Handled by the AI on its own** = tickets whose confidence gate decided "auto-resolve" / tickets the gate has decided. It is the gate's first decision.
- **AI answers customers rejected** = tickets the gate auto-resolved that the customer later sent back ("Not solved") / tickets the gate auto-resolved.
- **SLA met on time** = answered before the deadline / (answered on time + answered late + breached). Tickets still inside their deadline are not counted yet.
- **Avg first response** counts only tickets an agent has answered, so tickets nobody answered yet are NOT in it; read it together with the SLA numbers.
- **Why the AI passed tickets to a person** = the one reason recorded for each escalation.
- **Tickets created and resolved per day** counts events by day: created = ticket created; resolved = the AI auto-resolved it or an agent resolved it. A ticket reopened and resolved again is counted again.
- All numbers come from your own tickets. In a demo they reflect your test tickets, not real customers; say so in the report.
- Tests: 234 expected on your laptop (233 passed here + the torch test).

### Also fixed in this version
- On a phone the page scrolled sideways because wide tables stretched the layout; wide tables now scroll inside their own card.

### Module 8b: grounding fixes
- A faithful paraphrase is no longer rejected for neutral verbs (click, tap, press, start, begin, simply) that the article words differently.
- Numbers written as words (three, ten, twenty...) are now checked like digits, so "ten times per year" no longer passes against an article saying "three".
- The reply prompt now tells the model to reuse the article's own wording.
- The gate compares recognized English durations with the closest article sentence or clause. It checks units, range endpoints and business-day qualifiers. A mismatch appears under **How the assistant decided**. Unrecognized wording can escape this check, and a valid paraphrase may be escalated if it matches a different clause.

### Module 8c: Ollama dropping out
- If Ollama refuses the connection, the app now starts `ollama serve` itself (local address only, at most once a minute) and retries once. Turn this off with `SMARTRESOLVE_OLLAMA_AUTOSTART=0`.
- `python -m app.services.rerun` (or `--ids 43 44`) re-runs tickets that were escalated ONLY because the model was unreachable and that no agent has touched. They go through the normal draft, grounding and gate steps, so they can still be escalated for a real reason. The earlier decision stays in the audit trail.
- Honest limit: if Ollama is not installed on PATH or fails to start, tickets are still escalated (safe default) and this command is the recovery.

## Module 9: evaluation, demo checklist, password tool
- `python -m app.eval.run` measures priority, sentiment, duplicate detection and the confidence gate on a labelled CSV and writes `data/eval/report.md`, `results.json` and `gate_replies.csv`.
  - Own data: copy `eval/tickets_labelled.csv`, replace the rows, run `python -m app.eval.run --csv mine.csv`. Blank columns are skipped.
  - For labelled tickets assigned High, the report and `triage.priority.high_review` in the JSON show the decision source, the base confidence and whether the priority rules independently matched High. Review the ticket before treating a missing rule match as an error.
  - Block 10D uses 40 new synthetic scenarios. Run `python -m app.eval.run --csv eval/triage_holdout.csv --skip-gate --out data/eval/10d` to check priority and sentiment separately from the original evaluation. See [the results and limitations](FINAL_REPORT.md#block-10d-fresh-scenarios).
  - The 40 scenarios became regression cases during Block 10E. Use a separate output directory for revised results. Run `python -m app.eval.run --csv eval/incident_probes.csv --skip-gate --out data/eval/10e-recheck` for the additional 12 priority checks.
  - `--skip-gate` runs without the model. `--gate-limit 10` tests only the first 10 gate tickets (each takes up to a minute).
  - The report warns loudly when a fallback engine (rules, word list, hashing) ran instead of the real model; such numbers must not be quoted.
  - Reported with 95% intervals. The gate section counts **unsafe auto-resolves** (tickets that needed a human but the AI answered) separately from answerable tickets the AI merely did not resolve.
  - Honest limits: the starter file has 62 tickets written by the project's author; its labels, especially priority, are subjective. 'Resolved by AI' is not 'correct'; check `gate_replies.csv` by reading it.
- `python -m app.set_password user@example.com` changes a password (there was no other way to do it before).
- `docs/DEMO_CHECKLIST.md`: feature-by-feature demo script, and the steps that must be done before real use.

## Final report
See `docs/FINAL_REPORT.md` (what was built, measured results, limits, steps before real use) and `docs/DEMO_CHECKLIST.md`.

## The web interface (version 1.0.0)

The old single-page test screen was replaced by the final interface in `app/static/`:
plain JavaScript modules, no libraries and nothing loaded from the internet (the fonts are
included in `app/static/assets/fonts`). Open http://127.0.0.1:8000 after starting the server.

* **Customers:** Home (ask a question, see recent tickets), My tickets, ticket page with rating and "No, send it to a person".
* **Agents:** Queue (list on the left, ticket on the right, priority shown as a coloured edge), Insights, Knowledge base, Satisfaction. "How the assistant decided" on each ticket shows the confidence score and why it was passed on.
* **Admins:** everything above plus Team, Saved replies and Activity (audit log).
* Light, dark or system theme from the account menu. Works on phone width. Press `/` in the queue to search.
* After updating, press **Ctrl+F5** once so the browser loads the new files (they are also set to revalidate on every load).
* The browser console may show a grey "404" for `/tickets/<id>/csat`. That is normal: it means "not rated yet", and the page handles it.
* Tests: `tests/test_ui_static.py` checks that every page file is served, every import resolves, nothing is loaded from other sites and no `innerHTML` is used.
