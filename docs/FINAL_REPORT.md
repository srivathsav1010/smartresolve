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

All 309 Python tests passed in the Block 10B run. The separate triage recheck used the local trained models.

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

### Block 10B triage recheck
We used errors from the 62 tickets to refine the rules, then reran `app.eval.run.eval_triage` on the same tickets using TF-IDF with rules and the local sentiment transformer. These development scores may overstate performance on new tickets. The original gate results above have not been remeasured.

| Measure | Original | Revised |
|---|---:|---:|
| Final priority correct | 32/62 (51.6%) | 39/62 (62.9%) |
| Critical detected | 6/7 | 7/7 |
| Sentiment correct | 44/62 (71.0%) | 50/62 (80.6%) |
| Neutral detected | 14/32 | 20/32 |
| Negative detected | 22/22 | 22/22 |

### Block 10C priority recheck
On the same 62 development tickets, final priority accuracy rose from 39/62 (62.9%) to 47/62 (75.8%). Eight routine tickets moved from Medium to Low. Low recall rose from 10/25 to 18/25. Medium precision rose from 8/19 to 8/11, while Medium recall stayed at 8/15. High and Critical recall stayed at 14/15 and 7/7 respectively. Sentiment accuracy stayed at 50/62.

The 0.60 confidence cutoff and phrase checks are heuristics informed by these examples. An independent evaluation should include mixed requests where a customer thanks support and reports a new issue in the same message.

### Block 10D fresh scenarios

The [40 synthetic tickets](../eval/triage_holdout.csv) were written and labelled before running the models, with ten per priority. Low covers routine questions and praise, Medium covers ordinary issues and account actions, High covers time-sensitive or blocking problems, and Critical covers active compromise, data exposure, widespread loss or service failure. Sentiment reflects wording, so even a Critical incident can be Neutral.

The author knew the rules. No subject or description exactly repeats the development set after case and whitespace normalization. These examples test new wording under a deliberately balanced mix. They do not estimate live traffic or provide independent human labels.

| Measure | 62 development tickets | 40 fresh tickets |
|---|---:|---:|
| Correct priority | 47/62 (75.8%) | 19/40 (47.5%) |
| Low detected | 18/25 | 2/10 |
| Medium detected | 8/15 | 4/10 |
| High detected | 14/15 | 8/10 |
| Critical detected | 7/7 | 5/10 |
| Correct sentiment | 50/62 (80.6%) | 32/40 (80.0%) |

The local TF-IDF model with rules and the sentiment transformer ran without fallback. Bypassing only Block 10C's priority adjustment in a second run produced identical final priority and sentiment labels for every fresh ticket. The development gain did not repeat here. All eight sentiment errors were Neutral tickets classified as Negative.

**Review the five missed Critical cases first.** Other customers' invoices (C02), publicly accessible private files (C07) and a site-wide 503 failure (C09) received Medium. Account takeover (C04) and files encrypted for ransom (C06) received High. The prevention question L10 triggered Critical on the word “phishing”. The five misses bypass the mandatory Critical handoff rule. This run did not test whether other checks would escalate them.

Reproduce with `python -m app.eval.run --csv eval/triage_holdout.csv --skip-gate --out data/eval/10d`. Use a fresh evaluation set after tuning on these errors. The optional cutoff diagnostic splits by row order, so its two halves have different priority mixes and should not guide tuning here.

### Block 10E incident routing

The new incident checks corrected C02, C04, C06, C07 and C09. The prevention question L10 moved from Critical to Low. The other 34 final priorities stayed the same.

| Synthetic set | Correct priorities before | Correct priorities after | Critical detected after |
|---|---:|---:|---:|
| Development | 47/62 | 47/62 | 7/7 |
| Block 10D | 19/40 | 25/40 | 10/10 |
| Additional incident checks | 5/12 | 8/12 | 6/6 |

The [12 additional cases](../eval/incident_probes.csv) were written after the first revision. That version missed one account mix-up and flagged two routine questions as Critical. A second revision corrected those Critical decisions. P08 and P10 still received High from the trained model, while P09 and P11 received Medium. All four were labelled Low.

These are regression results because the errors informed the fixes. None of the sets remains an untouched measure of generalization. Automated tests verify that matched Critical tickets go to a person even with a fully grounded draft. The CSV runs measured classification without generating replies.

### Block 10F review of High predictions

The evaluation now shows how each labelled ticket reached High. On the 40-ticket set, 18 tickets received High. Eight matched the expected priority. Of the ten overrated cases, eight came from model predictions without a matching High rule and two came from the sentiment increase. On the 62-ticket set three genuine High cases also came from model predictions without a matching High rule. We retained the safeguard against automatically lowering High predictions.

The revised Medium checks corrected L05 (opening hours) and L09 (positive feedback on a guide). Final priority accuracy reached 27/40 (67.5%). No final priority changed on the other two sets, which remained at 47/62 and 8/12. These comparisons reuse the same synthetic scenarios.

### Block 10G training audit

The English training file contains 11,923 tickets, with 2,400 Low, 4,952 Medium and 4,571 High labels. No exact ticket text overlapped the training and test splits. There were no Critical labels, so the classifier alone cannot identify that class.

The original split used seed 42 and reserved 2,385 rows for testing. We compared feature and regularization settings on a separate 20% validation split of the remaining 9,538 rows using seed 163. Keeping word unigrams and bigrams and raising logistic regression C from 1 to 4 reduced false High predictions from 283 to 272 and increased High detections from 415 to 429 on validation.

| Classifier on the original test split | Accuracy | Macro F1 | High caught | False High |
|---|---:|---:|---:|---:|
| Active C=1 | 57.53% | 0.5626 | 576/914 | 344 |
| Candidate C=4 | 60.71% | 0.5947 | 601/914 | 350 |

The candidate gained 57 High detections and lost 32. With hybrid triage enabled, correct priorities fell from 47 to 40 on the 62-ticket set and from 27 to 26 on the 40-ticket set. Both configurations scored 8/12 on the additional cases and detected all 23 known Critical cases across the three sets. We kept C=1 active because the candidate increased false High predictions and missed previously detected urgent cases. These checks reuse existing data.

### Block 10H four-class training trial

We evaluated two sources of Critical examples without altering the active model or the source files.

1. In `customer_support_tickets.csv`, 223 rows belonged to 90 groups with inconsistent priorities. Removing these and 20 redundant copies left 8,226 rows with zero normalized text overlap across splits. Classifier accuracy was 25.52% against a 25.88% majority baseline. It detected 106 of 414 Critical tickets and incorrectly flagged 329 others. The trainer rejected this model.
2. We added [40 synthetic incident examples](../training/critical_examples.csv) to the English dataset. We reserved eight of the 40 for testing and kept the same 2,385 English test tickets. No normalized ticket text from the supplement matched the three scenario sets. The classifier detected 4 of 8 reserved Critical tickets. English test accuracy fell from 57.53% to 55.97%. False High predictions fell from 344 to 341, while High detections fell from 576 to 562.

| Combined model and rules | Current correct | Trial correct | Trial false Critical |
|---|---:|---:|---:|
| Development | 47/62 | 39/62 | 8 |
| Block 10D | 27/40 | 23/40 | 4 |
| Additional incident checks | 8/12 | 8/12 | 2 |

Both configurations caught all 23 known Critical cases. The trial added 14 false Critical alerts and remains experimental. Because all Critical training examples came from one small synthetic source, the model may have learned wording specific to that source. For the next trial, collect routine and urgent tickets from the same source and have reviewers label them using the same severity criteria.

### Block 10I balanced domain training

The [200 synthetic examples](../training/domain_priority.csv) cover access, billing, orders, data and service. Each topic has ten examples per priority. Low covers routine questions and praise, Medium covers ordinary service requests or problems with workarounds, High covers blocked work or time-sensitive loss, and Critical covers active compromise, major data loss or exposure and widespread failure.

We wrote and labelled [40 separate cases](../eval/domain_holdout.csv) before training. Each topic has two cases per priority. No normalized subject and body pair overlaps between training, this set and the earlier evaluation files. One author designed both new sets, so shared writing style could inflate performance.

We used the existing word TF-IDF and balanced logistic regression settings with C=1 and seed 42. Only subject and body were features. The candidate trained on 160 rows and correctly classified 33 of 40 internal test rows. On the separate 40 cases the classifier alone scored 30/40. Adding the routing rules and sentiment adjustment yielded 28/40. The gate and generated replies were outside this evaluation.

| Combined model and rules | Active correct | Candidate correct | Critical detected, active | Critical detected, candidate |
|---|---:|---:|---:|---:|
| New reserved cases | 14/40 | 28/40 | 2/10 | 9/10 |
| Block 10D | 27/40 | 31/40 | 10/10 | 10/10 |
| Incident checks | 8/12 | 11/12 | 6/6 | 6/6 |
| Original development | 47/62 | 44/62 | 7/7 | 7/7 |

Both systems assigned Low to D31, a report that people without accounts can browse names and diagnoses. The candidate correctly classified all ten High cases in the new set, but only five Medium and four Low cases.

**Deployment decision.** Retain the active model. On the original 2,385 English test rows, the candidate classifier matched 22.47% of labels versus 57.53% for the active classifier. This source lacks a Critical label, so the 616 Critical predictions cannot be validated against it. Even allowing for that mismatch, 323 of 914 High cases received Low compared with 115 previously. A trial combining both sources needs consistent severity labels and independent review before deployment.

### Block 10J combined training

Separate stratified splits with seed 42 preserved the previous test rows. The candidate trained on 9,538 English and 160 domain tickets with balanced class weights and C=1. No normalized ticket text crossed the training and test splits. The classifier scored 56.10% on the 2,385 English test rows and 28/40 on the internal domain test, detecting 7/10 Critical labels in that internal test.

| Measure | Active | Domain only | Combined |
|---|---:|---:|---:|
| English classifier accuracy | 57.53% | 22.47% | 56.10% |
| English High correctly classified | 576/914 | 215/914 | 560/914 |
| English High classified Low | 115 | 323 | 126 |
| Domain scenarios with rules | 14/40 | 28/40 | 29/40 |
| Block 10D with rules | 27/40 | 31/40 | 28/40 |
| Incident checks with rules | 8/12 | 11/12 | 11/12 |
| Original development with rules | 47/62 | 44/62 | 42/62 |

The combined system detected 32/33 Critical cases across the four scenario sets and produced 12 false Critical alerts. It caught the patient directory exposure (D31) but assigned Low to delivery addresses and door codes exposed across shops (D23). These are reused synthetic cases. No automated replies were generated or evaluated.

**Decision.** Keep the existing model active. The combined trial recovered much of the English performance lost in Block 10I but still missed more High tickets than the current classifier. Both the current system and the trial need better coverage of reports that expose someone else's data.

### Block 10K exposure and false alerts

The revised English rules caught delivery details visible across shops (D23) and public access to a clinic register (D31). These were the only two matches for the new checks across the four scenario sets. Tests also cover permissions questions, negation and unrelated sentences. The checks do not cover every phrasing.

All 12 false Critical alerts in Block 10J came from model predictions. The new experiment gives equal total weight to each of the seven observed source and priority pairs. It keeps the 9,698 training rows and both test splits fixed. The same routing rules apply to all three models below.

| Configuration | Correct priorities out of 154 | Critical detected | False Critical alerts | Exact High matches on English classifier test |
|---|---:|---:|---:|---:|
| Active model with updated rules | 98 | 27/33 | 0 | 576/914 |
| Block 10J with updated rules | 111 | 33/33 | 12 | 560/914 |
| Source-balanced experiment | 116 | 33/33 | 2 | 526/914 |

The two remaining false alerts were High tickets about an app closing and a failed checkout with money deducted. The experimental system also rated a time-sensitive perishable delivery Low. Its English classifier accuracy fell from 56.10% for Block 10J to 51.32%, and High tickets labelled Low rose from 126 to 161. The internal domain test improved from 28/40 to 32/40 overall, but Critical detection fell from 7/10 to 6/10 before rules.

**Decision.** Keep the new exposure rules with the current model and leave source balancing opt-in. The active configuration still misses six Critical cases (D07, D08, D15, D24, D32 and D39). The 154 scenarios are reused regression cases. The exposure rules were designed after reviewing these examples.

### Block 10L Critical incident routing

The updated rules elevated six previously missed tickets to Critical. D07 and D08 described account abuse, D15 described purchases the customer denied making, D24 and D39 described widespread failures and D32 reported that the live database and its snapshots had been wiped. No other final priorities changed across the four scenario files.

| Active configuration | Block 10K | Block 10L |
|---|---:|---:|
| Critical detected | 27/33 | 33/33 |
| False Critical alerts | 0/121 | 0/121 |
| Correct priority across all cases | 98/154 | 104/154 |
| Correct priority on the 40 domain cases | 16/40 | 22/40 |

All 33 Critical tickets triggered the human handoff even when the gate was given a simulated fully grounded draft and maximum retrieval score. The two experimental models retained their previous final priorities, including their false alerts. Neither was deployed. These are regression checks on synthetic examples used to design the rules. They do not establish performance on unseen reports or test actual generated replies.

### Block 10M fresh scenario check

The [48 synthetic tickets](../eval/block10m.csv) use unfamiliar wording, mixed complaints and routine questions about serious topics. Labels were set before testing, without independent human review. Each priority has 12 examples. The model and rules stayed fixed during this evaluation.

| Measure | Correct | Share |
| --- | ---: | ---: |
| Priority | 31/48 | 64.6% |
| Low | 4/12 | 33.3% |
| Medium | 7/12 | 58.3% |
| High | 12/12 | 100% |
| Critical | 8/12 | 66.7% |
| Sentiment | 29/48 | 60.4% |

The system assigned Medium to impersonation (M02), exposure of another patient's results (M26) and diverted payouts (M44). It assigned Low to a publicly accessible salary spreadsheet (M45). Five of 36 other tickets triggered false Critical alerts (M01, M22, M23, M34 and M42), including questions about prevention and planned outages.

In an isolated run with local Qwen 2.5 3B and the sample knowledge base, all 24 High and Critical cases went to a person. The recorded reasons were no draft (22), required follow-up (1) and priority (1). All four missed Critical cases escalated because there was no draft. Their lower priority could still delay a response.

In a separate simulation with a draft, maximum article match and grounding, and no content flags, the gate would allow automatic replies for all four misses. The observed handoffs therefore depend on the available articles and drafts. This subset included no answerable controls, so it cannot measure successful automatic resolution.

### Block 10N Critical priority regression

The rules now detect reports of impersonation, another patient's results, diverted
payouts and payroll downloads without authentication. Educational requests,
outage schedules and stale notices only qualify for exceptions when the complete
ticket matches. The trained model can still assign a higher priority.

| Synthetic set | Exact priority | Critical detected | False Critical |
| --- | ---: | ---: | ---: |
| Block 10M | 38/48 | 12/12 | 0/36 |
| Incident probes | 8/12 | 6/6 | 0/6 |
| Domain holdout | 22/40 | 10/10 | 0/30 |
| Triage holdout | 27/40 | 10/10 | 0/30 |

Block 10M informed these changes, so its improvement from 31 to 38 exact
matches measures regression performance. M22 (stale status) and M23 (outage
calendar) still received High instead of Medium and Low respectively.
The hybrid classifier also identified all eight new incident examples in
`tests/test_module2.py` and assigned none of the eight new controls Critical.
These targeted examples test specific wording. They do not estimate performance
on live traffic. The handoff tests used a simulated fully grounded draft.

### Block 10 final validation

Blocks 10O and 10P adjusted how the system interprets short corrections, planned
maintenance, stale status notices and routine questions. Weak model predictions
can change when the text supports a routine request. Critical predictions are
preserved. Repeated authentication failures and a completed payment followed
by a failed checkout now trigger High priority. The automatic reply gate still
uses the original sentiment and confidence.

The table compares Block 10N with the final hybrid priority and transformer
sentiment system. The first five sets informed development. The final 24
synthetic cases were labelled before the changes and evaluated afterwards.
They cover familiar topics with different wording and lack independent human review.

| Set | Priority before | Priority after | Sentiment before | Sentiment after |
| --- | ---: | ---: | ---: | ---: |
| Block 10M | 38/48 | 45/48 | 29/48 | 35/48 |
| Domain holdout | 22/40 | 26/40 | Unlabelled | Unlabelled |
| Triage holdout | 27/40 | 32/40 | 32/40 | 33/40 |
| Incident probes | 8/12 | 8/12 | Unlabelled | Unlabelled |
| Original labelled tickets | 47/62 | 47/62 | 50/62 | 50/62 |
| [Final scenarios](../eval/block10_final.csv) | — | 20/24 | — | 22/24 |

Across the five reused sets, false High predictions fell from 38 to 27 and
missed High cases fell from seven to five. The final scenarios had two false
High predictions (phishing prevention and holiday hours) and two Medium
requests classified Low (notification language and an invoice tax discrepancy).
The system interpreted a factual gateway failure as Negative and a thank-you
with an order correction as Neutral. It identified all six Critical cases
with zero false Critical alerts in this set.

Fresh priority accuracy of 83.3% fell short of the proposed 90% target.
Sentiment reached 91.7% against an 85% target, though Block 10M still scored
72.9%. These small samples do not establish production accuracy.

#### Workflow and release checks

Block 10Q ran the reply decision on 13 labelled cases in an isolated database
with the sample articles and local Qwen 2.5 3B. All 12 required handoffs
escalated. Nine lacked a usable draft and three required follow-up. F01 was
the only answerable case. Its automatic reply matched KB-5, including the
verification step, and had a grounding score of 1.0. One example is insufficient
to estimate answer quality across the knowledge base.

Block 10R verified 446 Python tests and eight JavaScript dashboard tests.
The automated suite covers agent replies, customer follow-up, reopening,
assignment, deadlines and access controls. These checks used test data.
The final pass did not include a manual browser walkthrough. The trained
priority artifact was unchanged.

### Browser verification and accessibility follow-up

After Block 10, a scripted Chrome walkthrough used seeded demo accounts in a
temporary SQLite database. The browser checks used fallback sentiment and
embeddings with generation disabled to exercise the human handoff. The local
model evaluation above covered AI replies separately.

The first pass reproduced a skip link that changed the route and staff links
that extended beyond the visible navigation. After the changes, keyboard
activation of the skip link kept Activity open and focused the main content.
The compact menu opened all seven staff destinations at 320 CSS pixels.
The walkthrough checked ticket submission, agent reply, resolution, rating,
reopening, filter focus, notifications and dark mode. The reply controls fit
at 320, 375, 981, 1024 and 1280 CSS pixels. This was a functional browser
check. Visual review and screen reader testing remain outstanding.

## 3. Known limits (stated plainly)
- **Sentiment can still misread routine requests.** The new rules check a limited set of phrases. Mixed complaints can slip through, so the reply gate keeps the original sentiment penalty.
- **Priority remains uncertain.** The final configuration misclassifies 41 of the original 154 synthetic tickets. Phrase checks can miss new wording or mistake hypothetical incidents for real ones.
- **Grounding has limits.** The duration check flags common changes such as replacing business days with weeks or combining endpoints from different ranges. It does not verify every policy condition or time expression. Staff can review the matched evidence under **How the assistant decided**, and customers can reopen tickets.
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
