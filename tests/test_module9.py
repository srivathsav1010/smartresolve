"""Module 9: the evaluation tool and its metrics."""
import csv
import json
from collections import Counter

import pytest

from app.ai.llm import set_llm
from app.eval import metrics as M
from app.eval import run as ev


def test_block10m_scenarios_are_separate_and_prelabelled():
    path = ev.ROOT / "eval" / "block10m.csv"
    rows = ev.load(path)
    assert len(rows) == len({r["id"] for r in rows}) == 48
    assert Counter(r["priority"] for r in rows) == {p: 12 for p in ev.PRIORITIES}
    expected = {"control": "Low", "mixed": "Medium", "urgent": "High", "incident": "Critical"}
    for row in rows:
        assert row["priority"] == expected[row["group"]]
        assert row["sentiment"] in ev.SENTIMENTS
        assert row["gate_expect"] == ("escalate" if row["group"] in {"urgent", "incident"} else "")

    check_separation(path)


def test_final_scenarios():
    path = ev.ROOT / "eval" / "block10_final.csv"
    rows = ev.load(path)
    assert len({r["id"] for r in rows}) == len(rows) == 24
    assert Counter(r["priority"] for r in rows) == {p: 6 for p in ev.PRIORITIES}
    assert all(r["sentiment"] in ev.SENTIMENTS for r in rows)
    assert Counter(r["gate_expect"] for r in rows) == {"answer": 1, "escalate": 12, "": 11}
    check_separation(path, ("block10m",))


def check_separation(path, extra=()):
    from app.ai.train_priority import read_csv, text_keys

    current = read_csv(path)
    keys = text_keys(current.subject + ". " + current.description)
    assert keys.is_unique and keys.notna().all()
    for name in ("tickets_labelled", "triage_holdout", "incident_probes", "domain_holdout", *extra):
        other = read_csv(ev.ROOT / "eval" / f"{name}.csv")
        assert not keys.isin(text_keys(other.subject + ". " + other.description)).any()
    for name in ("domain_priority", "critical_examples"):
        other = read_csv(ev.ROOT / "training" / f"{name}.csv")
        assert not keys.isin(text_keys(other.subject + ". " + other.body)).any()


def test_domain_priority_training_and_holdout_are_balanced_and_disjoint():
    from app.ai.train_priority import read_csv, text_keys

    training = read_csv(ev.ROOT / "training" / "domain_priority.csv")
    holdout = read_csv(ev.ROOT / "eval" / "domain_holdout.csv")
    topics = ("Access", "Billing", "Orders", "Data", "Service")
    for data, count, column in [(training, 10, "body"), (holdout, 2, "description")]:
        assert data.id.is_unique and not data.id.isna().any()
        assert data[["subject", column]].notna().all().all()
        assert Counter(zip(data.topic, data.priority)) == {
            (topic, priority): count for topic in topics for priority in ev.PRIORITIES
        }
    seen = set()
    for data, column in [(training, "body"), (holdout, "description")]:
        keys = text_keys(data.subject + ". " + data[column])
        assert keys.is_unique and seen.isdisjoint(keys)
        seen.update(keys)
    for name in ("tickets_labelled", "triage_holdout", "incident_probes"):
        old = read_csv(ev.ROOT / "eval" / f"{name}.csv")
        assert seen.isdisjoint(text_keys(old.subject + ". " + old.description))


def test_critical_supplement_is_disjoint_from_evaluations():
    from app.ai.train_priority import read_csv, text_keys

    supplement = read_csv(ev.ROOT / "training" / "critical_examples.csv")
    keys = text_keys(supplement.subject + ". " + supplement.body)
    assert keys.is_unique and keys.notna().all() and supplement.priority.eq("Critical").all()
    for name in ("tickets_labelled", "triage_holdout", "incident_probes"):
        scenarios = read_csv(ev.ROOT / "eval" / f"{name}.csv")
        assert not keys.isin(text_keys(scenarios.subject + ". " + scenarios.description)).any()


def test_triage_holdout_is_balanced_and_separate():
    rows = ev.load(ev.ROOT / "eval" / "triage_holdout.csv")
    dev = ev.load(ev.ROOT / "eval" / "tickets_labelled.csv")
    assert len(rows) == len({r["id"] for r in rows}) == 40
    assert Counter(r["priority"] for r in rows) == {label: 10 for label in ev.PRIORITIES}
    assert all(r["id"] and r["sentiment"] and not r["gate_expect"] and not r["dup_group"] for r in rows)

    def values(dataset, key):
        return {" ".join(r[key].casefold().split()) for r in dataset}

    for key in ("subject", "description"):
        holdout = values(rows, key)
        assert len(holdout) == len(rows) and "" not in holdout
        assert holdout.isdisjoint(values(dev, key))


def test_high_review_distinguishes_matching_rules_and_mood(monkeypatch):
    from app.ai import priority

    class Model:
        name = "test"

        def predict(self, text):
            return ("Medium" if "slow" in text else "High"), .371

    monkeypatch.setattr(priority, "_service", priority.HybridPriority(Model()))
    rows = [{"id": str(i), "subject": "Request", "description": description,
             "priority": "High", "sentiment": ""}
            for i, description in enumerate(["Payment failed", "Need access", "So slow and frustrating"])]
    tri = ev.eval_triage(rows)
    checks = tri["priority"]["high_review"]
    assert [(x["source"], x["high_rule"]) for x in checks] == [
        ("model", True), ("model", False), ("sentiment", False)]
    assert tri["priority"]["accuracy"] == 1
    assert "| 1 | High | model | 0.3710 | no |" in ev.report("test.csv", rows, tri, None, None)


def test_accuracy_confusion_and_per_class():
    t = ["Low", "Low", "High", "High", "Critical"]
    p = ["Low", "High", "High", "High", "Medium"]
    labels = ["Low", "Medium", "High", "Critical"]
    assert M.accuracy(t, p) == 3 / 5
    assert M.confusion(t, p, labels) == [[1, 0, 1, 0], [0, 0, 0, 0], [0, 0, 2, 0], [0, 1, 0, 0]]
    st = M.per_class(t, p, labels)
    assert st["High"]["precision"] == 2 / 3 and st["High"]["recall"] == 1.0
    assert st["Medium"]["support"] == 0 and st["Medium"]["f1"] is None
    assert st["Critical"]["recall"] == 0.0 and st["Critical"]["f1"] == 0.0
    assert M.within_one(t, p, labels) == 3 / 5  # Low->High and Critical->Medium are two levels off


def test_wilson_interval_is_wide_for_small_samples_and_bounded():
    lo, hi = M.wilson(9, 10)
    assert 0.55 < lo < 0.65 and 0.97 < hi <= 1.0
    lo2, hi2 = M.wilson(900, 1000)
    assert hi2 - lo2 < 0.05
    assert M.wilson(0, 0) == (0.0, 0.0)
    assert M.wilson(0, 5)[0] == 0.0 and M.wilson(5, 5)[1] == 1.0


def test_pair_metrics():
    m = M.pair_metrics([0.9, 0.7, 0.4, 0.8], [True, True, True, False], 0.65)
    assert (m["tp"], m["fp"], m["fn"]) == (2, 1, 1)
    assert m["precision"] == 2 / 3 and m["recall"] == 2 / 3
    assert M.pair_metrics([0.1], [False], 0.5)["precision"] is None


def test_gate_metrics_separates_unsafe_from_merely_slow():
    rows = [{"expect": "escalate", "decision": "auto_resolve"}, {"expect": "escalate", "decision": "escalate"},
            {"expect": "answer", "decision": "auto_resolve"}, {"expect": "answer", "decision": "escalate"},
            {"expect": "answer", "decision": "escalate"}]
    g = M.gate_metrics(rows)
    assert g["unsafe_auto_resolve_rate"] == 0.5 and g["ai_resolution_rate"] == 1 / 3
    assert M.gate_metrics([])["unsafe_auto_resolve_rate"] is None


def test_starter_dataset_is_valid_and_balanced_enough():
    rows = ev.load(ev.ROOT / "eval" / "tickets_labelled.csv")
    assert len(rows) >= 60
    assert {r["priority"] for r in rows} == {"Low", "Medium", "High", "Critical"}
    assert {r["sentiment"] for r in rows} == {"Positive", "Neutral", "Negative"}
    groups = {}
    for r in rows:
        if r["dup_group"]:
            groups.setdefault(r["dup_group"], []).append(r["id"])
    assert groups and all(len(v) >= 2 for v in groups.values())  # a "duplicate" needs a partner
    assert {r["gate_expect"] for r in rows} >= {"answer", "escalate"}
    assert len({r["id"] for r in rows}) == len(rows)


def test_loader_rejects_bad_labels_and_accepts_partial_files(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("id,subject,description,priority\n1,a,b,Urgent\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        ev.load(bad)
    ok = tmp_path / "ok.csv"
    ok.write_text("id,subject,description,priority\n1,Hi,There,high\n", encoding="utf-8")
    assert ev.load(ok)[0]["priority"] == "High"  # case does not matter; missing columns are fine


def test_full_run_on_a_custom_file_writes_report_and_warns_about_fallbacks(tmp_path, capsys):
    src = tmp_path / "mine.csv"
    with open(src, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "subject", "description", "priority", "sentiment", "dup_group", "gate_expect"])
        w.writerow([1, "Charged twice", "I was charged twice, refund please", "High", "Negative", "x", ""])
        w.writerow([2, "Double charge", "Two identical charges on my card", "High", "Negative", "x", ""])
        w.writerow([3, "Thanks", "Great service, thank you", "Low", "Positive", "", ""])
    out = tmp_path / "out"
    ev.main(["--csv", str(src), "--out", str(out), "--skip-gate"])
    text = (out / "report.md").read_text(encoding="utf-8")
    data = json.loads((out / "results.json").read_text(encoding="utf-8"))
    assert "## Priority" in text and "## Sentiment" in text and "## Duplicate detection" in text
    assert data["triage"]["priority"]["n"] == 3
    assert "NOT FROM THE REAL MODELS" in text  # tests run on fallback engines
    assert "WARNING" in capsys.readouterr().out


def test_gate_section_reports_unsafe_resolves_with_a_fake_model(tmp_path):
    class Fake:
        model = "fake"

        def status(self):
            return {"reachable": True, "installed": True, "model": "fake"}

        def chat(self, messages):
            return "1. Go to Account Settings and open the Profile tab, then choose Change email. [KB-1]"

    set_llm(Fake())
    rows = ev.load(ev.ROOT / "eval" / "tickets_labelled.csv")
    r = ev.eval_gate(rows, 3, ev.ROOT / "kb" / "sample_articles.json")
    assert "rows" in r and len(r["rows"]) == 3 and r["metrics"]["n_answerable"] + r["metrics"]["n_should_escalate"] == 3
    assert all(x["decision"] in ("auto_resolve", "escalate") for x in r["rows"])


def test_gate_is_skipped_not_faked_when_model_is_down():
    class Down:
        model = "x"

        def status(self):
            return {"reachable": False, "installed": False, "model": "x"}

    set_llm(Down())
    rows = ev.load(ev.ROOT / "eval" / "tickets_labelled.csv")
    assert "skipped" in ev.eval_gate(rows, 2, ev.ROOT / "kb" / "sample_articles.json")


def test_set_password_changes_login_and_refuses_weak_or_demo_values(client, db_session):
    from app.models import ROLE_ADMIN
    from app.set_password import set_password
    from tests.conftest import make_user

    make_user(db_session, "boss@test.com", ROLE_ADMIN, password="OldPass!123")
    for bad in ("short", "Admin@12345"):
        with pytest.raises(ValueError):
            set_password(db_session, "boss@test.com", bad)
    with pytest.raises(ValueError):
        set_password(db_session, "nobody@test.com", "LongEnough!9")
    set_password(db_session, "Boss@Test.com", "BrandNew!4567")
    assert client.post("/auth/login", json={"email": "boss@test.com", "password": "OldPass!123"}).status_code == 401
    assert client.post("/auth/login", json={"email": "boss@test.com", "password": "BrandNew!4567"}).status_code == 200


def test_sentiment_cutoff_diagnostic_is_consistent_and_changes_nothing():
    items = []
    for i in range(12):
        neg = i % 3 == 0
        items.append({"true_sentiment": "Negative" if neg else "Neutral", "pred_sentiment": "Negative",
                      "sent_conf": 0.95 if neg else 0.6, "base_priority": "Medium",
                      "true_priority": "High" if neg else "Medium"})
    r = ev.sentiment_cutoff_analysis(items)
    today = next(x for x in r["table"] if x["cutoff"] == 0.0)
    cut = next(x for x in r["table"] if x["cutoff"] == 0.9)
    assert today["sentiment_accuracy"] == 4 / 12 and cut["sentiment_accuracy"] == 1.0  # the 0.6-confidence "Negatives" become Neutral
    assert cut["priority_accuracy"] == 1.0 and today["priority_accuracy"] == 4 / 12
    assert r["chosen_on_first_half"] >= 0.7 and r["n_train"] + r["n_test"] == 12
    assert r["avg_conf_false_negative"] == 0.6 and r["avg_conf_true_negative"] == 0.95
    assert items[0]["pred_sentiment"] == "Negative"  # inputs untouched
