"""Module 9: the evaluation tool and its metrics."""
import csv
import json

import pytest

from app.ai.llm import set_llm
from app.eval import metrics as M
from app.eval import run as ev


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
