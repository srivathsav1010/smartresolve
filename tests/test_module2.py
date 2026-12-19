import json
import random

import pytest

from app.ai import sentiment as sentiment_mod
from app.ai.labels import PRIORITIES, normalize_priority, normalize_sentiment, raise_priority
from app.ai.priority import MLPriority, RulePriority, get_priority_service
from app.ai.sentiment import LexiconSentiment, TransformerSentiment, get_sentiment_service
from app.ai.train_priority import parse_label_map, train
from app.ai.triage import triage_ticket
from tests.conftest import register_customer


# ---------- labels ----------
def test_raise_priority_one_level_and_cap():
    assert raise_priority("Low") == "Medium"
    assert raise_priority("Medium") == "High"
    assert raise_priority("High") == "Critical"
    assert raise_priority("Critical") == "Critical"


def test_normalize_priority_labels():
    assert normalize_priority(" HIGH ") == "High"
    assert normalize_priority("Urgent") == "Critical"
    assert normalize_priority("normal") == "Medium"
    assert normalize_priority("whatever") is None
    assert normalize_priority(None) is None
    assert normalize_priority("p0", {"p0": "Critical"}) == "Critical"


def test_normalize_sentiment_labels():
    assert normalize_sentiment("negative") == "Negative"
    assert normalize_sentiment("LABEL_0") == "Negative"
    assert normalize_sentiment("LABEL_2") == "Positive"
    assert normalize_sentiment("mixed") is None


# ---------- lexicon sentiment ----------
@pytest.mark.parametrize(
    "text,expected",
    [
        ("I was charged twice and this is really frustrating", "Negative"),
        ("This is unacceptable, the worst service ever", "Negative"),
        ("Thanks, great support, the problem is resolved", "Positive"),
        ("How do I change my email address?", "Neutral"),
        ("I am not happy with the delay", "Negative"),  # negation flips "happy"
        ("", "Neutral"),
    ],
)
def test_lexicon_sentiment(text, expected):
    label, conf = LexiconSentiment().predict(text)
    assert label == expected
    assert 0.0 <= conf <= 1.0


# ---------- transformer sentiment (mocked: no download in tests) ----------
def test_transformer_sentiment_maps_labels_with_mock_pipeline():
    seen = {}

    def factory(name):
        seen["name"] = name
        return lambda text, **kw: [{"label": "negative", "score": 0.93}]

    engine = TransformerSentiment(model_name="fake/model", pipeline_factory=factory)
    assert seen["name"] == "fake/model"
    assert engine.predict("bad") == ("Negative", 0.93)


def test_transformer_sentiment_handles_nested_and_old_style_labels():
    factory = lambda name: (lambda text, **kw: [[{"label": "LABEL_2", "score": 0.8}]])
    assert TransformerSentiment("m", factory).predict("x") == ("Positive", 0.8)


def test_transformer_sentiment_unknown_label_raises():
    factory = lambda name: (lambda text, **kw: [{"label": "angry", "score": 0.9}])
    with pytest.raises(ValueError):
        TransformerSentiment("m", factory).predict("x")


def test_auto_backend_falls_back_to_lexicon_when_transformer_fails(monkeypatch):
    monkeypatch.setenv("SMARTRESOLVE_SENTIMENT_BACKEND", "auto")

    def boom(*a, **k):
        raise RuntimeError("model not installed")

    monkeypatch.setattr(sentiment_mod, "TransformerSentiment", boom)
    assert get_sentiment_service().name == "lexicon"


def test_strict_transformer_backend_raises_real_errors(monkeypatch):
    monkeypatch.setenv("SMARTRESOLVE_SENTIMENT_BACKEND", "transformer")

    def boom(*a, **k):
        raise RuntimeError("model not installed")

    monkeypatch.setattr(sentiment_mod, "TransformerSentiment", boom)
    with pytest.raises(RuntimeError):
        get_sentiment_service()


# ---------- rule priority ----------
@pytest.mark.parametrize(
    "text,expected",
    [
        ("We suffered a data breach and customer records leaked", "Critical"),
        ("The whole system is down since morning", "Critical"),
        ("Payment failed and I was charged twice", "High"),
        ("How do I change my display name?", "Low"),
        ("My dashboard looks a bit different today", "Medium"),  # no rule matches -> default
    ],
)
def test_rule_priority(text, expected):
    label, conf = RulePriority().predict(text)
    assert label == expected
    assert conf < 0.7  # rule engine must never look very confident


def test_priority_service_uses_rules_when_model_file_missing():
    assert get_priority_service().name == "rules"


def test_priority_service_falls_back_when_model_file_is_corrupt(monkeypatch, tmp_path):
    bad = tmp_path / "bad.joblib"
    bad.write_text("this is not a model")
    monkeypatch.setenv("SMARTRESOLVE_PRIORITY_MODEL", str(bad))
    assert get_priority_service().name == "rules"


# ---------- training script ----------
def _write_csv(path, rows):
    import csv

    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["subject", "body", "priority"])
        w.writerows(rows)


def _separable_rows(n_per_class=40):
    vocab = {
        "Low": ["question", "information", "wondering", "how", "feature", "suggestion"],
        "Medium": ["slow", "sometimes", "intermittent", "minor", "glitch", "display"],
        "High": ["refund", "charged", "payment", "failed", "locked", "invoice"],
        "Critical": ["breach", "outage", "hacked", "fraud", "down", "dataloss"],
    }
    rng = random.Random(1)
    rows = []
    for label, words in vocab.items():
        for _ in range(n_per_class):
            body = " ".join(rng.choice(words) for _ in range(8))
            rows.append([f"{label} ticket {rng.choice(words)}", body, label.lower()])
    rng.shuffle(rows)
    return rows


def test_training_pipeline_learns_and_model_is_usable(tmp_path):
    csv_path = tmp_path / "t.csv"
    _write_csv(csv_path, _separable_rows())
    out, rep = tmp_path / "m.joblib", tmp_path / "r.json"
    m = train(csv_path, ["subject", "body"], "priority", out, rep)
    assert m["accuracy"] > 0.9 and m["better_than_baseline"] is True
    assert m["rows_used"] == 160 and out.exists() and rep.exists()
    saved = json.loads(rep.read_text())
    assert saved["confusion_matrix"]["labels"] == PRIORITIES

    engine = MLPriority(out)
    label, conf = engine.predict("breach outage hacked fraud down")
    assert label == "Critical" and 0.0 < conf <= 1.0
    # same text format as triage ("subject. body")
    assert engine.predict("question. information wondering how")[0] == "Low"


@pytest.mark.parametrize("seed", range(12))
def test_training_flags_labels_unrelated_to_text(tmp_path, seed):
    """Random labels must never be reported as a working classifier (checked on 12 datasets;
    a fixed 2-point margin used to fail 9 out of 40 such datasets)."""
    rng = random.Random(seed)
    words = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu".split()
    rows = [
        [" ".join(rng.choices(words, k=3)), " ".join(rng.choices(words, k=10)), rng.choice(["low", "medium", "high", "critical"])]
        for _ in range(500)
    ]
    csv_path = tmp_path / "random.csv"
    _write_csv(csv_path, rows)
    m = train(csv_path, ["subject", "body"], "priority", tmp_path / "m.joblib", tmp_path / "r.json")
    assert m["better_than_baseline"] is False
    assert m["model_saved"] is False and not (tmp_path / "m.joblib").exists()
    assert m["required_margin_over_baseline"] >= 0.02


def test_training_drops_unknown_labels_and_warns(tmp_path):
    rows = _separable_rows(30) + [["x", "y", "banana"], ["z", "w", ""]]
    csv_path = tmp_path / "t.csv"
    _write_csv(csv_path, rows)
    m = train(csv_path, ["subject", "body"], "priority", tmp_path / "m.joblib", tmp_path / "r.json")
    assert m["rows_used"] == 120
    assert any("Dropped 2" in w for w in m["warnings"])
    assert any("banana" in w for w in m["warnings"])


def test_training_warns_when_dataset_is_small(tmp_path):
    csv_path = tmp_path / "small.csv"
    _write_csv(csv_path, _separable_rows(10))
    m = train(csv_path, ["subject", "body"], "priority", tmp_path / "m.joblib", tmp_path / "r.json")
    assert any("not reliable" in w for w in m["warnings"])


def test_training_reports_wrong_column_names(tmp_path):
    csv_path = tmp_path / "t.csv"
    _write_csv(csv_path, _separable_rows(10))
    with pytest.raises(ValueError, match="not found"):
        train(csv_path, ["nope"], "priority", tmp_path / "m.joblib", tmp_path / "r.json")


def test_extra_label_map_is_used(tmp_path):
    rows = [[f"s{i}", f"b{i} word{i % 3}", "p0" if i % 2 else "p9"] for i in range(60)]
    csv_path = tmp_path / "t.csv"
    _write_csv(csv_path, rows)
    m = train(
        csv_path, ["subject", "body"], "priority", tmp_path / "m.joblib", tmp_path / "r.json",
        extra_label_map=parse_label_map("p0:Critical,p9:Low"),
    )
    assert set(m["class_counts"]) == {"Critical", "Low"}


def test_parse_label_map_rejects_bad_targets():
    assert parse_label_map("a:low, b:critical") == {"a": "Low", "b": "Critical"}
    with pytest.raises(SystemExit):
        parse_label_map("a:banana")


# ---------- triage rule: negative sentiment raises priority ----------
def test_negative_sentiment_raises_priority_one_level():
    r = triage_ticket("Slow dashboard", "The dashboard is slow and I am frustrated, this is terrible")
    assert r.sentiment == "Negative"
    assert r.base_priority == "Medium" and r.final_priority == "High" and r.priority_raised is True


def test_neutral_sentiment_keeps_priority():
    r = triage_ticket("Dashboard looks different", "The dashboard layout changed this morning")
    assert r.sentiment == "Neutral" and r.priority_raised is False
    assert r.final_priority == r.base_priority


def test_critical_stays_critical_when_negative():
    r = triage_ticket("Data breach", "We had a data breach and this is unacceptable")
    assert r.base_priority == "Critical" and r.final_priority == "Critical"
    assert r.priority_raised is False


def test_triage_result_reports_engines():
    d = triage_ticket("Hello there", "How do I change my email address?").to_dict()
    assert d["priority_engine"] == "rules" and d["sentiment_engine"] == "lexicon"


# ---------- API integration ----------
def test_ticket_gets_priority_and_sentiment_and_audit_entry(client, admin_headers):
    h = register_customer(client, "ai1@test.com")
    r = client.post(
        "/tickets",
        json={"subject": "Payment deducted twice", "description": "I was charged twice, this is really frustrating."},
        headers=h,
    )
    assert r.status_code == 201
    t = r.json()
    assert t["sentiment"] == "Negative"
    assert t["priority"] == "High"  # rule baseline "High" (charged twice); negative sentiment cannot push it into Critical

    logs = client.get("/admin/audit-log", headers=admin_headers).json()
    triaged = [json.loads(x["detail"]) for x in logs if x["action"] == "ticket_triaged"]
    assert len(triaged) == 1
    d = triaged[0]
    assert d["ticket_id"] == t["id"] and d["base_priority"] == "High" and d["final_priority"] == "High"
    assert d["priority_raised"] is False and d["sentiment"] == "Negative"


def test_ticket_survives_ai_failure_and_failure_is_logged(client, admin_headers, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("model crashed")

    monkeypatch.setattr("app.routers.tickets.triage_ticket", boom)
    h = register_customer(client, "ai2@test.com")
    r = client.post(
        "/tickets",
        json={"subject": "Something broke", "description": "Please help me with my account."},
        headers=h,
    )
    assert r.status_code == 201  # the ticket must never be lost
    t = r.json()
    assert t["priority"] is None and t["sentiment"] is None
    logs = client.get("/admin/audit-log", headers=admin_headers).json()
    failed = [x for x in logs if x["action"] == "triage_failed"]
    assert len(failed) == 1 and "model crashed" in failed[0]["detail"]
    assert len(client.get("/tickets/mine", headers=h).json()) == 1


def test_preview_endpoint_roles(client, agent_headers):
    body = {"subject": "Login problem", "description": "I cannot login and I am angry about it"}
    cust = register_customer(client, "ai3@test.com")
    assert client.post("/triage/preview", json=body).status_code == 401
    assert client.post("/triage/preview", json=body, headers=cust).status_code == 403
    r = client.post("/triage/preview", json=body, headers=agent_headers)
    assert r.status_code == 200
    out = r.json()
    assert out["sentiment"] == "Negative" and out["final_priority"] in PRIORITIES
    assert client.get("/tickets/mine", headers=cust).json() == []  # preview creates nothing


def test_health_reports_engines(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["priority_engine"] == "rules" and body["sentiment_engine"] == "lexicon"


def test_raise_priority_cap():
    assert raise_priority("Medium", cap="High") == "High"
    assert raise_priority("High", cap="High") == "High"
    assert raise_priority("Critical", cap="High") == "Critical"
    assert raise_priority("High") == "Critical"


def test_negative_sentiment_never_creates_critical():
    r = triage_ticket("Reset email not arriving", "I have been waiting 20 minutes and this is really frustrating.")
    assert r.sentiment == "Negative" and r.final_priority != "Critical"
