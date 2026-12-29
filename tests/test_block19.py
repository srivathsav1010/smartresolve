from types import SimpleNamespace

import pytest

from app.ai import rag, triage
from app.routers.drafts import agent_copy
from app.ai.priority import HybridPriority, RulePriority


@pytest.mark.parametrize("text, expected", [
    ("We cannot dispatch shipments and the courier leaves in twenty minutes.", "High"),
    ("I am blocked from submitting the application and it closes in an hour.", "High"),
    ("If I cannot upload the file in ten minutes what happens?", "Medium"),
    ("I cannot print. My meeting starts in an hour.", "Medium"),
    ("The issue was resolved. I am not blocked from submitting in an hour.", "Medium"),
    ("I cannot file a claim within 72 hours.", "Medium"),
    ("Someone hacked my account. I cannot submit my report in one hour.", "Critical"),
])
def test_time_sensitive_task(text, expected):
    assert RulePriority().predict(text)[0] == expected


@pytest.mark.parametrize("extra, expected", [
    ("", "Neutral"), (" I'm stressed.", "Negative"), (" I am very concerned.", "Negative"),
    (" I am furious.", "Negative"),
])
def test_time_pressure_keeps_priority_and_gate(monkeypatch, extra, expected):
    model = SimpleNamespace(name="test", predict=lambda _: ("Low", .7))
    mood = SimpleNamespace(name="transformer", predict=lambda _: ("Negative", .83))
    monkeypatch.setattr(triage, "get_priority_service", lambda: HybridPriority(model))
    monkeypatch.setattr(triage, "get_sentiment_service", lambda: mood)
    result = triage.triage_ticket("Registration", "I cannot submit my form and registration closes in an hour." + extra)
    assert result.final_priority == "High"
    assert result.sentiment == expected
    assert (result.raw_sentiment, result.raw_sentiment_confidence) == ("Negative", .83)


def test_scenarios_are_distinct():
    import csv
    from pathlib import Path
    from scripts.prepare_priority import key
    root = Path(__file__).resolve().parents[1]
    with (root / "eval/support_scenarios.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert [r["id"] for r in rows] == [f"S{i:02}" for i in range(1, 41)]
    bodies = {key(r["description"]) for r in rows}
    assert len(bodies) == 40
    for name in ("domain_priority", "critical_examples"):
        with (root / "training" / (name + ".csv")).open(encoding="utf-8-sig") as stream:
            assert bodies.isdisjoint(key(r.get("body") or r["description"]) for r in csv.DictReader(stream))


@pytest.mark.parametrize("extra, expected", [
    ("", "Neutral"), (" I am furious.", "Negative"),
    (" We are blocked.", "Negative"), (" It happens every time.", "Negative"),
])
def test_factual_error_report(monkeypatch, extra, expected):
    model = SimpleNamespace(name="test", predict=lambda _: ("Medium", .8))
    mood = SimpleNamespace(name="transformer", predict=lambda _: ("Negative", .82))
    monkeypatch.setattr(triage, "get_priority_service", lambda: HybridPriority(model))
    monkeypatch.setattr(triage, "get_sentiment_service", lambda: mood)
    result = triage.triage_ticket("Preview", "The button returns an error." + extra)
    assert result.sentiment == expected
    assert result.raw_sentiment == "Negative" and result.raw_sentiment_confidence == .82


@pytest.mark.parametrize("message, expected", [
    ("How can we prevent unauthorized access?", False),
    ("How do I protect against unauthorised access?", False),
    ("Unauthorized access to our records.", True),
    ("How can we prevent unauthorized access attempts detected today?", True),
    ("How do we prevent unauthorized access? My account was hacked.", True),
    ("How can I prevent unauthorized access? Unauthorized access to payroll.", True),
    ("How do I prevent unauthorized access? Someone changed my password.", True),
    ("How do I prevent unauthorized access? Money is missing.", True),
])
def test_prevention_keeps_incident_checks(message, expected):
    assert (RulePriority().predict(message)[0] == "Critical") == expected


@pytest.mark.parametrize("message, expected", [
    ("The preview shows the wrong font.", "Medium"),
    ("The preview shows the wrong font. I am furious.", "High"),
    ("The preview is blocked and we need it immediately.", "High"),
    ("Frequent service interruptions affect all departments.", "High"),
    ("Account access has stopped.", "High"),
    ("Our users report repeated disconnections.", "High"),
    ("There are processing delays across our systems.", "High"),
    ("My account was hacked.", "Critical"),
    ("I was charged twice.", "High"),
])
def test_negative_model_context(monkeypatch, message, expected):
    model = SimpleNamespace(name="test", predict=lambda text: ("Medium", .8))
    mood = SimpleNamespace(name="transformer", predict=lambda text: ("Negative", .94))
    monkeypatch.setattr(triage, "get_priority_service", lambda: HybridPriority(model))
    monkeypatch.setattr(triage, "get_sentiment_service", lambda: mood)
    result = triage.triage_ticket("Help", message)
    assert result.final_priority == expected
    assert result.raw_sentiment == result.sentiment == "Negative"
    assert result.raw_sentiment_confidence == .94
    assert result.priority_raised == (result.base_priority != expected)


@pytest.fixture
def billing(monkeypatch):
    article = SimpleNamespace(id=8, title="Double payment", category="Billing",
        content="The billing team will verify the order and review both charges for a refund.")
    hits = [(article, .91)]
    monkeypatch.setattr(rag.store, "search", lambda *a, **kw: hits)
    monkeypatch.setattr(rag, "min_score", lambda: .4)
    monkeypatch.setattr(rag, "get_llm", lambda: SimpleNamespace(chat=lambda _: "NO_ANSWER"))
    return hits


def test_charge_context_across_turns(billing):
    draft = rag.draft_reply(None, "Charged twice", "My order number is SR-123.",
                            feedback="Both transactions have been posted.", for_agent=True)
    assert "SR-123" in draft.text and draft.cited_ids == [8]
    assert "worry" in agent_copy(draft.text, "Negative")


@pytest.mark.parametrize("update", ["One is pending.", "Order SR-456.", "One was reversed."])
def test_conflicts_need_review(billing, update):
    draft = rag.draft_reply(None, "Charged twice", "Order SR-123. Both charges are completed.",
                            earlier_updates=update, feedback="Please investigate the duplicate payment.", for_agent=True)
    assert draft.no_answer


@pytest.mark.parametrize("answer", ["Please share your order number.", "Are both payments completed?",
                                    "Use the settings page. [KB-98]"])
def test_repeat_or_invalid_source(billing, monkeypatch, answer):
    monkeypatch.setattr(rag, "get_llm", lambda: SimpleNamespace(chat=lambda _: answer))
    result = rag.draft_reply(None, "Charged twice", "Order SR-123. Both charges are completed.",
                             feedback="Any news?", for_agent=True)
    assert result.no_answer and not result.text


def test_ambiguous_articles(billing, monkeypatch):
    billing.append((SimpleNamespace(id=9, title="Profile", category="Accounts"), .90))
    monkeypatch.setattr(rag, "get_llm", lambda: pytest.fail("Ambiguous request reached the model"))
    result = rag.draft_reply(None, "Help", "How do I fix it?")
    assert result.no_answer and len(result.sources) == 2


def test_local_neighbor_index(tmp_path):
    import joblib
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.dummy import DummyClassifier
    from app.ai.neighbor_priority import NeighborPriority
    from app.ai.priority import MLPriority

    text = "My scheduled export was interrupted during the upload to our reporting dashboard"
    labels = ["High", "Low", "Medium"]
    vec = TfidfVectorizer()
    matrix = vec.fit_transform([text, "billing plan", "email address"])
    baseline = DummyClassifier(strategy="prior").fit(
        np.zeros((5, 1)), ["Critical", "High", "Low", "Medium", "Medium"])
    index = NeighborPriority(baseline, vec, matrix, labels)
    path = tmp_path / "test.joblib"
    joblib.dump(dict(pipeline=index, classes=list(baseline.classes_), meta={"neighbor_rows": 3}), path)
    model = MLPriority(path)
    assert model.predict_ex(text) == ("High", .2, "neighbors")
    assert model.predict(text) == ("High", .2)
    assert model.predict_ex("scheduled export") == ("Medium", .4, "model")
    assert model.predict_ex("unrelated " * 15) == ("Medium", .4, "model")
    assert HybridPriority(model).predict(text + " My account was hacked.")[0] == "Critical"
    baseline.fit(np.zeros((5, 1)), ["Critical", "Critical", "High", "Low", "Medium"])
    assert index.predict([text])[0] == "Critical"


@pytest.mark.parametrize("body, expected", [
    ("The preview shows the wrong font.", "Medium"),
    ("I am furious about this issue.", "High"),
    ("I cannot access my account.", "High"),
])
def test_neighbor_mood(monkeypatch, body, expected):
    model = SimpleNamespace(name="test", predict_ex=lambda _: ("Medium", .3, "neighbors"))
    mood = SimpleNamespace(name="transformer", predict=lambda _: ("Negative", .99))
    monkeypatch.setattr(triage, "get_priority_service", lambda: HybridPriority(model))
    monkeypatch.setattr(triage, "get_sentiment_service", lambda: mood)
    assert triage.triage_ticket("Support", body).final_priority == expected


def test_laptop_configuration(monkeypatch):
    import os
    from scripts.run_local import configure_laptop
    for key in ("MKL_NUM_THREADS", "HF_HUB_OFFLINE", "TOKENIZERS_PARALLELISM", "OPENBLAS_NUM_THREADS"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("OMP_NUM_THREADS", "3")
    configure_laptop()
    assert "HF_HUB_OFFLINE" not in os.environ
    assert os.environ["OMP_NUM_THREADS"] == "3"
    assert os.environ["MKL_NUM_THREADS"] == "2"
    configure_laptop(True)
    assert os.environ["HF_HUB_OFFLINE"] == "1"


def test_missing_local_experiment_is_explicit(tmp_path, monkeypatch):
    from scripts import run_local
    monkeypatch.setitem(run_local.MODELS, "calibrated", tmp_path / "missing.joblib")
    with pytest.raises(SystemExit, match="check_calibration"):
        run_local.select_model("calibrated")


def test_background_reuses_triage(client, monkeypatch):
    from app.services import pipeline
    from tests.conftest import register_customer
    monkeypatch.setenv("SMARTRESOLVE_PIPELINE", "on")
    monkeypatch.setattr(pipeline, "triage_ticket", lambda *a: pytest.fail("Repeated triage"))
    headers = register_customer(client, "reuse@example.org")
    response = client.post("/tickets", headers=headers, json={
        "subject": "Account hacked", "description": "My account was hacked yesterday."})
    assert response.is_success
    assert client.get("/tickets/" + str(response.json()["id"]), headers=headers).json()["status"] == "escalated"
