from types import SimpleNamespace

import numpy as np
import pytest

from app.ai import triage
from app.ai.impact import impact_priority
from app.ai.priority import HybridPriority, MLPriority


def predict(monkeypatch, body, scores, mood="Neutral"):
    model = MLPriority.__new__(MLPriority)
    model.meta = {"neighbor_rows": 3}
    model.classes = ["Low", "Medium", "High", "Critical"]
    model.pipeline = SimpleNamespace(decision=lambda _: (np.asarray(scores), True, .18))
    engine = HybridPriority(model)
    monkeypatch.setattr(triage, "get_priority_service", lambda: engine)
    sentiment = SimpleNamespace(name="transformer", predict=lambda _: (mood, .8))
    monkeypatch.setattr(triage, "get_sentiment_service", lambda: sentiment)
    return triage.triage_ticket("Support", body)


@pytest.mark.parametrize("mood", ["Positive", "Neutral", "Negative"])
@pytest.mark.parametrize("body", [
    "We cannot process any payments.",
    "Our customers can no longer submit orders.",
    "Nobody can sign in.",
    "My bank shows two posted charges for a single purchase.",
])
def test_business_impact_independent_of_tone(monkeypatch, body, mood):
    result = predict(monkeypatch, body, [.78, .12, .08, .02], mood)
    assert result.final_priority == "High"
    assert result.priority_decided_by == "business-impact"
    assert result.raw_sentiment == mood and result.priority_confidence == .18
    assert not result.priority_raised  # no sentiment bump


@pytest.mark.parametrize("body", [
    "What if we cannot process payments?",
    "Nobody can sign in to the test environment.",
    "Our team cannot process payments. This has been resolved.",
    "I want to check whether I was billed twice.",
    "How do we prevent errors?",
])
def test_non_incidents(body):
    assert impact_priority(body, "Low", .08, "Neutral") is None


def test_margin_is_independent_of_gate_confidence(monkeypatch):
    question = "Can you provide your brochure?"
    close = predict(monkeypatch, question, [.41, .49, .08, .02])
    strong = predict(monkeypatch, question, [.08, .82, .08, .02])
    risky = predict(monkeypatch, question, [.08, .49, .41, .02])
    assert close.final_priority == "Low" and close.original_priority == "Medium"
    assert strong.final_priority == risky.final_priority == "Medium"
    assert close.priority_confidence == strong.priority_confidence == .18
    fault = predict(monkeypatch, "The export returns an error.", [.49, .41, .08, .02])
    assert (fault.final_priority, fault.priority_decided_by) == ("Medium", "reported-fault")


def test_mixed_and_critical_reports(monkeypatch):
    question = "Can you provide your brochure? "
    scores = [.41, .49, .08, .02]
    assert predict(monkeypatch, question + "An invoice is missing.", scores).final_priority == "Medium"
    assert predict(monkeypatch, question + "I am furious.", scores, "Negative").final_priority == "High"
    assert predict(monkeypatch, "We cannot ship orders. My account was hacked.", scores).final_priority == "Critical"


def test_standalone_planning_and_catalog(monkeypatch):
    model = SimpleNamespace(name="test", predict=lambda _: ("High", .59))
    mood = SimpleNamespace(name="transformer", predict=lambda _: ("Negative", .91))
    monkeypatch.setattr(triage, "get_priority_service", lambda: HybridPriority(model))
    monkeypatch.setattr(triage, "get_sentiment_service", lambda: mood)
    question = "What if we cannot process payments during maintenance?"
    result = triage.triage_ticket("Planning", question)
    assert (result.final_priority, result.sentiment, result.raw_sentiment) == ("Medium", "Neutral", "Negative")
    assert triage.triage_ticket("Planning", question + " We cannot accept payments now.").final_priority == "High"
    assert triage.triage_ticket("Planning", question + " My account was hacked.").final_priority == "Critical"
    assert triage.triage_ticket("Information", "Could you send me your product brochure?").final_priority == "Low"
    assert triage.triage_ticket("Nobody can sign in", question).final_priority == "High"
