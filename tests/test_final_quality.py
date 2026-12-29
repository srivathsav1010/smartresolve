import json
from types import SimpleNamespace

import pytest
from sqlalchemy import select

from app.ai import rag, triage
from app.ai.duplicates import compatible, signature
from app.services.learning import sentiment_path
from app.ai.llm import LLMUnavailable
from app.ai.priority import HybridPriority
from app.models import GateDecision, Ticket, TicketWorkflow
from app.services import pipeline
from tests.conftest import register_customer


def test_security_training_is_distinct_from_an_incident():
    question = "How can we prevent a data breach?"
    training = signature("Security training", question)
    incident = signature("Security training", question + " Someone hacked my account yesterday and changed my password.")
    assert compatible(training, training)
    assert compatible(incident, incident)
    assert not compatible(training, incident)
    assert not compatible(incident, training)


@pytest.mark.parametrize("extra, expected", [
    ("", "Low"),
    (" We cannot accept payments.", "High"),
    (" Someone hacked my account yesterday.", "Critical"),
])
def test_appreciation_priority(monkeypatch, extra, expected):
    model = SimpleNamespace(name="test", predict=lambda _: ("High", .85))
    mood = SimpleNamespace(name="transformer", predict=lambda _: ("Positive", .98))
    monkeypatch.setattr(triage, "get_priority_service", lambda: HybridPriority(model))
    monkeypatch.setattr(triage, "get_sentiment_service", lambda: mood)
    result = triage.triage_ticket("Excellent customer support",
        "Thank you so much for your excellent support. Everything is working perfectly now "
        "and I really appreciate your assistance." + extra)
    assert result.final_priority == expected
    assert result.original_priority == ("Critical" if expected == "Critical" else "High")


def test_timeline_uses_ticket_opening_sentiment():
    ticket = SimpleNamespace(subject="Account hacked", sentiment="Negative",
        description="Someone hacked my account and used my card without permission. This is an emergency.")
    assert sentiment_path(ticket, []) == {"labels": ["Negative"], "direction": "Opening message only"}
    update = SimpleNamespace(author_type="customer", text="Thanks, great help")
    assert sentiment_path(ticket, [update]) == {"labels": ["Negative", "Positive"], "direction": "Improved"}


@pytest.mark.parametrize("extra, expected", [
    ("", "Low"),
    (" Someone hacked my account yesterday.", "Critical"),
    (" We detected unauthorized access.", "Critical"),
])
def test_training_question_keeps_incident_protection(monkeypatch, extra, expected):
    model = SimpleNamespace(name="test", predict=lambda _: ("High", .47))
    mood = SimpleNamespace(name="transformer", predict=lambda _: ("Negative", .72))
    monkeypatch.setattr(triage, "get_priority_service", lambda: HybridPriority(model))
    monkeypatch.setattr(triage, "get_sentiment_service", lambda: mood)
    result = triage.triage_ticket("Security training", "How can we prevent a data breach?" + extra)
    assert result.final_priority == expected
    assert result.raw_sentiment == "Negative"


@pytest.mark.parametrize("subject, body, reason", [
    ("Account hacked", "Someone hacked my account and changed the password.", "priority"),
    ("Two problems", "I was charged twice and I cannot log in.", "multiple_requests"),
])
def test_support_receives_ticket_before_generation(client, db_session, monkeypatch, subject, body, reason):
    monkeypatch.setenv("SMARTRESOLVE_PIPELINE", "on")
    observed = []

    def unavailable(db, *args):
        ticket = db.scalar(select(Ticket))
        observed.append((ticket.status, db.get(TicketWorkflow, ticket.id) is not None))
        raise LLMUnavailable("offline")

    monkeypatch.setattr(pipeline, "draft_reply", unavailable)
    headers = register_customer(client, "handoff@example.org")
    result = client.post("/tickets", headers=headers, json={"subject": subject, "description": body})
    assert result.status_code == 201
    assert observed == [("escalated", True)]
    decision = db_session.query(GateDecision).one()
    assert decision.override == reason
    assert json.loads(decision.signals_json)["score_skipped"]


@pytest.mark.parametrize("subject, body, title", [
    ("New email", "How can I change my email address and verify the new address?", "Verify a replacement email address"),
    ("My tickets", "Where can I find my previous support tickets?", "Find my previous support tickets"),
    ("Reopen ticket", "How do I reopen a resolved ticket?", "Reopen a resolved support ticket"),
    ("Rating", "How do I change my rating?", "Change a previously submitted rating"),
])
def test_direct_procedure_is_narrow_and_cited(monkeypatch, subject, body, title):
    article = SimpleNamespace(id=12, title=title, content=rag._bundled_procedures()[title])
    monkeypatch.setattr(rag.store, "search", lambda *a, **kw: [(article, .87)])
    monkeypatch.setattr(rag, "min_score", lambda: .4)
    calls = []
    monkeypatch.setattr(rag, "get_llm", lambda: SimpleNamespace(chat=lambda _: calls.append(1) or "NO_ANSWER"))
    draft = rag.draft_reply(None, subject, body)
    assert not calls and draft.cited_ids == [12] and not draft.no_answer
    assert draft.text == article.content.removeprefix("Demo content. ") + " [KB-12]"
    assert rag.draft_reply(None, subject, body + " I have already tried that.").no_answer
    article.content += " Contact us for assistance."
    assert rag.draft_reply(None, subject, body).no_answer
    assert len(calls) == 2
