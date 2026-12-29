from types import SimpleNamespace

import pytest
from sqlalchemy import select

from app.ai import rag
from app.ai.duplicates import compatible, signature
from app.ai.payment_context import payment_memory
from app.ai.priority import RulePriority
from app.models import TicketMessage, User
from tests.conftest import register_customer
from tests.test_block14 import case
from tests.test_block16 import context


@pytest.mark.parametrize("question", [
    "Security training. How can we prevent a data breach?",
    "Maintenance schedule. When is the next planned outage?",
    "How can I prevent future security breaches?",
])
def test_prevention_is_not_an_incident(question):
    assert RulePriority().predict(question)[0] == "Low"
    assert RulePriority().predict(question + " My account was hacked.")[0] == "Critical"


def test_status_disagreement_keeps_related_tickets_separate():
    complete = signature("Charged twice", "Order AA-123. Both transactions are completed.")
    pending = signature("Charged twice", "Order AA-123. One transaction is pending.")
    assert not compatible(complete, pending)
    assert compatible(complete, signature("Charged twice", "Order aa-123. Both payments have been posted."))


def test_conflicting_and_corrected_orders():
    result = context("Charged twice for order AB-123", "Order AB-456.")
    assert "Affected order" in result["missing"]
    assert "Which order" in result["question"]
    result = context("Charged twice for order AB-123", "Correction, order AB-456.")
    assert result["references"] == ["AB-456"]
    assert "Affected order" not in result["missing"]


def test_correction_does_not_transfer_status_between_orders():
    original = "Order AB-123. Both charges are completed."
    correction = "Correction, order AB-456."
    result = context("Charged twice", original, correction)
    assert result["missing"] == ["Charge status"]
    fields = rag._corrected_context("Charged twice", original, "", "", correction)
    assert "AB-123" not in str(fields) and "Both charges are completed" not in str(fields)


def test_memory_is_bounded_and_does_not_echo_free_text():
    assert payment_memory(["Order 4111111111111111", "Some private details", "Order AB-123",
                           "Both payments are completed.", "One is pending."]) == [
        "Order AB-123", "One charge is pending."]


@pytest.fixture
def articles(monkeypatch):
    billing = SimpleNamespace(id=2, title="Charged twice", category="Billing",
                              content="The billing team will verify the order and review both charges for a refund.")
    other = SimpleNamespace(id=1, title="Change my email", category="Profile", content="Change your email.")
    monkeypatch.setattr(rag.store, "search", lambda *a, **kw: [(other, .90), (billing, .89)])
    monkeypatch.setattr(rag, "min_score", lambda: .4)
    monkeypatch.setattr(rag, "get_llm", lambda: pytest.fail("This path should not need Ollama"))


def test_offline_followup_after_agent_turn(articles, client, db_session, admin_headers):
    register_customer(client, "followup@example.org")
    ticket = case(db_session, db_session.scalar(select(User.id).where(User.role == "customer")))
    ticket.subject = "Charged twice"
    for role, text in [("customer", "Order AB-123. Personal note."),
                       ("agent", "Are the charges completed?"), ("customer", "Both charges are now completed.")]:
        db_session.add(TicketMessage(ticket_id=ticket.id, author_type=role, text=text))
    db_session.commit()
    response = client.post(f"/tickets/{ticket.id}/draft", headers=admin_headers)
    assert response.status_code == 201
    draft = response.json()
    assert "AB-123" in draft["agent_text"] and "Personal note" not in draft["agent_text"]
    assert draft["cited_ids"] == [2] and draft["top_score"] == .89


def test_unresolved_conflict_prevents_drafting(articles):
    draft = rag.draft_reply(None, "Charged twice", "Order AA-111.", feedback="Order BB-222.", for_agent=True)
    assert draft.no_answer and "Multiple order" in draft.reason


def test_invented_reference_is_rejected(articles, monkeypatch):
    monkeypatch.setattr(rag, "get_llm", lambda: SimpleNamespace(chat=lambda _: "Checking order ZZ-999. [KB-2]"))
    draft = rag.draft_reply(None, "Charged twice", "Order AA-111.", for_agent=True)
    assert draft.no_answer and "reference" in draft.reason
