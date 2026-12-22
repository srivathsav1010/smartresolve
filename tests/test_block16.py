from datetime import timedelta
from types import SimpleNamespace

import pytest
from sqlalchemy import select

from app.ai.llm import LLMUnavailable
from app.models import AuditLog, Ticket, TicketMessage, User, StaffNote, REOPEN_NOTE
from app.services.copilot import case_context
from tests.conftest import register_customer


def context(subject, *updates):
    ticket = SimpleNamespace(subject=subject, description="")
    return case_context(ticket, [TicketMessage(author_type="customer", text=t) for t in updates])


@pytest.mark.parametrize("subject,expected", [
    ("Charged twice and both payments are completed", ["Order reference"]),
    ("Charged twice", ["Order reference", "Charge status"]),
    ("Charged twice for order SR-124", ["Charge status"]),
    ("Where is my order?", ["Order reference"]),
    ("My account was hacked and I was charged twice", []),
    ("Payment failed", ["Payment error"]),
    ("Change my email", []),
])
def test_questions(subject, expected):
    result = context(subject)
    assert result["missing"] == expected
    assert bool(result["question"]) == bool(expected)


def test_customer_corrects_payment_status():
    data = context("Charged twice", "One payment is pending.",
                   "Both transactions show as completed. Neither transaction is pending.")
    assert data["facts"] == ["Both charges reported complete"]
    assert data["missing"] == ["Order reference"]


def test_cross_message_context():
    data = context("Charged twice", "Order reference is SR-123", "Both transactions are completed.",
                   "Please investigate and refund me.")
    assert not data["question"]
    assert data["facts"] == ["Order SR-123", "Both charges reported complete"]
    assert "Refund" in data["topics"]
    assert "[masked]" in context("Order 4111111111111111")["facts"][0]


@pytest.mark.parametrize("answer", ["1", "999", "invented reply", None])
def test_staff_only_copilot(client, db_session, admin_headers, monkeypatch, answer):
    db = db_session
    customer = register_customer(client, "guide@example.org")
    owner = db.scalar(select(User).where(User.role == "customer"))
    ticket = Ticket(customer_id=owner.id, subject="Charged twice", description="Contact me@example.org",
                    status="escalated")
    db.add(ticket)
    db.flush()
    url = f"/tickets/{ticket.id}/copilot"
    db.add(StaffNote(ticket_id=ticket.id, author_id=owner.id, text="PRIVATE"))
    db.add(AuditLog(created_at=ticket.created_at, action="ticket_assigned", detail='{"ticket_id": %d}' % ticket.id))
    for kind, text in [("agent", "Order AA-111"), ("system", REOPEN_NOTE + " Reason: Missing steps"),
                       ("customer", "Both payments are completed.")]:
        db.add(TicketMessage(ticket_id=ticket.id, author_type=kind, text=text,
                             created_at=ticket.created_at + timedelta(seconds=1)))
    db.commit()
    assert client.get(url, headers=customer).status_code == 403
    assert client.post(url + "/summary", headers=customer).status_code == 403
    data = client.get(url, headers=admin_headers).json()
    assert data["missing"] == ["Order reference"]
    assert [e["label"] for e in data["timeline"]] == [
        "Ticket opened", "Assigned to support", "Agent replied", "Customer reopened the ticket", "Customer replied"]

    def chat(messages):
        assert "PRIVATE" not in str(messages) and "me@example.org" not in str(messages)
        if answer is None:
            raise LLMUnavailable("offline")
        return answer
    monkeypatch.setattr("app.routers.collaboration.get_llm", lambda: SimpleNamespace(chat=chat))
    summary = client.post(url + "/summary", headers=admin_headers).json()
    if answer == "1":
        assert len(summary["items"]) == 3 and summary["items"][1]["label"] == "Agent"
    else:
        assert summary["items"] == data["summary_items"]
        assert "Both payments" in summary["items"][1]["text"]
        assert "Order AA-111" in summary["items"][2]["text"]
        assert "order reference" in summary["items"][3]["text"]
    assert "invented reply" not in str(summary) and "PRIVATE" not in str(summary)


@pytest.mark.parametrize("text,blocked", [
    ("Send your password and verification code.", True),
    ("Please share your OTP.", True),
    ("Your card is 4111 1111 1111 1111.", True),
    ("Do not delay. Please give me your CVV.", True),
    ("Please provide your full card number.", True),
    ("Never share your password or verification code.", False),
    ("We can send a password reset link.", False),
    ("Please share the last four digits of your card number.", False),
])
def test_sensitive_reply(text, blocked):
    from app.services.copilot import sensitive_reply
    assert sensitive_reply(text) is blocked


def test_mandatory_correction_and_resolution(client, db_session, admin_headers):
    db = db_session
    register_customer(client, "fix@example.org")
    owner = db.scalar(select(User).where(User.role == "customer"))
    ticket = Ticket(customer_id=owner.id, subject="Charged twice", description="Please check order AB-111.",
                    status="escalated")
    db.add(ticket)
    db.commit()
    url = f"/tickets/{ticket.id}"
    for resolve in (False, True):
        response = client.post(url + "/reply", headers=admin_headers,
                               json={"text": "Please send your verification code.", "resolve": resolve})
        assert response.status_code == 422
    db.refresh(ticket)
    assert ticket.status == "escalated"
    assert not db.scalar(select(TicketMessage).where(TicketMessage.ticket_id == ticket.id))
    response = client.post(url + "/reply", headers=admin_headers,
                           json={"text": "Never share your password. Billing needs to review the charge.", "resolve": True})
    assert response.is_success
    data = client.get(url + "/copilot", headers=admin_headers).json()
    assert data["closed"] and not data["actions"] and not data["question"]
    assert "resolved by support" in data["summary_items"][-1]["text"]
    assert "pending work" in data["summary_items"][-1]["text"]
    ticket.status = "resolved_by_ai"
    db.commit()
    data = client.get(url + "/copilot", headers=admin_headers).json()
    assert data["closed"] and "assistant" in data["summary_items"][-1]["text"]
