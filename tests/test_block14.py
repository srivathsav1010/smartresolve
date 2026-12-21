from datetime import timedelta

from sqlalchemy import select

from app.models import (
    AuditLog, GateDecision, Ticket, TicketMessage, TicketWorkflow, User, utcnow,
)
from tests.conftest import register_customer


def case(db, customer_id, agent_id=None):
    t = Ticket(customer_id=customer_id, subject="Order question", description="Write to me@example.org",
               assigned_agent_id=agent_id, status="escalated")
    db.add(t)
    db.commit()
    return t


def test_workspace_privacy_and_tags(client, db_session, agent_headers, admin_headers):
    customer = register_customer(client, "case@example.org")
    agent = db_session.scalar(select(User).where(User.role == "agent"))
    owner = db_session.scalar(select(User).where(User.role == "customer"))
    t = case(db_session, owner.id)
    url = f"/tickets/{t.id}/workspace"
    payload = {"action": "note", "value": "Internal observation"}
    assert client.get(url, headers=customer).status_code == 403
    assert client.post(url, headers=customer, json=payload).status_code == 403
    assert client.post(url, headers=agent_headers, json=payload).status_code == 403
    t.assigned_agent_id = agent.id
    db_session.commit()
    result = client.post(url, headers=agent_headers, json=payload)
    assert result.json()["notes"][0]["text"] == payload["value"]
    assert "[email]" in result.json()["brief"][0]["text"]
    assert client.get(url, headers=admin_headers).json()["notes"] == result.json()["notes"]
    for path in ("", "/messages"):
        assert payload["value"] not in client.get(f"/tickets/{t.id}{path}", headers=customer).text
    assert all(payload["value"] not in x.detail for x in db_session.scalars(select(AuditLog)))
    for tag in (" Billing  Review ", "billing review"):
        assert client.post(url, headers=admin_headers, json={"action": "tag", "value": tag}).json()["tags"] == ["billing review"]
    assert client.get("/tickets", headers=agent_headers).json()[0]["tags"] == ["billing review"]
    assert "billing review" not in client.get("/tickets/mine", headers=customer).text
    assert client.post(url, headers=agent_headers, json={"action": "untag", "value": "billing review"}).json()["tags"] == []
    for action, value in [("tag", "<script>"), ("note", "  "), ("note", "a" * 2001)]:
        assert client.post(url, headers=admin_headers, json={"action": action, "value": value}).status_code == 422


def test_links_are_symmetric_and_reversible(client, db_session, admin_headers, agent_headers):
    register_customer(client, "a@example.org")
    register_customer(client, "b@example.org")
    owners = list(db_session.scalars(select(User.id).where(User.role == "customer")))
    agent = db_session.scalar(select(User.id).where(User.role == "agent"))
    a, b, c = case(db_session, owners[0], agent), case(db_session, owners[0]), case(db_session, owners[1])

    def change(one, two, action="link", headers=admin_headers):
        return client.post(f"/tickets/{one.id}/workspace", headers=headers,
                           json={"action": action, "value": f"#{two.id}"})

    assert change(a, a).status_code == 422
    assert change(a, c).status_code == 422
    assert change(a, b, headers=agent_headers).status_code == 403
    assert change(a, b).json()["links"][0]["id"] == b.id
    assert change(b, a).json()["links"] == [{"id": a.id, "subject": a.subject}]
    assert change(b, a, "unlink").json()["links"] == []
    assert not client.get(f"/tickets/{a.id}/workspace", headers=admin_headers).json()["links"]
    assert a.status == b.status == "escalated"


def test_draft_context_excludes_notes_and_older_turns(client, db_session, admin_headers, monkeypatch):
    from app.ai.llm import LLMUnavailable
    from app.routers import drafts

    register_customer(client, "case@example.org")
    t = case(db_session, db_session.scalar(select(User.id).where(User.role == "customer")))
    url = f"/tickets/{t.id}"
    client.post(url + "/workspace", headers=admin_headers, json={"action": "note", "value": "PRIVATE"})
    for role, text in [("customer", "old detail"), ("agent", "Prior reply"), ("customer", "Order ABC123"),
                       ("customer", "Both transactions completed")]:
        db_session.add(TicketMessage(ticket_id=t.id, author_type=role, text=text))
    db_session.commit()
    brief = client.get(url + "/workspace", headers=admin_headers).json()["brief"]
    assert [i["text"] for i in brief[1:]] == ["Prior reply", "Both transactions completed"]
    captured = {}

    def fake(*args, **kwargs):
        captured.update(kwargs)
        raise LLMUnavailable("offline")

    monkeypatch.setattr(drafts, "draft_reply", fake)
    assert client.post(url + "/draft", headers=admin_headers).status_code == 503
    assert captured["previous"] == "Prior reply"
    assert captured["feedback"] == "Both transactions completed"
    assert captured["earlier_updates"] == "Order ABC123"
    assert "PRIVATE" not in str(captured)


def test_review_uses_actual_decisions_and_live_deadlines(client, db_session, admin_headers):
    customer = register_customer(client, "case@example.org")
    owner = db_session.scalar(select(User.id).where(User.role == "customer"))
    now = utcnow()
    for reason in ("no_draft", "ungrounded", "ai_unavailable", ""):
        t = case(db_session, owner)
        db_session.add(GateDecision(ticket_id=t.id, decision="escalate" if reason else "auto_resolve",
                                    score=.75, threshold=.7, override=reason))
        db_session.add(TicketWorkflow(ticket_id=t.id, category="Invoices", escalated_at=now-timedelta(hours=2),
                                      due_at=now-timedelta(minutes=2), responded_at=None if not reason else now))
    db_session.commit()
    assert client.get("/analytics/overview", headers=customer).status_code == 403
    report = client.get("/analytics/overview", headers=admin_headers).json()["review"]
    assert report["coverage"][0]["topic"] == "Invoices"
    assert report["coverage"][0]["count"] == 2
    assert [r["id"] for r in report["quality"]] == [t.id]
    assert [r["state"] for r in report["deadlines"]] == ["breached"]
