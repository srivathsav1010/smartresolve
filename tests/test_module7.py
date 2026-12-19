"""Module 7: canned responses, CSAT surveys, live notifications."""
import json

import pytest
from sqlalchemy import select

from app.models import (
    ROLE_AGENT, AgentProfile, CannedResponse, CsatSurvey, Notification, Ticket, User,
)
from app.services import canned
from tests.conftest import login, make_user, register_customer


def _ticket(db, customer_id, status="escalated", agent_id=None, subject="Charged twice"):
    t = Ticket(customer_id=customer_id, subject=subject, description="I was charged twice for one order.",
               status=status, priority="High", sentiment="Negative", assigned_agent_id=agent_id)
    db.add(t)
    db.commit()
    db.refresh(t)
    return t


@pytest.fixture()
def world(client, db_session, admin_headers):
    cust_h = register_customer(client, "c7@test.com", name="Cara Customer")
    cust = db_session.scalar(select(User).where(User.email == "c7@test.com"))
    agent = make_user(db_session, "a7@test.com", ROLE_AGENT, name="Alex Agent")
    db_session.add(AgentProfile(user_id=agent.id, skills_json="[]", max_open=5, active=1))
    db_session.commit()
    return {"cust_h": cust_h, "cust": cust, "agent": agent, "agent_h": login(client, "a7@test.com"), "admin_h": admin_headers}


# ---------- canned responses ----------
def test_defaults_added_once(db_session):
    assert canned.ensure_defaults(db_session) == len(canned.DEFAULTS)
    assert canned.ensure_defaults(db_session) == 0
    row = db_session.scalar(select(CannedResponse))
    row.active = 0
    db_session.commit()
    assert canned.ensure_defaults(db_session) == 0  # deactivated templates are not brought back


def test_fill_only_known_placeholders(db_session, world):
    t = _ticket(db_session, world["cust"].id)
    out = canned.fill("Hi {customer_name}, #{ticket_id} {agent_name} {subject} {other} {0}", t, world["cust"], world["agent"])
    assert out == "Hi Cara Customer, #%d Alex Agent Charged twice {other} {0}" % t.id


def test_agent_lists_and_fills_templates(client, db_session, world):
    canned.ensure_defaults(db_session)
    t = _ticket(db_session, world["cust"].id, agent_id=world["agent"].id)
    r = client.get(f"/canned?ticket_id={t.id}", headers=world["agent_h"])
    assert r.status_code == 200
    body = next(c for c in r.json() if c["title"] == "Acknowledge ticket")["body"]
    assert "Cara Customer" in body and f"#{t.id}" in body and "Alex Agent" in body and "{" not in body
    raw = client.get("/canned", headers=world["agent_h"]).json()
    assert "{customer_name}" in next(c for c in raw if c["title"] == "Acknowledge ticket")["body"]
    assert client.get("/canned?q=password", headers=world["agent_h"]).status_code == 200
    assert client.get("/canned?ticket_id=9999", headers=world["agent_h"]).status_code == 404


def test_customer_cannot_use_canned(client, world):
    assert client.get("/canned", headers=world["cust_h"]).status_code == 403
    assert client.get("/admin/canned", headers=world["cust_h"]).status_code == 403
    assert client.get("/admin/canned", headers=world["agent_h"]).status_code == 403
    r = client.post("/admin/canned", headers=world["agent_h"], json={"title": "x y", "body": "hello there"})
    assert r.status_code == 403


def test_admin_manages_templates(client, db_session, world):
    h = world["admin_h"]
    r = client.post("/admin/canned", headers=h, json={"title": "  Refund info ", "category": "Billing", "body": "Hello {customer_name}, we are on it."})
    assert r.status_code == 201 and r.json()["title"] == "Refund info"
    cid = r.json()["id"]
    assert client.post("/admin/canned", headers=h, json={"title": "x", "body": "hello there"}).status_code == 422
    assert client.post("/admin/canned", headers=h, json={"title": "Ok title", "body": "   "}).status_code == 422
    r = client.put(f"/admin/canned/{cid}", headers=h, json={"title": "Refund info", "category": "Billing", "body": "Updated text here", "active": False})
    assert r.status_code == 200 and r.json()["active"] is False
    assert all(c["id"] != cid for c in client.get("/canned", headers=world["agent_h"]).json())
    assert any(c["id"] == cid for c in client.get("/admin/canned", headers=h).json())
    assert client.put("/admin/canned/9999", headers=h, json={"title": "Ok title", "body": "hello there"}).status_code == 404


# ---------- customer notifications ----------
def test_agent_reply_notifies_customer(client, db_session, world):
    t = _ticket(db_session, world["cust"].id, agent_id=world["agent"].id)
    assert client.post(f"/tickets/{t.id}/reply", headers=world["agent_h"], json={"text": "Working on it now."}).status_code == 200
    notes = client.get("/notifications", headers=world["cust_h"]).json()
    assert [n["kind"] for n in notes] == ["agent_reply"] and notes[0]["ticket_id"] == t.id
    client.post(f"/tickets/{t.id}/reply", headers=world["agent_h"], json={"text": "All fixed for you.", "resolve": True})
    kinds = [n["kind"] for n in client.get("/notifications", headers=world["cust_h"]).json()]
    assert kinds[0] == "resolved"


def test_customer_sees_only_own_notifications(client, db_session, world):
    other_h = register_customer(client, "other7@test.com", name="Other Person")
    t = _ticket(db_session, world["cust"].id, agent_id=world["agent"].id)
    client.post(f"/tickets/{t.id}/reply", headers=world["agent_h"], json={"text": "Working on it now."})
    assert client.get("/notifications", headers=other_h).json() == []


# ---------- CSAT ----------
def test_csat_flow(client, db_session, world):
    t = _ticket(db_session, world["cust"].id, status="resolved", agent_id=world["agent"].id)
    h = world["cust_h"]
    assert client.get(f"/tickets/{t.id}/csat", headers=h).status_code == 404
    r = client.post(f"/tickets/{t.id}/csat", headers=h, json={"rating": 5, "comment": "  Great help  "})
    assert r.status_code == 200 and r.json()["rating"] == 5 and r.json()["comment"] == "Great help"
    r = client.post(f"/tickets/{t.id}/csat", headers=h, json={"rating": 4})  # changing the rating replaces it
    assert r.json()["rating"] == 4
    assert db_session.scalar(select(CsatSurvey).where(CsatSurvey.ticket_id == t.id)).handled_by == world["agent"].id
    assert client.get(f"/tickets/{t.id}/csat", headers=world["agent_h"]).json()["rating"] == 4


@pytest.mark.parametrize("bad", [0, 6, -1, "x", None, 2.5])
def test_csat_rejects_bad_rating(client, db_session, world, bad):
    t = _ticket(db_session, world["cust"].id, status="resolved")
    assert client.post(f"/tickets/{t.id}/csat", headers=world["cust_h"], json={"rating": bad}).status_code == 422


def test_csat_rules(client, db_session, world):
    open_t = _ticket(db_session, world["cust"].id, status="escalated")
    assert client.post(f"/tickets/{open_t.id}/csat", headers=world["cust_h"], json={"rating": 3}).status_code == 409
    other_h = register_customer(client, "o7@test.com", name="Other Person")
    done = _ticket(db_session, world["cust"].id, status="resolved_by_ai")
    assert client.post(f"/tickets/{done.id}/csat", headers=other_h, json={"rating": 3}).status_code == 404
    assert client.get(f"/tickets/{done.id}/csat", headers=other_h).status_code == 404
    assert client.post(f"/tickets/{done.id}/csat", headers=world["agent_h"], json={"rating": 3}).status_code == 403
    assert client.post("/tickets/9999/csat", headers=world["cust_h"], json={"rating": 3}).status_code == 404
    assert client.post(f"/tickets/{done.id}/csat", headers=world["cust_h"], json={"rating": 3, "comment": "x" * 1001}).status_code == 422
    r = client.post(f"/tickets/{done.id}/csat", headers=world["cust_h"], json={"rating": 3})
    assert r.status_code == 200
    assert db_session.scalar(select(CsatSurvey).where(CsatSurvey.ticket_id == done.id)).handled_by is None  # the AI


def test_low_rating_alerts_admin(client, db_session, world):
    admin = db_session.scalar(select(User).where(User.email == "admin@test.com"))
    t = _ticket(db_session, world["cust"].id, status="resolved", agent_id=world["agent"].id)
    client.post(f"/tickets/{t.id}/csat", headers=world["cust_h"], json={"rating": 2})
    notes = db_session.scalars(select(Notification).where(Notification.user_id == admin.id, Notification.kind == "csat_low")).all()
    assert len(notes) == 1 and "2/5" in notes[0].text
    t2 = _ticket(db_session, world["cust"].id, status="resolved", agent_id=world["agent"].id)
    client.post(f"/tickets/{t2.id}/csat", headers=world["cust_h"], json={"rating": 3})
    assert len(db_session.scalars(select(Notification).where(Notification.kind == "csat_low")).all()) == 1


def test_csat_summary(client, db_session, world):
    other = make_user(db_session, "a8@test.com", ROLE_AGENT, name="Second Agent")
    for status, agent, rating in [("resolved", world["agent"], 5), ("resolved", world["agent"], 3),
                                  ("resolved", other, 1), ("resolved_by_ai", None, 4)]:
        t = _ticket(db_session, world["cust"].id, status=status, agent_id=agent.id if agent else None)
        client.post(f"/tickets/{t.id}/csat", headers=world["cust_h"], json={"rating": rating})
    _ticket(db_session, world["cust"].id, status="resolved")  # resolved but not rated
    s = client.get("/csat/summary", headers=world["admin_h"]).json()
    assert s["responses"] == 4 and s["average"] == 3.25
    assert s["distribution"] == {"1": 1, "2": 0, "3": 1, "4": 1, "5": 1}
    assert s["ai_average"] == 4 and s["human_average"] == 3 and s["resolved_tickets"] == 5 and s["response_rate"] == 0.8
    by = {a["name"]: a for a in s["per_agent"]}
    assert by["Alex Agent"]["average"] == 4 and by["Second Agent"]["average"] == 1
    mine = client.get("/csat/summary", headers=world["agent_h"]).json()
    assert [a["name"] for a in mine["per_agent"]] == ["Alex Agent"]
    assert client.get("/csat/summary", headers=world["cust_h"]).status_code == 403


def test_csat_summary_empty(client, world):
    s = client.get("/csat/summary", headers=world["admin_h"]).json()
    assert s["responses"] == 0 and s["average"] is None and s["response_rate"] is None


# ---------- live notifications ----------
def _stream(client, headers, query="", seconds=1):
    chunks = []
    with client.stream("GET", f"/notifications/stream?timeout={seconds}&interval=0.2{query}", headers=headers) as r:
        assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
        for line in r.iter_lines():
            chunks.append(line)
    return "\n".join(chunks)


def test_stream_needs_login(client):
    assert client.get("/notifications/stream?timeout=1").status_code == 401


def test_stream_delivers_only_new_notifications_for_me(client, db_session, world):
    t = _ticket(db_session, world["cust"].id, agent_id=world["agent"].id)
    client.post(f"/tickets/{t.id}/reply", headers=world["agent_h"], json={"text": "First reply here."})
    out = _stream(client, world["cust_h"])
    assert "event: ready" in out and "event: bye" in out
    assert "event: notification" not in out  # old ones are not replayed without last_id
    out = _stream(client, world["cust_h"], "&last_id=0")
    assert "event: notification" in out and "agent_reply" in out
    data = [json.loads(l[5:]) for l in out.splitlines() if l.startswith("data:") and '"kind"' in l]
    assert len(data) == 1 and data[0]["ticket_id"] == t.id
    assert "event: notification" not in _stream(client, world["agent_h"], "&last_id=0")  # not mine


def test_stream_resumes_after_last_id(client, db_session, world):
    t = _ticket(db_session, world["cust"].id, agent_id=world["agent"].id)
    client.post(f"/tickets/{t.id}/reply", headers=world["agent_h"], json={"text": "First reply here."})
    first = db_session.scalar(select(Notification).where(Notification.user_id == world["cust"].id))
    client.post(f"/tickets/{t.id}/reply", headers=world["agent_h"], json={"text": "Second reply here."})
    out = _stream(client, world["cust_h"], f"&last_id={first.id}")
    assert out.count("event: notification") == 1
    out = _stream(client, {**world["cust_h"], "Last-Event-ID": str(first.id)})
    assert out.count("event: notification") == 1


def test_stream_picks_up_a_notification_created_while_open(client, db_session, world):
    import threading
    import time

    t = _ticket(db_session, world["cust"].id, agent_id=world["agent"].id)

    def later():
        time.sleep(0.3)
        db_session.add(Notification(user_id=world["cust"].id, kind="agent_reply", ticket_id=t.id, text="live one"))
        db_session.commit()

    th = threading.Thread(target=later)
    th.start()
    out = _stream(client, world["cust_h"], seconds=2)
    th.join()
    assert "live one" in out


# ---------- fixes found while re-checking Module 7 ----------
def test_admin_resolving_gets_the_credit_not_the_ai(client, db_session, world):
    t = _ticket(db_session, world["cust"].id, status="escalated", agent_id=None)  # unassigned
    assert client.post(f"/tickets/{t.id}/reply", headers=world["admin_h"], json={"text": "Fixed it for you.", "resolve": True}).status_code == 200
    client.post(f"/tickets/{t.id}/csat", headers=world["cust_h"], json={"rating": 1})
    s = client.get("/csat/summary", headers=world["admin_h"]).json()
    assert s["ai_responses"] == 0 and s["human_responses"] == 1


def test_credit_goes_to_whoever_sent_the_last_agent_message(client, db_session, world):
    other = make_user(db_session, "a9@test.com", ROLE_AGENT, name="Other Agent")
    t = _ticket(db_session, world["cust"].id, status="escalated", agent_id=world["agent"].id)
    client.post(f"/tickets/{t.id}/reply", headers=world["admin_h"], json={"text": "Handled by admin.", "resolve": True})
    client.post(f"/tickets/{t.id}/csat", headers=world["cust_h"], json={"rating": 4})
    row = db_session.scalar(select(CsatSurvey).where(CsatSurvey.ticket_id == t.id))
    admin = db_session.scalar(select(User).where(User.email == "admin@test.com"))
    assert row.handled_by == admin.id and row.handled_by != other.id


def test_reopening_removes_the_old_rating_and_keeps_rate_at_most_100(client, db_session, world):
    t = _ticket(db_session, world["cust"].id, status="resolved_by_ai")
    client.post(f"/tickets/{t.id}/csat", headers=world["cust_h"], json={"rating": 5})
    assert client.post(f"/tickets/{t.id}/reopen", headers=world["cust_h"], json={"reason": ""}).status_code == 200
    assert client.get(f"/tickets/{t.id}/csat", headers=world["cust_h"]).status_code == 404
    s = client.get("/csat/summary", headers=world["admin_h"]).json()
    assert s["responses"] == 0 and s["ai_responses"] == 0


def test_response_rate_never_above_100_percent(client, db_session, world):
    a = _ticket(db_session, world["cust"].id, status="resolved_by_ai")
    client.post(f"/tickets/{a.id}/csat", headers=world["cust_h"], json={"rating": 5})
    a.status = "escalated"  # reopened by some other path, rating left behind
    db_session.commit()
    _ticket(db_session, world["cust"].id, status="resolved")
    assert client.get("/csat/summary", headers=world["admin_h"]).json()["response_rate"] == 0.0


def test_double_first_rating_does_not_crash(client, db_session, world, monkeypatch):
    from app.routers import engage

    t = _ticket(db_session, world["cust"].id, status="resolved", agent_id=world["agent"].id)
    real_get = db_session.get
    calls = {"n": 0}

    def racy_get(model, ident, *a, **k):  # the first lookup says "no rating yet" although another request just saved one
        if model is CsatSurvey and calls["n"] == 0:
            calls["n"] += 1
            db_session.add(CsatSurvey(ticket_id=t.id, customer_id=world["cust"].id, rating=5, comment="", handled_by=None))
            db_session.commit()
            return None
        return real_get(model, ident, *a, **k)

    monkeypatch.setattr(db_session, "get", racy_get)
    r = client.post(f"/tickets/{t.id}/csat", headers=world["cust_h"], json={"rating": 4})
    assert r.status_code == 200 and r.json()["rating"] == 4
    assert len(db_session.scalars(select(CsatSurvey)).all()) == 1
    assert engage  # imported to make sure the module loads


def test_low_rating_edit_alerts_only_once(client, db_session, world):
    t = _ticket(db_session, world["cust"].id, status="resolved", agent_id=world["agent"].id)
    for rating in (2, 1, 2):
        client.post(f"/tickets/{t.id}/csat", headers=world["cust_h"], json={"rating": rating})
    assert len(db_session.scalars(select(Notification).where(Notification.kind == "csat_low")).all()) == 1
    client.post(f"/tickets/{t.id}/csat", headers=world["cust_h"], json={"rating": 5})
    client.post(f"/tickets/{t.id}/csat", headers=world["cust_h"], json={"rating": 1})  # dropped again after being fine
    assert len(db_session.scalars(select(Notification).where(Notification.kind == "csat_low")).all()) == 2


def test_stream_rejects_odd_ids_without_crashing(client, world):
    assert _stream(client, {**world["cust_h"], "Last-Event-ID": "9999999999999999999999"}).count("event: ready") == 1
    assert client.get("/notifications/stream?last_id=99999999999999999999", headers=world["cust_h"]).status_code == 422
    assert client.get("/notifications/stream?interval=0.01", headers=world["cust_h"]).status_code == 422


def test_stream_ends_when_the_server_is_shutting_down(client, world):
    from app.routers import engage

    engage.SHUTDOWN.set()
    try:
        out = _stream(client, world["cust_h"], seconds=30)
    finally:
        engage.SHUTDOWN.clear()
    assert "event: ready" in out and "event: bye" not in out  # ended at once, did not wait 30 s


def test_sla_reset_command(client, db_session, world, monkeypatch):
    from datetime import timedelta

    from app import sla_reset
    from app.models import TicketWorkflow, utcnow
    from app.services import assignment

    old = utcnow() - timedelta(days=9)
    t = _ticket(db_session, world["cust"].id, agent_id=world["agent"].id)
    done = _ticket(db_session, world["cust"].id, agent_id=world["agent"].id)
    for x, responded in ((t, None), (done, old)):
        db_session.add(TicketWorkflow(ticket_id=x.id, escalated_at=old, due_at=old, sla_priority="High", responded_at=responded, breached_at=old))
    db_session.commit()

    class _Ctx:  # the command uses SessionLocal() as a context manager; hand it the test database
        def __enter__(self):
            return db_session

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(sla_reset, "SessionLocal", lambda: _Ctx())
    monkeypatch.setattr(sla_reset, "init_db", lambda: None)
    assert sla_reset.main() == 1
    db_session.expire_all()
    wf = db_session.get(TicketWorkflow, t.id)
    assert wf.breached_at is None and assignment.aware(wf.due_at) > utcnow()
    assert db_session.get(TicketWorkflow, done.id).breached_at is not None  # answered tickets are untouched
