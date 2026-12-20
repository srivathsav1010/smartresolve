import json
from datetime import timedelta

import pytest

from app.ai.llm import set_llm
from app.kb import store
from app.models import AgentProfile, Notification, Ticket, TicketWorkflow, ROLE_AGENT, utcnow
from app.services import assignment, sla
from tests.conftest import login, make_user, register_customer
from tests.test_module5 import EMAIL, FakeLLM, HACKED, SAMPLE

BILLING = {"subject": "Charged twice", "description": "I see the same order charged twice on my card, what is going on with this payment?"}
MOON = {"subject": "Do you ship to the moon", "description": "Does your company offer free delivery to the moon base?"}


@pytest.fixture()
def kb(db_session):
    return store.add_articles(db_session, json.loads(SAMPLE.read_text(encoding="utf-8")), source="test")


@pytest.fixture()
def on(monkeypatch):
    monkeypatch.setenv("SMARTRESOLVE_PIPELINE", "on")


def agent(db, email, skills=None, max_open=5, active=True):
    u = make_user(db, email, ROLE_AGENT, name=email.split("@")[0])
    if skills is not None or max_open != 5 or not active:
        db.add(AgentProfile(user_id=u.id, skills_json=json.dumps(skills or []), max_open=max_open, active=int(active)))
        db.commit()
    return u


def escalated_ticket(db, customer_email, subject="Charged twice", priority="Medium", description=BILLING["description"]):
    cust = make_user(db, customer_email, "customer")
    t = Ticket(customer_id=cust.id, subject=subject, description=description, status="escalated", priority=priority)
    db.add(t)
    db.commit()
    return t


# ---------- assignment rule ----------
def test_skill_match_beats_lower_load(db_session, kb):
    a1 = agent(db_session, "billing@t.com", ["Billing and Payments"])
    agent(db_session, "tech@t.com", ["Technical Support"])
    t = escalated_ticket(db_session, "c1@t.com")
    assignment.on_escalated(db_session, t)
    wf = db_session.get(TicketWorkflow, t.id)
    assert wf.category == "Billing and Payments"
    assert t.assigned_agent_id == a1.id and "skill match" in wf.assignment_reason


def test_least_loaded_skilled_agent_wins_and_ties_go_to_lower_id(db_session, kb):
    a1 = agent(db_session, "b1@t.com", ["Billing and Payments"])
    a2 = agent(db_session, "b2@t.com", ["Billing and Payments"])
    t1 = escalated_ticket(db_session, "c1@t.com")
    assignment.on_escalated(db_session, t1)
    assert t1.assigned_agent_id == a1.id  # tie -> lower id
    t2 = escalated_ticket(db_session, "c2@t.com")
    assignment.on_escalated(db_session, t2)
    assert t2.assigned_agent_id == a2.id  # a1 now holds one ticket
    t3 = escalated_ticket(db_session, "c3@t.com")
    assignment.on_escalated(db_session, t3)
    assert t3.assigned_agent_id == a1.id


def test_falls_back_to_any_free_agent_when_no_skill_match(db_session, kb):
    a = agent(db_session, "tech@t.com", ["Technical Support"])
    t = escalated_ticket(db_session, "c1@t.com")
    assignment.on_escalated(db_session, t)
    assert t.assigned_agent_id == a.id
    assert "no free agent with skill" in db_session.get(TicketWorkflow, t.id).assignment_reason


def test_agent_without_profile_is_a_generalist(db_session, kb):
    a = agent(db_session, "plain@t.com")
    t = escalated_ticket(db_session, "c1@t.com")
    assignment.on_escalated(db_session, t)
    assert t.assigned_agent_id == a.id


def test_inactive_agent_gets_nothing_and_capacity_is_respected(db_session, kb):
    agent(db_session, "off@t.com", ["Billing and Payments"], active=False)
    a2 = agent(db_session, "on@t.com", ["Billing and Payments"], max_open=1)
    t1 = escalated_ticket(db_session, "c1@t.com")
    assignment.on_escalated(db_session, t1)
    assert t1.assigned_agent_id == a2.id
    t2 = escalated_ticket(db_session, "c2@t.com")
    assignment.on_escalated(db_session, t2)
    assert t2.assigned_agent_id is None  # a2 is full, the other is inactive
    assert db_session.get(TicketWorkflow, t2.id).assignment_reason.startswith("waiting")


def test_waiting_tickets_are_assigned_most_urgent_first_when_room_appears(db_session, kb):
    a = agent(db_session, "only@t.com", ["Billing and Payments"], max_open=1)
    first = escalated_ticket(db_session, "c0@t.com")
    assignment.on_escalated(db_session, first)
    low = escalated_ticket(db_session, "c1@t.com", priority="Low")
    crit = escalated_ticket(db_session, "c2@t.com", priority="Critical")
    for t in (low, crit):
        assignment.on_escalated(db_session, t)
        assert t.assigned_agent_id is None
    first.status = "resolved"
    db_session.commit()
    assert assignment.assign_pending(db_session) == 1
    assert crit.assigned_agent_id == a.id and low.assigned_agent_id is None


def test_no_similar_article_gives_general_category(db_session, kb):
    agent(db_session, "a@t.com")
    t = escalated_ticket(db_session, "c1@t.com", subject="Zebra", description="Quantum flux capacitor orbital banana zebra")
    assignment.on_escalated(db_session, t)
    assert db_session.get(TicketWorkflow, t.id).category == "General"


# ---------- SLA ----------
def test_sla_targets_follow_priority(db_session, kb):
    agent(db_session, "a@t.com")
    got = {}
    for i, p in enumerate(["Critical", "High", "Medium", "Low"]):
        t = escalated_ticket(db_session, f"c{i}@t.com", priority=p)
        assignment.on_escalated(db_session, t)
        wf = db_session.get(TicketWorkflow, t.id)
        got[p] = round((sla.aware(wf.due_at) - sla.aware(wf.escalated_at)).total_seconds() / 60)
    assert got == {"Critical": 15, "High": 60, "Medium": 240, "Low": 480}


def test_sla_scale_env(db_session, kb, monkeypatch):
    monkeypatch.setenv("SMARTRESOLVE_SLA_SCALE", "0.1")
    assert abs(assignment.sla_minutes("Critical") - 1.5) < 1e-9


def test_sla_states_over_time(db_session, kb):
    agent(db_session, "a@t.com")
    t = escalated_ticket(db_session, "c@t.com", priority="High")
    assignment.on_escalated(db_session, t)
    wf = db_session.get(TicketWorkflow, t.id)
    start = sla.aware(wf.escalated_at)
    assert sla.state(wf, start + timedelta(minutes=10)) == "running"
    assert sla.state(wf, start + timedelta(minutes=50)) == "at_risk"  # 75 % of 60 = 45
    assert sla.state(wf, start + timedelta(minutes=61)) == "breached"
    wf.responded_at = start + timedelta(minutes=20)
    assert sla.state(wf, start + timedelta(minutes=200)) == "met"
    wf.responded_at = start + timedelta(minutes=90)
    assert sla.state(wf, start + timedelta(minutes=200)) == "met_late"


def test_scan_warns_and_alerts_once_each_and_notifies_agent_and_admin(db_session, kb):
    a = agent(db_session, "a@t.com")
    admin = make_user(db_session, "boss@t.com", "admin")
    t = escalated_ticket(db_session, "c@t.com", priority="High")
    assignment.on_escalated(db_session, t)
    start = sla.aware(db_session.get(TicketWorkflow, t.id).escalated_at)
    assert sla.scan(db_session, start + timedelta(minutes=10))["warned"] == 0
    assert sla.scan(db_session, start + timedelta(minutes=50))["warned"] == 1
    assert sla.scan(db_session, start + timedelta(minutes=55))["warned"] == 0  # once
    assert sla.scan(db_session, start + timedelta(minutes=70))["breached"] == 1
    assert sla.scan(db_session, start + timedelta(minutes=80))["breached"] == 0
    kinds = lambda uid: sorted(n.kind for n in db_session.query(Notification).filter_by(user_id=uid))
    assert kinds(a.id) == ["assigned", "sla_breach", "sla_warning"]
    assert kinds(admin.id) == ["sla_breach", "sla_warning"]


def test_answered_tickets_are_not_alerted(db_session, kb):
    agent(db_session, "a@t.com")
    t = escalated_ticket(db_session, "c@t.com", priority="Critical")
    assignment.on_escalated(db_session, t)
    wf = db_session.get(TicketWorkflow, t.id)
    wf.responded_at = utcnow()
    db_session.commit()
    assert sla.scan(db_session, utcnow() + timedelta(days=2))["breached"] == 0


# ---------- full flow through the API ----------
def test_gate_escalation_assigns_and_starts_sla(client, db_session, kb, on):
    set_llm(FakeLLM("Change your password and contact your bank. [KB-8]"))
    a = agent(db_session, "sec@t.com", ["Customer Service", "Billing and Payments", "Technical Support"])
    cust = register_customer(client, "hack@t.com")
    t = client.post("/tickets", json=HACKED, headers=cust).json()
    row = db_session.get(Ticket, t["id"])
    assert row.status == "escalated" and row.assigned_agent_id == a.id
    wf = db_session.get(TicketWorkflow, t["id"])
    assert wf.sla_priority == "Critical"
    h = login(client, "sec@t.com")
    seen = client.get("/tickets", headers=h).json()[0]
    assert seen["assigned_agent_name"] == "sec" and seen["sla_state"] == "running" and seen["category"]
    assert "sla_state" not in client.get("/tickets/mine", headers=cust).json()[0] or client.get("/tickets/mine", headers=cust).json()[0]["sla_state"] is None


def test_reopened_ticket_gets_routed(client, db_session, kb, on):
    from tests.test_module5 import EMAIL_REPLY, email_article_id

    a = agent(db_session, "gen@t.com")
    set_llm(FakeLLM(EMAIL_REPLY.format(id=email_article_id(db_session))))
    cust = register_customer(client, "re@t.com")
    t = client.post("/tickets", json=EMAIL, headers=cust).json()
    assert db_session.get(Ticket, t["id"]).status == "resolved_by_ai"
    assert db_session.get(TicketWorkflow, t["id"]) is None
    assert client.post(f"/tickets/{t['id']}/reopen", json={"reason": "no"}, headers=cust).status_code == 200
    db_session.expire_all()
    assert db_session.get(Ticket, t["id"]).assigned_agent_id == a.id
    assert db_session.get(TicketWorkflow, t["id"]) is not None


def test_agent_reply_stops_clock_and_resolve_frees_capacity(client, db_session, kb):
    a = agent(db_session, "a@t.com", max_open=1)
    t1 = escalated_ticket(db_session, "c1@t.com")
    t2 = escalated_ticket(db_session, "c2@t.com")
    assignment.on_escalated(db_session, t1)
    assignment.on_escalated(db_session, t2)
    assert t1.assigned_agent_id == a.id and t2.assigned_agent_id is None
    h = login(client, "a@t.com")
    r = client.post(f"/tickets/{t1.id}/reply", json={"text": "We are checking your payment.", "resolve": False}, headers=h)
    assert r.status_code == 200
    db_session.expire_all()
    assert db_session.get(TicketWorkflow, t1.id).responded_at is not None and t1.status == "escalated"
    client.post(f"/tickets/{t1.id}/reply", json={"text": "Refund issued.", "resolve": True}, headers=h)
    db_session.expire_all()
    assert t1.status == "resolved" and t2.assigned_agent_id == a.id
    cust1 = login(client, "c1@t.com")
    msgs = client.get(f"/tickets/{t1.id}/messages", headers=cust1).json()
    assert [m["author_type"] for m in msgs] == ["agent", "agent"]


def test_customer_followup_stays_in_thread(client, db_session, kb, admin_headers):
    a = agent(db_session, "a@t.com")
    t = escalated_ticket(db_session, "c@t.com")
    assignment.on_escalated(db_session, t)
    due = db_session.get(TicketWorkflow, t.id).due_at
    customer = login(client, "c@t.com")
    staff = login(client, "a@t.com")
    other = register_customer(client, "other@test.com")
    path = f"/tickets/{t.id}"
    url = path + "/messages"
    body = {"text": "  My order reference is DEMO-17.  "}
    assert client.post(url, headers=other, json=body).status_code == 404
    assert client.post(url, headers=staff, json=body).status_code == 403
    assert client.post(url, headers=customer, json={"text": "   "}).status_code == 422
    assert client.post(url, headers=customer, json={"text": "a" * 5001}).status_code == 422
    first = client.post(url, headers=customer, json=body)
    assert first.status_code == 201 and first.json()["text"] == body["text"].strip()
    wf = db_session.get(TicketWorkflow, t.id)
    assert wf.due_at == due and wf.responded_at is None and t.assigned_agent_id == a.id
    notes = client.get("/notifications", headers=staff).json()
    assert sum(n["kind"] == "customer_reply" and n["ticket_id"] == t.id for n in notes) == 1
    assert "DEMO-17" not in str(notes)
    assert client.post(path + "/reply", headers=staff, json={"text": "Can you confirm the date?"}).is_success
    responded = wf.responded_at
    assert responded is not None
    assert client.post(url, headers=customer, json={"text": "December 20"}).status_code == 201
    assert wf.responded_at == responded and wf.due_at == due
    for headers in (customer, staff):
        assert [m["author_type"] for m in client.get(url, headers=headers).json()] == ["customer", "agent", "customer"]
    records = client.get("/admin/audit-log", headers=admin_headers).json()
    assert sum(r["action"] == "customer_replied" for r in records) == 2
    assert "DEMO-17" not in str(records)
    assert client.post(path + "/reply", headers=staff, json={"text": "Done.", "resolve": True}).is_success
    assert client.post(url, headers=customer, json=body).status_code == 409


def test_unassigned_customer_reply_alerts_admin(client, db_session, admin_headers):
    t = escalated_ticket(db_session, "cust@t.com")
    result = client.post(f"/tickets/{t.id}/messages", headers=login(client, "cust@t.com"), json={"text": "More details"})
    assert result.status_code == 201
    assert any(n["kind"] == "customer_reply" and n["ticket_id"] == t.id
               for n in client.get("/notifications", headers=admin_headers).json())


def test_contextual_agent_copy():
    from app.routers.drafts import agent_copy
    billing = agent_copy("Refunds take 5 to 7 business days to appear.", "Negative", "Charged twice")
    assert "second charge" in billing and "If approved, refunds take 5 to 7 business days" in billing
    security = agent_copy("Check your settings.", "Negative", "My account was hacked")
    assert "urgent" in security and "second charge" not in security


def test_reply_permissions(client, db_session, kb):
    a1 = agent(db_session, "a1@t.com", ["Billing and Payments"])
    agent(db_session, "a2@t.com", ["Technical Support"])
    t = escalated_ticket(db_session, "c@t.com")
    assignment.on_escalated(db_session, t)
    h2 = login(client, "a2@t.com")
    assert client.post(f"/tickets/{t.id}/reply", json={"text": "hello there"}, headers=h2).status_code == 403
    cust = login(client, "c@t.com")
    assert client.post(f"/tickets/{t.id}/reply", json={"text": "hello there"}, headers=cust).status_code == 403
    open_t = Ticket(customer_id=t.customer_id, subject="x y z", description="long enough description", status="open")
    db_session.add(open_t)
    db_session.commit()
    h1 = login(client, "a1@t.com")
    assert client.post(f"/tickets/{open_t.id}/reply", json={"text": "hello there"}, headers=h1).status_code == 409


def test_admin_agent_management_and_manual_assignment(client, db_session, kb, admin_headers):
    a1 = agent(db_session, "a1@t.com", ["Billing and Payments"])
    a2 = agent(db_session, "a2@t.com", ["Technical Support"])
    t = escalated_ticket(db_session, "c@t.com")
    assignment.on_escalated(db_session, t)
    assert t.assigned_agent_id == a1.id
    r = client.post(f"/tickets/{t.id}/assign", json={"agent_id": a2.id}, headers=admin_headers)
    assert r.status_code == 200
    db_session.expire_all()
    assert t.assigned_agent_id == a2.id
    r = client.put(f"/admin/agents/{a2.id}", json={"skills": ["Billing and Payments", " "], "max_open": 3, "active": True}, headers=admin_headers)
    assert r.json()["skills"] == ["Billing and Payments"] and r.json()["max_open"] == 3
    table = {x["email"]: x for x in client.get("/admin/agents", headers=admin_headers).json()}
    assert table["a2@t.com"]["open_tickets"] == 1 and table["a1@t.com"]["open_tickets"] == 0
    h = login(client, "a1@t.com")
    assert client.get("/admin/agents", headers=h).status_code == 403
    assert client.post(f"/tickets/{t.id}/assign", json={"agent_id": a1.id}, headers=h).status_code == 403
    assert client.put(f"/admin/agents/{t.customer_id}", json={}, headers=admin_headers).status_code == 404


def test_sla_overview_and_scan_endpoints(client, db_session, kb, admin_headers):
    agent(db_session, "a@t.com")
    t = escalated_ticket(db_session, "c@t.com", priority="High")
    assignment.on_escalated(db_session, t)
    wf = db_session.get(TicketWorkflow, t.id)
    wf.due_at = utcnow() - timedelta(minutes=1)
    wf.escalated_at = utcnow() - timedelta(minutes=61)
    db_session.commit()
    assert client.post("/admin/sla/scan", headers=admin_headers).json()["breached"] == 1
    ov = client.get("/sla/overview", headers=admin_headers).json()
    assert ov["states"] == {"breached": 1} and ov["needs_attention"][0]["ticket_id"] == t.id


def test_notifications_are_private_and_markable(client, db_session, kb):
    a1 = agent(db_session, "a1@t.com")
    a2 = agent(db_session, "a2@t.com")
    t = escalated_ticket(db_session, "c@t.com")
    assignment.on_escalated(db_session, t)
    h1, h2 = login(client, "a1@t.com"), login(client, "a2@t.com")
    notes = client.get("/notifications", headers=h1).json()
    assert len(notes) == 1 and notes[0]["kind"] == "assigned" and notes[0]["read_at"] is None
    assert client.get("/notifications", headers=h2).json() == []
    assert client.post(f"/notifications/{notes[0]['id']}/read", headers=h2).status_code == 404
    assert client.post(f"/notifications/{notes[0]['id']}/read", headers=h1).json()["read_at"] is not None
    assert client.get("/notifications?unread_only=true", headers=h1).json() == []
    assert client.post("/notifications/read-all", headers=h1).json() == {"marked": 0}


def test_routing_failure_never_undoes_the_decision(client, db_session, kb, on, monkeypatch):
    set_llm(FakeLLM("Change your password and contact your bank. [KB-8]"))
    agent(db_session, "a@t.com")
    monkeypatch.setattr(assignment, "on_escalated", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    cust = register_customer(client, "boom@t.com")
    t = client.post("/tickets", json=HACKED, headers=cust).json()
    assert db_session.get(Ticket, t["id"]).status == "escalated"
    from app.models import AuditLog
    assert any(l.action == "routing_failed" for l in db_session.query(AuditLog))


def test_ticket_with_no_agents_waits_and_is_flagged(db_session, kb):
    t = escalated_ticket(db_session, "c@t.com")
    assignment.on_escalated(db_session, t)
    assert t.assigned_agent_id is None
    assert "no active agent" in db_session.get(TicketWorkflow, t.id).assignment_reason


def test_manual_assignment_respects_capacity_unless_forced(client, db_session, kb, admin_headers):
    a1 = agent(db_session, "a1@t.com", ["Billing and Payments"], max_open=1)
    a2 = agent(db_session, "a2@t.com", ["Technical Support"], max_open=1)
    t1 = escalated_ticket(db_session, "c1@t.com")
    t2 = escalated_ticket(db_session, "c2@t.com")
    assignment.on_escalated(db_session, t1)
    assignment.on_escalated(db_session, t2)
    assert {t1.assigned_agent_id, t2.assigned_agent_id} == {a1.id, a2.id}
    t3 = escalated_ticket(db_session, "c3@t.com")
    assignment.on_escalated(db_session, t3)
    assert t3.assigned_agent_id is None
    r = client.post(f"/tickets/{t3.id}/assign", json={"agent_id": a1.id}, headers=admin_headers)
    assert r.status_code == 409 and "capacity" in r.json()["detail"]
    r = client.post(f"/tickets/{t3.id}/assign", json={"agent_id": a1.id, "force": True}, headers=admin_headers)
    assert r.status_code == 200
    db_session.expire_all()
    assert t3.assigned_agent_id == a1.id
