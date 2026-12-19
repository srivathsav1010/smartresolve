"""Regression tests for the problems found in the full audit of modules 1-6 (Module 6d)."""
from datetime import timedelta

import pytest

from app.ai import gate
from app.ai.grounding import sentences
from app.ai.llm import set_llm
from app.ai.priority import RulePriority
from app.models import GateDecision, Notification, Ticket, TicketWorkflow, utcnow
from app.services import assignment, pipeline
from tests.conftest import login, make_user, register_customer
from tests.test_module5 import FakeLLM
from tests.test_module6 import BILLING, agent, escalated_ticket, kb  # noqa: F401  (kb fixture)


# ---------- gate: grounding is a hard requirement ----------
def _decide(grounding, **kw):
    args = dict(top_score=0.9, embedder_kind="embedding", priority_confidence=1.0, final_priority="Medium",
                sentiment="Neutral", sentiment_confidence=0.0, grounding=grounding, has_draft=True)
    args.update(kw)
    return gate.decide(**args)


def test_any_unsupported_sentence_forces_escalation_even_with_a_high_score():
    d = _decide(0.34)
    assert d.decision == gate.ESCALATE and d.override == "ungrounded" and d.score >= d.threshold
    assert _decide(0.67).decision == gate.ESCALATE
    assert _decide(1.0).decision == gate.AUTO_RESOLVE


# ---------- grounding: nothing may skip the check by accident ----------
def test_filler_needs_a_word_boundary_and_numbers_are_never_filler():
    reply = ("Higher fees of 50 dollars apply to all orders. Have a 90 day limit on every refund. "
             "If you need cash instead, we pay 200 dollars in store credit. Contact the CEO. "
             "Hello, thanks for contacting us. Thank you.")
    got = sentences(reply)
    assert any(s.startswith("Higher fees") for s in got)
    assert any(s.startswith("Have a 90 day") for s in got)
    assert any(s.startswith("If you need cash") for s in got)
    assert "Contact the CEO." in got
    assert not any(s.startswith("Hello") or s.startswith("Thank") for s in got)


def test_closing_phrases_are_still_ignored():
    for filler in ["Hope this helps.", "Let us know if you need anything else.", "Please let us know if that works.",
                   "I'm sorry for the trouble.", "Best regards, Support Team"]:
        assert sentences(filler) == [], filler


def test_citation_markers_are_all_removed_for_the_customer():
    for raw in ["Do this. [KB-1]", "Do this. [KB-1, KB-2]", "Do this. (KB-3)", "Do this. [KB 3]", "Do this [kb-7]."]:
        assert "KB" not in pipeline.customer_text(raw).upper().replace("DO THIS", ""), raw


# ---------- priority rules ----------
@pytest.mark.parametrize("text,expected", [
    ("my account was compromised and someone stole money", "Critical"),
    ("I think this is a phishing attack, I lost money", "Critical"),
    ("someone used my card without permission", "Critical"),
    ("I can’t log in to my account", "High"),
])
def test_more_danger_phrases_are_recognised(text, expected):
    assert RulePriority().predict(text)[0] == expected


def test_rule_phrases_match_whole_words_only():
    assert RulePriority().predict("what shows tomorrow in the dashboard")[0] == "Medium"
    assert RulePriority().predict("How to change my plan?")[0] == "Low"


# ---------- what customers may see ----------
def test_customer_never_sees_assignment_or_other_customers_duplicates(client, db_session, kb):
    agent(db_session, "a@t.com", ["Billing and Payments"])
    h1 = register_customer(client, "c1@t.com")
    h2 = register_customer(client, "c2@t.com")
    t1 = client.post("/tickets", json=BILLING, headers=h1).json()
    t2 = client.post("/tickets", json=BILLING, headers=h2).json()  # identical text, other customer
    assert t2["possible_duplicate"] is False and t2["duplicate_of_id"] is None  # not leaked
    t3 = client.post("/tickets", json=BILLING, headers=h1).json()
    assert t3["possible_duplicate"] is False  # customers never get the flag
    db_session.get(Ticket, t1["id"]).status = "escalated"
    db_session.commit()
    assignment.on_escalated(db_session, db_session.get(Ticket, t1["id"]))
    mine = client.get("/tickets/mine", headers=h1).json()
    assert all(t["assigned_agent_id"] is None and t["assigned_agent_name"] is None for t in mine)
    one = {t["id"]: t for t in client.get("/tickets/mine", headers=h2).json()}
    assert one[t2["id"]]["possible_duplicate"] is False and one[t2["id"]]["duplicate_of_id"] is None
    staff = login(client, "a@t.com")
    flagged = {t["id"]: t for t in client.get("/tickets", headers=staff).json()}
    assert flagged[t2["id"]]["possible_duplicate"] is True and flagged[t2["id"]]["duplicate_of_id"] == t1["id"]
    assert flagged[t1["id"]]["assigned_agent_id"] is not None


# ---------- blank input ----------
def test_whitespace_only_input_is_rejected(client, db_session, kb):
    h = register_customer(client, "c@t.com")
    assert client.post("/tickets", json={"subject": "   ", "description": " " * 12}, headers=h).status_code == 422
    assert client.post("/tickets", json={"subject": "Real subject", "description": "          x"}, headers=h).status_code == 422
    assert client.post("/auth/register", json={"name": "   ", "email": "n@t.com", "password": "Passw0rd!x"}).status_code == 422
    a = agent(db_session, "a@t.com")
    t = escalated_ticket(db_session, "c2@t.com")
    t.assigned_agent_id = a.id
    db_session.commit()
    ha = login(client, "a@t.com")
    assert client.post(f"/tickets/{t.id}/reply", json={"text": "   ", "resolve": True}, headers=ha).status_code == 422
    db_session.expire_all()
    assert t.status == "escalated"
    assert client.post(f"/tickets/{t.id}/reopen", json={"reason": "x" * 600}, headers=h).status_code in (404, 409, 422)


# ---------- agents leaving ----------
def test_deactivating_an_agent_hands_their_tickets_on(client, db_session, kb, admin_headers):
    a1 = agent(db_session, "a1@t.com", ["Billing and Payments"])
    a2 = agent(db_session, "a2@t.com", ["Billing and Payments"])
    t = escalated_ticket(db_session, "c@t.com")
    assignment.on_escalated(db_session, t)
    assert t.assigned_agent_id == a1.id
    r = client.put(f"/admin/agents/{a1.id}", json={"skills": ["Billing and Payments"], "max_open": 5, "active": False}, headers=admin_headers)
    assert r.status_code == 200
    db_session.expire_all()
    assert t.assigned_agent_id == a2.id
    assert any(n.user_id == a1.id and n.kind == "unassigned" for n in db_session.query(Notification))
    r = client.post(f"/tickets/{t.id}/assign", json={"agent_id": a1.id, "force": True}, headers=admin_headers)
    assert r.status_code == 409 and "not active" in r.json()["detail"]


def test_reassigning_notifies_the_previous_agent(client, db_session, kb, admin_headers):
    a1 = agent(db_session, "a1@t.com", ["Billing and Payments"])
    a2 = agent(db_session, "a2@t.com", ["Technical Support"])
    t = escalated_ticket(db_session, "c@t.com")
    assignment.on_escalated(db_session, t)
    assert client.post(f"/tickets/{t.id}/assign", json={"agent_id": a2.id}, headers=admin_headers).status_code == 200
    kinds = [(n.user_id, n.kind) for n in db_session.query(Notification)]
    assert (a1.id, "unassigned") in kinds and (a2.id, "assigned") in kinds


# ---------- routing robustness ----------
def test_escalated_ticket_without_routing_is_routed_by_the_next_pass(db_session, kb):
    a = agent(db_session, "a@t.com")
    t = escalated_ticket(db_session, "c@t.com", priority="High")
    assert db_session.get(TicketWorkflow, t.id) is None
    assert assignment.assign_pending(db_session) == 1
    assert t.assigned_agent_id == a.id and db_session.get(TicketWorkflow, t.id).sla_priority == "High"


def test_routing_twice_does_not_restart_the_sla_clock(db_session, kb):
    agent(db_session, "a@t.com")
    t = escalated_ticket(db_session, "c@t.com")
    assignment.on_escalated(db_session, t)
    wf = db_session.get(TicketWorkflow, t.id)
    first_due = wf.due_at
    assignment.on_escalated(db_session, t)  # e.g. a second worker routes the same ticket
    wf = db_session.get(TicketWorkflow, t.id)
    assert wf.due_at == first_due
    wf.responded_at = utcnow()  # an agent answered; a customer reopening starts a NEW round
    db_session.commit()
    assignment.on_escalated(db_session, t)
    wf = db_session.get(TicketWorkflow, t.id)
    assert wf.due_at != first_due and wf.responded_at is None


def test_waiting_reason_is_written_once_not_every_scan(db_session, kb):
    t = escalated_ticket(db_session, "c@t.com")
    assignment.on_escalated(db_session, t)
    reasons = []
    for _ in range(3):
        assignment.assign_pending(db_session)
        reasons.append(db_session.get(TicketWorkflow, t.id).assignment_reason)
    assert len(set(reasons)) == 1 and reasons[0].startswith("waiting")


# ---------- stuck tickets ----------
def test_stuck_open_and_processing_tickets_are_picked_up(client, db_session, kb, monkeypatch):
    monkeypatch.setenv("SMARTRESOLVE_PIPELINE", "on")
    set_llm(FakeLLM("NO_ANSWER"))
    cust = make_user(db_session, "c@t.com", "customer")
    old = utcnow() - timedelta(hours=1)
    stuck_open = Ticket(customer_id=cust.id, subject="Stuck one", description="This ticket was never processed.", status="open", created_at=old)
    stuck_proc = Ticket(customer_id=cust.id, subject="Stuck two", description="Server died while processing this.", status="processing", created_at=old)
    fresh = Ticket(customer_id=cust.id, subject="Fresh one", description="Just created a moment ago, still running.", status="open")
    db_session.add_all([stuck_open, stuck_proc, fresh])
    db_session.commit()
    assert pipeline.recover_stuck(db_session) == 2
    db_session.expire_all()
    assert stuck_open.status == "escalated" and stuck_proc.status == "escalated" and fresh.status == "open"


def test_a_ticket_being_processed_is_not_processed_again(db_session, kb, monkeypatch):
    monkeypatch.setattr(pipeline.database, "open_session", lambda: db_session)
    monkeypatch.setattr(pipeline, "CLOSE_SESSION", False)
    cust = make_user(db_session, "c@t.com", "customer")
    t = Ticket(customer_id=cust.id, subject="Busy one", description="Another worker already claimed this ticket.", status="processing")
    db_session.add(t)
    db_session.commit()
    pipeline.process_ticket(t.id)
    assert db_session.query(GateDecision).count() == 0 and t.status == "processing"


def test_triage_result_is_saved_when_it_failed_at_creation(db_session, kb, monkeypatch):
    monkeypatch.setattr(pipeline.database, "open_session", lambda: db_session)
    monkeypatch.setattr(pipeline, "CLOSE_SESSION", False)
    set_llm(FakeLLM("NO_ANSWER"))
    agent(db_session, "a@t.com")
    cust = make_user(db_session, "c@t.com", "customer")
    t = Ticket(customer_id=cust.id, subject="Account hacked", description="Someone hacked my account and used my card.", status="open")
    db_session.add(t)
    db_session.commit()
    assert t.priority is None
    pipeline.process_ticket(t.id)
    db_session.expire_all()
    assert t.priority == "Critical" and t.sentiment is not None
    assert db_session.get(TicketWorkflow, t.id).sla_priority == "Critical"


# ---------- reopen after a human resolved it ----------
def test_customer_can_reopen_a_ticket_an_agent_resolved(client, db_session, kb):
    a = agent(db_session, "a@t.com", ["Billing and Payments"])
    h = register_customer(client, "c@t.com")
    t = client.post("/tickets", json=BILLING, headers=h).json()
    row = db_session.get(Ticket, t["id"])
    row.status, row.assigned_agent_id = "resolved", a.id
    db_session.commit()
    r = client.post(f"/tickets/{t['id']}/reopen", json={"reason": "still broken"}, headers=h)
    assert r.status_code == 200
    db_session.expire_all()
    assert row.status == "escalated" and db_session.get(TicketWorkflow, t["id"]) is not None
    assert client.post(f"/tickets/{t['id']}/reopen", json={"reason": ""}, headers=h).status_code == 409  # already open again


# ---------- drafts ----------
def test_drafts_of_a_missing_ticket_is_404(client, admin_headers):
    assert client.get("/tickets/9999/drafts", headers=admin_headers).status_code == 404


# ---------- login hardening ----------
def test_login_inputs_are_length_limited(client):
    assert client.post("/auth/login", json={"email": "a" * 5000 + "@t.com", "password": "x"}).status_code == 422
    assert client.post("/auth/login", json={"email": "a@t.com", "password": "x" * 5000}).status_code == 422


def test_repeated_failed_logins_are_throttled(client, db_session):
    make_user(db_session, "victim@t.com", "customer")
    for _ in range(5):
        assert client.post("/auth/login", json={"email": "victim@t.com", "password": "wrong-password"}).status_code == 401
    r = client.post("/auth/login", json={"email": "victim@t.com", "password": "wrong-password"})
    assert r.status_code == 429 and "Retry-After" in r.headers
    assert client.post("/auth/login", json={"email": "victim@t.com", "password": "Passw0rd!x"}).status_code == 429
    # another account is not affected
    make_user(db_session, "other@t.com", "customer")
    assert client.post("/auth/login", json={"email": "other@t.com", "password": "Passw0rd!x"}).status_code == 200


def test_successful_login_clears_the_failure_count(client, db_session):
    make_user(db_session, "u@t.com", "customer")
    for _ in range(4):
        client.post("/auth/login", json={"email": "u@t.com", "password": "bad-password"})
    assert client.post("/auth/login", json={"email": "u@t.com", "password": "Passw0rd!x"}).status_code == 200
    for _ in range(4):
        assert client.post("/auth/login", json={"email": "u@t.com", "password": "bad-password"}).status_code == 401


def test_secret_key_is_random_and_persisted_when_not_configured(tmp_path):
    from app.config import load_secret

    path = tmp_path / "secret.key"
    first = load_secret(None, path)
    assert len(first) >= 32 and "dev-secret" not in first
    assert load_secret(None, path) == first  # stable across restarts
    assert load_secret("my-own-secret-from-env-" + "x" * 20, path) == "my-own-secret-from-env-" + "x" * 20
