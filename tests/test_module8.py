"""Module 8: dashboard numbers, access rules, CSV export."""
from datetime import timedelta

import pytest
from sqlalchemy import select

from app.models import (
    ROLE_AGENT, CsatSurvey, GateDecision, Ticket, TicketMessage, TicketWorkflow, User, utcnow,
)
from tests.conftest import login, make_user, register_customer


def _t(db, cust, status, priority="Medium", sentiment="Neutral", agent=None, age_days=0.0, subject="A problem"):
    t = Ticket(customer_id=cust.id, subject=subject, description="Describing the problem in detail.", status=status,
               priority=priority, sentiment=sentiment, assigned_agent_id=agent.id if agent else None,
               created_at=utcnow() - timedelta(days=age_days))
    db.add(t)
    db.commit()
    return t


def _gate(db, t, decision, score=0.8, override=""):
    db.add(GateDecision(ticket_id=t.id, decision=decision, score=score, threshold=0.7, override=override, reason="x"))
    db.commit()


def _wf(db, t, category="Billing", minutes_to_due=60, responded_after=None, resolved=False, escalated_ago=0):
    start = utcnow() - timedelta(minutes=escalated_ago)
    db.add(TicketWorkflow(ticket_id=t.id, category=category, escalated_at=start, due_at=start + timedelta(minutes=minutes_to_due),
                          sla_priority=t.priority or "Medium",
                          responded_at=start + timedelta(minutes=responded_after) if responded_after is not None else None,
                          resolved_at=start + timedelta(minutes=responded_after) if resolved and responded_after is not None else None))
    db.commit()


@pytest.fixture()
def world(client, db_session, admin_headers):
    cust_h = register_customer(client, "c8@test.com", name="Cara Customer")
    cust = db_session.scalar(select(User).where(User.email == "c8@test.com"))
    a = make_user(db_session, "a8a@test.com", ROLE_AGENT, name="Agent A")
    b = make_user(db_session, "a8b@test.com", ROLE_AGENT, name="Agent B")
    return {"cust": cust, "cust_h": cust_h, "a": a, "b": b, "a_h": login(client, "a8a@test.com"), "admin_h": admin_headers}


def _scenario(db, w):
    c, a, b = w["cust"], w["a"], w["b"]
    t1 = _t(db, c, "resolved_by_ai", "Low");  _gate(db, t1, "auto_resolve", 0.9)
    t2 = _t(db, c, "resolved_by_ai", "Medium"); _gate(db, t2, "auto_resolve", 0.8)
    t3 = _t(db, c, "escalated", "High", "Negative", agent=a); _gate(db, t3, "escalate", 0.2, "no_draft"); _wf(db, t3, "Billing", 60, None, escalated_ago=5)
    t4 = _t(db, c, "resolved", "High", "Negative", agent=a); _gate(db, t4, "escalate", 0.6, "ungrounded")
    _wf(db, t4, "Billing", 60, responded_after=30, resolved=True, escalated_ago=120)
    db.add(TicketMessage(ticket_id=t4.id, author_type="agent", author_id=a.id, text="Fixed it for you."))
    t5 = _t(db, c, "escalated", "Critical", "Negative", agent=b); _gate(db, t5, "auto_resolve", 0.75)  # the AI answered, the customer said no
    _wf(db, t5, "Technical Support", 15, None, escalated_ago=300)
    t6 = _t(db, c, "open", None, None)
    old = _t(db, c, "resolved_by_ai", "Low", age_days=100); _gate(db, old, "auto_resolve", 0.9)
    db.add(CsatSurvey(ticket_id=t1.id, customer_id=c.id, rating=5, handled_by=None))
    db.add(CsatSurvey(ticket_id=t4.id, customer_id=c.id, rating=3, handled_by=a.id))
    db.commit()
    return t1, t2, t3, t4, t5, t6, old


def test_overview_numbers(client, db_session, world):
    _scenario(db_session, world)
    r = client.get("/analytics/overview?days=30", headers=world["admin_h"])
    assert r.status_code == 200
    d = r.json()
    assert d["totals"] == {"tickets": 6, "answered_by_ai": 2, "resolved_by_agent": 1, "with_an_agent": 2, "being_processed": 1, "possible_duplicates": 0}
    g = d["gate"]
    assert (g["decided"], g["auto_resolved"], g["escalated"]) == (5, 3, 2)
    assert g["ai_resolution_rate"] == 0.6 and g["reopened_after_ai_answer"] == 1 and g["ai_answer_rejected_rate"] == 0.333
    assert g["avg_score_auto"] == 0.817 and g["avg_score_escalated"] == 0.4
    assert {x["label"]: x["count"] for x in g["escalation_reasons"]} == {"no_draft": 1, "ungrounded": 1}
    s = d["sla"]
    assert s["states"] == {"running": 1, "met": 1, "breached": 1} and s["compliance_rate"] == 0.5
    assert s["avg_first_response_min"] == 30.0 and s["median_first_response_min"] == 30.0
    assert {x["label"]: x["count"] for x in d["by_priority"]} == {"Critical": 1, "High": 2, "Medium": 1, "Low": 1, "Unclassified": 1}
    assert [x["label"] for x in d["by_priority"]] == ["Critical", "High", "Medium", "Low", "Unclassified"]  # fixed order, not by size
    assert {x["label"]: x["count"] for x in d["by_category"]} == {"Billing": 2, "Technical Support": 1}
    assert d["csat"] == {"responses": 2, "average": 4.0}
    assert d["snapshot"]["waiting_for_a_person"] == 2 and d["snapshot"]["breached_now"] == 1 and d["snapshot"]["being_processed"] == 1


def test_period_filter_and_all_time(client, db_session, world):
    _scenario(db_session, world)
    assert client.get("/analytics/overview?days=30", headers=world["admin_h"]).json()["totals"]["tickets"] == 6
    assert client.get("/analytics/overview?days=0", headers=world["admin_h"]).json()["totals"]["tickets"] == 7
    d = client.get("/analytics/overview?days=7", headers=world["admin_h"]).json()
    assert len(d["per_day"]) == 7
    assert len(client.get("/analytics/overview?days=0", headers=world["admin_h"]).json()["per_day"]) == 90
    for bad in ("days=-1", "days=99999", "tz=900", "tz=abc"):
        assert client.get(f"/analytics/overview?{bad}", headers=world["admin_h"]).status_code == 422


def test_agent_rows_and_access(client, db_session, world):
    _scenario(db_session, world)
    rows = {r["name"]: r for r in client.get("/analytics/overview", headers=world["admin_h"]).json()["agents"]}
    assert rows["Agent A"]["open_now"] == 1 and rows["Agent A"]["resolved"] == 1
    assert rows["Agent A"]["avg_first_response_min"] == 30.0 and rows["Agent A"]["csat_average"] == 3.0
    assert rows["Agent B"]["open_now"] == 1 and rows["Agent B"]["breached_now"] == 1 and rows["Agent B"]["resolved"] == 0
    mine = client.get("/analytics/overview", headers=world["a_h"]).json()["agents"]
    assert [r["name"] for r in mine] == ["Agent A"]  # an agent never sees a colleague's numbers
    assert client.get("/analytics/overview", headers=world["cust_h"]).status_code == 403
    assert client.get("/analytics/overview").status_code == 401


def test_empty_database(client, world):
    d = client.get("/analytics/overview", headers=world["admin_h"]).json()
    assert d["totals"]["tickets"] == 0 and d["gate"]["ai_resolution_rate"] is None and d["sla"]["compliance_rate"] is None
    assert d["csat"]["average"] is None and len(d["per_day"]) == 30 and all(x["created"] == 0 for x in d["per_day"])


def test_per_day_uses_the_viewers_day_boundaries(client, db_session, world):
    t = _t(db_session, world["cust"], "escalated")
    late = utcnow().replace(hour=20, minute=0, second=0, microsecond=0) - timedelta(days=1)
    t.created_at = late
    db_session.commit()
    utc_day = late.date().isoformat()
    india_day = (late + timedelta(minutes=330)).date().isoformat()
    assert utc_day != india_day  # 20:00 UTC is already the next morning in India
    for tz, day in ((0, utc_day), (330, india_day)):
        d = client.get(f"/analytics/overview?days=30&tz={tz}", headers=world["admin_h"]).json()
        assert {x["date"]: x["created"] for x in d["per_day"]}[day] == 1
        assert sum(x["created"] for x in d["per_day"]) == 1


def test_customer_numbers_are_only_theirs(client, db_session, world):
    t1 = _t(db_session, world["cust"], "resolved_by_ai")
    db_session.add(TicketMessage(ticket_id=t1.id, author_type="ai", text="Here is the answer."))
    _t(db_session, world["cust"], "escalated")
    other = make_user(db_session, "other8@test.com", "customer", name="Other Person")
    _t(db_session, other, "resolved")
    db_session.commit()
    d = client.get("/analytics/mine", headers=world["cust_h"]).json()
    assert d["tickets"] == 2 and d["answered_by_ai"] == 1 and d["waiting_for_agent"] == 1 and d["resolved_by_agent"] == 0
    assert d["awaiting_your_rating"] == 1 and d["ratings_given"] == 0 and d["avg_first_reply_min"] is not None
    assert client.get("/analytics/mine", headers=world["a_h"]).status_code == 403


# ---------- CSV export ----------
def test_csv_export(client, db_session, world):
    t1, *_ = _scenario(db_session, world)
    evil = _t(db_session, world["cust"], "escalated", subject='=HYPERLINK("http://x","click")')
    r = client.get("/admin/export/tickets.csv", headers=world["admin_h"])
    assert r.status_code == 200 and "attachment" in r.headers["content-disposition"]
    text = r.content.decode("utf-8-sig")
    assert r.content.startswith(b"\xef\xbb\xbf")  # Excel opens it as UTF-8
    lines = text.strip().splitlines()
    assert lines[0].startswith("ticket_id,created_at_utc,subject,status,priority")
    assert len(lines) == 1 + 8  # header + 8 tickets (6 + old + the evil one)
    assert "'=HYPERLINK" in text and ',=HYPERLINK' not in text  # a customer's subject can never run as a formula
    assert len(client.get("/admin/export/tickets.csv?days=30", headers=world["admin_h"]).content.decode("utf-8-sig").strip().splitlines()) == 1 + 7
    assert client.get("/admin/export/tickets.csv", headers=world["a_h"]).status_code == 403
    assert client.get("/admin/export/tickets.csv", headers=world["cust_h"]).status_code == 403
    assert evil.id


def test_safe_cell():
    from app.routers.analytics import safe_cell

    assert safe_cell("=1+1") == "'=1+1" and safe_cell("+1") == "'+1" and safe_cell("-1") == "'-1" and safe_cell("@x") == "'@x"
    assert safe_cell("normal") == "normal" and safe_cell(None) == "" and safe_cell(5) == "5"
