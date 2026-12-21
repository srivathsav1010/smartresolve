from types import SimpleNamespace

import pytest
from sqlalchemy import select

from app.ai.duplicates import check_and_store, signature
from app.eval.block15 import evaluate
from app.models import (CONFIRMED_NOTE, REOPEN_NOTE, CsatSurvey, GateDecision, StaffNote,
                        Ticket, TicketMessage, User)
from app.services.learning import calibration, feedback_report, sentiment_path
from tests.conftest import make_user, register_customer


def add_ticket(db, owner, reference="AA-124", status="escalated"):
    ticket = Ticket(customer_id=owner, subject="Charged twice for the same order",
                    description=f"I was charged twice on my card for order {reference}. Please investigate.",
                    status=status)
    db.add(ticket)
    db.flush()
    return ticket


def test_conflicting_reference_skips_even_a_high_score(db_session, monkeypatch):
    assert signature("", "Order REF-123")[0] == {"ref-123"}
    assert signature("", "Order ref: 123")[0] == {"123"}
    monkeypatch.setenv("SMARTRESOLVE_DUPLICATE_THRESHOLD", "0.1")
    owner = make_user(db_session, "dup@example.org", "customer").id
    first = add_ticket(db_session, owner)
    check_and_store(db_session, first)
    different = add_ticket(db_session, owner, "AA-888")
    assert not check_and_store(db_session, different).is_duplicate
    repeated = add_ticket(db_session, owner)
    assert check_and_store(db_session, repeated).duplicate_of_id == first.id


def test_missing_order_reference_filters_old_and_new_flags(db_session, monkeypatch):
    from app.models import TicketEmbedding
    from app.routers.tickets import serialize
    from app.services.analytics import overview

    monkeypatch.setenv("SMARTRESOLVE_DUPLICATE_THRESHOLD", "0.1")
    db = db_session
    owner = make_user(db, "orders@example.org", "customer").id
    admin = make_user(db, "review@example.org", "admin")
    generic = add_ticket(db, owner, "")
    check_and_store(db, generic)
    specific = add_ticket(db, owner)
    assert not check_and_store(db, specific).is_duplicate
    repeat = add_ticket(db, owner)
    assert check_and_store(db, repeat).duplicate_of_id == specific.id

    # Simulate a flag stored before reference checks were introduced.
    old = db.get(TicketEmbedding, specific.id)
    old.duplicate_of_id, old.duplicate_score = generic.id, .9
    db.commit()
    first, second = serialize([specific, repeat], admin, db)
    assert not first.possible_duplicate and first.duplicate_of_id is None
    assert second.duplicate_of_id == specific.id
    assert overview(db, 0, 0, admin)["totals"]["possible_duplicates"] == 1
    assert old.duplicate_of_id == generic.id


def test_staff_history_excludes_other_customers_low_ratings_and_private_notes(client, db_session, admin_headers):
    db = db_session
    customer = register_customer(client, "case@example.org")
    owner = db.scalar(select(User.id).where(User.email == "case@example.org"))
    other = make_user(db, "other@example.org", "customer").id
    for account, text, rating in [(other, "Other customer", 5), (owner, "Bad advice", 1),
                                  (owner, "Check your statement.", 4)]:
        old = add_ticket(db, account, status="resolved")
        check_and_store(db, old)
        db.add(TicketMessage(ticket_id=old.id, author_type="agent", text=text))
        db.add(StaffNote(ticket_id=old.id, author_id=account, text="Private note"))
        db.add(CsatSurvey(ticket_id=old.id, customer_id=account, rating=rating, handled_by=1))
    current = add_ticket(db, owner)
    check_and_store(db, current)
    url = f"/tickets/{current.id}/workspace"
    assert client.get(url, headers=customer).status_code == 403
    data = client.get(url, headers=admin_headers).json()
    assert [r["reply"] for r in data["resolutions"]] == ["Check your statement."]
    assert data["resolutions"][0]["id"] == old.id
    assert "Private note" not in str(data)
    old.status = "escalated"
    db.commit()
    assert not client.get(url, headers=admin_headers).json()["resolutions"]


def test_sentiment_uses_only_customer_updates():
    t = SimpleNamespace(subject="Angry", description="Awful experience")
    msgs = [TicketMessage(author_type="agent", text="Thanks"),
            TicketMessage(author_type="system", text=REOPEN_NOTE),
            TicketMessage(author_type="system", text=REOPEN_NOTE + " Reason: Please review"),
            TicketMessage(author_type="customer", text="Thanks, great help")]
    assert sentiment_path(t, msgs) == {"labels": ["Negative", "Neutral", "Positive"], "direction": "Improved"}


def test_calibration_weights_only_observed_scores():
    assert calibration([])["gap"] is None
    assert calibration([(.99, None)])["gap"] is None
    result = calibration([(.7, 1), (.7, 0), (.8, None), (1.0, 0)])
    assert [b["observed"] for b in result["bands"]] == [0, 2, 0, 1]
    assert result["gap"] == pytest.approx((.2 * 2 + 1) / 3)


def test_rating_edits_and_reopens_are_counted_once(client, db_session, admin_headers):
    db = db_session
    owner = make_user(db, "outcome@example.org", "customer").id
    t = add_ticket(db, owner, status="resolved_by_ai")
    db.add(GateDecision(ticket_id=t.id, score=.91, threshold=.7, decision="auto_resolve"))
    survey = CsatSurvey(ticket_id=t.id, customer_id=owner, rating=3)
    db.add(survey)
    db.commit()

    def report():
        return client.get("/analytics/overview", headers=admin_headers).json()["feedback"]

    assert report()["observed"] == 0
    survey.rating, survey.comment = 1, "wrong answer"
    db.commit()
    assert report()["reasons"] == [{"label": "Incorrect answer", "count": 1}]
    survey.rating = 5
    db.commit()
    assert report()["bands"][-1]["acceptance"] == 1
    for kind, text in [("system", CONFIRMED_NOTE), ("system", REOPEN_NOTE + " Reason: missing steps"),
                       ("agent", "New answer"), ("system", CONFIRMED_NOTE)]:
        db.add(TicketMessage(ticket_id=t.id, author_type=kind, text=text))
    survey.handled_by = 1
    db.commit()
    data = report()
    assert data["reasons"] == [{"label": "Missing steps", "count": 1}]
    assert data["observed"] == data["total"] == 1 and data["gap"] == pytest.approx(.91)


def test_offline_benchmark():
    result = evaluate()
    assert result["total"] >= 24 and not result["failures"]
