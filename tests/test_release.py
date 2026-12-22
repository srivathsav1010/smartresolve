"""Local release checks, no model downloads or persistent database required."""
from datetime import timedelta

from sqlalchemy import event

from app import __version__
from app.models import Ticket, TicketMessage, utcnow
from app.routers.analytics import safe_cell
from app.services.analytics import for_customer
from tests.conftest import make_user


def test_dashboard_constant_query_count(db_session):
    db = db_session
    user = make_user(db, "dashboard@example.org", "customer")
    opened = utcnow()
    for i in range(30):
        t = Ticket(customer_id=user.id, subject=str(i), description="test", created_at=opened)
        db.add(t)
        db.flush()
        for kind, delay in [("system", 1), ("agent", 5), ("agent", 15)]:
            db.add(TicketMessage(ticket_id=t.id, author_type=kind, text="test",
                                 created_at=opened + timedelta(minutes=delay)))
    db.commit()
    db.refresh(user)
    queries = []

    def record(conn, cursor, statement, *args):
        queries.append(statement)

    event.listen(db.get_bind(), "before_cursor_execute", record)
    try:
        result = for_customer(db, user)
    finally:
        event.remove(db.get_bind(), "before_cursor_execute", record)
    assert result["tickets"] == 30 and result["avg_first_reply_min"] == 5
    assert len(queries) == 3


def test_release_health_and_privacy(client, admin_headers, monkeypatch):
    from app.ai import llm
    from types import SimpleNamespace
    assert client.get("/health").json()["version"] == __version__
    monkeypatch.setattr(llm, "get_llm", lambda: SimpleNamespace(status=lambda: {
        "reachable": False, "installed": False, "model": "demo", "error": "local path", "installed_models": ["other"]
    }))
    assert client.get("/health/llm").json() == {"reachable": False, "installed": False, "model": "demo"}
    r = client.get("/analytics/overview", headers=admin_headers)
    assert r.status_code == 200 and "no-store" in r.headers["cache-control"]


def test_export_neutralizes_leading_whitespace():
    for cell in ["   =1+2", "\n@foo", "   +22", "\tvalue", "\rvalue"]:
        assert safe_cell(cell) == "'" + cell
    assert safe_cell("Customer invoice") == "Customer invoice"


def test_in_memory_gate_evaluation(monkeypatch):
    from app.eval import run
    from app.ai import llm
    from types import SimpleNamespace
    monkeypatch.setattr(llm, "get_llm", lambda: SimpleNamespace(
        status=lambda: {"reachable": True, "installed": True}, model="stub"))
    monkeypatch.setattr("app.ai.rag.draft_reply", lambda *args: SimpleNamespace(
        text="", no_answer=True, top_score=None, reason="No matching article"))
    result = run.eval_gate([dict(id="qa", subject="Unlisted request", description="Question",
                                 gate_expect="escalate")], 1, run.ROOT / "kb" / "sample_articles.json")
    assert result["metrics"]["unsafe_auto_resolved"] == 0 and result["metrics"]["n_should_escalate"] == 1
