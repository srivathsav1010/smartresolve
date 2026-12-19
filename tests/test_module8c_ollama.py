"""Ollama going away: autostart + retry, and re-running tickets that were escalated only for that reason."""
import httpx
import pytest

from app.ai import llm as llm_mod
from app.ai.llm import LLMUnavailable, OllamaClient, set_llm
from app.models import GateDecision, Ticket, TicketMessage
from app.services import rerun
from tests.conftest import register_customer
from tests.test_module5 import EMAIL, EMAIL_REPLY, FakeLLM, email_article_id, kb, on  # noqa: F401


class _Resp:
    status_code = 200

    def json(self):
        return {"message": {"content": "hello"}}


def test_chat_starts_ollama_and_retries_once(monkeypatch):
    calls = {"post": 0, "start": 0}

    def post(url, **kw):
        calls["post"] += 1
        if calls["post"] == 1:
            raise httpx.ConnectError("refused")
        return _Resp()

    monkeypatch.setattr(llm_mod.httpx, "post", post)
    monkeypatch.setattr(llm_mod, "try_start_ollama", lambda url: calls.__setitem__("start", calls["start"] + 1) or True)
    assert OllamaClient("http://127.0.0.1:11434", "m").chat([{"role": "user", "content": "x"}]) == "hello"
    assert calls == {"post": 2, "start": 1}


def test_chat_gives_up_cleanly_when_ollama_cannot_start(monkeypatch):
    def post(url, **kw):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(llm_mod.httpx, "post", post)
    monkeypatch.setattr(llm_mod, "try_start_ollama", lambda url: False)
    with pytest.raises(LLMUnavailable):
        OllamaClient("http://127.0.0.1:11434", "m").chat([])


def test_autostart_never_for_remote_hosts_or_when_disabled(monkeypatch):
    monkeypatch.setattr(llm_mod.shutil, "which", lambda n: "/bin/ollama")
    started = []
    monkeypatch.setattr(llm_mod.subprocess, "Popen", lambda *a, **k: started.append(a))
    assert llm_mod.try_start_ollama("http://example.com:11434") is False
    monkeypatch.setenv("SMARTRESOLVE_OLLAMA_AUTOSTART", "0")
    assert llm_mod.try_start_ollama("http://127.0.0.1:11434") is False
    assert started == []


def test_rerun_resolves_ticket_escalated_only_because_model_was_down(client, db_session, kb, on):  # noqa: F811
    class Down:
        model = "x"

        def chat(self, messages):
            raise LLMUnavailable("Ollama is not reachable")

    set_llm(Down())
    cust = register_customer(client, "rr@test.com")
    tid = client.post("/tickets", json=EMAIL, headers=cust).json()["id"]
    assert client.get(f"/tickets/{tid}", headers=cust).json()["status"] == "escalated"
    set_llm(FakeLLM(EMAIL_REPLY.format(id=email_article_id(db_session))))
    assert rerun.eligible_ids(db_session) == [tid]
    done = rerun.rerun(db_session)
    from app.services import pipeline
    for i in done:
        pipeline.process_ticket(i)
    db_session.expire_all()
    t = db_session.get(Ticket, tid)
    assert t.status == "resolved_by_ai" and t.assigned_agent_id is None
    kinds = [m.author_type for m in db_session.query(TicketMessage).filter_by(ticket_id=tid).order_by(TicketMessage.id)]
    assert kinds == ["ai"]  # the "passed to an agent" note is gone
    assert db_session.query(GateDecision).filter_by(ticket_id=tid).count() == 2  # both decisions stay on record
    assert rerun.eligible_ids(db_session) == []  # never picked up twice


def test_rerun_leaves_real_escalations_alone(client, db_session, kb, on):  # noqa: F811
    set_llm(FakeLLM("NO_ANSWER"))
    cust = register_customer(client, "rr2@test.com")
    tid = client.post("/tickets", json=EMAIL, headers=cust).json()["id"]
    assert client.get(f"/tickets/{tid}", headers=cust).json()["status"] == "escalated"
    assert rerun.eligible_ids(db_session) == []
