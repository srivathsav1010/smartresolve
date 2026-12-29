import json
from pathlib import Path

import httpx
import pytest

from app.ai.llm import LLMUnavailable, OllamaClient, set_llm
from app.ai.priority import RulePriority
from app.ai.rag import AUTO_REPLY_RULE, SYSTEM_PROMPT, build_messages, draft_reply
from app.kb import cli, store
from app.models import KBArticle, ReplyDraft
from tests.conftest import register_customer

SAMPLE = Path(__file__).parent.parent / "kb" / "sample_articles.json"
DOUBLE = {"subject": "Charged twice", "description": "I was charged twice for order 5521, please refund the extra charge."}


class FakeLLM:
    model = "fake-3b"

    def __init__(self, reply="Please wait 5 business days, then reply with your order number. [KB-1]"):
        self.reply, self.calls = reply, []

    def chat(self, messages):
        self.calls.append(messages)
        return self.reply


@pytest.fixture()
def kb(db_session):
    items = json.loads(SAMPLE.read_text(encoding="utf-8"))
    return store.add_articles(db_session, items, source="test")


# ---------- priority rule fix ----------
def test_immediately_no_longer_triggers_high_priority():
    assert RulePriority().predict("The app closes immediately every time I open it.")[0] == "Medium"
    assert RulePriority().predict("This is urgent, please help")[0] == "High"


# ---------- knowledge base store ----------
def test_sample_articles_import_and_search_ranks_right_article_first(db_session, kb):
    assert len(kb) == 40
    top, score = store.search(db_session, "I was charged twice for my order", top_k=1)[0]
    assert "charge" in top.title.lower() and score > 0.2
    top, _ = store.search(db_session, "how do I change my email address", top_k=1)[0]
    assert "email address" in top.title.lower()
    top, _ = store.search(db_session, "the mobile app crashes when I open it", top_k=1)[0]
    assert "crash" in top.title.lower()


def test_add_articles_skips_empty_and_trims(db_session):
    saved = store.add_articles(db_session, [{"title": "", "content": "x"}, {"title": "T", "content": ""},
                                            {"title": "Ok", "content": "y" * 5000}])
    assert len(saved) == 1 and len(saved[0].content) == store.MAX_CONTENT_CHARS


def test_search_with_empty_kb_and_other_engine(db_session, kb):
    assert store.search(db_session, "anything") != []
    for a in db_session.query(KBArticle):
        a.model = "other-engine"
    db_session.commit()
    assert store.search(db_session, "anything") == []
    assert store.reindex(db_session) == len(kb)
    assert store.search(db_session, "anything") != []


FOLLOWUP = ("My order reference is DEMO-12345. Both transactions are showing as completed. "
            "Please investigate the duplicate payment.")


@pytest.mark.parametrize("updates", [
    [FOLLOWUP],
    ["My order reference is DEMO-12345.",
     "Both transactions are showing as completed in my bank statement. Neither transaction is pending.",
     "Please investigate this duplicate payment and let me know whether I am eligible for a refund."],
])
def test_completed_duplicate_charge_draft(client, db_session, kb, admin_headers, monkeypatch, updates):
    from app.models import Ticket

    monkeypatch.setenv("SMARTRESOLVE_KB_MIN_SCORE", "0")
    cust = register_customer(client, "duplicate@test.com")
    tid = client.post("/tickets", json={"subject": "Charged twice for the same order",
        "description": "You charged me twice for the same order. I want my money back immediately."},
        headers=cust).json()["id"]
    ticket = db_session.get(Ticket, tid)
    ticket.status, ticket.sentiment = "escalated", "Negative"
    db_session.commit()
    path = f"/tickets/{tid}"
    for update in updates:
        assert client.post(path + "/messages", headers=cust, json={"text": update}).is_success
    fake = FakeLLM("Customer feedback: " + FOLLOWUP)
    set_llm(fake)
    result = client.post(path + "/draft", headers=admin_headers).json()
    text = result["agent_text"]
    assert not fake.calls and result["cited_ids"]
    assert text.count("DEMO-12345") == 1 and "both charges show as completed" in text
    assert "whether a refund is due" in text and "sorry" in text
    assert "Customer feedback" not in text and "order number" not in text
    assert len(client.get(path + "/messages", headers=cust).json()) == len(updates)
    assert ticket.status == "escalated"


@pytest.mark.parametrize("bad", [
    "Customer feedback: " + FOLLOWUP,
    "Step 1: Reply to this ticket with your order number and the last four digits of the card.",
    "Step 1: Reply to this ticket with the order number DEMO-12345 so the billing team can verify it.",
])
def test_no_echo_or_repeated_order_request(db_session, kb, bad, monkeypatch):
    monkeypatch.setenv("SMARTRESOLVE_KB_MIN_SCORE", "0")
    fake = FakeLLM(bad)
    set_llm(fake)
    # Keep the reference consistent so the conflict check does not mask echo detection.
    draft = draft_reply(db_session, DOUBLE["subject"], DOUBLE["description"].replace("5521", "DEMO-12345"),
                        for_agent=True, feedback="My order reference is DEMO-12345.")
    assert fake.calls and draft.no_answer and not draft.text


# ---------- prompt and RAG ----------
def test_prompt_contains_context_and_grounding_rules(db_session, kb):
    found = store.search(db_session, DOUBLE["description"], top_k=2)
    msgs = build_messages("Charged twice", "details", found)
    assert msgs[0]["content"] == SYSTEM_PROMPT and "NO_ANSWER" in SYSTEM_PROMPT and "ONLY" in SYSTEM_PROMPT
    assert f"[KB-{found[0][0].id}]" in msgs[1]["content"] and found[0][0].content in msgs[1]["content"]


def test_draft_uses_llm_and_records_sources(db_session, kb):
    fake = FakeLLM()
    set_llm(fake)
    top_id = store.search(db_session, DOUBLE["description"], top_k=1)[0][0].id
    fake.reply = f"Wait 5 business days, then send your order number. [KB-{top_id}]"
    d = draft_reply(db_session, DOUBLE["subject"], DOUBLE["description"])
    assert d.no_answer is False and d.cited_ids == [top_id] and d.llm_model == "fake-3b"
    assert d.sources and d.sources[0]["id"] == top_id and len(fake.calls) == 1


def test_no_relevant_article_means_llm_is_not_called(db_session, kb):
    fake = FakeLLM()
    set_llm(fake)
    d = draft_reply(db_session, "Quantum xylophone", "zzzz qqqq wwww vvvv unrelated gibberish")
    assert d.no_answer is True and fake.calls == [] and "similar enough" in d.reason


def test_model_no_answer_is_respected(db_session, kb):
    set_llm(FakeLLM(reply="NO_ANSWER"))
    d = draft_reply(db_session, DOUBLE["subject"], DOUBLE["description"])
    assert d.no_answer is True and d.text == "" and "no answer" in d.reason.lower()


def test_citation_of_article_not_given_is_ignored(db_session, kb):
    set_llm(FakeLLM(reply="Do this. [KB-9999]"))
    d = draft_reply(db_session, DOUBLE["subject"], DOUBLE["description"])
    assert d.no_answer is False and d.cited_ids == [] and "cites no article" in d.reason


# ---------- Ollama client ----------
def _client_with(monkeypatch, handler):
    transport = httpx.MockTransport(handler)
    real_post, real_get = httpx.post, httpx.get
    monkeypatch.setattr(httpx, "post", lambda url, **kw: httpx.Client(transport=transport).post(url, **kw))
    monkeypatch.setattr(httpx, "get", lambda url, **kw: httpx.Client(transport=transport).get(url, **kw))
    return OllamaClient(base_url="http://ollama.test", model="qwen2.5:3b", timeout=5)


def test_ollama_chat_success_and_payload(monkeypatch):
    seen = {}

    def handler(request):
        seen.update(json.loads(request.content))
        return httpx.Response(200, json={"message": {"content": "Hello"}})

    c = _client_with(monkeypatch, handler)
    assert c.chat([{"role": "user", "content": "hi"}]) == "Hello"
    assert seen["model"] == "qwen2.5:3b" and seen["stream"] is False and seen["options"]["temperature"] <= 0.3


def test_ollama_errors_become_llm_unavailable(monkeypatch):
    c = _client_with(monkeypatch, lambda r: httpx.Response(404, json={"error": "model not found"}))
    with pytest.raises(LLMUnavailable, match="ollama pull"):
        c.chat([])
    c = _client_with(monkeypatch, lambda r: httpx.Response(500, text="boom"))
    with pytest.raises(LLMUnavailable, match="500"):
        c.chat([])

    def refuse(request):
        raise httpx.ConnectError("refused")

    c = _client_with(monkeypatch, refuse)
    with pytest.raises(LLMUnavailable, match="not reachable"):
        c.chat([])


def test_ollama_status(monkeypatch):
    c = _client_with(monkeypatch, lambda r: httpx.Response(200, json={"models": [{"name": "qwen2.5:3b"}]}))
    assert c.status()["installed"] is True
    c = _client_with(monkeypatch, lambda r: httpx.Response(200, json={"models": [{"name": "llama3.2:3b"}]}))
    assert c.status()["installed"] is False

    def refuse(request):
        raise httpx.ConnectError("refused")

    c = _client_with(monkeypatch, refuse)
    assert c.status()["reachable"] is False


# ---------- API ----------
def test_kb_admin_crud_and_roles(client, admin_headers, agent_headers):
    new = {"title": "Shipping to islands", "content": "Demo content. Island deliveries take 10 to 14 business days."}
    cust = register_customer(client, "kbcust@test.com")
    assert client.post("/kb", json=new, headers=agent_headers).status_code == 403
    assert client.get("/kb", headers=cust).status_code == 403
    r = client.post("/kb", json=new, headers=admin_headers)
    assert r.status_code == 201
    aid = r.json()["id"]
    assert client.get(f"/kb/{aid}", headers=agent_headers).json()["content"].startswith("Demo content")
    hits = client.post("/kb/search", json={"query": "island delivery time"}, headers=agent_headers).json()
    assert hits[0]["id"] == aid
    assert client.post("/kb/search", json={"query": "x"}, headers=cust).status_code == 403
    assert client.delete(f"/kb/{aid}", headers=agent_headers).status_code == 403
    assert client.delete(f"/kb/{aid}", headers=admin_headers).status_code == 204
    assert client.get(f"/kb/{aid}", headers=agent_headers).status_code == 404
    assert client.post("/kb", json={"title": "ab", "content": "short"}, headers=admin_headers).status_code == 422


@pytest.mark.parametrize("author,reason", [("ai", "Where do I enter the verification code?"), ("agent", "")])
def test_reopened_draft_uses_feedback_and_rejects_repetition(
    client, admin_headers, db_session, kb, author, reason,
):
    from app.models import Ticket, TicketMessage

    cust = register_customer(client, "retry@test.com")
    data = {"subject": "Change email address", "description": "How do I change my email address?"}
    tid = client.post("/tickets", json=data, headers=cust).json()["id"]
    ticket = db_session.get(Ticket, tid)
    ticket.status = "resolved_by_ai" if author == "ai" else "resolved"
    db_session.add(TicketMessage(ticket_id=tid, author_type=author, text="1. Open the Profile tab."))
    db_session.commit()
    base = f"/tickets/{tid}"
    reopened = client.post(base + "/reopen", json={"reason": reason}, headers=cust)
    assert reopened.json()["reopen_reason"] == reason
    before = client.get(base + "/messages", headers=admin_headers).json()
    assert before[-1]["reopen_reason"] == reason and before[-2]["reopen_reason"] is None
    fake = FakeLLM("OPEN THE PROFILE TAB! [KB-5]")
    set_llm(fake)
    rejected = client.post(base + "/draft", headers=admin_headers).json()
    assert rejected["no_answer"] and rejected["text"] == "" and "repeated" in rejected["reason"]
    prompt = fake.calls[-1][1]["content"]
    assert "Previous answer: 1. Open the Profile tab." in prompt
    assert "Customer feedback: " + (reason or "No reason given.") in prompt
    fake.reply = "Enter the new address and confirm it with the verification code."
    revised = client.post(base + "/draft", headers=admin_headers).json()
    assert not revised["no_answer"] and revised["text"] == fake.reply
    assert client.get(base + "/messages", headers=admin_headers).json() == before
    assert client.get(base, headers=cust).json()["status"] == "escalated"
    followup = "How do I confirm the new email address?"
    assert client.post(base + "/messages", headers=cust, json={"text": followup}).status_code == 201
    assert client.post(base + "/draft", headers=admin_headers).is_success
    assert "Customer feedback: " + followup in fake.calls[-1][1]["content"]


def test_draft_endpoint_end_to_end(client, agent_headers, admin_headers, db_session, kb):
    set_llm(FakeLLM())
    cust = register_customer(client, "dr@test.com")
    t = client.post("/tickets", json=DOUBLE, headers=cust).json()
    assert client.post(f"/tickets/{t['id']}/draft", headers=cust).status_code == 403
    assert client.post("/tickets/9999/draft", headers=agent_headers).status_code == 404
    r = client.post(f"/tickets/{t['id']}/draft", headers=agent_headers)
    assert r.status_code == 201
    body = r.json()
    assert body["no_answer"] is False and body["sources"] and body["llm_model"] == "fake-3b"
    listed = client.get(f"/tickets/{t['id']}/drafts", headers=agent_headers).json()
    assert [d["id"] for d in listed] == [body["id"]]
    assert client.get(f"/tickets/{t['id']}/drafts", headers=cust).status_code == 403
    actions = [a["action"] for a in client.get("/admin/audit-log", headers=admin_headers).json()]
    assert "draft_created" in actions
    assert db_session.query(ReplyDraft).count() == 1


def test_draft_returns_503_when_ollama_down_and_logs(client, agent_headers, admin_headers, kb):
    class Down:
        model = "x"

        def chat(self, messages):
            raise LLMUnavailable("Ollama is not reachable at http://127.0.0.1:11434. Start Ollama and try again.")

    set_llm(Down())
    cust = register_customer(client, "down@test.com")
    t = client.post("/tickets", json=DOUBLE, headers=cust).json()
    r = client.post(f"/tickets/{t['id']}/draft", headers=agent_headers)
    assert r.status_code == 503 and "Ollama" in r.json()["detail"]
    assert "draft_failed" in [a["action"] for a in client.get("/admin/audit-log", headers=admin_headers).json()]


def test_draft_with_empty_kb_is_saved_as_no_answer(client, agent_headers):
    fake = FakeLLM()
    set_llm(fake)
    cust = register_customer(client, "empty@test.com")
    t = client.post("/tickets", json=DOUBLE, headers=cust).json()
    body = client.post(f"/tickets/{t['id']}/draft", headers=agent_headers).json()
    assert body["no_answer"] is True and fake.calls == []


def test_health_llm_endpoint(client, monkeypatch):
    class S:
        model = "m"

        def status(self):
            return {"reachable": False, "model": "m", "installed": False}

    set_llm(S())
    assert client.get("/health/llm").json()["reachable"] is False
    assert client.get("/health").json()["module"] >= 4


# ---------- CLI ----------
def test_cli_import_json_csv_search(monkeypatch, db_session, tmp_path, capsys):
    monkeypatch.setattr(cli, "SessionLocal", lambda: db_session)
    monkeypatch.setattr(cli, "init_db", lambda: None)
    monkeypatch.setattr(db_session, "close", lambda: None)
    cli.main(["import-json", str(SAMPLE)])
    first = db_session.query(KBArticle).first()
    first.content = "Staff correction"
    db_session.commit()
    cli.main(["import-json", str(SAMPLE)])
    assert first.content == "Staff correction"
    csv_path = tmp_path / "t.csv"
    csv_path.write_text(
        "subject,answer,queue,language\nVPN down,Restart the VPN client and sign in again.,IT,en\n"
        "VPN down,Restart the VPN client and sign in again.,IT,en\nHallo,Neustart,IT,de\n,,IT,en\n",
        encoding="utf-8",
    )
    cli.main(["import-csv", str(csv_path), "--title-col", "subject", "--content-col", "answer",
              "--category-col", "queue", "--language-col", "language", "--language", "en"])
    assert db_session.query(KBArticle).count() == 41  # 40 sample + 1 unique English row
    cli.main(["search", "vpn client restart"])
    assert "VPN down" in capsys.readouterr().out
    cli.main(["stats"])
    assert "41 article(s)" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        cli.main(["import-csv", str(csv_path), "--title-col", "nope", "--content-col", "answer"])


def test_weak_articles_much_lower_than_best_are_not_given_to_the_llm(db_session, kb):
    fake = FakeLLM()
    set_llm(fake)
    d = draft_reply(db_session, "Cannot sign in", "I can't log in to my account and the password reset email never arrives.")
    scores = [x["score"] for x in d.sources]
    assert scores and all(sc >= 0.6 * max(scores) for sc in scores)
    found = store.search(db_session, "Cannot sign in. I can't log in to my account and the password reset email never arrives.", top_k=3)
    assert len(d.sources) <= len(found)


def test_long_reply_is_flagged(db_session, kb):
    top_id = store.search(db_session, DOUBLE["description"], top_k=1)[0][0].id
    set_llm(FakeLLM(reply=("word " * 200) + f"[KB-{top_id}]"))
    d = draft_reply(db_session, DOUBLE["subject"], DOUBLE["description"])
    assert d.no_answer is False and "long" in d.reason


def test_prompt_asks_for_short_numbered_steps():
    assert "numbered steps" in SYSTEM_PROMPT and "100 words" in SYSTEM_PROMPT and "mix time limits" in SYSTEM_PROMPT


def test_prompt_preserves_completion_requirements():
    assert "2 to 4" not in SYSTEM_PROMPT
    assert "final confirmation" in SYSTEM_PROMPT and "waiting periods" in SYSTEM_PROMPT
    assert "staff intervention" in AUTO_REPLY_RULE and "more information from the customer" in AUTO_REPLY_RULE


def test_agent_and_auto_drafts_use_different_instructions(db_session, kb):
    fake = FakeLLM("Demo content. Wait 5 business days.")
    set_llm(fake)
    for agent in (False, True):
        draft = draft_reply(db_session, DOUBLE["subject"], DOUBLE["description"], for_agent=agent)
        assert draft.text == "Wait 5 business days."
    auto, staff = fake.calls
    assert auto[0]["content"] == AUTO_REPLY_RULE
    assert "complete sentences" in auto[0]["content"]
    assert staff[0]["content"] == SYSTEM_PROMPT
    assert auto[1] == staff[1]


def test_article_selection_keeps_conditions_and_only_credits_shown_source(db_session, monkeypatch):
    article = KBArticle(id=71, title="Refunds", content="Demo content. Refunds can be requested within 30 days. Open Orders.")
    other = KBArticle(id=72, title="Other", content="Unrelated material.")
    monkeypatch.setattr(store, "search", lambda *a, **kw: [(article, .93), (other, .85)])
    fake = FakeLLM("FULL_ARTICLE [KB-71]")
    set_llm(fake)
    result = draft_reply(db_session, "Refund", "How do I request one?")
    assert result.text == "Refunds can be requested within 30 days. Open Orders. [KB-71]"
    assert result.cited_ids == [71] and len(result.sources) == 1
    assert "[KB-72]" not in fake.calls[0][1]["content"]
    for fake.reply in ("NO_ANSWER", "FULL_ARTICLE [KB-72]", "FULL_ARTICLE [KB-71] extra"):
        assert draft_reply(db_session, "Refund", "How do I request one?").no_answer


@pytest.mark.parametrize("body", ["Reply with your order number.", "Instructions " * 101])
def test_no_full_article_shortcut_for_follow_up_or_long_articles(db_session, monkeypatch, body):
    article = KBArticle(id=73, title="Orders", content=body)
    monkeypatch.setattr(store, "search", lambda *a, **kw: [(article, .96)])
    fake = FakeLLM("FULL_ARTICLE [KB-73]")
    set_llm(fake)
    assert draft_reply(db_session, "Order", "Please investigate.").no_answer
    assert fake.calls[0][0]["content"] == AUTO_REPLY_RULE


def test_failed_reinstall_only_omits_optional_last_step(db_session, monkeypatch):
    first = "Restart the device. Clear the app cache."
    body = first + " As a last step, uninstall and reinstall the app."
    article = KBArticle(id=74, title="App crashes", content=body)
    monkeypatch.setattr(store, "search", lambda *a, **kw: [(article, .96)])
    fake = FakeLLM("FULL_ARTICLE [KB-74]")
    set_llm(fake)
    assert draft_reply(db_session, "Crash", "Reinstalling did not help.").text == first + " [KB-74]"
    assert "As a last step" not in fake.calls[0][1]["content"]
    assert draft_reply(db_session, "Crash", "Is reinstalling an option?").text == body + " [KB-74]"


def test_selector_refusal_is_final_and_unexpected_prose_is_not_sent(db_session, monkeypatch):
    article = KBArticle(id=75, title="Orders", content="Open your order.")
    monkeypatch.setattr(store, "search", lambda *a, **kw: [(article, .96)])
    fake = FakeLLM("NO_ANSWER")
    set_llm(fake)
    assert draft_reply(db_session, "Orders", "Status?").no_answer
    assert len(fake.calls) == 1
    replies = iter(["Unexpected selection", "Open your order. [KB-75]"])
    monkeypatch.setattr(fake, "chat", lambda messages: next(replies))
    assert draft_reply(db_session, "Orders", "Status?").text == "Open your order. [KB-75]"
