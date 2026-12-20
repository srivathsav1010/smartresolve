import json
from pathlib import Path

import pytest

from app.ai import gate
from app.ai.embeddings import HashingEmbedder
from app.ai.grounding import groundedness, sentences
from app.ai.llm import LLMUnavailable, set_llm
from app.kb import store
from app.models import GateDecision, ReplyDraft, Ticket
from app.services import pipeline
from tests.conftest import register_customer

SAMPLE = Path(__file__).parent.parent / "kb" / "sample_articles.json"
EMAIL = {"subject": "Change email address", "description": "How do I change the email address on my account?"}
EMAIL_REPLY = (
    "1. Go to Account Settings and open the Profile tab, then choose Change email.\n"
    "2. Enter the new address and confirm it with the verification code sent to the new address. [KB-{id}]"
)
HACKED = {"subject": "Account hacked", "description": "Someone used my card for fraud and nobody is helping me. Unacceptable!"}


class FakeLLM:
    model = "fake-3b"

    def __init__(self, reply):
        self.reply = reply
        self.calls = 0

    def chat(self, messages):
        self.calls += 1
        return self.reply


@pytest.fixture()
def on(monkeypatch):
    monkeypatch.setenv("SMARTRESOLVE_PIPELINE", "on")


@pytest.fixture()
def kb(db_session):
    return store.add_articles(db_session, json.loads(SAMPLE.read_text(encoding="utf-8")), source="test")


def email_article_id(db_session):
    return store.search(db_session, EMAIL["description"], top_k=1)[0][0].id


def _decide(**over):
    base = dict(top_score=0.8, embedder_kind="embedding", priority_confidence=0.8, final_priority="Medium",
                sentiment="Neutral", sentiment_confidence=0.9, grounding=1.0, has_draft=True)
    base.update(over)
    return gate.decide(**base)


# ---------- the gate rule itself ----------
def test_gate_score_formula_and_threshold():
    d = _decide()
    assert d.decision == gate.AUTO_RESOLVE and d.override == ""
    assert abs(d.score - (0.45 * 1.0 + 0.10 * 0.8 + 0.45 * 1.0)) < 1e-9
    low = _decide(top_score=0.0, grounding=1.0, priority_confidence=0.3)
    assert low.decision == gate.ESCALATE and low.override == "" and low.score < low.threshold


def test_negative_sentiment_lowers_score_by_confidence():
    neutral = _decide(top_score=0.6, grounding=0.9)
    negative = _decide(top_score=0.6, grounding=0.9, sentiment="Negative", sentiment_confidence=1.0)
    assert abs((neutral.score - negative.score) - 0.15) < 1e-9
    assert negative.signals["sentiment_penalty"] == 0.15


def test_overrides_beat_a_perfect_score():
    assert _decide(final_priority="Critical").override == "priority"
    assert _decide(final_priority="Critical").decision == gate.ESCALATE
    assert _decide(has_draft=False, draft_reason="nothing").override == "no_draft"


def test_threshold_from_environment(monkeypatch):
    monkeypatch.setenv("SMARTRESOLVE_GATE_THRESHOLD", "0.99")
    assert _decide(top_score=0.7).decision == gate.ESCALATE
    assert _decide().threshold == 0.99


def test_signals_are_clamped():
    d = _decide(top_score=5.0, priority_confidence=3.0, grounding=9.0)
    assert d.signals["retrieval"] == 1.0 and d.signals["classifier"] == 1.0 and d.signals["grounding"] == 1.0


# ---------- groundedness ----------
class Art:
    def __init__(self, title, content):
        self.title, self.content = title, content


ARTICLE = Art("Change email", "Go to Account Settings and open the Profile tab. Choose Change email. "
                              "Confirm the new address with the verification code.")


def test_sentences_strip_numbers_citations_and_filler():
    out = sentences("Hello,\n1. Open the Profile tab in settings. [KB-3]\n2. Thank you for your patience today.")
    assert out == ["Open the Profile tab in settings."]


def test_supported_vs_invented_sentences():
    e = HashingEmbedder()
    good, det = groundedness("Open the Profile tab and choose Change email. Confirm the new address with the verification code.", [ARTICLE], e)
    assert good == 1.0 and all(d["supported"] for d in det)
    bad, det = groundedness("Call our hotline at 555-0100 for a free gift voucher worth fifty dollars.", [ARTICLE], e)
    assert bad == 0.0 and det[0]["supported"] is False
    mixed, det = groundedness("Open the Profile tab and choose Change email. Call our hotline at 555-0100 for a free voucher.", [ARTICLE], e)
    assert mixed == 0.5 and [d["supported"] for d in det] == [True, False]


def test_groundedness_empty_inputs():
    e = HashingEmbedder()
    assert groundedness("", [ARTICLE], e) == (0.0, [])
    assert groundedness("Open the Profile tab and choose Change email.", [], e) == (0.0, [])


# ---------- pipeline through the API ----------
def test_incomplete_email_procedure_is_not_sent(client, db_session, kb, on):
    aid = email_article_id(db_session)
    set_llm(FakeLLM(f"Open the Profile tab and choose Change email. [KB-{aid}]"))
    cust = register_customer(client, "incomplete@test.com")
    t = client.post("/tickets", json=EMAIL, headers=cust).json()
    decision = db_session.query(GateDecision).one()
    assert decision.override == "incomplete" and decision.decision == gate.ESCALATE
    msgs = client.get(f"/tickets/{t['id']}/messages", headers=cust).json()
    assert [m["author_type"] for m in msgs] == ["system"]


@pytest.mark.parametrize("text", [
    "Reply with your order number and the last four digits of the card.",
    "Please provide your order number.",
    "Our billing team will verify the order.",
    "Please provide the details and I will issue a corrected copy.",
])
def test_follow_up_blocks_even_high_scoring_answers(text):
    decision = _decide(reply=text)
    assert decision.score >= decision.threshold and decision.override == "follow_up"
    assert decision.decision == gate.ESCALATE
    assert _decide(reply=text, final_priority="Critical").override == "priority"


def test_partial_billing_advice_does_not_close_dispute():
    article = json.loads(SAMPLE.read_text(encoding="utf-8"))[0]["content"]
    assert _decide(reply="Wait 5 business days.", primary_article=article).override == "follow_up"


def test_refund_deadline_must_be_present():
    article = "Refunds can be requested within 30 days of purchase."
    assert _decide(reply="Open your order.", primary_article=article).override == "incomplete"
    assert _decide(reply=article, primary_article=article).decision == gate.AUTO_RESOLVE


def test_grounded_neutral_ticket_is_auto_resolved(client, db_session, kb, on, admin_headers):
    aid = email_article_id(db_session)
    fake = FakeLLM(EMAIL_REPLY.format(id=aid))
    set_llm(fake)
    cust = register_customer(client, "ok@test.com")
    t = client.post("/tickets", json=EMAIL, headers=cust).json()
    assert t["status"] == "open"  # the POST answer is immediate; the pipeline works after it
    row = client.get(f"/tickets/{t['id']}", headers=cust).json()
    assert row["status"] == "resolved_by_ai"
    msgs = client.get(f"/tickets/{t['id']}/messages", headers=cust).json()
    assert [m["author_type"] for m in msgs] == ["ai"] and "[KB-" not in msgs[0]["text"] and "Profile tab" in msgs[0]["text"]
    d = db_session.query(GateDecision).one()
    assert d.decision == "auto_resolve" and d.score >= d.threshold and d.draft_id is not None
    actions = [a["action"] for a in client.get("/admin/audit-log", headers=admin_headers).json()]
    assert "gate_decision" in actions


def test_critical_ticket_always_goes_to_a_human_even_with_a_draft(client, db_session, kb, on):
    set_llm(FakeLLM("Change your password and contact your bank. [KB-8]"))
    cust = register_customer(client, "crit@test.com")
    t = client.post("/tickets", json=HACKED, headers=cust).json()
    assert client.get(f"/tickets/{t['id']}", headers=cust).json()["priority"] == "Critical"
    assert client.get(f"/tickets/{t['id']}", headers=cust).json()["status"] == "escalated"
    d = db_session.query(GateDecision).one()
    assert d.decision == "escalate" and d.override == "priority"
    assert db_session.query(ReplyDraft).count() == 1  # the draft is kept for the agent
    msgs = client.get(f"/tickets/{t['id']}/messages", headers=cust).json()
    assert msgs[0]["author_type"] == "system" and "support agent" in msgs[0]["text"]


def test_no_knowledge_base_means_escalation_without_calling_the_model(client, db_session, on):
    fake = FakeLLM("never used")
    set_llm(fake)
    cust = register_customer(client, "nokb@test.com")
    t = client.post("/tickets", json=EMAIL, headers=cust).json()
    assert client.get(f"/tickets/{t['id']}", headers=cust).json()["status"] == "escalated"
    assert fake.calls == 0
    assert db_session.query(GateDecision).one().override == "no_draft"


def test_model_down_escalates_and_keeps_ticket(client, db_session, kb, on):
    class Down:
        model = "x"

        def chat(self, messages):
            raise LLMUnavailable("Ollama is not reachable")

    set_llm(Down())
    cust = register_customer(client, "down5@test.com")
    t = client.post("/tickets", json=EMAIL, headers=cust).json()
    assert client.get(f"/tickets/{t['id']}", headers=cust).json()["status"] == "escalated"
    d = db_session.query(GateDecision).one()
    assert d.override == "ai_unavailable" and "unavailable" in d.reason.lower()


def test_ungrounded_reply_is_escalated(client, db_session, kb, on):
    aid = email_article_id(db_session)
    set_llm(FakeLLM(f"Call our hotline 555-0100 and win a free gift voucher worth fifty dollars today. [KB-{aid}]"))
    cust = register_customer(client, "hall@test.com")
    t = client.post("/tickets", json=EMAIL, headers=cust).json()
    assert client.get(f"/tickets/{t['id']}", headers=cust).json()["status"] == "escalated"
    d = db_session.query(GateDecision).one()
    signals = json.loads(d.signals_json)
    assert signals["grounding"] == 0.0 and d.override == "ungrounded"
    assert signals["sentence_support"][0]["supported"] is False


def test_pipeline_crash_escalates_instead_of_losing_the_ticket(client, db_session, kb, on, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("kaboom")

    monkeypatch.setattr(pipeline, "draft_reply", boom)
    cust = register_customer(client, "crash@test.com")
    t = client.post("/tickets", json=EMAIL, headers=cust).json()
    row = client.get(f"/tickets/{t['id']}", headers=cust).json()
    assert row["status"] == "escalated" and row["priority"] is not None
    assert db_session.query(GateDecision).one().override == "pipeline_error"


def test_pipeline_is_idempotent_and_can_be_switched_off(client, db_session, kb, monkeypatch):
    set_llm(FakeLLM("x"))
    cust = register_customer(client, "off@test.com")
    t = client.post("/tickets", json=EMAIL, headers=cust).json()  # pipeline is "off" by default in tests
    assert client.get(f"/tickets/{t['id']}", headers=cust).json()["status"] == "open"
    assert db_session.query(GateDecision).count() == 0
    pipeline.process_ticket(t["id"])
    pipeline.process_ticket(t["id"])
    assert db_session.query(GateDecision).count() == 1  # the second run did nothing


# ---------- reopen, messages, gate view, stats ----------
def _resolved_ticket(client, db_session, email="r@test.com"):
    aid = email_article_id(db_session)
    set_llm(FakeLLM(EMAIL_REPLY.format(id=aid)))
    cust = register_customer(client, email)
    t = client.post("/tickets", json=EMAIL, headers=cust).json()
    return cust, t["id"]


def test_confirmation_is_independent_of_rating_and_can_be_reopened(client, db_session, kb, on, admin_headers):
    cust, tid = _resolved_ticket(client, db_session)
    path = f"/tickets/{tid}"
    other = register_customer(client, "other-confirm@test.com")
    assert client.post(path + "/confirm", headers=other).status_code == 404
    assert client.post(path + "/confirm", headers=admin_headers).status_code == 403
    first = client.post(path + "/confirm", headers=cust).json()
    assert first["system_event"] == "confirmed"
    assert client.post(path + "/confirm", headers=cust).json()["id"] == first["id"]
    assert client.get(path + "/messages", headers=cust).json()[-1] == first
    assert client.get(path, headers=cust).json()["status"] == "resolved_by_ai"
    assert client.get("/csat/summary", headers=admin_headers).json()["responses"] == 0
    assert client.post(path + "/reopen", json={}, headers=cust).is_success
    assert client.post(path + "/confirm", headers=cust).status_code == 409
    assert client.post(path + "/reply", headers=admin_headers, json={"text": "New answer", "resolve": True}).is_success
    assert client.post(path + "/confirm", headers=cust).json()["id"] != first["id"]


def test_billing_copy_and_gate():
    from app.routers.drafts import agent_copy

    promise = "Our billing team will verify the order and refund the extra charge."
    assert gate.review_reason(promise, "")[0] == "follow_up"
    request = "Please provide your order number and the last four digits of your card."
    copy = agent_copy(f"{request} {promise} {request} [KB-1]", "Negative")
    assert copy.startswith("I'm sorry") and "eligibility" in copy
    assert copy.count(request) == 1 and promise not in copy and "[KB-" not in copy
    assert agent_copy("Open Settings. Open Settings.", "Neutral") == "Open Settings."
    assert agent_copy("", "Negative") == ""


def test_customer_can_reopen_an_ai_answer(client, db_session, kb, on, admin_headers):
    cust, tid = _resolved_ticket(client, db_session)
    r = client.post(f"/tickets/{tid}/reopen", json={"reason": "Did not help"}, headers=cust)
    assert r.status_code == 200 and "Did not help" in r.json()["text"]
    assert client.get(f"/tickets/{tid}", headers=cust).json()["status"] == "escalated"
    assert client.post(f"/tickets/{tid}/reopen", json={}, headers=cust).status_code == 409  # only once
    actions = [a["action"] for a in client.get("/admin/audit-log", headers=admin_headers).json()]
    assert "ticket_reopened" in actions


def test_reopen_and_messages_respect_ownership_and_roles(client, db_session, kb, on, agent_headers):
    cust, tid = _resolved_ticket(client, db_session, "own@test.com")
    other = register_customer(client, "intruder@test.com")
    assert client.post(f"/tickets/{tid}/reopen", json={}, headers=other).status_code == 404
    assert client.get(f"/tickets/{tid}/messages", headers=other).status_code == 404
    assert client.post(f"/tickets/{tid}/reopen", json={}, headers=agent_headers).status_code == 403
    assert client.get(f"/tickets/{tid}/messages", headers=agent_headers).status_code == 200
    assert client.get("/tickets/999/messages", headers=agent_headers).status_code == 404


def test_gate_endpoint_is_staff_only_and_explains(client, db_session, kb, on, agent_headers):
    cust, tid = _resolved_ticket(client, db_session, "g@test.com")
    assert client.get(f"/tickets/{tid}/gate", headers=cust).status_code == 403
    body = client.get(f"/tickets/{tid}/gate", headers=agent_headers).json()
    assert body["decision"] == "auto_resolve" and set(body["signals"]) >= {"retrieval", "grounding", "classifier", "weights"}
    assert client.get("/tickets/999/gate", headers=agent_headers).status_code == 404
    other = register_customer(client, "g2@test.com")
    tid2 = client.post("/tickets", json=EMAIL, headers=other).json()["id"]
    db_session.query(GateDecision).filter(GateDecision.ticket_id == tid2).delete()
    db_session.commit()
    assert client.get(f"/tickets/{tid2}/gate", headers=agent_headers).status_code == 404


def test_stats(client, db_session, kb, on, agent_headers):
    assert client.get("/gate/stats", headers=agent_headers).json()["auto_resolve_rate"] is None
    cust, tid = _resolved_ticket(client, db_session, "s@test.com")
    client.post("/tickets", json=HACKED, headers=cust)
    client.post(f"/tickets/{tid}/reopen", json={}, headers=cust)
    s = client.get("/gate/stats", headers=agent_headers).json()
    assert s["decisions"] == 2 and s["auto_resolved"] == 1 and s["escalated"] == 1
    assert s["auto_resolve_rate"] == 0.5 and s["escalation_overrides"] == {"priority": 1}
    assert s["reopened_by_customers"] == 1
    assert client.get("/gate/stats", headers=cust).status_code == 403


def test_health_reports_module_9(client):
    assert client.get("/health").json()["module"] == 9


# ---------- Module 5b: clause-level grounding, reprocess command ----------
INVOICE = Art(
    "Requesting an invoice or receipt",
    "Invoices for each order are available under Orders, then Download invoice. For a monthly subscription, "
    "invoices are listed under Account Settings, then Billing history.",
)


def test_source_units_include_clauses():
    from app.ai.grounding import source_units

    units = source_units(INVOICE.title, INVOICE.content)
    assert INVOICE.title in units
    assert any(u == "invoices are listed under Account Settings" for u in units)
    assert all(len(u.split()) >= 2 for u in units)


def test_short_step_from_a_long_sentence_is_supported(monkeypatch):
    # With a strict threshold, matching the whole long sentence scores 0.35 (not supported),
    # while matching the clause "invoices are listed under Account Settings" scores 0.45 (supported).
    monkeypatch.setenv("SMARTRESOLVE_SUPPORT_THRESHOLD", "0.40")
    e = HashingEmbedder()
    score, det = groundedness("Go to Account Settings.", [INVOICE], e)
    assert score == 1.0 and det[0]["best_similarity"] > 0.40
    whole_sentence_only = max(
        float(e.encode(["Go to Account Settings."])[0] @ v)
        for v in e.encode(["For a monthly subscription, invoices are listed under Account Settings, then Billing history."])
    )
    assert whole_sentence_only < 0.40


def test_reprocess_command_handles_open_tickets(client, db_session, kb, monkeypatch, capsys):
    from app.services import reprocess

    aid = email_article_id(db_session)
    set_llm(FakeLLM(EMAIL_REPLY.format(id=aid)))
    cust = register_customer(client, "re5@test.com")
    t1 = client.post("/tickets", json=EMAIL, headers=cust).json()["id"]  # pipeline off -> stays open
    t2 = client.post("/tickets", json=HACKED, headers=cust).json()["id"]
    monkeypatch.setattr(reprocess, "SessionLocal", lambda: db_session)
    monkeypatch.setattr(reprocess, "init_db", lambda: None)
    monkeypatch.setattr(db_session, "close", lambda: None)
    reprocess.main(["--ids", str(t1)])
    assert db_session.get(Ticket, t1).status == "resolved_by_ai" and db_session.get(Ticket, t2).status == "open"
    reprocess.main([])
    assert db_session.get(Ticket, t2).status == "escalated"
    assert "Processing 1 open ticket" in capsys.readouterr().out


# ---------- Module 5c: hybrid (semantic + word overlap) support rule ----------
REFUND = Art("How to request a refund", "Approved refunds are returned to the original payment method within 5 to 7 business days.")


def test_low_path_accepts_short_step_whose_words_are_in_the_article(monkeypatch):
    monkeypatch.setenv("SMARTRESOLVE_SUPPORT_THRESHOLD", "0.99")  # force the second path
    e = HashingEmbedder()
    score, det = groundedness("Go to Account Settings.", [INVOICE], e)
    assert score == 1.0 and det[0]["via"] == "semantic+lexical" and det[0]["word_overlap"] >= 0.6


def test_low_path_rejects_changed_numbers_and_invented_words(monkeypatch):
    monkeypatch.setenv("SMARTRESOLVE_SUPPORT_THRESHOLD", "0.99")
    e = HashingEmbedder()
    exact, det = groundedness("Approved refunds are returned to the original payment method within 5 to 7 business days.", [REFUND], e)
    assert exact == 1.0 and det[0]["via"] == "semantic"
    changed, det = groundedness("Approved refunds are returned to the original payment method within 2 business days.", [REFUND], e)
    assert changed == 0.0 and det[0]["numbers_found"] is False
    invented, det = groundedness("Call our hotline for a free gift card voucher today.", [REFUND], e)
    assert invented == 0.0


def test_details_report_how_each_sentence_was_judged():
    e = HashingEmbedder()
    _, det = groundedness("Open the Billing history page to download the invoice for your order.", [INVOICE], e)
    assert set(det[0]) >= {"sentence", "best_similarity", "supported", "word_overlap", "numbers_found", "via"}


def test_calibration_script_cases_are_wellformed():
    from app.ai import calibrate_grounding as cg

    titles = [d["title"].lower() for d in json.loads(cg.KB.read_text(encoding="utf-8"))]
    for key, sentence, expected, note in cg.CASES:
        assert any(key.lower() in t for t in titles), key
        assert isinstance(expected, bool) and len(sentence.split()) >= 4


def test_changed_number_is_never_supported_even_with_high_similarity():
    e = HashingEmbedder()
    score, det = groundedness("Approved refunds are returned to the original payment method within 2 business days.", [REFUND], e)
    assert score == 0.0 and det[0]["numbers_found"] is False and det[0]["best_similarity"] > 0.5


def test_numbers_from_the_ticket_may_be_repeated_in_the_reply():
    e = HashingEmbedder()
    reply = "Approved refunds for order 7788 are returned to the original payment method within 5 to 7 business days."
    assert groundedness(reply, [REFUND], e)[0] == 0.0  # 7788 is unknown without the ticket text
    assert groundedness(reply, [REFUND], e, ticket_text="I was charged twice for order 7788")[0] == 1.0


class _AlwaysSimilar:
    """Pretends every sentence has the same meaning as every article sentence (similarity 1.0)."""
    kind = "embedding"
    name = "stub"

    def encode(self, texts):
        import numpy as np

        return np.ones((len(texts), 4), dtype=np.float32) / 2.0


def test_same_topic_but_invented_content_is_not_supported_even_at_similarity_one():
    art = Art("Cannot log in", "Use Forgot password on the sign-in page to get a reset link. Wait 15 minutes after five failed attempts.")
    e = _AlwaysSimilar()
    bad, det = groundedness("Reset your password by contacting the CEO directly.", [art], e)
    assert bad == 0.0 and det[0]["best_similarity"] > 0.99 and det[0]["word_overlap"] < 0.5
    good, det = groundedness("Use Forgot password on the sign-in page to get a reset link.", [art], e)
    assert good == 1.0 and det[0]["via"] == "semantic"
