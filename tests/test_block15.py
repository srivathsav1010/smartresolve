from types import SimpleNamespace

import pytest

from app.ai import gate, rag
from app.ai.embeddings import HashingEmbedder
from app.ai.grounding import groundedness
from app.ai.intents import analyze
from app.services.assignment import categorize


@pytest.mark.parametrize("subject,body,expected", [
    ("Delivery to Mars", "Do you deliver products to Mars?", "General"),
    ("Delivery to the Moon", "What are your delivery charges?", "General"),
    ("Where is my order?", "The package is delayed", "Returns and Exchanges"),
    ("Monthly plan", "Can I terminate my monthly membership?", "Customer Service"),
    ("Statement", "Two posted payments for the same purchase", "Billing and Payments"),
    ("Card", "My card was declined", "Billing and Payments"),
    ("Duplicate charge", "I need a refund", "Billing and Payments"),
    ("Payment", "My account was hacked and I was charged twice", "Customer Service"),
])
def test_category_before_semantic_match(subject, body, expected):
    assert categorize(None, SimpleNamespace(subject=subject, description=body)) == (expected, None)


def test_mixed_requests_never_close_on_one_good_answer():
    result = analyze("Charged twice", "I cannot access my account and want to cancel my subscription.")
    assert result["labels"] == ["Duplicate payment", "Account access", "Subscription cancellation"]
    assert result["category"] == "Billing and Payments"
    decision = gate.decide(top_score=1, embedder_kind="hashing", priority_confidence=1, final_priority="Medium",
                           sentiment="Neutral", sentiment_confidence=1, grounding=1, has_draft=True,
                           multiple_requests=result["multiple"])
    assert decision.decision == "escalate" and decision.override == "multiple_requests"


def test_related_remedy_and_negated_cancellation():
    result = analyze("Charged twice", "Please refund me. I don't want to cancel my subscription.")
    assert result["labels"] == ["Duplicate payment"] and not result["multiple"]


def test_correction_removes_superseded_reference():
    fields = rag._corrected_context("Order ID ABC-111", "Order number ABC-111", "Checking ABC-111.",
                                    "Order ref ABC-111\nCorrection, my order ID is ABC-222.", "Any news?")
    assert "ABC-111" not in str(fields) and "ABC-222" in fields[-1]


@pytest.mark.parametrize("false_claim", ["You can return opened items.", "The discount is 90%."])
def test_policy_guard(false_claim):
    article = SimpleNamespace(title="Policy", content="You cannot return opened items. The discount is 10%.")
    score, details = groundedness(false_claim, [article], HashingEmbedder(), ticket_text=false_claim)
    assert score == 0 and not details[0]["policy_supported"]


def test_newer_payment_status_blocks_old_completion_template():
    article = "Our billing team will verify the order and review both charges for a refund."
    original = "Order reference is ABC-123. Both transactions are completed."
    assert rag._duplicate_charge_followup(original + " Neither transaction is pending.", article)
    assert not rag._duplicate_charge_followup(original + "\nCorrection, one is pending.", article)


def test_unverified_refund_confirmation(monkeypatch):
    article = SimpleNamespace(id=1, title="Billing", content="A staff member reviews refund requests.")
    monkeypatch.setattr(rag.store, "search", lambda *a, **kw: [(article, 1)])
    monkeypatch.setattr(rag, "get_llm", lambda: SimpleNamespace(chat=lambda messages: "Your refund was issued. [KB-1]"))
    result = rag.draft_reply(None, "Refund", "Did you refund me?", for_agent=True)
    assert result.no_answer and not result.text and "verified transaction" in result.reason
