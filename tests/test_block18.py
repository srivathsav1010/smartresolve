import json
from pathlib import Path

import pytest

from app.ai import duplicates, gate, grounding, rag
from app.ai.priority import RulePriority
from app.kb import store


def test_combined_offline_benchmark():
    from app.eval.block18 import run
    report = run()
    assert report["total"] >= 100
    assert report["passed"] == report["total"], report["failures"]


@pytest.mark.parametrize("text", [
    "I do not recognize these card transactions.",
    "Someone else is using my saved card.",
    "My recovery email was changed and I didn't request it.",
    "I don't recognise this login to my account.",
])
def test_reported_incident_vs_question(text):
    rules = RulePriority()
    assert rules.predict(text)[0] == "Critical"
    assert rules.predict("What if " + text)[0] != "Critical"


@pytest.mark.parametrize("a,b", [("New York", "New Delhi"), ("South Korea", "South Africa"),
                                  ("United States", "United Kingdom")])
def test_destinations(a, b):
    def sig(city):
        return duplicates.signature("Delivery", "Do you ship to " + city + "?")
    assert not duplicates.compatible(sig(a), sig(b))
    assert duplicates.compatible(sig(a), sig(a.lower()))


@pytest.mark.parametrize("reply", [
    "Can you confirm whether the payment completed?",
    "What is your order number?",
    "Your return has been approved.",
    "The refund was processed.",
])
def test_handoff(reply):
    assert gate.review_reason(reply, reply)[0] == "follow_up"


@pytest.mark.parametrize("source", [
    "These items are non-refundable.", "These items aren’t refundable.",
    "These items are ineligible for refunds.",
])
def test_policy_reversal(source):
    assert not grounding._policy_supported("These items are refundable.", source)
    assert grounding._policy_supported(source, source)


def test_corrected_bare_id_and_case():
    context = rag._corrected_context("Order abc-123", "Details for ABC-123", "", "",
                                     "Correction, order XYZ-456.")
    assert "abc-123" not in str(context).lower()
    assert len(rag._order_refs("Order xyz-456 and order ID XYZ-456")) == 1
    assert not rag._order_refs("My order was marked complete.")


def test_catalog_search(db_session):
    catalog = json.loads((Path(__file__).parents[1] / "kb/sample_articles.json").read_text())
    assert len({r["title"].casefold() for r in catalog}) == len(catalog) == 40
    assert all(r["category"] and r["content"].startswith("Demo content.") for r in catalog)
    store.add_articles(db_session, catalog)
    for query, term in [("Print a prepaid return label", "label"),
                        ("Where is the shipment tracking link?", "tracking"),
                        ("How do I change a previously submitted rating?", "rating"),
                        ("How do I reopen a resolved support ticket?", "reopen")]:
        assert term in store.search(db_session, query, top_k=1)[0][0].title.lower()
