from types import SimpleNamespace

import numpy as np
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer

from app.ai import triage
from app.ai.neighbor_priority import ExpandedPriority
from app.ai.priority import HybridPriority, MLPriority
from scripts.expand_priority import split_extra
from scripts.prepare_priority import prepare


def test_expansion_reserves_old_bodies_and_conflicting_labels():
    records = [
        ("reserved", {"body": "Old request number 123"}),
        ("v400", {"body": "Old request number 456", "priority": "Medium"}),
        ("v400", {"body": "Change my billing address", "priority": "Medium"}),
        ("v400", {"body": "Change my billing address", "priority": "High"}),
        ("v400", {"body": "Where can I find a receipt?", "priority": "Low"}),
        ("v400", {"body": "Download fails when exporting invoices", "priority": "Medium"}),
    ]
    chosen, _ = prepare(records)
    assert len(chosen) == 2
    parts = split_extra(chosen)
    assert parts == split_extra(dict(reversed(list(chosen.items()))))
    assert len(set(parts["extra_train"] + parts["extra_check"])) == 2


TEXT = "The daily summary has stopped updating my list of completed registration forms"


def index(winner):
    classes = np.array(["Critical", "High", "Low", "Medium"])
    scores = np.where(classes == winner, .7, .1)
    old = SimpleNamespace(classes_=classes, decision=lambda text: (scores, True, .7))
    vec = TfidfVectorizer()
    x = vec.fit_transform([TEXT, "different topic", "account settings"])
    return ExpandedPriority(old, vec, x, ["Low", "High", "Medium"])


@pytest.mark.parametrize("winner", ["High", "Critical"])
def test_expansion_never_demotes_high_or_critical(winner):
    assert index(winner).predict([TEXT])[0] == winner


def test_no_match_short_text_or_gate_inflation():
    model = index("Medium")
    assert model.predict(["unrelated " * 20, "daily summary", TEXT]).tolist() == ["Medium", "Medium", "Low"]
    assert model.decision(TEXT)[2] == pytest.approx(.1)


def test_coverage_only_uses_fallback_for_unmatched_text():
    model = index("Medium")
    model.fallback_only = True
    assert model.predict([TEXT])[0] == "Medium"
    scores, _, confidence = model.baseline.decision(TEXT)
    model.baseline.decision = lambda _: (scores, False, confidence)
    assert model.predict([TEXT])[0] == "Low"
    assert model.decision(TEXT)[2] == pytest.approx(.1)


def test_expansion_preserves_negative_escalation(monkeypatch):
    model = MLPriority.__new__(MLPriority)
    model.pipeline = index("Medium")
    model.classes = model.pipeline.classes_
    model.meta = {"expanded": True, "neighbor_rows": 3}
    monkeypatch.setattr(triage, "get_priority_service", lambda: HybridPriority(model))
    mood = SimpleNamespace(name="transformer", predict=lambda text: ("Negative", .97))
    monkeypatch.setattr(triage, "get_sentiment_service", lambda: mood)
    result = triage.triage_ticket("Summary", TEXT + ". I am furious.")
    assert result.base_priority == "Medium" and result.final_priority == "High"
