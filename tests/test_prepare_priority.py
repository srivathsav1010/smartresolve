import pytest

from scripts.prepare_priority import clean, key, prepare, split


def example(body, priority="Low", source="original"):
    return source, {"subject": "", "body": body, "priority": priority}


def test_clean_and_group():
    assert "@" not in clean("Email me at test@example.com")
    assert "123456789" not in clean("Call 123456789")
    chosen, _ = prepare([
        example("Invoice 313 needs review!"), example("invoice 42 NEEDS review"),
        example("Refund is missing"), example("Refund is missing", "High"),
        example("Missing a parcel", "unknown"), example(""),
    ])
    assert list(chosen) == [key("Invoice 313 needs review")]


def test_exclude_prior_examples_and_templates():
    body = "Please help me change the shipping address for this order"
    chosen, _ = prepare([
        example(body, source="reserved"), example(body + " today", source="new"),
        example("Change the account settings"), example("Change the account settings", source="new"),
    ])
    assert not chosen


def test_holdout_is_fresh_disjoint_and_reproducible():
    data = {"old": ("original", "", "old", "High")}
    for label in ("Low", "Medium", "High"):
        for i in range(6):
            body = f"{label} case {i}"
            data[body] = ("new", "", body, label)
    parts = split(data, size=6)
    assert parts == split(dict(reversed(list(data.items()))), size=6)
    assert parts["train"] == [data["old"]]
    assert len(set(parts["validation"] + parts["test"])) == 12
    assert len(parts["supplement"]) == 6
    assert len(set(sum(parts.values(), []))) == len(data)
    with pytest.raises(ValueError):
        split(data, size=10)
