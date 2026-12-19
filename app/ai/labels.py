"""Label sets and helpers shared by the AI code."""

PRIORITIES = ["Low", "Medium", "High", "Critical"]
SENTIMENTS = ["Positive", "Neutral", "Negative"]

# Raw labels found in public datasets -> our four levels.
# "urgent" is mapped to Critical because many datasets use Low/Medium/High/Urgent.
_PRIORITY_ALIASES = {
    "low": "Low", "lowest": "Low", "minor": "Low", "p4": "Low",
    "medium": "Medium", "normal": "Medium", "moderate": "Medium", "p3": "Medium",
    "high": "High", "major": "High", "p2": "High",
    "critical": "Critical", "urgent": "Critical", "blocker": "Critical",
    "highest": "Critical", "p1": "Critical",
}

_SENTIMENT_ALIASES = {
    "positive": "Positive", "pos": "Positive", "label_2": "Positive",
    "neutral": "Neutral", "neu": "Neutral", "label_1": "Neutral",
    "negative": "Negative", "neg": "Negative", "label_0": "Negative",
}


def normalize_priority(raw, extra_map: dict | None = None) -> str | None:
    """Return one of PRIORITIES, or None if the label is not recognised."""
    if raw is None:
        return None
    key = str(raw).strip().lower()
    if extra_map and key in extra_map:
        return extra_map[key]
    return _PRIORITY_ALIASES.get(key)


def normalize_sentiment(raw) -> str | None:
    if raw is None:
        return None
    return _SENTIMENT_ALIASES.get(str(raw).strip().lower())


def raise_priority(priority: str, cap: str | None = None) -> str:
    """One level up (Low->Medium->High->Critical). Critical stays Critical.

    With `cap`, the raise never goes above that level (a priority already at or
    above the cap is returned unchanged)."""
    i = PRIORITIES.index(priority)
    top = len(PRIORITIES) - 1 if cap is None else PRIORITIES.index(cap)
    if i >= top:
        return priority
    return PRIORITIES[i + 1]
