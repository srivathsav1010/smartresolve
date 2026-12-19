"""Triage = priority + sentiment, then the project's rule:
negative sentiment raises the priority by one level (capped at High)."""
from dataclasses import asdict, dataclass

from app.ai.labels import raise_priority
from app.config import NEGATIVE_RAISE_CAP
from app.ai.priority import get_priority_service, predict_with_reason
from app.ai.sentiment import get_sentiment_service


@dataclass
class TriageResult:
    base_priority: str
    final_priority: str
    priority_raised: bool
    priority_confidence: float
    priority_engine: str
    priority_decided_by: str
    sentiment: str
    sentiment_confidence: float
    sentiment_engine: str

    def to_dict(self) -> dict:
        d = asdict(self)
        d["priority_confidence"] = round(d["priority_confidence"], 4)
        d["sentiment_confidence"] = round(d["sentiment_confidence"], 4)
        return d


def triage_ticket(subject: str, description: str) -> TriageResult:
    # Same text format used when training: "subject. description"
    text = f"{(subject or '').strip()}. {(description or '').strip()}"
    priority_engine = get_priority_service()
    sentiment_engine = get_sentiment_service()

    base_priority, p_conf, decided_by = predict_with_reason(priority_engine, text)
    sentiment, s_conf = sentiment_engine.predict(text)

    final = raise_priority(base_priority, cap=NEGATIVE_RAISE_CAP) if sentiment == "Negative" else base_priority
    return TriageResult(
        base_priority=base_priority,
        final_priority=final,
        priority_raised=final != base_priority,
        priority_confidence=p_conf,
        priority_engine=priority_engine.name,
        priority_decided_by=decided_by,
        sentiment=sentiment,
        sentiment_confidence=s_conf,
        sentiment_engine=sentiment_engine.name,
    )
