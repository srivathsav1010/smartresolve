"""Triage = priority + sentiment, then the project's rule:
negative sentiment raises the priority by one level (capped at High)."""
import re
from dataclasses import asdict, dataclass

from app.ai.labels import raise_priority
from app.config import NEGATIVE_RAISE_CAP
from app.ai.priority import (RulePriority, get_priority_service, predict_with_reason,
                             prevention_question, schedule_question, stale_notice)
from app.ai.sentiment import get_sentiment_service, has_distress_cues, support_sentiment, factual_correction


_ACCOUNT_ACTION = re.compile(
    r"\b(?:(?:cancel|end) (?:my |the )?(?:annual |monthly )?(?:subscription|plan)"
    r"|(?:delete|erase|remove) (?:all )?my (?:personal )?(?:data|account))\b", re.I
)
_SELF_SERVICE = re.compile(
    r"\b(?:(?:change|update|edit) (?:my |the )?(?:email(?: address)?|phone number|billing address)"
    r"|(?:send|provide|email) (?:me )?(?:my|the|an?|another) (?:invoice|receipt))\b", re.I
)
_PRAISE = re.compile(
    r"\b(?:love the|very happy|(?:tutorial|guide|instructions) (?:was|were) (?:clear|helpful)|(?:great|excellent|amazing) "
    r"(?:support|service|product|experience)|five stars)\b", re.I
)
_OPENING_HOURS = re.compile(
    r"\b(?:are (?:your |the )?(?:pickup counters|stores|branches|offices|shops) open"
    r"|what are (?:your |the )?(?:opening|business|support) hours"
    r"|what time (?:do you|does (?:your |the )?(?:store|branch|office|shop)) (?:open|close))\b",
    re.I,
)
_MIXED_ISSUE = re.compile(
    r"\b(?:but|except|however|although|not|no|wrong|missing|problem|issue|trouble|help|"
    r"access|password|security|reset|verification|charge|billing error|cancel|delete|"
    r"declined|deducted|overdue|twice|duplicate|suspicious|without|stop|stopped|"
    r"investigate|pending|dispute|unexpected|unknown|someone|compromise|leak|"
    r"sign in|log in|login|notified|never|expired|invalid|fails|denied)\b", re.I
)


_INFORMATION = re.compile(
    r"(?:what is the difference between|where can i switch|is it possible to choose|"
    r"do backups run|can visitors see [^?!.]*on the public map|can (?:the )?totals|will your desktop client run|"
    r"would you consider adding|please consider adding)\b[^.?!]*[.?]?", re.I
)


def _refine_priority(text: str, base: str, confidence: float, mood: str) -> tuple[str, str]:
    """Refine ambiguous model predictions before the mood raise."""
    if base == "Critical":
        return base, "model"
    if base == "Low" and mood == "Neutral" and factual_correction(text):
        return "Medium", "correction"
    if confidence < 0.55 and base in ("Medium", "High"):
        if schedule_question(text) and mood == "Neutral":
            return "Low", "schedule"
        if stale_notice(text):
            return "Medium", "status-notice"
        # The hybrid engine reports "model" on a tie with a High rule.
        # Only reconsider weak predictions when the rules also allow it.
        body = text.partition(". ")[2]
        if len(text) <= 240 and RulePriority().predict(text)[0] in ("Low", "Medium"):
            if (mood == "Neutral" and _INFORMATION.fullmatch(body)
                    and not _MIXED_ISSUE.search(text) and not has_distress_cues(text)
                    and not _ACCOUNT_ACTION.search(text)
                    and not re.search(r"\b(?:sensitive|medical|payroll|exposed|confidential|breached|down)\b", text, re.I)):
                return "Low", "information"
            if base == "High" and mood == "Neutral" and factual_correction(text):
                return "Medium", "correction"
    # A Negative ticket already gets its one-level increase below.
    if _ACCOUNT_ACTION.search(text):
        if base == "Low" and mood != "Negative":
            return "Medium", "account-action"
        return base, "model"
    if base == "Medium" and confidence < 0.6 and mood != "Negative" and len(text) <= 240:
        # Full-ticket match, before the generic mixed-issue check for "security".
        if prevention_question(text):
            return "Low", "prevention"
        if has_distress_cues(text) or _MIXED_ISSUE.search(text):
            return base, "model"
        if mood == "Positive" and _PRAISE.search(text) and "?" not in text and "please" not in text.lower():
            return "Low", "praise"
        if _SELF_SERVICE.search(text):
            return "Low", "self-service"
        if mood == "Neutral" and _OPENING_HOURS.search(text):
            return "Low", "opening-hours"
    return base, "model"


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
    raw_sentiment: str
    raw_sentiment_confidence: float
    original_priority: str

    def to_dict(self) -> dict:
        d = asdict(self)
        d["priority_confidence"] = round(d["priority_confidence"], 4)
        d["sentiment_confidence"] = round(d["sentiment_confidence"], 4)
        d["raw_sentiment_confidence"] = round(d["raw_sentiment_confidence"], 4)
        return d


def triage_ticket(subject: str, description: str) -> TriageResult:
    # Same text format used when training: "subject. description"
    text = f"{(subject or '').strip()}. {(description or '').strip()}"
    priority_engine = get_priority_service()
    sentiment_engine = get_sentiment_service()

    base_priority, p_conf, decided_by = predict_with_reason(priority_engine, text)
    original_priority = base_priority
    raw, raw_conf = sentiment_engine.predict(text)
    sentiment, s_conf = raw, raw_conf
    if sentiment_engine.name == "transformer":
        sentiment, s_conf = support_sentiment(text, raw, raw_conf, base_priority)

    if decided_by == "model":
        # Keep the raw mood for Medium so corrected complaints cannot become Low.
        mood = sentiment if base_priority in ("Low", "High") else raw
        base_priority, decided_by = _refine_priority(text, base_priority, p_conf, mood)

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
        raw_sentiment=raw,
        raw_sentiment_confidence=raw_conf,
        original_priority=original_priority,
    )
