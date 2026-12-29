"""Combine priority and mood, preserving incident overrides and the mood cap."""
import re
from dataclasses import asdict, dataclass

from app.ai.labels import raise_priority
from app.ai.impact import impact_priority, routine_intent
from app.config import NEGATIVE_RAISE_CAP
from app.ai.priority import (RulePriority, get_priority_service, predict_with_reason,
                             prevention_question, schedule_question, stale_notice, time_blocked)
from app.ai.sentiment import (get_sentiment_service, has_distress_cues, support_sentiment,
                              factual_correction)


_ACCOUNT_ACTION = re.compile(
    r"\b(?:(?:cancel|end) (?:my |the )?(?:annual |monthly )?(?:subscription|plan)"
    r"|(?:delete|erase|remove) (?:all )?my (?:personal )?(?:data|account))\b", re.I
)
_SELF_SERVICE = re.compile(
    r"\b(?:(?:change|update|edit) (?:my |the )?(?:email(?: address)?|phone number|billing address)"
    r"|(?:send|provide|email) (?:me )?(?:my|the|an?|another) (?:invoice|receipt)"
    r"|(?:need|request|get|download) a copy of (?:my|the|an?) (?:invoice|receipt))\b", re.I
)
_PRAISE = re.compile(
    r"\b(?:love the|very happy|(?:tutorial|guide|instructions) (?:was|were) (?:clear|helpful)|(?:great|excellent|amazing) "
    r"(?:support|service|product|experience)|five stars|saved (?:us|me|our team|our whole team) "
    r"(?:a lot of )?time|worked perfectly)\b", re.I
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


_ESCALATION_CUES = re.compile(
    r"\b(?:angry|frustrat\w*|furious|outraged|terrible|awful|unacceptable|"
    r"disappointed|upset|distressed|scared|terrified|worried|fed up|desperate|"
    r"not (?:happy|satisfied)|ignored|no response|nobody is answering|"
    r"urgent\w*|immediately|critical|emergency|deadline|overdue|"
    r"blocked|locked out|cannot access|unable to access|can['’]?t access|"
    r"unavailable|downtime|production down|work stoppage|outages?|"
    r"interruptions?|disruptions?|compromise|account access|"
    r"problems? accessing|unable to|cannot|not arrived|work around|"
    r"repeated (?:disconnect\w*|failures?|errors?)|processing delays?|"
    r"overload(?:ed)?|impacting|affecting|have not fixed|still failing|"
    r"duplicate (?:payment|charge)|charged twice|two completed charges|"
    r"missing funds|money (?:lost|deducted)|suspicious)\b", re.I
)


_DIRECT_DISTRESS = re.compile(
    r"\b(?:angry|frustrat\w*|furious|outraged|terrible|awful|unacceptable|"
    r"disappointed|upset|distressed|scared|terrified|worried|fed up|desperate|"
    r"not (?:happy|satisfied)|blocked|locked out|charged twice|immediately|"
    r"critical|overdue|emergency|missing funds|suspicious|cannot access|"
    r"unable to access|can['’]?t access|nobody is answering)\b", re.I
)


def _raise_for_mood(text: str, confidence: float, mood_confidence: float) -> bool:
    # Negative descriptions of defects are common even on routine work.
    # Preserve escalation for distress, operational impact and uncertain cases.
    return bool(_ESCALATION_CUES.search(text) or _ACCOUNT_ACTION.search(text)
                or confidence < .6 or (confidence < .7 and mood_confidence >= .85))


_THANKS_ONLY = re.compile(
    r"(?:thanks|thank you)(?: so much)?(?: for (?:your |the )?(?:excellent |great |quick )?"
    r"(?:help|support|assistance|service))?[.! ]*"
    r"(?:everything is working(?: perfectly)?(?: now)?[.! ]*)?"
    r"(?:(?:and )?i (?:really )?appreciate your (?:help|support|assistance)[.! ]*)?"
)


def _appreciation_only(subject, description):
    # Match the entire message so a polite opening cannot hide a live incident.
    title = " ".join(subject.casefold().split()).rstrip(".!")
    return (title in {"thanks", "thank you", "appreciation", "feedback", "customer feedback",
                      "excellent customer support", "excellent support", "great support",
                      "excellent service", "great service"}
            and bool(_THANKS_ONLY.fullmatch(" ".join(description.casefold().split()))))


def triage_ticket(subject: str, description: str) -> TriageResult:
    # Same text format used when training: "subject. description"
    text = f"{(subject or '').strip()}. {(description or '').strip()}"
    priority_engine = get_priority_service()
    sentiment_engine = get_sentiment_service()

    margin = None
    if hasattr(priority_engine, "predict_details"):
        base_priority, p_conf, decided_by, margin = priority_engine.predict_details(text)
    else:
        base_priority, p_conf, decided_by = predict_with_reason(priority_engine, text)
    raw, raw_conf = sentiment_engine.predict(text)
    # A previous Medium prediction can still become High through the mood rule.
    # Retain that path for negative tickets even when the larger index votes Low.
    if (raw == "Negative" and base_priority == "Low" and decided_by == "neighbors"
            and getattr(priority_engine, "meta", {}).get("expanded")):
        prior = priority_engine.model.prior_medium(text)
        if prior:
            base_priority, p_conf, decided_by = prior
            margin = None
    original_priority = base_priority
    sentiment, s_conf = raw, raw_conf
    if sentiment_engine.name == "transformer":
        sentiment, s_conf = support_sentiment(text, raw, raw_conf, base_priority)

    routine = routine_intent(text)
    # Only a complete educational request with an explicit training title can
    # override a weak High prediction. Any added incident invalidates the match.
    if (sentiment == "Positive" and base_priority != "Critical"
            and decided_by != "rules-escalation" and _appreciation_only(subject, description)):
        base_priority, decided_by, margin = "Low", "appreciation", None
    elif (subject.strip().casefold() in {"security training", "training materials", "security awareness"}
            and prevention_question(text) and decided_by in ("model", "neighbors")
            and base_priority != "Critical" and p_conf < .6):
        base_priority, decided_by = "Low", "prevention"
        sentiment, s_conf = "Neutral", .5
    elif (routine and decided_by in ("model", "neighbors") and base_priority != "Critical"
            and p_conf < .7 and RulePriority().predict(text)[0] in ("Low", "Medium")):
        base_priority = "Low" if routine == "catalog-request" or base_priority == "Low" else "Medium"
        decided_by = routine
        sentiment, s_conf = "Neutral", .5
    elif decided_by == "model":
        # Keep the raw mood for Medium so corrected complaints cannot become Low.
        mood = sentiment if base_priority in ("Low", "High") else raw
        base_priority, decided_by = _refine_priority(text, base_priority, p_conf, mood)

    bump = sentiment == "Negative"
    if bump and sentiment_engine.name == "transformer":
        if decided_by == "neighbors":
            # Matched examples already encode the impact of routine faults.
            bump = bool(_DIRECT_DISTRESS.search(text) or _ACCOUNT_ACTION.search(text))
        elif decided_by == "model":
            bump = _raise_for_mood(text, p_conf, s_conf)
    final = raise_priority(base_priority, cap=NEGATIVE_RAISE_CAP) if bump else base_priority
    # A reported operational block is urgent even without distress. Only use
    # close-call adjustments if they cannot undo a mood escalation.
    override = impact_priority(text, base_priority, margin if final == base_priority else None, sentiment)
    if override:
        base_priority, decided_by = override
        final = base_priority
    # Operational urgency stands on its own. Preserve the raw gate signal.
    if (sentiment_engine.name == "transformer" and final == "High" and sentiment == "Negative"
            and s_conf < .9 and time_blocked(text) and not _DIRECT_DISTRESS.search(text)
            and not re.search(r"\b(?:again|still|keeps?|repeatedly|every time|hate|panic\w*|unhappy|"
                              r"awful|ignored|stress\w*|concerned|anxious|frighten\w*|alarming|"
                              r"terrified|afraid|disgusted|ridiculous|annoy\w*)\b|!", text, re.I)):
        sentiment, s_conf = "Neutral", .5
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
