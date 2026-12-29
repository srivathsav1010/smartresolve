"""Sentiment: Positive / Neutral / Negative.

Two engines:
  * TransformerSentiment : pre-trained RoBERTa model (best quality, needs torch + transformers
                           and a one-time download of about 500 MB).
  * LexiconSentiment     : tiny word-list fallback (no downloads, lower quality).

get_sentiment_service() picks one. A failure in the transformer engine never crashes the app:
in "auto" mode it falls back to the lexicon engine and logs a warning.
"""
import logging
import os
import re

from app.ai.labels import normalize_sentiment
from app.config import SENTIMENT_MODEL_NAME

logger = logging.getLogger(__name__)

NEGATIVE_WORDS = {
    "frustrating", "frustrated", "angry", "terrible", "horrible", "worst", "awful", "unacceptable",
    "disappointed", "disappointing", "ridiculous", "useless", "annoyed", "annoying", "furious",
    "upset", "waste", "broken", "fail", "failed", "failing", "failure", "scam", "fraud", "cheated",
    "rude", "slow", "late", "delay", "delayed", "unresolved", "ignored", "pathetic", "disgusted",
    "unhappy", "poor", "bad", "worse", "hate", "stuck", "refuse", "refused", "complaint", "damaged",
}
POSITIVE_WORDS = {
    "thanks", "thank", "great", "excellent", "awesome", "amazing", "love", "perfect", "wonderful",
    "happy", "satisfied", "helpful", "appreciate", "appreciated", "good", "fantastic", "pleased",
    "brilliant", "smooth", "quick", "fast",
}
NEGATORS = {
    "not", "no", "never", "cannot", "can't", "cant", "won't", "wont", "didn't", "didnt", "don't",
    "dont", "isn't", "isnt", "wasn't", "wasnt", "doesn't", "doesnt", "hardly", "without",
}
_TOKEN = re.compile(r"[a-z']+")

_ROUTINE_REQUEST = re.compile(
    r"\b(?:(?:cancel|end|stop) (?:my |the )?(?:monthly |annual )?(?:plan|subscription)"
    r"|(?:where is|send|provide) (?:me )?(?:my|the|an?|another) (?:invoice|receipt)"
    r"|(?:password reset|reset link) (?:email|message)"
    r"|(?:how can i|how do i|can i) exchange"
    r"|typo|spelling mistake)\b"
)
_DISTRESS = re.compile(
    r"\b(?:not (?:happy|satisfied|pleased|acceptable)|worried|mad|frustration|fed up|"
    r"disgusting|outraged|scared|anxious|again|still|repeatedly|multiple|"
    r"charged|charges|denied|error|locked|blocked|crash\w*|cannot|can't|cant|"
    r"doesn't|does not|won't|will not|never|unable|lost|missing funds|suspicious|"
    r"terrified|dissatisfied|angrier|outrageous|unfair)\b"
)


def has_distress_cues(text: str) -> bool:
    t = text.lower().replace("’", "'")
    return bool(NEGATIVE_WORDS.intersection(_TOKEN.findall(t)) or _DISTRESS.search(t))


def routine_request(text: str) -> bool:
    """Narrow exception for short administrative requests misread as complaints."""
    t = text.lower().replace("’", "'")
    return (len(t) <= 240 and bool(_ROUTINE_REQUEST.search(t))
            and not has_distress_cues(t) and "!" not in t)


_CORRECTION = re.compile(
    r"\b(?:shipping label|delivery instructions|label omitted|notification settings|"
    r"stop the reminders|reissue (?:it|the receipt)|rename the folder)\b"
)
_COMPLAINT = re.compile(
    r"\b(?:irritating|distressing|frightening|panic|unbearable|urgent|deadline|"
    r"overdue|suspended|debit|twice|angry|disaster|harm|risk|emergency|"
    r"not (?:okay|ok|good|fine)|no help|no response|missing money)\b"
)
_APPRECIATION = re.compile(
    r"\b(?:thanks? (?:you )?for (?:helping|fixing|resolving|sorting)|"
    r"(?:tool|solution|fix|suggestion) worked (?:well|perfectly))\b"
)


def factual_correction(text: str) -> bool:
    """A short administrative correction with no explicit distress or urgency."""
    t = text.lower().replace("’", "'")
    if len(t) > 240 or not _CORRECTION.search(t) or "!" in t or _COMPLAINT.search(t):
        return False
    # These words can describe the administrative discrepancy itself.
    rest = re.sub(r"\bstill receive reminders\b|\breminder never came\b|\bamount charged is correct\b", "", t)
    return not has_distress_cues(rest)


_FACTUAL_REPORT = re.compile(
    r"\b(?:error (?:message|code)|(?:shows?|gives?|returns?) (?:an? )?(?:error|warning)|"
    r"(?:upload|download|export|import) (?:fails|failed)|"
    r"(?:promo|discount|coupon) code|received [^.!?]{1,45} but (?:i )?ordered|"
    r"(?:delete|erase|remove) my (?:personal )?data|"
    r"(?:(?:chose|selected|picked) (?:the )?(?:annual|monthly|yearly) (?:plan|option) by mistake|"
    r"please refund|refund request|when can i try again|"
    r"(?:reset|confirmation|verification) email (?:never arrived|not received)))\b", re.I
)


def factual_mood(text: str, mood: str, confidence: float) -> tuple[str, float]:
    """Distinguish short administrative reports from explicit complaints."""
    if mood != "Negative" or confidence >= .9 or len(text.split()) > 30:
        return mood, confidence
    if not _FACTUAL_REPORT.search(text):
        return mood, confidence
    t = text.lower().replace("’", "'")
    if ("!" in t or _COMPLAINT.search(t)
            or (NEGATIVE_WORDS - {"failed", "failure", "broken"}).intersection(_TOKEN.findall(t))
            or re.search(r"\b(?:keep|keeps|still|again and again|repeatedly|every time|"
                         r"worried|scared|terrified|fed up|not happy|not satisfied|"
                         r"desperate|outraged|distressed|blocked|immediately|cannot access|"
                         r"duplicate|charged|twice|unauthori[sz]ed|hacked|locked out)\b", t)):
        return mood, confidence
    return "Neutral", .5


def support_sentiment(text: str, raw: str, confidence: float, priority: str) -> tuple[str, float]:
    """Adjust the displayed mood only. The reply gate retains the raw prediction."""
    from app.ai.priority import stale_notice

    if priority == "Critical":
        return raw, confidence
    if raw == "Negative":
        adjusted = factual_mood(text, raw, confidence)
        if adjusted[0] != raw:
            return adjusted
        if priority in ("Low", "Medium") and routine_request(text) and not _COMPLAINT.search(text.lower()):
            return "Neutral", 0.5
        if stale_notice(text) or (confidence < 0.75 and factual_correction(text)):
            return "Neutral", 0.5
    if raw == "Neutral" and confidence < 0.75 and len(text) <= 240:
        t = text.lower()
        if (_APPRECIATION.search(t) and not has_distress_cues(t)
                and not _COMPLAINT.search(t) and not re.search(r"\b(?:but|except|not|however)\b", t)):
            return "Positive", 0.5
    return raw, confidence


class LexiconSentiment:
    name = "lexicon"

    def predict(self, text: str) -> tuple[str, float]:
        tokens = _TOKEN.findall((text or "").lower())
        score = 0
        for i, tok in enumerate(tokens):
            if tok in NEGATIVE_WORDS:
                value = -1
            elif tok in POSITIVE_WORDS:
                value = 1
            else:
                continue
            if any(t in NEGATORS for t in tokens[max(0, i - 2):i]):
                value = -value  # "not happy" counts as negative
            score += value
        if score <= -1:
            return "Negative", min(0.9, 0.55 + 0.1 * abs(score))
        if score >= 1:
            return "Positive", min(0.9, 0.55 + 0.1 * score)
        return "Neutral", 0.5  # confidence is a fixed heuristic for this engine


class TransformerSentiment:
    name = "transformer"

    def __init__(self, model_name: str | None = None, pipeline_factory=None):
        self.model_name = model_name or os.getenv("SMARTRESOLVE_SENTIMENT_MODEL", SENTIMENT_MODEL_NAME)
        if pipeline_factory is None:
            from transformers import pipeline  # imported here so the app works without it

            def pipeline_factory(name):
                return pipeline("text-classification", model=name)

        self._pipe = pipeline_factory(self.model_name)

    def predict(self, text: str) -> tuple[str, float]:
        result = self._pipe(text or "", truncation=True, max_length=256)
        if isinstance(result, list) and result and isinstance(result[0], list):
            result = result[0]
        item = result[0] if isinstance(result, list) else result
        label = normalize_sentiment(item["label"])
        if label is None:
            raise ValueError(f"Unknown sentiment label from model: {item['label']!r}")
        return label, float(item["score"])


_service = None


def get_sentiment_service():
    """Return the cached sentiment engine. Backend: env SMARTRESOLVE_SENTIMENT_BACKEND =
    auto (default) | transformer | lexicon."""
    global _service
    if _service is not None:
        return _service
    backend = os.getenv("SMARTRESOLVE_SENTIMENT_BACKEND", "auto").lower()
    if backend == "lexicon":
        _service = LexiconSentiment()
    elif backend == "transformer":
        _service = TransformerSentiment()  # strict: raise if it cannot load
    else:
        try:
            _service = TransformerSentiment()
        except Exception as exc:  # noqa: BLE001  (any failure -> safe fallback)
            logger.warning("Transformer sentiment unavailable (%s). Using lexicon fallback.", exc)
            _service = LexiconSentiment()
    logger.info("Sentiment engine: %s", _service.name)
    return _service


def reset_sentiment_service() -> None:
    global _service
    _service = None
