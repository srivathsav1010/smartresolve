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
