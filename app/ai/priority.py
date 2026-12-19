"""Priority: Low / Medium / High / Critical.

Two engines:
  * MLPriority   : TF-IDF + Logistic Regression trained by `python -m app.ai.train_priority`.
  * RulePriority : transparent keyword rules. Used alone when no trained model file exists.
                   Its confidence is a fixed low heuristic, so the confidence gate (Module 5)
                   will not trust it much.
  * HybridPriority (Module 2c): the trained model decides, but the rules may RAISE the priority
                   when a clear danger phrase appears (fraud, hacked, outage ... -> Critical;
                   charged twice, locked out ... -> at least High). Rules never lower a priority.
                   The reason for each decision is reported ("model" or "rules-escalation").
"""
import logging
import os
import re
from pathlib import Path

from app.config import DEFAULT_PRIORITY_MODEL_PATH

logger = logging.getLogger(__name__)

CRITICAL_PHRASES = [
    "data breach", "security breach", "hacked", "unauthorized", "unauthorised", "fraud", "fraudulent", "outage",
    "system is down", "site is down", "website is down", "production down", "data loss", "lost all",
    "compromised", "stolen", "stole", "phishing", "identity theft", "scam", "ransomware",
    "without my permission", "without permission", "without my authorization", "without my authorisation",
]
HIGH_PHRASES = [
    "charged twice", "double charged", "payment failed", "failed payment", "not working", "cannot login",
    "cant login", "cant log in", "cannot log in", "can not log in", "unable to log in", "unable to login",
    "locked out", "refund", "urgent", "asap", "deadline",
]
LOW_PHRASES = [
    "how do i", "how to", "question", "feature request", "suggestion", "wondering", "information",
    "change my", "update my",
]


def _compile(phrases: list[str]) -> re.Pattern:
    """Whole-word phrase match: 'hacked' must not match inside another word, 'how to' not inside 'show tomorrow'."""
    return re.compile(r"(?<![a-z0-9])(?:" + "|".join(re.escape(p) for p in phrases) + r")(?![a-z0-9])")


_CRITICAL, _HIGH, _LOW = _compile(CRITICAL_PHRASES), _compile(HIGH_PHRASES), _compile(LOW_PHRASES)


def normalise(text: str) -> str:
    """Lower case; curly apostrophes and the apostrophe itself removed (can't -> cant)."""
    return (text or "").lower().replace("\u2019", "'").replace("\u2018", "'").replace("'", "")


class RulePriority:
    name = "rules"

    def predict(self, text: str) -> tuple[str, float]:
        t = normalise(text)
        if _CRITICAL.search(t):
            return "Critical", 0.6
        if _HIGH.search(t):
            return "High", 0.55
        if _LOW.search(t):
            return "Low", 0.55
        return "Medium", 0.4


class MLPriority:
    name = "tfidf-logreg"

    def __init__(self, path: str | Path):
        import joblib

        bundle = joblib.load(path)
        self.pipeline = bundle["pipeline"]
        self.classes = list(bundle["classes"])
        self.meta = bundle.get("meta", {})

    def predict(self, text: str) -> tuple[str, float]:
        proba = self.pipeline.predict_proba([text or ""])[0]
        idx = int(proba.argmax())
        return self.classes[idx], float(proba[idx])


class HybridPriority:
    """Trained model + rule escalation. See the module docstring."""

    def __init__(self, model, rules=None):
        self.model = model
        self.rules = rules or RulePriority()
        self.name = f"{model.name}+rules"
        self.meta = getattr(model, "meta", {})

    def predict_ex(self, text: str) -> tuple[str, float, str]:
        from app.ai.labels import PRIORITIES

        label, conf = self.model.predict(text)
        rule_label, rule_conf = self.rules.predict(text)
        # Only danger rules (Critical/High) may escalate; the "Low" and default rules are ignored here.
        if rule_label in ("Critical", "High") and PRIORITIES.index(rule_label) > PRIORITIES.index(label):
            return rule_label, rule_conf, "rules-escalation"
        return label, conf, "model"

    def predict(self, text: str) -> tuple[str, float]:
        label, conf, _ = self.predict_ex(text)
        return label, conf


def predict_with_reason(engine, text: str) -> tuple[str, float, str]:
    """Works with every engine: returns (priority, confidence, decided_by)."""
    if hasattr(engine, "predict_ex"):
        return engine.predict_ex(text)
    label, conf = engine.predict(text)
    return label, conf, "model" if isinstance(engine, MLPriority) else "rules"


_service = None


def get_priority_service():
    """Trained model + rule escalation if the file exists, otherwise the rule baseline alone.
    Model path: env SMARTRESOLVE_PRIORITY_MODEL (default models/priority.joblib)."""
    global _service
    if _service is not None:
        return _service
    path = Path(os.getenv("SMARTRESOLVE_PRIORITY_MODEL", str(DEFAULT_PRIORITY_MODEL_PATH)))
    if path.exists():
        try:
            _service = HybridPriority(MLPriority(path))
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not load priority model %s (%s). Using rules.", path, exc)
            _service = RulePriority()
    else:
        logger.warning("No trained priority model at %s. Using the rule baseline.", path)
        _service = RulePriority()
    logger.info("Priority engine: %s", _service.name)
    return _service


def reset_priority_service() -> None:
    global _service
    _service = None
