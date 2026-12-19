"""The confidence gate: ONE explicit rule that decides auto-resolve or escalate to a human.

  score = 0.45*retrieval + 0.10*classifier + 0.45*grounding - 0.15*sentiment_confidence (if Negative)

  retrieval  : similarity of the best knowledge-base article, scaled to 0..1
  classifier : the priority model's confidence
  grounding  : share of reply sentences supported by the articles (see grounding.py)

Safety overrides come first and always escalate: no usable draft, a final priority in
GATE_ALWAYS_ESCALATE (Critical), or any reply sentence the knowledge base does not support
(grounding below GATE_MIN_GROUNDING). Otherwise score >= threshold -> auto-resolve, else escalate.
Every decision keeps all inputs, weights and the reason, so it can be audited and the threshold tuned.
"""
import os
from dataclasses import dataclass, field

from app.config import (
    GATE_ALWAYS_ESCALATE,
    GATE_MIN_GROUNDING,
    GATE_NEGATIVE_PENALTY,
    GATE_THRESHOLD,
    GATE_WEIGHTS,
    RETRIEVAL_REFERENCE_EMBEDDING,
    RETRIEVAL_REFERENCE_HASHING,
)

AUTO_RESOLVE = "auto_resolve"
ESCALATE = "escalate"


def threshold() -> float:
    return float(os.getenv("SMARTRESOLVE_GATE_THRESHOLD", GATE_THRESHOLD))


def clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


@dataclass
class GateDecision:
    decision: str
    score: float
    threshold: float
    override: str = ""
    reason: str = ""
    signals: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "decision": self.decision, "score": round(self.score, 4), "threshold": self.threshold,
            "override": self.override, "reason": self.reason, "signals": self.signals,
        }


def decide(
    *,
    top_score: float | None,
    embedder_kind: str,
    priority_confidence: float,
    final_priority: str,
    sentiment: str,
    sentiment_confidence: float,
    grounding: float,
    has_draft: bool,
    draft_reason: str = "",
    possible_duplicate: bool = False,
) -> GateDecision:
    ref = RETRIEVAL_REFERENCE_HASHING if embedder_kind == "hashing" else RETRIEVAL_REFERENCE_EMBEDDING
    retrieval = clamp01((top_score or 0.0) / ref)
    classifier = clamp01(priority_confidence)
    penalty = GATE_NEGATIVE_PENALTY * clamp01(sentiment_confidence) if sentiment == "Negative" else 0.0
    base = (
        GATE_WEIGHTS["retrieval"] * retrieval
        + GATE_WEIGHTS["classifier"] * classifier
        + GATE_WEIGHTS["grounding"] * clamp01(grounding)
    )
    score = max(0.0, base - penalty)
    thr = threshold()
    signals = {
        "retrieval": round(retrieval, 4), "top_similarity": None if top_score is None else round(top_score, 4),
        "classifier": round(classifier, 4), "grounding": round(clamp01(grounding), 4),
        "sentiment": sentiment, "sentiment_penalty": round(penalty, 4),
        "final_priority": final_priority, "weights": GATE_WEIGHTS, "possible_duplicate": possible_duplicate,
    }
    if not has_draft:
        return GateDecision(ESCALATE, score, thr, "no_draft", draft_reason or "No grounded draft reply.", signals)
    if final_priority in GATE_ALWAYS_ESCALATE:
        return GateDecision(ESCALATE, score, thr, "priority", f"{final_priority} tickets always go to a human.", signals)
    if clamp01(grounding) < GATE_MIN_GROUNDING:
        return GateDecision(ESCALATE, score, thr, "ungrounded",
                            f"Only {clamp01(grounding):.0%} of the reply is supported by the knowledge base.", signals)
    if score >= thr:
        return GateDecision(AUTO_RESOLVE, score, thr, "", f"Score {score:.2f} reached the threshold {thr:.2f}.", signals)
    return GateDecision(ESCALATE, score, thr, "", f"Score {score:.2f} is below the threshold {thr:.2f}.", signals)
