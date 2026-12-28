"""The confidence gate: ONE explicit rule that decides auto-resolve or escalate to a human.

  score = 0.45*retrieval + 0.10*classifier + 0.45*grounding - 0.15*sentiment_confidence (if Negative)

  retrieval  : similarity of the best knowledge-base article, scaled to 0..1
  classifier : the priority model's confidence
  grounding  : share of reply sentences supported by the articles (see grounding.py)

Safety overrides come first and always escalate: no usable draft, a final priority in
GATE_ALWAYS_ESCALATE (Critical), or any reply sentence the knowledge base does not support
(grounding below GATE_MIN_GROUNDING). Known incomplete and follow-up cases also go to staff.
Otherwise score >= threshold -> auto-resolve, else escalate.
Every decision keeps all inputs, weights and the reason, so it can be audited and the threshold tuned.
"""
import os
import re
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

REFUND_PROMISE = re.compile(
    r"\b(?:will|'ll|’ll|guarantee[ds]?)\b[^.!?\n]{0,90}\b(?:refund(?:ed)?|reimburse(?:d)?|money back)\b"
    r"|\b(?:refund|reimbursement)\s+(?:will|is guaranteed|has been approved)\b", re.I,
)


def review_reason(reply: str, article: str) -> tuple[str, str] | None:
    """Conservative checks for known omissions. Grounding alone checks only claims made."""
    text = " ".join(reply.lower().split())
    source = " ".join(article.lower().split())
    if re.search(r"\b(?:please |could you |can you |kindly )?(?:confirm|tell us|let us know|specify|clarify)"
                 r"\s+(?:whether|which|if|when|what)\b|\b(?:what is|what['’]s|could you share)"
                 r"\s+(?:your|the)\s+(?:order (?:id|reference|number)|tracking number)\b", text):
        return "follow_up", "The customer needs to provide more information before resolution."
    if re.search(r"\b(?:your |the )?(?:refund|cancellation|return|exchange) "
                 r"(?:has been|was|is) (?:approved|issued|processed|completed|confirmed)\b", text):
        return "follow_up", "Staff must verify the reported outcome before closing the case."
    if REFUND_PROMISE.search(text):
        return "follow_up", "A person must check refund eligibility before confirming a refund."
    if re.search(r"\b(?:reply (?:with|to us)|respond with|contact (?:our )?support|"
                 r"(?:send|provide|share|submit) (?:us |me )?(?:with )?(?:your|the) "
                 r"(?:order|card|last|account|email|receipt|screenshot|details|information)|"
                 r"(?:i|we|our (?:billing|support) team) will (?:issue|verify|review|investigate|refund))\b", text):
        return "follow_up", "The reply requires follow-up. A person should keep the ticket open."
    if "verification code" in source and "new address" in source:
        entry = re.search(r"\b(?:enter|type|input|add)\b.{0,35}\b(?:email|address)\b", text)
        verify = re.search(r"\b(?:confirm|verify|verification)\b", text)
        if not (entry and verify and re.search(r"\bcode\b", text)):
            return "incomplete", "The reply may omit entering or verifying the new address."
    if "authorization hold" in source and "both charges" in source:
        return "follow_up", "A person should check the charge status before closing a billing dispute."
    window = re.search(r"refunds can be requested within (\d+ days)", source)
    if window and window[1] not in text:
        return "incomplete", "The refund request deadline is missing from the reply."
    return None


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
    reply: str = "",
    primary_article: str = "",
    multiple_requests: bool = False,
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
    if multiple_requests:
        return GateDecision(ESCALATE, score, thr, "multiple_requests",
                            "Several requests need review before this ticket can be closed.", signals)
    review = review_reason(reply, primary_article)
    if review:
        override, reason = review
        return GateDecision(ESCALATE, score, thr, override, reason, signals)
    if score >= thr:
        return GateDecision(AUTO_RESOLVE, score, thr, "", f"Score {score:.2f} reached the threshold {thr:.2f}.", signals)
    return GateDecision(ESCALATE, score, thr, "", f"Score {score:.2f} is below the threshold {thr:.2f}.", signals)
