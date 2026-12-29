"""Local, read-only evidence from past support interactions."""
import re
from collections import Counter
from statistics import mean

import numpy as np
from sqlalchemy import func, select

from app.ai.duplicates import MAX_COMPARE, signature
from app.ai.sentiment import LexiconSentiment
from app.models import CsatSurvey, Ticket, TicketEmbedding, TicketMessage


def resolution_examples(db, ticket):
    """Only compare stored vectors. Never load a model on a workspace request."""
    current = db.get(TicketEmbedding, ticket.id)
    if not current:
        return []
    last_reply = (select(func.max(TicketMessage.id)).where(
        TicketMessage.ticket_id == Ticket.id, TicketMessage.author_type == "agent"
    ).correlate(Ticket).scalar_subquery())
    rows = db.execute(
        select(Ticket, TicketEmbedding, TicketMessage, CsatSurvey.rating)
        .select_from(Ticket).join(TicketEmbedding, TicketEmbedding.ticket_id == Ticket.id)
        .join(TicketMessage, TicketMessage.id == last_reply)
        .outerjoin(CsatSurvey, CsatSurvey.ticket_id == Ticket.id)
        .where(Ticket.customer_id == ticket.customer_id, Ticket.status == "resolved",
               Ticket.id != ticket.id, TicketEmbedding.model == current.model,
               TicketEmbedding.dim == current.dim, func.coalesce(CsatSurvey.rating, 5) >= 4)
        .order_by(Ticket.id.desc()).limit(MAX_COMPARE)
    )
    vec = np.frombuffer(current.vector, dtype=np.float32)
    _, destination, intents, state = signature(ticket.subject, ticket.description)
    found = []
    for other, embedding, reply, rating in rows:
        score = float(vec @ np.frombuffer(embedding.vector, dtype=np.float32))
        if score < 0.65:
            continue
        _, place, labels, other_state = signature(other.subject, other.description)
        if state and other_state and state != other_state:
            continue
        if (place and destination and place != destination) or (labels and intents and labels != intents):
            continue
        found.append({"id": other.id, "score": round(min(score, 1), 4),
                      "rating": rating, "reply": reply.text})
    return sorted(found, key=lambda r: (-r["score"], -(r["rating"] or 0), -r["id"]))[:3]


def sentiment_path(ticket, messages):
    """Anchor the timeline to the opening mood shown in the ticket details."""
    engine = LexiconSentiment()
    levels = ["Negative", "Neutral", "Positive"]
    opening = getattr(ticket, "sentiment", None)
    if opening not in levels:
        opening = engine.predict(ticket.subject + ". " + ticket.description)[0]
    labels = [opening]
    for message in messages:
        text = message.text if message.author_type == "customer" else message.reopen_reason
        if text:
            labels.append(engine.predict(text)[0])
    change = levels.index(labels[-1]) - levels.index(labels[0])
    direction = "Improved" if change > 0 else "Worsened" if change < 0 else "Unchanged"
    return {"labels": labels, "direction": direction if len(labels) > 1 else "Opening message only"}


_THEMES = [
    ("Missing steps", r"incomplete|missing|skipped|not enough|more detail|didn.t explain"),
    ("Incorrect answer", r"wrong|incorrect|inaccurate|unrelated|irrelevant"),
    ("Instructions failed", r"failed|doesn.t work|didn.t work|still|not working|cannot|can.t"),
    ("Requested a person", r"human|agent|person|representative"),
]


def feedback_theme(text):
    for label, pattern in _THEMES:
        if re.search(r"\b(?:" + pattern + r")\b", text, re.I):
            return label
    return "Other feedback" if text.strip() else "No comment"


def calibration(samples):
    """Group (score, outcome) pairs. Missing outcomes are excluded from the error."""
    groups = []
    error = 0
    observed = 0
    for low, high, label in [(0, .7, "Below 70%"), (.7, .8, "70 to <80%"),
                             (.8, .9, "80 to <90%"), (.9, 1.01, "90 to 100%")]:
        band = [(s, y) for s, y in samples if low <= s < high]
        known = [(s, y) for s, y in band if y is not None]
        confidence = mean(s for s, _ in known) if known else None
        success = mean(y for _, y in known) if known else None
        if known:
            error += len(known) * abs(confidence - success)
            observed += len(known)
        groups.append({"band": label, "total": len(band), "observed": len(known),
                       "confidence": confidence, "acceptance": success})
    return {"bands": groups, "observed": observed, "total": len(samples),
            "gap": error / observed if observed else None}


def feedback_report(db, auto, surveys):
    """One outcome per AI answer. Stop at the first reopen, before later agent feedback."""
    decisions = {d.ticket_id: d for d in auto}
    ratings = {s.ticket_id: s for s in surveys if s.handled_by is None}
    confirmed, reopened, human = set(), {}, set()
    if decisions:
        messages = db.scalars(select(TicketMessage).where(
            TicketMessage.ticket_id.in_(decisions),
            TicketMessage.author_type.in_(("system", "agent", "ai"))
        ).order_by(TicketMessage.id))
        for m in messages:
            tid = m.ticket_id
            if m.author_type == "ai":
                confirmed.discard(tid)
                human.discard(tid)
                reopened.pop(tid, None)
            elif m.author_type == "agent":
                human.add(tid)
            elif tid in human:
                continue
            elif m.reopen_reason is not None:
                reopened.setdefault(tid, m.reopen_reason)
            elif m.system_event == "confirmed":
                confirmed.add(tid)
    reasons = Counter()
    samples = []
    for tid, decision in decisions.items():
        survey = ratings.get(tid)
        outcome = None
        if tid in reopened:
            outcome = 0
            reasons[feedback_theme(reopened[tid])] += 1
        elif survey and survey.rating <= 2:
            outcome = 0
            reasons[feedback_theme(survey.comment)] += 1
        elif tid in confirmed or (survey and survey.rating >= 4):
            outcome = 1
        samples.append((decision.score, outcome))
    return {**calibration(samples), "reasons": [{"label": k, "count": v} for k, v in reasons.most_common()]}
