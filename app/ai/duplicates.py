"""Duplicate / similar ticket detection.

A new ticket is embedded and compared (cosine similarity) with the stored tickets that were
embedded by the same engine. If the best compatible match scores at or above the threshold, the ticket is
flagged as a possible duplicate of that ticket. Nothing is closed or merged automatically: the
flag is a hint for the agent, and every flag is written to the audit log.
"""
import os
import re
from dataclasses import dataclass

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.ai.embeddings import get_embedder
from app.ai.intents import analyze
from app.ai.payment_context import charge_state, order_refs
from app.ai.priority import prevention_question
from app.config import DUPLICATE_THRESHOLD_EMBEDDING, DUPLICATE_THRESHOLD_HASHING
from app.models import Ticket, TicketEmbedding

MAX_COMPARE = 5000  # newest tickets compared (plenty for a demo-sized system)


def ticket_text(subject: str, description: str) -> str:
    return f"{(subject or '').strip()}. {(description or '').strip()}"


def threshold_for(embedder) -> float:
    env = os.getenv("SMARTRESOLVE_DUPLICATE_THRESHOLD")
    if env:
        return float(env)
    return DUPLICATE_THRESHOLD_HASHING if embedder.kind == "hashing" else DUPLICATE_THRESHOLD_EMBEDDING


@dataclass
class DuplicateResult:
    is_duplicate: bool
    duplicate_of_id: int | None
    score: float | None
    threshold: float
    engine: str

    def to_dict(self) -> dict:
        return {
            "is_duplicate": self.is_duplicate,
            "duplicate_of_id": self.duplicate_of_id,
            "score": None if self.score is None else round(self.score, 4),
            "threshold": self.threshold,
            "engine": self.engine,
        }


def _to_bytes(vec: np.ndarray) -> bytes:
    return np.asarray(vec, dtype=np.float32).tobytes()


def _from_bytes(raw: bytes) -> np.ndarray:
    return np.frombuffer(raw, dtype=np.float32)


def top_matches(
    db: Session, vector: np.ndarray, model: str, exclude_id: int | None, limit: int = 5, before_id: int | None = None
):
    """[(ticket_id, score)] best first, among stored vectors made by the same engine.
    before_id: only compare with earlier tickets (so a ticket is never a duplicate of a later one)."""
    stmt = (
        select(TicketEmbedding.ticket_id, TicketEmbedding.vector, TicketEmbedding.dim)
        .where(TicketEmbedding.model == model)
        .where(TicketEmbedding.ticket_id < before_id if before_id is not None else True)
        .order_by(TicketEmbedding.ticket_id.desc())
        .limit(MAX_COMPARE)
    )
    ids, vectors = [], []
    for ticket_id, raw, dim in db.execute(stmt):
        if ticket_id == exclude_id or dim != len(vector):
            continue
        ids.append(ticket_id)
        vectors.append(_from_bytes(raw))
    if not ids:
        return []
    scores = np.vstack(vectors) @ vector
    order = np.argsort(-scores)[:limit]
    return [(ids[i], float(scores[i])) for i in order]


# Distinct references and destinations are stronger evidence than similar wording.
_DEST = re.compile(
    r"\b(?:ship(?:ping)?|deliver(?:y)?)\s+(?:products?\s+)?to\s+(?:the\s+)?"
    r"((?:(?:new|south|north|united|sri|san|hong)\s+)?[a-z]+)\b", re.I)


def order_references(text):
    return order_refs(text.casefold())


_PREVENTION_LABEL = "Security prevention"


def signature(subject, description):
    text = ticket_text(subject, description).casefold()
    labels = set(analyze(subject, description)["labels"]) - {"Complaint"}
    if prevention_question(text):
        labels.add(_PREVENTION_LABEL)
    destinations = {" ".join(place.split()) for place in _DEST.findall(text)}
    state = charge_state(text) if "Duplicate payment" in labels else None
    return order_references(text), destinations, labels, state


def compatible(left, right):
    # Even an unclassified incident must not inherit a training question's flag.
    if (_PREVENTION_LABEL in left[2]) != (_PREVENTION_LABEL in right[2]):
        return False
    # A missing reference cannot corroborate a specific order in either direction.
    return left[0] == right[0] and all(
        not a or not b or a == b for a, b in zip(left[1:], right[1:])
    )


def duplicate_links(db: Session, tickets: list[Ticket]) -> dict[int, tuple[int, float]]:
    """Filter older stored flags against current rules without rewriting audit history."""
    current = {t.id: t for t in tickets}
    if not current:
        return {}
    stmt = (
        select(TicketEmbedding.ticket_id, TicketEmbedding.duplicate_score, Ticket)
        .select_from(TicketEmbedding).join(Ticket, Ticket.id == TicketEmbedding.duplicate_of_id)
        .where(TicketEmbedding.ticket_id.in_(current))
    )
    links = {}
    for tid, score, other in db.execute(stmt):
        ticket = current[tid]
        if compatible(signature(ticket.subject, ticket.description), signature(other.subject, other.description)):
            links[tid] = (other.id, score)
    return links


def check_and_store(db: Session, ticket: Ticket) -> DuplicateResult:
    """Embed the ticket, look for a near-identical earlier ticket, store vector + verdict."""
    embedder = get_embedder()
    vector = embedder.encode([ticket_text(ticket.subject, ticket.description)])[0]
    threshold = threshold_for(embedder)
    matches = top_matches(db, vector, embedder.name, exclude_id=ticket.id, limit=50, before_id=ticket.id)
    candidates = [tid for tid, score in matches if score >= threshold]
    best_id, best_score = None, matches[0][1] if matches else None
    if candidates:
        current = signature(ticket.subject, ticket.description)
        by_id = {t.id: t for t in db.scalars(select(Ticket).where(Ticket.id.in_(candidates)))}
        for tid, score in matches:
            other = by_id.get(tid)
            if other and compatible(current, signature(other.subject, other.description)):
                best_id, best_score = tid, score
                break
    is_dup = best_id is not None
    record = db.get(TicketEmbedding, ticket.id)
    if record is None:
        record = TicketEmbedding(ticket_id=ticket.id)
        db.add(record)
    record.model = embedder.name
    record.dim = int(len(vector))
    record.vector = _to_bytes(vector)
    record.duplicate_of_id = best_id if is_dup else None
    record.duplicate_score = best_score if is_dup else None
    db.commit()
    return DuplicateResult(is_dup, record.duplicate_of_id, best_score, threshold, embedder.name)


def similar_to_ticket(db: Session, ticket: Ticket, limit: int = 5):
    """Most similar other tickets, for the agent's 'similar tickets' panel."""
    embedder = get_embedder()
    record = db.get(TicketEmbedding, ticket.id)
    if record is not None and record.model == embedder.name:
        vector = _from_bytes(record.vector)
    else:
        vector = embedder.encode([ticket_text(ticket.subject, ticket.description)])[0]
    return top_matches(db, vector, embedder.name, exclude_id=ticket.id, limit=limit)
