"""Duplicate / similar ticket detection.

A new ticket is embedded and compared (cosine similarity) with the stored tickets that were
embedded by the same engine. If the best match scores at or above the threshold, the ticket is
flagged as a possible duplicate of that ticket. Nothing is closed or merged automatically: the
flag is a hint for the agent, and every flag is written to the audit log.
"""
import os
from dataclasses import dataclass

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.ai.embeddings import get_embedder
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


def check_and_store(db: Session, ticket: Ticket) -> DuplicateResult:
    """Embed the ticket, look for a near-identical earlier ticket, store vector + verdict."""
    embedder = get_embedder()
    vector = embedder.encode([ticket_text(ticket.subject, ticket.description)])[0]
    threshold = threshold_for(embedder)
    matches = top_matches(db, vector, embedder.name, exclude_id=ticket.id, limit=1, before_id=ticket.id)
    best_id, best_score = matches[0] if matches else (None, None)
    is_dup = best_score is not None and best_score >= threshold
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
