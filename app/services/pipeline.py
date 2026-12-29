"""After a ticket is saved and triaged: draft a reply, run the confidence gate, act on the decision.

Runs in the background (the customer does not wait for the local model). Any failure escalates the
ticket to a human; a ticket is never lost and never left unexplained.
"""
import json
import logging
import re
from datetime import timedelta

from sqlalchemy import select, update

from app import config, database
from app.ai.intents import analyze
from app.ai import gate
from app.ai.embeddings import get_embedder
from app.ai.grounding import groundedness
from app.ai.llm import LLMUnavailable
from app.ai.rag import draft_reply
from app.ai.triage import TriageResult, triage_ticket
from app.deps import log_action
from app.ai.duplicates import duplicate_links
from app.models import HUMAN_NOTE, GateDecision, ReplyDraft, Ticket, TicketMessage, utcnow

logger = logging.getLogger(__name__)
CLOSE_SESSION = True  # tests keep their shared session open
# Internal source markers the model may leave in a reply: [KB-3], [KB-1, KB-2], (KB-3), [KB 3] ...
_CITE = re.compile(r"\s*[\[(]\s*KB[-\s]?\d+(?:\s*[,;]\s*(?:KB[-\s]?)?\d+)*\s*[\])]", re.IGNORECASE)

STATUS_OPEN = "open"
STATUS_PROCESSING = "processing"  # claimed by one worker; stops two workers deciding the same ticket
STATUS_AI = "resolved_by_ai"
STATUS_ESCALATED = "escalated"


def customer_text(text: str) -> str:
    """The reply as the customer sees it: without internal [KB-n] markers."""
    return _CITE.sub("", text).strip()


def process_ticket(ticket_id: int, initial: TriageResult | None = None) -> None:
    db = database.open_session()
    try:
        try:
            _process(db, ticket_id, initial)
        except Exception as exc:  # noqa: BLE001  (never lose a ticket)
            logger.exception("Pipeline failed for ticket %s", ticket_id)
            db.rollback()
            _record_failure(db, ticket_id, str(exc))
    finally:
        if CLOSE_SESSION:
            db.close()


def _record_failure(db, ticket_id: int, error: str) -> None:
    ticket = db.get(Ticket, ticket_id)
    if ticket is None or ticket.status not in (STATUS_OPEN, STATUS_PROCESSING):
        return
    d = gate.GateDecision(gate.ESCALATE, 0.0, gate.threshold(), "pipeline_error", f"Pipeline error: {error[:200]}")
    _apply(db, ticket, d, None)


def _apply(db, ticket: Ticket, d: gate.GateDecision, draft_row: ReplyDraft | None) -> None:
    db.refresh(ticket)
    if ticket.status not in (STATUS_OPEN, STATUS_PROCESSING):
        return  # somebody else already decided this ticket; never decide twice
    db.add(GateDecision(
        ticket_id=ticket.id, decision=d.decision, score=d.score, threshold=d.threshold, override=d.override,
        reason=d.reason[:400], signals_json=json.dumps(d.signals), draft_id=draft_row.id if draft_row else None,
    ))
    if d.decision == gate.AUTO_RESOLVE and draft_row is not None:
        ticket.status = STATUS_AI
        db.add(TicketMessage(ticket_id=ticket.id, author_type="ai", text=customer_text(draft_row.text)))
    else:
        ticket.status = STATUS_ESCALATED
        db.add(TicketMessage(ticket_id=ticket.id, author_type="system", text=HUMAN_NOTE))
    db.commit()
    log_action(db, None, "gate_decision", json.dumps({"ticket_id": ticket.id, **d.to_dict()}))
    from app.services.events import notify_customer

    if ticket.status == STATUS_ESCALATED:
        notify_customer(db, ticket, "escalated", f"Ticket #{ticket.id} was sent to support.")
        route_to_human(db, ticket)
    else:
        notify_customer(db, ticket, "ai_resolved", f"Ticket #{ticket.id} was answered by the AI assistant. Please check the reply and rate it, or press Not solved.")


def route_to_human(db, ticket: Ticket) -> None:
    """Module 6: category, SLA clock and auto-assignment. A failure here never undoes the decision."""
    from app.services import assignment

    try:
        assignment.on_escalated(db, ticket)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Routing failed for ticket %s", ticket.id)
        db.rollback()
        log_action(db, None, "routing_failed", f"ticket_id={ticket.id} error={str(exc)[:200]}")


def _claim(db, ticket_id: int) -> Ticket | None:
    """Atomically move open -> processing. Returns None if another worker already took the ticket."""
    result = db.execute(
        update(Ticket).where(Ticket.id == ticket_id, Ticket.status == STATUS_OPEN)
        .values(status=STATUS_PROCESSING).execution_options(synchronize_session=False)
    )
    db.commit()
    if result.rowcount != 1:
        return None
    ticket = db.get(Ticket, ticket_id)
    db.refresh(ticket)
    return ticket


def recover_stuck(db, minutes: float | None = None) -> int:
    """Pick up tickets that were never decided (server restarted or crashed while they were queued or
    being processed). Returns how many were processed."""
    from app.services.assignment import aware

    cutoff = utcnow() - timedelta(minutes=config.STUCK_TICKET_MINUTES if minutes is None else minutes)
    rows = db.scalars(select(Ticket).where(Ticket.status.in_((STATUS_OPEN, STATUS_PROCESSING)))).all()
    stuck = [t.id for t in rows if aware(t.created_at) < cutoff]
    for tid in stuck:
        db.execute(update(Ticket).where(Ticket.id == tid, Ticket.status == STATUS_PROCESSING)
                   .values(status=STATUS_OPEN).execution_options(synchronize_session=False))
        db.commit()
        logger.warning("Recovering stuck ticket %s", tid)
        process_ticket(tid)
    return len(stuck)


def _process(db, ticket_id: int, initial: TriageResult | None = None) -> None:
    ticket = _claim(db, ticket_id)
    if ticket is None:
        return  # already handled or being handled (or gone): running twice must not decide twice
    # Only the immediate in-process task receives the original prediction.
    # Recovery and failed submissions still retry inference from the database.
    triage = initial or triage_ticket(ticket.subject, ticket.description)
    if ticket.priority is None:  # triage failed when the ticket was created: keep the result now
        ticket.priority, ticket.sentiment = triage.final_priority, ticket.sentiment or triage.sentiment
        db.commit()
    priority = ticket.priority or triage.final_priority
    multiple = analyze(ticket.subject, ticket.description)["multiple"]
    mandatory = priority in config.GATE_ALWAYS_ESCALATE or multiple
    if mandatory:
        # Start assignment and the SLA clock before slow local generation.
        critical = priority in config.GATE_ALWAYS_ESCALATE
        decision = gate.GateDecision(
            gate.ESCALATE, 0.0, gate.threshold(), "priority" if critical else "multiple_requests",
            f"{priority} tickets always go to a human." if critical else "Several requests need review by a person.",
            {"score_skipped": True, "final_priority": priority, "multiple_requests": multiple},
        )
        _apply(db, ticket, decision, None)
        db.refresh(ticket)
        if ticket.status != STATUS_ESCALATED:
            return
    duplicate = False if mandatory else bool(duplicate_links(db, [ticket]))

    draft, draft_row, grounding_score, details = None, None, 0.0, []
    try:
        draft = draft_reply(db, ticket.subject, ticket.description)
    except LLMUnavailable as exc:
        if mandatory:
            return  # The handoff already succeeded.
        d = gate.decide(
            top_score=None, embedder_kind=get_embedder().kind, priority_confidence=triage.priority_confidence,
            final_priority=ticket.priority or triage.final_priority, sentiment=triage.raw_sentiment,
            sentiment_confidence=triage.raw_sentiment_confidence, grounding=0.0, has_draft=False,
            draft_reason=f"AI unavailable: {exc}", possible_duplicate=duplicate,
        )
        d.override = "ai_unavailable"
        _apply(db, ticket, d, None)
        return

    articles = []
    if draft.text:  # keep every draft, so an agent can start from it
        if mandatory:
            db.refresh(ticket)
            if ticket.status != STATUS_ESCALATED or db.scalar(select(TicketMessage.id).where(
                TicketMessage.ticket_id == ticket.id, TicketMessage.author_type.in_(("customer", "agent"))
            ).limit(1)):
                return
        draft_row = ReplyDraft(
            ticket_id=ticket.id, text=draft.text, no_answer=int(draft.no_answer), reason=draft.reason,
            sources_json=draft.sources_json(), top_score=draft.top_score, llm_model=draft.llm_model,
            seconds=draft.seconds, created_by=None,
        )
        db.add(draft_row)
        db.commit()
        if mandatory:
            return
        db.refresh(draft_row)
        given_ids = [s["id"] for s in draft.sources]
        articles = [a for a in (store_get(db, i) for i in given_ids) if a is not None]
        grounding_score, details = groundedness(
            draft.text, articles, get_embedder(), ticket_text=f"{ticket.subject} {ticket.description}"
        )

    if mandatory:
        return
    d = gate.decide(
        top_score=draft.top_score, embedder_kind=get_embedder().kind,
        priority_confidence=triage.priority_confidence, final_priority=ticket.priority or triage.final_priority,
        sentiment=triage.raw_sentiment, sentiment_confidence=triage.raw_sentiment_confidence,
        grounding=grounding_score, has_draft=bool(draft.text and not draft.no_answer),
        draft_reason=draft.reason, possible_duplicate=duplicate,
        multiple_requests=multiple,
        reply=draft.text, primary_article=articles[0].content if articles else "",
    )
    d.signals["sentence_support"] = details
    d.signals["sources"] = draft.sources
    _apply(db, ticket, d, draft_row)


def store_get(db, article_id: int):
    from app.models import KBArticle

    return db.get(KBArticle, article_id)
