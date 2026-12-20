import json

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.database import get_db
from app.deps import get_current_user, log_action, require_roles
from app.models import (
    CONFIRMED_NOTE, REOPEN_NOTE, ROLE_ADMIN, ROLE_AGENT, ROLE_CUSTOMER, AuditLog, CsatSurvey, GateDecision,
    Notification, Ticket, TicketMessage, User,
)
from app.schemas import CustomerReplyIn, GateOut, MessageOut, ReopenIn
from app.services.pipeline import STATUS_AI, STATUS_ESCALATED, route_to_human

router = APIRouter(tags=["confidence gate"])


def _visible_ticket(db: Session, user: User, ticket_id: int) -> Ticket:
    ticket = db.get(Ticket, ticket_id)
    # 404 (not 403) for other customers' tickets, so ids are not revealed.
    if ticket is None or (user.role == ROLE_CUSTOMER and ticket.customer_id != user.id):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Ticket not found")
    return ticket


@router.get("/tickets/{ticket_id}/messages", response_model=list[MessageOut])
def messages(ticket_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    _visible_ticket(db, user, ticket_id)
    stmt = select(TicketMessage).where(TicketMessage.ticket_id == ticket_id).order_by(TicketMessage.id)
    return list(db.scalars(stmt))


@router.post("/tickets/{ticket_id}/messages", response_model=MessageOut, status_code=201)
def customer_reply(
    ticket_id: int,
    data: CustomerReplyIn,
    user: User = Depends(require_roles(ROLE_CUSTOMER)),
    db: Session = Depends(get_db),
):
    """Append to the existing conversation without restarting the first-response clock."""
    ticket = _visible_ticket(db, user, ticket_id)
    if ticket.status != STATUS_ESCALATED:
        raise HTTPException(409, "You can reply while a ticket is with support. Reopen it if it was resolved.")
    msg = TicketMessage(ticket_id=ticket_id, author_type="customer", author_id=user.id, text=data.text)
    db.add(msg)
    recipients = ([ticket.assigned_agent_id] if ticket.assigned_agent_id is not None
                  else db.scalars(select(User.id).where(User.role == ROLE_ADMIN)))
    for recipient in recipients:
        db.add(Notification(user_id=recipient, kind="customer_reply", ticket_id=ticket_id,
                            text=f"The customer replied to ticket #{ticket_id}."))
    # Commit the message, notification and audit entry together. Keep reply text in the thread only.
    db.flush()
    log_action(db, user.id, "customer_replied", json.dumps({"ticket_id": ticket_id, "message_id": msg.id}))
    db.refresh(msg)
    return msg


@router.post("/tickets/{ticket_id}/confirm", response_model=MessageOut)
def confirm_solution(
    ticket_id: int,
    user: User = Depends(require_roles(ROLE_CUSTOMER)),
    db: Session = Depends(get_db),
):
    """Acknowledge the current resolution without changing attribution or CSAT."""
    ticket = _visible_ticket(db, user, ticket_id)
    if ticket.status not in (STATUS_AI, "resolved"):
        raise HTTPException(409, "Only answered or resolved tickets can be confirmed.")
    latest = db.scalar(select(TicketMessage).where(
        TicketMessage.ticket_id == ticket_id
    ).order_by(TicketMessage.id.desc()).limit(1))
    if latest and latest.system_event == "confirmed":
        return latest
    msg = TicketMessage(ticket_id=ticket_id, author_type="system", text=CONFIRMED_NOTE)
    db.add(msg)
    db.commit()
    db.refresh(msg)
    log_action(db, user.id, "ticket_confirmed", json.dumps({"ticket_id": ticket_id}))
    return msg


@router.post("/tickets/{ticket_id}/reopen", response_model=MessageOut)
def reopen(
    ticket_id: int,
    data: ReopenIn,
    user: User = Depends(require_roles(ROLE_CUSTOMER)),
    db: Session = Depends(get_db),
):
    """Customer says the answer (the AI's or an agent's) did not solve the problem: the ticket goes to a human."""
    ticket = _visible_ticket(db, user, ticket_id)
    if ticket.status not in (STATUS_AI, "resolved"):
        raise HTTPException(status.HTTP_409_CONFLICT, "Only tickets that were answered or resolved can be reopened.")
    ticket.status = STATUS_ESCALATED
    old_rating = db.get(CsatSurvey, ticket.id)
    if old_rating is not None:  # the rating was for the answer the customer now says did not work
        db.delete(old_rating)
    note = REOPEN_NOTE + (f" Reason: {data.reason.strip()}" if data.reason.strip() else "")
    msg = TicketMessage(ticket_id=ticket.id, author_type="system", text=note)
    db.add(msg)
    db.commit()
    db.refresh(msg)
    log_action(db, user.id, "ticket_reopened", json.dumps({"ticket_id": ticket.id, "reason": data.reason.strip()[:500]}))
    route_to_human(db, ticket)
    return msg


def _latest_decision(db: Session, ticket_id: int) -> GateDecision | None:
    stmt = select(GateDecision).where(GateDecision.ticket_id == ticket_id).order_by(GateDecision.id.desc()).limit(1)
    return db.scalars(stmt).first()


@router.get("/tickets/{ticket_id}/gate", response_model=GateOut)
def gate_decision(
    ticket_id: int,
    _: User = Depends(require_roles(ROLE_AGENT, ROLE_ADMIN)),
    db: Session = Depends(get_db),
):
    """Why the gate decided what it did: score, every signal, threshold, any override."""
    if db.get(Ticket, ticket_id) is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Ticket not found")
    d = _latest_decision(db, ticket_id)
    if d is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No gate decision for this ticket (yet).")
    return GateOut(
        ticket_id=d.ticket_id, decision=d.decision, score=round(d.score, 4), threshold=d.threshold,
        override=d.override, reason=d.reason, signals=json.loads(d.signals_json or "{}"), created_at=d.created_at,
    )


@router.get("/gate/stats")
def gate_stats(_: User = Depends(require_roles(ROLE_AGENT, ROLE_ADMIN)), db: Session = Depends(get_db)):
    """Counts for the report: how many tickets the AI resolved, how many went to humans and why."""
    rows = list(db.scalars(select(GateDecision)))
    total = len(rows)
    auto = sum(r.decision == "auto_resolve" for r in rows)
    overrides: dict[str, int] = {}
    for r in rows:
        if r.override:
            overrides[r.override] = overrides.get(r.override, 0) + 1
    reopened = db.scalar(select(func.count()).select_from(AuditLog).where(AuditLog.action == "ticket_reopened")) or 0
    return {
        "decisions": total,
        "auto_resolved": auto,
        "escalated": total - auto,
        "auto_resolve_rate": round(auto / total, 4) if total else None,
        "average_score": round(sum(r.score for r in rows) / total, 4) if total else None,
        "escalation_overrides": overrides,
        "reopened_by_customers": reopened,
    }
