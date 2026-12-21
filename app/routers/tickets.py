import json
import os

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.ai.duplicates import check_and_store, similar_to_ticket
from app.ai.triage import triage_ticket
from app.database import get_db
from app.deps import get_current_user, log_action, require_roles
from app.models import ROLE_ADMIN, ROLE_AGENT, ROLE_CUSTOMER, Ticket, TicketEmbedding, TicketTag, TicketWorkflow, User
from app.schemas import SimilarOut, TicketIn, TicketOut
from app.services import pipeline, sla

router = APIRouter(prefix="/tickets", tags=["tickets"])


def serialize(tickets: list[Ticket], user: User, db: Session) -> list[TicketOut]:
    """Ticket output. Duplicate flags, assignments and SLA are for staff only; a customer sees his own
    tickets with status, priority and sentiment."""
    ids = [t.id for t in tickets]
    records = {}
    if ids:
        for rec in db.scalars(select(TicketEmbedding).where(TicketEmbedding.ticket_id.in_(ids))):
            records[rec.ticket_id] = rec
    staff = user.role in (ROLE_AGENT, ROLE_ADMIN)
    workflows, names = {}, {}
    tags = {}
    if staff and ids:
        for row in db.scalars(select(TicketTag).where(TicketTag.ticket_id.in_(ids)).order_by(TicketTag.tag)):
            tags.setdefault(row.ticket_id, []).append(row.tag)
        for wf in db.scalars(select(TicketWorkflow).where(TicketWorkflow.ticket_id.in_(ids))):
            workflows[wf.ticket_id] = wf
        agent_ids = {t.assigned_agent_id for t in tickets if t.assigned_agent_id}
        if agent_ids:
            names = {u.id: u.name for u in db.scalars(select(User).where(User.id.in_(agent_ids)))}
    out = []
    for t in tickets:
        item = TicketOut.model_validate(t)
        item.tags = tags.get(t.id, [])
        if not staff:
            item.assigned_agent_id = None  # staff-only
        rec = records.get(t.id)
        # Duplicate information is for staff only: it is computed across ALL customers, so showing it
        # to a customer would reveal that somebody else wrote something similar.
        if staff and rec is not None and rec.duplicate_of_id is not None:
            item.possible_duplicate = True
            item.duplicate_of_id = rec.duplicate_of_id
            item.duplicate_score = round(rec.duplicate_score, 4)
        wf = workflows.get(t.id)
        if staff and wf is not None:
            item.category, item.assignment_reason = wf.category, wf.assignment_reason
            item.sla_state, item.sla_due_at = sla.state(wf), sla.aware(wf.due_at)
            item.sla_minutes_left = sla.minutes_left(wf)
        if staff and t.assigned_agent_id:
            item.assigned_agent_name = names.get(t.assigned_agent_id)
        out.append(item)
    return out


@router.post("", response_model=TicketOut, status_code=status.HTTP_201_CREATED)
def create_ticket(
    data: TicketIn,
    background_tasks: BackgroundTasks,
    user: User = Depends(require_roles(ROLE_CUSTOMER)),
    db: Session = Depends(get_db),
):
    """Customers submit tickets. The ticket is saved first, then the AI classifies it.
    If the AI step fails, the ticket still exists (unclassified) and the failure is logged."""
    ticket = Ticket(
        customer_id=user.id,
        subject=data.subject.strip(),
        description=data.description.strip(),
    )
    db.add(ticket)
    db.commit()
    db.refresh(ticket)
    log_action(db, user.id, "ticket_created", f"ticket_id={ticket.id}")

    try:
        result = triage_ticket(ticket.subject, ticket.description)
        ticket.priority = result.final_priority
        ticket.sentiment = result.sentiment
        db.commit()
        log_action(db, user.id, "ticket_triaged", json.dumps({"ticket_id": ticket.id, **result.to_dict()}))
    except Exception as exc:  # noqa: BLE001  (a broken AI step must never lose a ticket)
        db.rollback()
        log_action(db, user.id, "triage_failed", f"ticket_id={ticket.id} error={str(exc)[:200]}")

    # Module 3: duplicate check. Also guarded: it can never lose the ticket.
    try:
        dup = check_and_store(db, ticket)
        if dup.is_duplicate:
            log_action(db, user.id, "duplicate_detected", json.dumps({"ticket_id": ticket.id, **dup.to_dict()}))
    except Exception as exc:  # noqa: BLE001
        db.rollback()
        log_action(db, user.id, "duplicate_check_failed", f"ticket_id={ticket.id} error={str(exc)[:200]}")
    # Module 5: draft a reply and run the confidence gate in the background (can be switched off).
    if os.getenv("SMARTRESOLVE_PIPELINE", "on").lower() != "off":
        background_tasks.add_task(pipeline.process_ticket, ticket.id)
    db.refresh(ticket)
    return serialize([ticket], user, db)[0]


@router.get("/mine", response_model=list[TicketOut])
def my_tickets(
    user: User = Depends(require_roles(ROLE_CUSTOMER)),
    db: Session = Depends(get_db),
):
    stmt = select(Ticket).where(Ticket.customer_id == user.id).order_by(Ticket.id.desc())
    return serialize(list(db.scalars(stmt)), user, db)


@router.get("", response_model=list[TicketOut])
def all_tickets(
    user: User = Depends(require_roles(ROLE_AGENT, ROLE_ADMIN)),
    db: Session = Depends(get_db),
):
    return serialize(list(db.scalars(select(Ticket).order_by(Ticket.id.desc()))), user, db)


@router.get("/{ticket_id}/similar", response_model=list[SimilarOut])
def similar_tickets(
    ticket_id: int,
    _: User = Depends(require_roles(ROLE_AGENT, ROLE_ADMIN)),
    db: Session = Depends(get_db),
):
    """Agent tool: the most similar earlier or later tickets, with similarity scores."""
    ticket = db.get(Ticket, ticket_id)
    if ticket is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Ticket not found")
    result = []
    for other_id, score in similar_to_ticket(db, ticket):
        other = db.get(Ticket, other_id)
        if other is not None:
            result.append(
                SimilarOut(
                    ticket_id=other.id, subject=other.subject, status=other.status,
                    priority=other.priority, score=round(score, 4),
                )
            )
    return result


@router.get("/{ticket_id}", response_model=TicketOut)
def get_ticket(
    ticket_id: int,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    ticket = db.get(Ticket, ticket_id)
    # Return 404 (not 403) for other customers' tickets so ticket ids are not revealed.
    if ticket is None or (user.role == ROLE_CUSTOMER and ticket.customer_id != user.id):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Ticket not found")
    return serialize([ticket], user, db)[0]
