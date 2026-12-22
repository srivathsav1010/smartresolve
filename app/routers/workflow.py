"""Module 6 endpoints: agents (skills/capacity), manual assignment, agent replies, SLA overview, notifications."""
import json

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.database import get_db
from app.deps import get_current_user, log_action, require_roles
from app.models import (
    ROLE_ADMIN, ROLE_AGENT, AgentProfile, Notification, Ticket, TicketMessage, TicketWorkflow, User, utcnow,
)
from app.schemas import AgentIn, AgentOut, AgentReplyIn, AssignIn, MessageOut, NotificationOut
from app.services import assignment, sla
from app.services.copilot import sensitive_reply
from app.services.assignment import STATUS_ESCALATED, STATUS_RESOLVED

router = APIRouter(tags=["assignment and SLA"])


# ---------- agents ----------
@router.get("/admin/agents", response_model=list[AgentOut])
def list_agents(_: User = Depends(require_roles(ROLE_ADMIN)), db: Session = Depends(get_db)):
    return assignment.agent_table(db)


@router.put("/admin/agents/{user_id}", response_model=AgentOut)
def set_agent(user_id: int, data: AgentIn, admin: User = Depends(require_roles(ROLE_ADMIN)), db: Session = Depends(get_db)):
    user = db.get(User, user_id)
    if user is None or user.role != ROLE_AGENT:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Agent not found")
    profile = db.get(AgentProfile, user_id)
    if profile is None:
        profile = AgentProfile(user_id=user_id)
        db.add(profile)
    profile.skills_json = json.dumps(sorted({s.strip() for s in data.skills if s.strip()}))
    was_active = bool(profile.active) if profile.active is not None else True
    profile.max_open, profile.active = data.max_open, int(data.active)
    db.commit()
    log_action(db, admin.id, "agent_profile_updated", json.dumps({"agent_id": user_id, **data.model_dump()}))
    if was_active and not data.active:
        assignment.release_agent_tickets(db, user_id, "the agent was deactivated")
    else:
        assignment.assign_pending(db)  # more capacity or new skills may free waiting tickets
    return next(a for a in assignment.agent_table(db) if a["user_id"] == user_id)


# ---------- assignment ----------
def _escalated_ticket(db: Session, ticket_id: int) -> Ticket:
    ticket = db.get(Ticket, ticket_id)
    if ticket is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Ticket not found")
    if ticket.status != STATUS_ESCALATED:
        raise HTTPException(status.HTTP_409_CONFLICT, "Only tickets waiting for a human can be handled here.")
    return ticket


@router.post("/tickets/{ticket_id}/assign")
def assign_manually(ticket_id: int, data: AssignIn, admin: User = Depends(require_roles(ROLE_ADMIN)), db: Session = Depends(get_db)):
    ticket = _escalated_ticket(db, ticket_id)
    agent = db.get(User, data.agent_id)
    if agent is None or agent.role != ROLE_AGENT:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Agent not found")
    row = next((a for a in assignment.agent_table(db) if a["user_id"] == agent.id), None)
    if row and not row["active"]:
        raise HTTPException(status.HTTP_409_CONFLICT, f"{agent.name} is not active. Activate the agent first.")
    if row and ticket.assigned_agent_id != agent.id and row["open_tickets"] >= row["max_open"] and not data.force:
        raise HTTPException(status.HTTP_409_CONFLICT, f"{agent.name} already has {row['open_tickets']} of {row['max_open']} tickets. Raise the capacity first, or confirm to assign anyway.")
    assignment.assign(db, ticket, agent, f"manual assignment by {admin.name}", actor_id=admin.id)
    assignment.assign_pending(db)  # the previous agent may now have room for a waiting ticket
    return {"ticket_id": ticket.id, "assigned_agent_id": agent.id}


# ---------- agent reply (stops the SLA clock) ----------
@router.post("/tickets/{ticket_id}/reply", response_model=MessageOut)
def agent_reply(
    ticket_id: int,
    data: AgentReplyIn,
    user: User = Depends(require_roles(ROLE_AGENT, ROLE_ADMIN)),
    db: Session = Depends(get_db),
):
    ticket = _escalated_ticket(db, ticket_id)
    if user.role == ROLE_AGENT and ticket.assigned_agent_id != user.id:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "This ticket is not assigned to you.")
    if sensitive_reply(data.text):
        raise HTTPException(422, "Remove sensitive values or requests for credentials, codes or full card numbers before sending.")
    msg = TicketMessage(ticket_id=ticket.id, author_type="agent", author_id=user.id, text=data.text.strip())
    db.add(msg)
    wf = db.get(TicketWorkflow, ticket.id)
    now = utcnow()
    if wf is not None and wf.responded_at is None:
        wf.responded_at = now
    if data.resolve:
        ticket.status = STATUS_RESOLVED
        if wf is not None:
            wf.resolved_at = now
    db.commit()
    db.refresh(msg)
    log_action(db, user.id, "agent_replied", json.dumps({"ticket_id": ticket.id, "resolved": data.resolve, "sla": sla.state(wf)}))
    from app.services.events import notify_customer

    if data.resolve:
        notify_customer(db, ticket, "resolved", f"Ticket #{ticket.id} was resolved by a support agent. Please rate your experience.")
        assignment.assign_pending(db)  # this agent has room again
    else:
        notify_customer(db, ticket, "agent_reply", f"A support agent replied to ticket #{ticket.id}.")
    return msg


# ---------- SLA ----------
@router.get("/sla/overview")
def sla_overview(_: User = Depends(require_roles(ROLE_AGENT, ROLE_ADMIN)), db: Session = Depends(get_db)):
    """Counts by SLA state, and the tickets that are breached or at risk right now."""
    counts: dict[str, int] = {}
    urgent = []
    for wf, ticket in db.execute(select(TicketWorkflow, Ticket).join(Ticket, Ticket.id == TicketWorkflow.ticket_id)).all():
        s = sla.state(wf)
        counts[s] = counts.get(s, 0) + 1
        if s in ("breached", "at_risk") and ticket.status == STATUS_ESCALATED:
            urgent.append({"ticket_id": ticket.id, "subject": ticket.subject, "priority": wf.sla_priority, "state": s,
                           "minutes_left": sla.minutes_left(wf), "assigned_agent_id": ticket.assigned_agent_id})
    waiting = db.scalar(select(func.count()).select_from(Ticket).where(
        Ticket.status == STATUS_ESCALATED, Ticket.assigned_agent_id.is_(None))) or 0
    return {"states": counts, "needs_attention": urgent, "unassigned_waiting": waiting}


@router.post("/admin/sla/scan")
def run_scan(_: User = Depends(require_roles(ROLE_ADMIN)), db: Session = Depends(get_db)):
    """Run the SLA check now (the server also runs it every minute)."""
    return sla.scan(db)


# ---------- notifications ----------
@router.get("/notifications", response_model=list[NotificationOut])
def my_notifications(unread_only: bool = False, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    q = select(Notification).where(Notification.user_id == user.id)
    if unread_only:
        q = q.where(Notification.read_at.is_(None))
    return list(db.scalars(q.order_by(Notification.id.desc()).limit(50)))


@router.post("/notifications/read-all")
def read_all(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    n = 0
    for note in db.scalars(select(Notification).where(Notification.user_id == user.id, Notification.read_at.is_(None))):
        note.read_at = utcnow()
        n += 1
    db.commit()
    return {"marked": n}


@router.post("/notifications/{notification_id}/read", response_model=NotificationOut)
def mark_read(notification_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    note = db.get(Notification, notification_id)
    if note is None or note.user_id != user.id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Notification not found")
    if note.read_at is None:
        note.read_at = utcnow()
        db.commit()
    return note
