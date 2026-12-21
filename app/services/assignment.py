"""Module 6: categorise an escalated ticket, start its SLA clock and assign it to an agent.

Assignment rule (explicit, so it can be explained in the report):
  1. Candidates are active agents holding fewer open tickets than their capacity.
  2. Agents whose skills include the ticket's category are preferred; if none of them is free,
     any free agent is used.
  3. Among the candidates the agent with the lowest load (open / capacity) wins; ties go to the
     fewer open tickets, then the lower id.
  4. If everybody is at capacity the ticket waits unassigned; it is assigned as soon as someone frees up.
"""
import json
import logging
import threading
from datetime import datetime, timedelta, timezone

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app import config
from app.ai.intents import analyze
from app.deps import log_action
from app.kb import store
from app.models import (
    ROLE_AGENT, AgentProfile, Notification, Ticket, TicketWorkflow, User, utcnow,
)

logger = logging.getLogger(__name__)

_assign_lock = threading.RLock()  # one assignment decision at a time (the SLA loop and requests share this process)

STATUS_ESCALATED = "escalated"
STATUS_RESOLVED = "resolved"
PRIORITY_RANK = {"Critical": 0, "High": 1, "Medium": 2, "Low": 3}


def aware(dt: datetime | None) -> datetime | None:
    """SQLite hands back naive datetimes; everything is stored in UTC."""
    if dt is not None and dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt


def notify(db: Session, user_id: int, kind: str, ticket_id: int | None, text: str) -> None:
    db.add(Notification(user_id=user_id, kind=kind, ticket_id=ticket_id, text=text[:400]))
    db.commit()


def skills_of(profile: AgentProfile | None) -> list[str]:
    if profile is None:
        return []
    try:
        return [str(s) for s in json.loads(profile.skills_json or "[]")]
    except ValueError:
        return []


def categorize(db: Session, ticket: Ticket) -> tuple[str, float | None]:
    """Use explicit requests first, then fall back to the closest KB article."""
    category = analyze(ticket.subject, ticket.description)["category"]
    if category:
        # No retrieval score for rule-based routing.
        return category, None
    from app.ai.rag import min_score

    try:
        hits = store.search(db, f"{ticket.subject}. {ticket.description}", top_k=1)
    except Exception:  # noqa: BLE001
        logger.exception("categorize failed for ticket %s", ticket.id)
        return config.GENERAL_CATEGORY, None
    if not hits:
        return config.GENERAL_CATEGORY, None
    article, score = hits[0]
    if score < min_score() or not article.category:
        return config.GENERAL_CATEGORY, round(score, 4)
    return article.category, round(score, 4)


def sla_minutes(priority: str | None) -> float:
    import os

    scale = float(os.getenv("SMARTRESOLVE_SLA_SCALE", "1") or 1)
    base = config.SLA_FIRST_RESPONSE_MINUTES.get(priority or "Medium", config.SLA_FIRST_RESPONSE_MINUTES["Medium"])
    return base * scale


def loads(db: Session) -> dict[int, int]:
    rows = db.execute(
        select(Ticket.assigned_agent_id, func.count())
        .where(Ticket.status == STATUS_ESCALATED, Ticket.assigned_agent_id.is_not(None))
        .group_by(Ticket.assigned_agent_id)
    ).all()
    return {a: n for a, n in rows}


def agent_table(db: Session) -> list[dict]:
    """Every agent with skills, capacity, active flag and current load."""
    profiles = {p.user_id: p for p in db.scalars(select(AgentProfile))}
    current = loads(db)
    out = []
    for u in db.scalars(select(User).where(User.role == ROLE_AGENT).order_by(User.id)):
        p = profiles.get(u.id)
        out.append({
            "user_id": u.id, "name": u.name, "email": u.email, "skills": skills_of(p),
            "max_open": p.max_open if p else config.DEFAULT_MAX_OPEN,
            "active": bool(p.active) if p else True, "open_tickets": current.get(u.id, 0),
        })
    return out


def choose_agent(db: Session, category: str) -> tuple[User | None, str]:
    table = [a for a in agent_table(db) if a["active"]]
    if not table:
        return None, "no active agent"
    free = [a for a in table if a["open_tickets"] < a["max_open"]]
    if not free:
        return None, "all agents are at capacity"
    wanted = category.strip().lower()
    skilled = [a for a in free if wanted in [s.strip().lower() for s in a["skills"]]]
    pool, why = (skilled, f"skill match '{category}'") if skilled else (free, f"no free agent with skill '{category}'; least loaded")
    best = min(pool, key=lambda a: (a["open_tickets"] / a["max_open"], a["open_tickets"], a["user_id"]))
    return db.get(User, best["user_id"]), f"{why}; load {best['open_tickets']}/{best['max_open']} before this ticket"


def assign(db: Session, ticket: Ticket, agent: User, reason: str, actor_id: int | None = None) -> None:
    wf = db.get(TicketWorkflow, ticket.id)
    previous = ticket.assigned_agent_id
    if previous is not None and previous != agent.id:
        notify(db, previous, "unassigned", ticket.id, f"Ticket #{ticket.id} was reassigned to {agent.name}.")
    ticket.assigned_agent_id = agent.id
    if wf is not None:
        wf.assigned_at = utcnow()
        wf.assignment_reason = reason[:300]
    db.commit()
    log_action(db, actor_id, "ticket_assigned", json.dumps({"ticket_id": ticket.id, "agent_id": agent.id, "reason": reason}))
    notify(db, agent.id, "assigned", ticket.id, f"Ticket #{ticket.id} ({ticket.priority or 'no priority'}) was assigned to you: {ticket.subject}")


def try_assign(db: Session, ticket: Ticket) -> bool:
    with _assign_lock:
        db.refresh(ticket)  # another thread may have decided in the meantime
        if ticket.status != STATUS_ESCALATED or ticket.assigned_agent_id is not None:
            return ticket.assigned_agent_id is not None
        wf = db.get(TicketWorkflow, ticket.id)
        category = wf.category if wf else config.GENERAL_CATEGORY
        agent, reason = choose_agent(db, category)
        if agent is None:
            waiting = f"waiting: {reason}"
            if wf is not None and wf.assignment_reason != waiting:
                wf.assignment_reason = waiting
                db.commit()
            return False
        assign(db, ticket, agent, reason)
        return True


def release_agent_tickets(db: Session, agent_id: int, why: str) -> int:
    """Take every open ticket away from an agent (deactivated, leaving) so it can go to someone else."""
    with _assign_lock:
        tickets = list(db.scalars(select(Ticket).where(Ticket.status == STATUS_ESCALATED, Ticket.assigned_agent_id == agent_id)))
        for t in tickets:
            t.assigned_agent_id = None
            wf = db.get(TicketWorkflow, t.id)
            if wf is not None:
                wf.assignment_reason = f"waiting: {why}"
            notify(db, agent_id, "unassigned", t.id, f"Ticket #{t.id} was taken off you: {why}.")
        db.commit()
        if tickets:
            log_action(db, None, "tickets_released", json.dumps({"agent_id": agent_id, "tickets": [t.id for t in tickets], "why": why}))
        assign_pending(db)
        return len(tickets)


def on_escalated(db: Session, ticket: Ticket) -> None:
    """Called whenever a ticket goes to a human: category, SLA clock, assignment."""
    now = utcnow()
    wf = db.get(TicketWorkflow, ticket.id)
    still_running = wf is not None and wf.responded_at is None and wf.resolved_at is None
    if not still_running:  # first escalation, or a new round after a reply/resolution: (re)start the clock
        category, score = categorize(db, ticket)
        if wf is None:
            wf = TicketWorkflow(ticket_id=ticket.id)
            db.add(wf)
        wf.category, wf.category_score = category, score
        wf.escalated_at, wf.sla_priority = now, ticket.priority or "Medium"
        wf.due_at = now + timedelta(minutes=sla_minutes(ticket.priority))
        wf.responded_at = wf.resolved_at = wf.warned_at = wf.breached_at = None
        db.commit()
        log_action(db, None, "sla_started", json.dumps({"ticket_id": ticket.id, "priority": wf.sla_priority, "due_at": wf.due_at.isoformat(), "category": category}))
    if ticket.assigned_agent_id is not None:  # a reopened ticket keeps its agent, unless that agent left
        row = next((a for a in agent_table(db) if a["user_id"] == ticket.assigned_agent_id), None)
        if row is None or not row["active"]:
            ticket.assigned_agent_id = None
            db.commit()
    if ticket.assigned_agent_id is None:
        try_assign(db, ticket)


def assign_pending(db: Session) -> int:
    """Assign waiting tickets (most urgent, then oldest, first). Returns how many were assigned."""
    waiting = list(db.scalars(select(Ticket).where(Ticket.status == STATUS_ESCALATED, Ticket.assigned_agent_id.is_(None))))
    waiting.sort(key=lambda t: (PRIORITY_RANK.get(t.priority or "Medium", 2), t.id))
    n = 0
    for t in waiting:
        if db.get(TicketWorkflow, t.id) is None:
            # escalated but never routed (routing failed once): give it its category, SLA clock and agent now
            on_escalated(db, t)
            n += t.assigned_agent_id is not None
        elif try_assign(db, t):
            n += 1
    return n
