"""Module 6: SLA state of a ticket and the periodic check that raises warnings and breach alerts."""
import asyncio
import logging
import os
from datetime import datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from app import config, database
from app.deps import log_action
from app.models import ROLE_ADMIN, Ticket, TicketWorkflow, User, utcnow
from app.services import assignment
from app.services.assignment import STATUS_ESCALATED, aware, notify

logger = logging.getLogger(__name__)


def state(wf: TicketWorkflow | None, now: datetime | None = None) -> str | None:
    """running | at_risk | breached | met | met_late  (None: no SLA for this ticket)."""
    if wf is None:
        return None
    now = now or utcnow()
    due, start = aware(wf.due_at), aware(wf.escalated_at)
    if wf.responded_at is not None:
        return "met" if aware(wf.responded_at) <= due else "met_late"
    if now > due:
        return "breached"
    total = (due - start).total_seconds()
    if total > 0 and (now - start).total_seconds() >= config.SLA_WARN_FRACTION * total:
        return "at_risk"
    return "running"


def minutes_left(wf: TicketWorkflow | None, now: datetime | None = None) -> float | None:
    if wf is None or wf.responded_at is not None:
        return None
    return round((aware(wf.due_at) - (now or utcnow())).total_seconds() / 60, 1)


def _recipients(db: Session, ticket: Ticket) -> list[int]:
    ids = [u for (u,) in db.execute(select(User.id).where(User.role == ROLE_ADMIN))]
    if ticket.assigned_agent_id is not None:
        ids.append(ticket.assigned_agent_id)
    return sorted(set(ids))


def scan(db: Session, now: datetime | None = None) -> dict:
    """Warn at 75 % of the time, alert on breach (once each), and assign waiting tickets."""
    now = now or utcnow()
    warned = breached = 0
    rows = db.execute(
        select(TicketWorkflow, Ticket).join(Ticket, Ticket.id == TicketWorkflow.ticket_id)
        .where(Ticket.status == STATUS_ESCALATED, TicketWorkflow.responded_at.is_(None))
    ).all()
    for wf, ticket in rows:
        s = state(wf, now)
        if s == "breached" and wf.breached_at is None:
            wf.breached_at = now
            db.commit()
            log_action(db, None, "sla_breached", f'{{"ticket_id": {ticket.id}, "priority": "{wf.sla_priority}"}}')
            for uid in _recipients(db, ticket):
                notify(db, uid, "sla_breach", ticket.id, f"SLA BREACHED: ticket #{ticket.id} ({wf.sla_priority}) has had no reply since it was escalated.")
            breached += 1
        elif s == "at_risk" and wf.warned_at is None:
            wf.warned_at = now
            db.commit()
            for uid in _recipients(db, ticket):
                notify(db, uid, "sla_warning", ticket.id, f"SLA at risk: ticket #{ticket.id} ({wf.sla_priority}) has {minutes_left(wf, now)} minutes left for a first reply.")
            warned += 1
    assigned = assignment.assign_pending(db)
    return {"checked": len(rows), "warned": warned, "breached": breached, "assigned": assigned}


async def sla_loop() -> None:
    """Runs inside the server every SMARTRESOLVE_SLA_INTERVAL seconds (default 60; 0 = off): SLA warnings and
    breach alerts, assignment of waiting tickets, and recovery of tickets that were never decided."""
    interval = float(os.getenv("SMARTRESOLVE_SLA_INTERVAL", "60") or 0)
    if interval <= 0:
        return
    while True:
        try:
            await asyncio.to_thread(_scan_once)  # also once right at start-up
        except Exception:  # noqa: BLE001
            logger.exception("SLA scan failed")
        await asyncio.sleep(interval)


def _scan_once() -> None:
    from app.services import pipeline

    db = database.open_session()
    try:
        scan(db)
        if os.getenv("SMARTRESOLVE_PIPELINE", "on").lower() != "off":
            pipeline.recover_stuck(db)  # tickets lost to a restart or crash get decided now
    finally:
        db.close()
