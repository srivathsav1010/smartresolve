"""Restart the first-response clock of every escalated ticket nobody has answered yet (demo data only):
  python -m app.sla_reset
Old test tickets show as thousands of minutes overdue; this gives them a fresh deadline from now, by priority.
It changes nothing else. Do not use it on real data: it hides genuine breaches."""
from datetime import timedelta

from sqlalchemy import select

from app.database import SessionLocal, init_db
from app.models import Ticket, TicketWorkflow, utcnow
from app.services.assignment import STATUS_ESCALATED, sla_minutes


def main() -> int:
    init_db()
    now, n = utcnow(), 0
    with SessionLocal() as db:
        for wf, ticket in db.execute(select(TicketWorkflow, Ticket).join(Ticket, Ticket.id == TicketWorkflow.ticket_id)).all():
            if ticket.status == STATUS_ESCALATED and wf.responded_at is None:
                wf.escalated_at, wf.sla_priority = now, ticket.priority or "Medium"
                wf.due_at = now + timedelta(minutes=sla_minutes(ticket.priority))
                wf.warned_at = wf.breached_at = None
                n += 1
        db.commit()
    print(f"SLA clock restarted on {n} unanswered escalated ticket(s).")
    return n


if __name__ == "__main__":
    main()
