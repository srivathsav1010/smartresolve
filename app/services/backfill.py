"""Give tickets that were escalated BEFORE Module 6 a category, an SLA clock and an agent:
  python -m app.services.backfill
The SLA clock of these old tickets starts now (their real escalation time is not recorded as an SLA)."""
from sqlalchemy import select

from app.database import SessionLocal, init_db
from app.models import Ticket, TicketWorkflow
from app.services import assignment


def main():
    init_db()
    with SessionLocal() as db:
        ids = [t.id for t in db.scalars(select(Ticket).where(Ticket.status == "escalated").order_by(Ticket.id))
               if db.get(TicketWorkflow, t.id) is None]
        for tid in ids:
            assignment.on_escalated(db, db.get(Ticket, tid))
            t = db.get(Ticket, tid)
            print(f"  #{tid}: assigned to agent {t.assigned_agent_id}" if t.assigned_agent_id else f"  #{tid}: waiting (no free agent)")
        print(f"{len(ids)} ticket(s) processed")


if __name__ == "__main__":
    main()
