"""Run the draft + confidence gate for tickets that are still 'open':  python -m app.services.reprocess
Useful for tickets created before the pipeline existed, or while Ollama was off.
Options: --limit N (default all), --ids 3 5 7 (only these tickets)."""
import argparse

from app.database import SessionLocal, init_db
from app.models import Ticket
from app.services import pipeline


def main(argv=None):
    p = argparse.ArgumentParser(description="Process open tickets through the draft + gate pipeline")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--ids", type=int, nargs="*")
    a = p.parse_args(argv)
    init_db()
    db = SessionLocal()
    try:
        q = db.query(Ticket.id).filter(Ticket.status == "open")
        if a.ids:
            q = q.filter(Ticket.id.in_(a.ids))
        ids = [i for (i,) in q.order_by(Ticket.id)]
    finally:
        db.close()
    if a.limit:
        ids = ids[: a.limit]
    print(f"Processing {len(ids)} open ticket(s); each can take up to a minute with the local model...")
    for tid in ids:
        pipeline.process_ticket(tid)
        db = SessionLocal()
        try:
            t = db.get(Ticket, tid)
            print(f"  #{tid}: {t.status}")
        finally:
            db.close()


if __name__ == "__main__":
    main()
