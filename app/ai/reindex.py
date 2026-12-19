"""Recompute the vectors of all tickets with the current engine:  python -m app.ai.reindex
Run it after changing the embedding engine. Duplicate flags are recomputed in ticket order."""
from app.ai.duplicates import check_and_store
from app.ai.embeddings import get_embedder
from app.database import SessionLocal, init_db
from app.models import Ticket


def main():
    init_db()
    embedder = get_embedder()
    print(f"Engine: {embedder.name}")
    db = SessionLocal()
    try:
        tickets = db.query(Ticket).order_by(Ticket.id).all()
        flagged = 0
        for t in tickets:
            if check_and_store(db, t).is_duplicate:
                flagged += 1
        print(f"Re-indexed {len(tickets)} ticket(s); {flagged} flagged as possible duplicates.")
    finally:
        db.close()


if __name__ == "__main__":
    main()
