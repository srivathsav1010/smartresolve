"""Give tickets a second chance that were escalated ONLY because the AI model was not reachable.

    python -m app.services.rerun            (all such tickets)
    python -m app.services.rerun --ids 43 44

A ticket qualifies when: it is escalated, its latest gate decision has override 'ai_unavailable', and no agent has
written to it yet. It goes back through the normal pipeline (draft, grounding check, confidence gate), so it can
still be escalated again for any real reason. Its agent assignment and SLA clock are released first."""
import argparse

from sqlalchemy import select

from app.database import SessionLocal, init_db
from app.models import GateDecision, Ticket, TicketMessage, TicketWorkflow
from app.services import pipeline
from app.services.assignment import notify
from app.deps import log_action


def eligible_ids(db, ids=None) -> list[int]:
    out = []
    q = select(Ticket.id).where(Ticket.status == "escalated").order_by(Ticket.id)
    for (tid,) in db.execute(q):
        if ids and tid not in ids:
            continue
        last = db.scalars(select(GateDecision).where(GateDecision.ticket_id == tid).order_by(GateDecision.id.desc())).first()
        if last is None or last.override != "ai_unavailable":
            continue
        if db.scalar(select(TicketMessage.id).where(TicketMessage.ticket_id == tid, TicketMessage.author_type == "agent")):
            continue
        out.append(tid)
    return out


def rerun(db, ids=None) -> list[int]:
    done = []
    for tid in eligible_ids(db, ids):
        t = db.get(Ticket, tid)
        if t.assigned_agent_id is not None:
            notify(db, t.assigned_agent_id, "unassigned", tid, f"Ticket #{tid} is being re-checked by the AI and was taken off you for now.")
        t.assigned_agent_id = None
        t.status = "open"
        wf = db.get(TicketWorkflow, tid)
        if wf is not None:
            db.delete(wf)
        note = db.scalars(select(TicketMessage).where(TicketMessage.ticket_id == tid, TicketMessage.author_type == "system",
                                                      TicketMessage.text == pipeline.HUMAN_NOTE).order_by(TicketMessage.id.desc())).first()
        if note is not None:
            db.delete(note)
        db.commit()
        log_action(db, None, "gate_rerun", f"ticket_id={tid} reason=ai_unavailable")
        done.append(tid)
    return done


def main(argv=None):
    p = argparse.ArgumentParser(description="Re-run tickets escalated only because the AI was unavailable")
    p.add_argument("--ids", type=int, nargs="*")
    a = p.parse_args(argv)
    init_db()
    db = SessionLocal()
    try:
        ids = rerun(db, set(a.ids) if a.ids else None)
    finally:
        db.close()
    print(f"Re-running {len(ids)} ticket(s); each can take up to a minute with the local model...")
    for tid in ids:
        pipeline.process_ticket(tid)
        db = SessionLocal()
        try:
            print(f"  #{tid}: {db.get(Ticket, tid).status}")
        finally:
            db.close()


if __name__ == "__main__":
    main()
