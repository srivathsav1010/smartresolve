"""Show or change agent skills and capacity:
  python -m app.agents                                   (list)
  python -m app.agents --set agent1@smartresolve.local --skills "Billing and Payments,Customer Service" --max 5 [--inactive]
Skills are knowledge-base categories (python -m app.kb.cli list shows them)."""
import argparse
import json

from sqlalchemy import select

from app.database import SessionLocal, init_db
from app.models import AgentProfile, User
from app.services import assignment


def main(argv=None):
    p = argparse.ArgumentParser(description="Agent skills and capacity")
    p.add_argument("--set", metavar="EMAIL")
    p.add_argument("--skills", default=None, help="comma separated categories")
    p.add_argument("--max", type=int, default=None, dest="max_open")
    p.add_argument("--inactive", action="store_true")
    a = p.parse_args(argv)
    init_db()
    with SessionLocal() as db:
        if a.set:
            user = db.scalar(select(User).where(User.email == a.set.lower()))
            if user is None or user.role != "agent":
                raise SystemExit(f"No agent with email {a.set}")
            prof = db.get(AgentProfile, user.id) or AgentProfile(user_id=user.id)
            db.add(prof)
            if a.skills is not None:
                prof.skills_json = json.dumps(sorted({s.strip() for s in a.skills.split(",") if s.strip()}))
            if a.max_open is not None:
                prof.max_open = a.max_open
            prof.active = 0 if a.inactive else 1
            db.commit()
            print(f"Updated {a.set}")
            n = assignment.assign_pending(db)
            if n:
                print(f"{n} waiting ticket(s) assigned")
        for row in assignment.agent_table(db):
            print(f"{row['email']:<30} open {row['open_tickets']}/{row['max_open']}  {'active' if row['active'] else 'INACTIVE'}  skills: {', '.join(row['skills']) or '(none - generalist)'}")


if __name__ == "__main__":
    main()
