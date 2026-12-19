"""Creates demo users. Run once:  python -m app.seed

These passwords are for local development only. Change them if you ever share the app.
"""
from sqlalchemy import select

from app.database import SessionLocal, init_db
import json

from app.models import ROLE_ADMIN, ROLE_AGENT, ROLE_CUSTOMER, AgentProfile, User
from app.security import hash_password

DEMO_USERS = [
    ("Admin", "admin@smartresolve.local", "Admin@12345", ROLE_ADMIN),
    ("Agent One", "agent1@smartresolve.local", "Agent@12345", ROLE_AGENT),
    ("Agent Two", "agent2@smartresolve.local", "Agent@12345", ROLE_AGENT),
    ("Demo Customer", "customer@smartresolve.local", "Customer@12345", ROLE_CUSTOMER),
]


# Demo skills = knowledge-base categories (see kb/sample_articles.json). Change them with
#   python -m app.agents --set agent1@smartresolve.local --skills "Billing and Payments" --max 5
DEMO_SKILLS = {
    "agent1@smartresolve.local": ["Billing and Payments", "Customer Service"],
    "agent2@smartresolve.local": ["Technical Support", "Service Outages and Maintenance", "Returns and Exchanges"],
}


def main():
    init_db()
    with SessionLocal() as db:
        for name, email, password, role in DEMO_USERS:
            if db.scalar(select(User).where(User.email == email)):
                print(f"exists : {email}")
                continue
            db.add(User(name=name, email=email, password_hash=hash_password(password), role=role))
            print(f"created: {email}  ({role})")
        db.commit()
        for email, skills in DEMO_SKILLS.items():
            user = db.scalar(select(User).where(User.email == email))
            if user and db.get(AgentProfile, user.id) is None:
                db.add(AgentProfile(user_id=user.id, skills_json=json.dumps(skills), max_open=5, active=1))
                print(f"profile: {email} skills={skills}")
        db.commit()


if __name__ == "__main__":
    main()
