"""Canned responses (Module 7): demo templates and placeholder filling."""
import re

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models import CannedResponse, Ticket, User

PLACEHOLDERS = ("customer_name", "ticket_id", "agent_name", "subject")
_TOKEN = re.compile(r"\{(" + "|".join(PLACEHOLDERS) + r")\}")

# Demo templates: generic wording, no company facts. Admins edit or deactivate them in the app.
DEFAULTS = [
    ("Acknowledge ticket", "General",
     "Hello {customer_name},\n\nThank you for contacting us about ticket #{ticket_id}. I am looking into it now and will update you shortly.\n\nRegards,\n{agent_name}"),
    ("Need more information", "General",
     "Hello {customer_name},\n\nTo help with ticket #{ticket_id} I need a little more detail. Could you tell me what you were doing when the problem happened, the exact message you saw, and the device or browser you use? A screenshot helps too.\n\nRegards,\n{agent_name}"),
    ("Passed to a specialist", "General",
     "Hello {customer_name},\n\nI have passed ticket #{ticket_id} to a colleague who specialises in this area. You do not need to do anything; we will reply here as soon as we have an update.\n\nRegards,\n{agent_name}"),
    ("Apology for the delay", "General",
     "Hello {customer_name},\n\nI am sorry for the wait on ticket #{ticket_id}. I have it now and will give it my full attention.\n\nRegards,\n{agent_name}"),
    ("Checking the charge", "Billing",
     "Hello {customer_name},\n\nThank you for reporting the charge on ticket #{ticket_id}. I am checking the payment records and will confirm what happened and what we will do next.\n\nRegards,\n{agent_name}"),
    ("Account security steps", "Security",
     "Hello {customer_name},\n\nFor ticket #{ticket_id}, please change your password now, sign out of all devices, and do not share any codes you receive. I am reviewing the account activity and will write again with the result.\n\nRegards,\n{agent_name}"),
    ("Issue resolved", "Closing",
     "Hello {customer_name},\n\nI have resolved ticket #{ticket_id}. If the problem comes back or anything is still unclear, press \"Not solved\" on the ticket and it will come straight back to us.\n\nRegards,\n{agent_name}"),
    ("Thanks and closing", "Closing",
     "Hello {customer_name},\n\nThank you for your patience and for contacting us. Please rate your experience on ticket #{ticket_id}; it helps us improve.\n\nRegards,\n{agent_name}"),
]


def ensure_defaults(db: Session) -> int:
    """Adds the demo templates only when the table has never held a template."""
    if (db.scalar(select(func.count()).select_from(CannedResponse)) or 0) > 0:
        return 0
    for title, category, body in DEFAULTS:
        db.add(CannedResponse(title=title, category=category, body=body, active=1))
    db.commit()
    return len(DEFAULTS)


def fill(body: str, ticket: Ticket, customer: User | None, agent: User | None) -> str:
    """Replaces the known placeholders only; any other braces stay as written."""
    values = {
        "customer_name": customer.name if customer else "there",
        "ticket_id": str(ticket.id),
        "agent_name": agent.name if agent else "Support",
        "subject": ticket.subject,
    }
    return _TOKEN.sub(lambda m: values[m.group(1)], body)
