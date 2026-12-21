"""Staff workspace. Private text never enters public messages, prompts or audit details."""
import json
import re
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.ai.intents import analyze
from app.database import get_db
from app.services.learning import resolution_examples, sentiment_path
from app.deps import log_action, require_roles
from app.models import (
    ROLE_ADMIN, ROLE_AGENT, RelatedTicket, StaffNote, Ticket, TicketMessage, TicketTag, User,
)

router = APIRouter(prefix="/tickets", tags=["staff collaboration"])
staff = require_roles(ROLE_AGENT, ROLE_ADMIN)


def ticket_for_staff(db, ticket_id, user, *, write=False):
    ticket = db.get(Ticket, ticket_id)
    if ticket is None:
        raise HTTPException(404, "Ticket not found")
    if write and user.role != ROLE_ADMIN and user.id != ticket.assigned_agent_id:
        raise HTTPException(403, "Only the assigned agent or an administrator can make changes.")
    return ticket


def excerpt(text: str) -> str:
    """Bounded extracts, with common contact and payment patterns masked."""
    text = re.sub(r"\S+@\S+\.\S+", "[email]", text)
    text = re.sub(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)", "[number]", text)
    text = re.sub(r"(?i)\b(?:password|otp|verification code|pin)\b\s*(?:is\b|[:=])\s*\S+", "[private]", text)
    text = " ".join(text.split())
    return text if len(text) <= 240 else text[:239] + "…"


def brief(ticket, messages):
    items = [("Original request", ticket.description)]
    latest = {}
    for m in messages:
        if m.author_type == "customer" or m.reopen_reason is not None:
            latest["customer"] = (m.id, "Latest customer update", m.reopen_reason or
                                  ("Reopened without a reason" if m.author_type == "system" else m.text))
        elif m.author_type in ("agent", "ai"):
            latest["reply"] = (m.id, "Last agent reply" if m.author_type == "agent" else "Last AI answer", m.text)
    items.extend((label, text) for _, label, text in sorted(latest.values()))
    return [{"label": label, "text": excerpt(text)} for label, text in items]


@router.get("/{ticket_id}/workspace")
def workspace(ticket_id: int, user: User = Depends(staff), db: Session = Depends(get_db)):
    ticket = ticket_for_staff(db, ticket_id, user)
    messages = db.scalars(select(TicketMessage).where(TicketMessage.ticket_id == ticket_id)
                          .order_by(TicketMessage.id))
    messages = list(messages)
    examples = resolution_examples(db, ticket)
    for item in examples:
        item["reply"] = excerpt(item["reply"])
    notes = db.execute(select(StaffNote, User.name).join(User, User.id == StaffNote.author_id)
                       .where(StaffNote.ticket_id == ticket_id).order_by(StaffNote.id.desc()))
    pairs = db.scalars(select(RelatedTicket).where(or_(RelatedTicket.left_id == ticket_id,
                                                       RelatedTicket.right_id == ticket_id)))
    ids = [p.right_id if p.left_id == ticket_id else p.left_id for p in pairs]
    related = db.scalars(select(Ticket).where(Ticket.id.in_(ids), Ticket.customer_id == ticket.customer_id)
                         .order_by(Ticket.id))
    return {
        "brief": brief(ticket, messages),
        "sentiment_path": sentiment_path(ticket, messages),
        "resolutions": examples,
        "requests": analyze(ticket.subject, ticket.description),
        "notes": [{"author": name, "text": note.text, "created_at": note.created_at} for note, name in notes],
        "tags": list(db.scalars(select(TicketTag.tag).where(TicketTag.ticket_id == ticket_id).order_by(TicketTag.tag))),
        "links": [{"id": t.id, "subject": t.subject} for t in related],
    }


class Change(BaseModel):
    action: Literal["note", "tag", "untag", "link", "unlink"]
    value: str = Field(min_length=1, max_length=2000)


@router.post("/{ticket_id}/workspace")
def change(ticket_id: int, data: Change, user: User = Depends(staff), db: Session = Depends(get_db)):
    ticket = ticket_for_staff(db, ticket_id, user, write=True)
    value = data.value.strip()
    audit = {"ticket_id": ticket_id}
    if not value:
        raise HTTPException(422, "Enter a value.")
    if data.action == "note":
        db.add(StaffNote(ticket_id=ticket.id, author_id=user.id, text=value))
    else:
        if data.action in ("tag", "untag"):
            tag = " ".join(value.lower().split())
            if not re.fullmatch(r"[a-z0-9][a-z0-9 _-]{0,29}", tag):
                raise HTTPException(422, "Use 1 to 30 letters, numbers, spaces, underscores or hyphens.")
            entry = TicketTag(ticket_id=ticket.id, tag=tag)
            key = (ticket.id, tag)
        else:
            if not re.fullmatch(r"#?[1-9]\d{0,17}", value):
                raise HTTPException(422, "Enter a ticket number.")
            other_id = int(value.lstrip("#"))
            other = ticket_for_staff(db, other_id, user, write=True)
            if other_id == ticket.id or other.customer_id != ticket.customer_id:
                raise HTTPException(422, "Choose another ticket from the same customer.")
            audit["related_id"] = other_id
            key = tuple(sorted((ticket.id, other_id)))
            entry = RelatedTicket(left_id=key[0], right_id=key[1])
        existing = db.get(type(entry), key)
        if data.action in ("untag", "unlink"):
            if existing:
                db.delete(existing)
        elif existing is None:
            db.add(entry)
    try:
        log_action(db, user.id, "workspace_" + data.action, json.dumps(audit))
    except IntegrityError:
        db.rollback()
        raise HTTPException(409, "This ticket changed. Refresh and try again.") from None
    return workspace(ticket_id, user, db)
