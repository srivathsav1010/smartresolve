"""Notifications for customers and live delivery (Module 7)."""
import logging

from sqlalchemy.orm import Session

from app.models import Ticket
from app.services.assignment import notify

logger = logging.getLogger(__name__)


def notify_customer(db: Session, ticket: Ticket, kind: str, text: str) -> None:
    """Tell the ticket's owner something happened. A failure here never breaks the main action."""
    try:
        notify(db, ticket.customer_id, kind, ticket.id, text)
    except Exception:  # noqa: BLE001
        logger.exception("Could not notify customer of ticket %s", ticket.id)
        db.rollback()
