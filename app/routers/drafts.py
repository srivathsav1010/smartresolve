import json

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.ai.llm import LLMUnavailable
from app.ai.rag import draft_reply
from app.database import get_db
from app.deps import log_action, require_roles
from app.models import ROLE_ADMIN, ROLE_AGENT, ReplyDraft, Ticket, TicketMessage, User
from app.schemas import DraftOut

router = APIRouter(prefix="/tickets", tags=["draft replies"])


def to_out(d: ReplyDraft) -> DraftOut:
    info = json.loads(d.sources_json or "{}")
    return DraftOut(
        id=d.id, ticket_id=d.ticket_id, text=d.text, no_answer=bool(d.no_answer), reason=d.reason,
        sources=info.get("given", []), cited_ids=info.get("cited_ids", []), top_score=d.top_score,
        llm_model=d.llm_model, seconds=None if d.seconds is None else round(d.seconds, 2), created_at=d.created_at,
    )


@router.post("/{ticket_id}/draft", response_model=DraftOut, status_code=status.HTTP_201_CREATED)
def create_draft(
    ticket_id: int,
    user: User = Depends(require_roles(ROLE_AGENT, ROLE_ADMIN)),
    db: Session = Depends(get_db),
):
    """Draft a reply from the knowledge base. Takes a few seconds to a minute (local model)."""
    ticket = db.get(Ticket, ticket_id)
    if ticket is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Ticket not found")
    try:
        description = ticket.description
        latest = db.scalar(select(TicketMessage.text).where(
            TicketMessage.ticket_id == ticket_id, TicketMessage.author_type == "system"
        ).order_by(TicketMessage.id.desc()).limit(1))
        if latest and latest.startswith("The customer says the problem is not solved."):
            description += "\nCustomer follow-up: " + latest
        result = draft_reply(db, ticket.subject, description, for_agent=True)
    except LLMUnavailable as exc:
        log_action(db, user.id, "draft_failed", f"ticket_id={ticket_id} error={str(exc)[:200]}")
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from None
    record = ReplyDraft(
        ticket_id=ticket.id, text=result.text, no_answer=int(result.no_answer), reason=result.reason,
        sources_json=result.sources_json(), top_score=result.top_score, llm_model=result.llm_model,
        seconds=result.seconds, created_by=user.id,
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    log_action(db, user.id, "draft_created", json.dumps({"ticket_id": ticket.id, "draft_id": record.id, **{
        k: v for k, v in result.to_dict().items() if k != "text"}}))
    return to_out(record)


@router.get("/{ticket_id}/drafts", response_model=list[DraftOut])
def list_drafts(
    ticket_id: int,
    _: User = Depends(require_roles(ROLE_AGENT, ROLE_ADMIN)),
    db: Session = Depends(get_db),
):
    if db.get(Ticket, ticket_id) is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Ticket not found")
    stmt = select(ReplyDraft).where(ReplyDraft.ticket_id == ticket_id).order_by(ReplyDraft.id.desc())
    return [to_out(d) for d in db.scalars(stmt)]
