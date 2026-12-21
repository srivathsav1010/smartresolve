import json
import re

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.ai.gate import REFUND_PROMISE
from app.ai.llm import LLMUnavailable
from app.ai.rag import draft_reply
from app.database import get_db
from app.deps import log_action, require_roles
from app.models import REOPEN_NOTE, ROLE_ADMIN, ROLE_AGENT, ReplyDraft, Ticket, TicketMessage, User
from app.schemas import DraftOut
from app.services.pipeline import customer_text

router = APIRouter(prefix="/tickets", tags=["draft replies"])


def _reply_words(text: str) -> list[str]:
    # Ignore source markers, list numbering, whitespace and punctuation.
    unnumbered = re.sub(r"(?m)^\s*\d+[.)]\s+", "", customer_text(text))
    return re.findall(r"\w+", unnumbered.casefold())


def agent_copy(text: str, sentiment: str | None, subject: str = "") -> str:
    """Prepare the editable copy only. Keep the recorded draft and gate evidence intact."""
    seen = set()
    lines = []
    requested_order = False
    for line in customer_text(text).splitlines():
        parts = []
        for sentence in re.split(r"(?<!\d\.)(?<=[.!?])\s+(?=[A-Z])", line.strip()):
            if not sentence:
                continue
            if REFUND_PROMISE.search(sentence):
                sentence = "Our team needs to review the charge before confirming refund eligibility."
            sentence = re.sub(r"^Refunds take\b", "If approved, refunds take", sentence, flags=re.I)
            key = " ".join(sentence.casefold().split())
            if key in seen:
                continue
            if "order number" in key and "last four digits" in key:
                if requested_order and key.startswith(("please provide", "please reply with")):
                    continue
                requested_order = True
            seen.add(key)
            parts.append(sentence)
        if parts:
            lines.append(" ".join(parts))
    copy = "\n".join(lines)
    if copy and sentiment == "Negative" and not re.search(r"\b(sorry|apologi[sz]e|understand)\b", copy, re.I):
        context = (subject + " " + copy).lower()
        if re.search(r"\b(hacked|unauthori[sz]ed|compromised|fraud)\b", context):
            opening = "I'm sorry this happened. I understand how urgent it is to secure your account."
        elif re.search(r"\b(charged twice|duplicate (charge|payment)|double charge|authorization hold)\b", context):
            opening = "I'm sorry for the worry this second charge has caused."
        else:
            opening = "I'm sorry you're dealing with this. I understand how frustrating this can be."
        copy = opening + "\n\n" + copy
    return copy


def to_out(d: ReplyDraft, ticket: Ticket) -> DraftOut:
    info = json.loads(d.sources_json or "{}")
    return DraftOut(
        agent_text=agent_copy(d.text, ticket.sentiment, ticket.subject) if not d.no_answer else "",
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
        latest = db.scalar(select(TicketMessage).where(
            TicketMessage.ticket_id == ticket_id,
            (TicketMessage.author_type == "customer") |
            ((TicketMessage.author_type == "system") & TicketMessage.text.startswith(REOPEN_NOTE)),
        ).order_by(TicketMessage.id.desc()).limit(1))
        previous = feedback = None
        context = ""
        if latest is not None:
            feedback = latest.text if latest.author_type == "customer" else latest.reopen_reason
            prior = db.scalar(select(TicketMessage).where(
                TicketMessage.ticket_id == ticket_id, TicketMessage.id < latest.id,
                TicketMessage.author_type.in_(("agent", "ai")),
            ).order_by(TicketMessage.id.desc()).limit(1))
            previous = prior.text if prior else None
            # Preserve consecutive updates since the last support reply. Never read staff notes.
            updates = db.scalars(select(TicketMessage).where(
                TicketMessage.ticket_id == ticket_id,
                TicketMessage.id > (prior.id if prior else 0), TicketMessage.id < latest.id,
                (TicketMessage.author_type == "customer") |
                ((TicketMessage.author_type == "system") & TicketMessage.text.startswith(REOPEN_NOTE)),
            ).order_by(TicketMessage.id.desc()).limit(6))
            earlier = [m.text if m.author_type == "customer" else m.reopen_reason for m in updates]
            context = "\n".join(x[:250] for x in reversed(earlier) if x)
        result = draft_reply(db, ticket.subject, ticket.description, for_agent=True,
                             feedback=feedback, previous=previous, earlier_updates=context)
        if previous and result.text and _reply_words(previous) == _reply_words(result.text):
            result.no_answer = True
            result.text = ""
            result.reason = "The draft repeated the previous answer. Write a different reply."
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
    return to_out(record, ticket)


@router.get("/{ticket_id}/drafts", response_model=list[DraftOut])
def list_drafts(
    ticket_id: int,
    _: User = Depends(require_roles(ROLE_AGENT, ROLE_ADMIN)),
    db: Session = Depends(get_db),
):
    ticket = db.get(Ticket, ticket_id)
    if ticket is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Ticket not found")
    stmt = select(ReplyDraft).where(ReplyDraft.ticket_id == ticket_id).order_by(ReplyDraft.id.desc())
    return [to_out(d, ticket) for d in db.scalars(stmt)]
