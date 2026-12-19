"""Module 7: canned responses, CSAT surveys and the live notification stream."""
import asyncio
import json
import re
import signal
import threading

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app import database
from app.database import get_db
from app.deps import get_current_user, log_action, require_roles
from app.models import (
    ROLE_ADMIN, ROLE_AGENT, ROLE_CUSTOMER, CannedResponse, CsatSurvey, Notification, Ticket, TicketMessage, User, utcnow,
)
from app.schemas import CannedIn, CannedOut, CsatIn, CsatOut
from app.services import canned
from app.services.assignment import notify

router = APIRouter(tags=["canned responses, CSAT, live notifications"])

RESOLVED = ("resolved", "resolved_by_ai")
LOW_RATING = 2


# ---------- canned responses ----------
@router.get("/canned")
def list_canned(
    ticket_id: int | None = None,
    q: str = Query("", max_length=100),
    user: User = Depends(require_roles(ROLE_AGENT, ROLE_ADMIN)),
    db: Session = Depends(get_db),
):
    """Active templates. With ticket_id the placeholders are already filled in for that ticket."""
    ticket = None
    if ticket_id is not None:
        ticket = db.get(Ticket, ticket_id)
        if ticket is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Ticket not found")
    stmt = select(CannedResponse).where(CannedResponse.active == 1).order_by(CannedResponse.category, CannedResponse.title)
    needle = q.strip().lower()
    out = []
    for c in db.scalars(stmt):
        if needle and needle not in (c.title + " " + c.category + " " + c.body).lower():
            continue
        body = c.body
        if ticket is not None:
            body = canned.fill(body, ticket, db.get(User, ticket.customer_id), user)
        out.append({"id": c.id, "title": c.title, "category": c.category, "body": body})
    return out


@router.get("/admin/canned", response_model=list[CannedOut])
def admin_list_canned(_: User = Depends(require_roles(ROLE_ADMIN)), db: Session = Depends(get_db)):
    return list(db.scalars(select(CannedResponse).order_by(CannedResponse.category, CannedResponse.title)))


@router.post("/admin/canned", response_model=CannedOut, status_code=status.HTTP_201_CREATED)
def create_canned(data: CannedIn, admin: User = Depends(require_roles(ROLE_ADMIN)), db: Session = Depends(get_db)):
    row = CannedResponse(title=data.title, category=data.category, body=data.body, active=int(data.active), created_by=admin.id)
    db.add(row)
    db.commit()
    db.refresh(row)
    log_action(db, admin.id, "canned_created", json.dumps({"id": row.id, "title": row.title}))
    return row


@router.put("/admin/canned/{canned_id}", response_model=CannedOut)
def update_canned(canned_id: int, data: CannedIn, admin: User = Depends(require_roles(ROLE_ADMIN)), db: Session = Depends(get_db)):
    row = db.get(CannedResponse, canned_id)
    if row is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Template not found")
    row.title, row.category, row.body, row.active = data.title, data.category, data.body, int(data.active)
    db.commit()
    db.refresh(row)
    log_action(db, admin.id, "canned_updated", json.dumps({"id": row.id, "title": row.title, "active": data.active}))
    return row


# ---------- CSAT ----------
def _csat_ticket(db: Session, user: User, ticket_id: int) -> Ticket:
    ticket = db.get(Ticket, ticket_id)
    if ticket is None or (user.role == ROLE_CUSTOMER and ticket.customer_id != user.id):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Ticket not found")
    return ticket


def _resolver_id(db: Session, ticket: Ticket) -> int | None:
    """Who gets the credit for a rating: None = the AI assistant, otherwise whoever sent the last agent message
    (an admin can resolve a ticket that was assigned to somebody else, or to nobody)."""
    if ticket.status != "resolved":
        return None
    last = db.scalars(select(TicketMessage).where(TicketMessage.ticket_id == ticket.id, TicketMessage.author_type == "agent")
                      .order_by(TicketMessage.id.desc()).limit(1)).first()
    if last is not None and last.author_id is not None:
        return last.author_id
    return ticket.assigned_agent_id or 0  # 0 = a person whose id was not recorded; never counted as the AI


@router.post("/tickets/{ticket_id}/csat", response_model=CsatOut)
def submit_csat(ticket_id: int, data: CsatIn, user: User = Depends(require_roles(ROLE_CUSTOMER)), db: Session = Depends(get_db)):
    """The customer rates a resolved ticket from 1 to 5. Rating again replaces the earlier rating."""
    ticket = _csat_ticket(db, user, ticket_id)
    if ticket.status not in RESOLVED:
        raise HTTPException(status.HTTP_409_CONFLICT, "You can rate a ticket once it has been answered or resolved.")
    handled_by = _resolver_id(db, ticket)
    row = db.get(CsatSurvey, ticket.id)
    previous = row.rating if row is not None else None
    if row is None:
        row = CsatSurvey(ticket_id=ticket.id, customer_id=user.id, rating=data.rating, comment=data.comment, handled_by=handled_by)
        db.add(row)
    else:
        row.rating, row.comment, row.handled_by, row.created_at = data.rating, data.comment, handled_by, utcnow()
    try:
        db.commit()
    except IntegrityError:  # a double click sent two first ratings at once: the second one updates the first
        db.rollback()
        row = db.get(CsatSurvey, ticket.id)
        if row is None:
            raise
        previous = row.rating
        row.rating, row.comment, row.handled_by, row.created_at = data.rating, data.comment, handled_by, utcnow()
        db.commit()
    db.refresh(row)
    log_action(db, user.id, "csat_submitted", json.dumps({"ticket_id": ticket.id, "rating": data.rating}))
    if data.rating <= LOW_RATING and (previous is None or previous > LOW_RATING):  # one alert, not one per edit
        for admin in db.scalars(select(User).where(User.role == ROLE_ADMIN)):
            notify(db, admin.id, "csat_low", ticket.id, f"Low rating ({data.rating}/5) on ticket #{ticket.id}: {ticket.subject}")
    return row


@router.get("/tickets/{ticket_id}/csat", response_model=CsatOut)
def get_csat(ticket_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    ticket = _csat_ticket(db, user, ticket_id)
    row = db.get(CsatSurvey, ticket.id)
    if row is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No rating yet")
    return row


def _avg(values: list[int]) -> float | None:
    return round(sum(values) / len(values), 2) if values else None


@router.get("/csat/summary")
def csat_summary(user: User = Depends(require_roles(ROLE_AGENT, ROLE_ADMIN)), db: Session = Depends(get_db)):
    """Satisfaction numbers. Admins see every agent; an agent sees only their own row."""
    rows = list(db.scalars(select(CsatSurvey)))
    ratings = [r.rating for r in rows]
    ai = [r.rating for r in rows if r.handled_by is None]
    human = [r.rating for r in rows if r.handled_by is not None]
    resolved = db.scalar(select(func.count()).select_from(Ticket).where(Ticket.status.in_(RESOLVED))) or 0
    rated_now = db.scalar(select(func.count()).select_from(CsatSurvey).join(Ticket, Ticket.id == CsatSurvey.ticket_id)
                          .where(Ticket.status.in_(RESOLVED))) or 0
    per_agent = []
    for agent in db.scalars(select(User).where(User.role == ROLE_AGENT).order_by(User.id)):
        if user.role == ROLE_AGENT and agent.id != user.id:
            continue
        mine = [r.rating for r in rows if r.handled_by == agent.id]
        per_agent.append({"agent_id": agent.id, "name": agent.name, "responses": len(mine), "average": _avg(mine)})
    return {
        "responses": len(rows),
        "average": _avg(ratings),
        "distribution": {str(n): ratings.count(n) for n in range(1, 6)},
        "ai_average": _avg(ai), "ai_responses": len(ai),
        "human_average": _avg(human), "human_responses": len(human),
        "resolved_tickets": resolved,
        "response_rate": round(min(1.0, rated_now / resolved), 3) if resolved else None,
        "per_agent": per_agent,
    }


# ---------- live notifications (server-sent events) ----------
SHUTDOWN = threading.Event()  # set on Ctrl+C / SIGTERM so open streams end and the server can stop
STREAM_SECONDS = 60  # streams are short-lived; the page reconnects from the last id it saw


def install_shutdown_hook() -> None:
    """uvicorn waits for open responses before it stops, so an open stream would block Ctrl+C.
    Chain onto its signal handlers: set the flag first, then let uvicorn do its normal shutdown."""
    for name in ("SIGINT", "SIGTERM", "SIGBREAK"):
        sig = getattr(signal, name, None)
        if sig is None:
            continue
        try:
            previous = signal.getsignal(sig)

            def handler(signum, frame, previous=previous):
                SHUTDOWN.set()
                if callable(previous):
                    previous(signum, frame)

            signal.signal(sig, handler)
        except (ValueError, OSError):  # not the main thread (tests): nothing to hook
            pass

def _new_notifications(user_id: int, after_id: int) -> list[dict]:
    db = database.open_session()
    try:
        rows = db.scalars(select(Notification).where(Notification.user_id == user_id, Notification.id > after_id)
                          .order_by(Notification.id).limit(50)).all()
        return [{"id": n.id, "kind": n.kind, "ticket_id": n.ticket_id, "text": n.text,
                 "created_at": n.created_at.isoformat()} for n in rows]
    finally:
        if database.CLOSE_SESSION:
            db.close()


def _latest_id(user_id: int) -> int:
    db = database.open_session()
    try:
        return db.scalar(select(func.max(Notification.id)).where(Notification.user_id == user_id)) or 0
    finally:
        if database.CLOSE_SESSION:
            db.close()


def sse(event: str, data: dict | str, event_id: int | None = None) -> str:
    head = f"id: {event_id}\n" if event_id is not None else ""
    return f"{head}event: {event}\ndata: {data if isinstance(data, str) else json.dumps(data)}\n\n"


@router.get("/notifications/stream")
async def notification_stream(
    request: Request,
    last_id: int | None = Query(None, ge=0, le=10**12),
    timeout: int = Query(STREAM_SECONDS, ge=1, le=300),
    interval: float = Query(1.0, ge=0.2, le=10),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """New notifications for the signed-in user, pushed as they happen (server-sent events).
    The browser sends the Authorization header with fetch(); the stream ends after `timeout` seconds
    and the page reconnects with the last id it saw."""
    user_id = user.id
    if database.CLOSE_SESSION:
        db.close()  # give the connection back; the stream opens short sessions of its own
    header_id = request.headers.get("last-event-id", "")
    start = last_id if last_id is not None else (int(header_id) if re.fullmatch(r"[0-9]{1,12}", header_id) else None)
    if start is None:
        start = await run_in_threadpool(_latest_id, user_id)

    async def events():
        cursor, waited, since_beat = start, 0.0, 0.0
        yield "retry: 3000\n" + sse("ready", {"last_id": cursor})
        while waited < timeout:
            if SHUTDOWN.is_set() or await request.is_disconnected():
                return
            for n in await run_in_threadpool(_new_notifications, user_id, cursor):
                cursor = n["id"]
                yield sse("notification", n, n["id"])
                since_beat = 0.0
            await asyncio.sleep(interval)
            waited += interval
            since_beat += interval
            if since_beat >= 15:
                yield ": ping\n\n"
                since_beat = 0.0
        yield sse("bye", {"last_id": cursor})

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
