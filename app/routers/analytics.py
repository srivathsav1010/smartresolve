"""Module 8: dashboard numbers and the CSV export."""
import csv
import io
from datetime import timedelta

from fastapi import APIRouter, Depends, Query
from fastapi.responses import Response
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database import get_db
from app.deps import log_action, require_roles
from app.models import (
    ROLE_ADMIN, ROLE_AGENT, ROLE_CUSTOMER, CsatSurvey, GateDecision, Ticket, TicketWorkflow, User, utcnow,
)
from app.services import analytics, sla
from app.services.assignment import aware

router = APIRouter(tags=["dashboards and analytics"])


@router.get("/analytics/overview")
def overview(
    days: int = Query(30, ge=0, le=3650, description="Tickets created in the last N days; 0 = all time"),
    tz: int = Query(0, ge=-840, le=840, description="The viewer's UTC offset in minutes (India: 330), for day boundaries"),
    user: User = Depends(require_roles(ROLE_AGENT, ROLE_ADMIN)),
    db: Session = Depends(get_db),
):
    return analytics.overview(db, days, tz, user)


@router.get("/analytics/mine")
def my_numbers(user: User = Depends(require_roles(ROLE_CUSTOMER)), db: Session = Depends(get_db)):
    """A customer's own numbers only."""
    return analytics.for_customer(db, user)


def safe_cell(value) -> str:
    """Spreadsheet programs run text that starts with = + - @ as a formula; a ticket subject is typed by a customer."""
    text = "" if value is None else str(value)
    return "'" + text if text.startswith(("\t", "\r", "\n")) or text.lstrip().startswith(("=", "+", "-", "@")) else text


@router.get("/admin/export/tickets.csv")
def export_tickets(
    days: int = Query(0, ge=0, le=3650),
    admin: User = Depends(require_roles(ROLE_ADMIN)),
    db: Session = Depends(get_db),
):
    """Every ticket with its decision, SLA outcome and rating, for the project report (opens in Excel)."""
    since = utcnow() - timedelta(days=days) if days else None
    decisions = {}
    for d in db.scalars(select(GateDecision).order_by(GateDecision.id)):
        decisions[d.ticket_id] = d
    workflows = {w.ticket_id: w for w in db.scalars(select(TicketWorkflow))}
    surveys = {s.ticket_id: s for s in db.scalars(select(CsatSurvey))}
    names = {u.id: u.name for u in db.scalars(select(User))}
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["ticket_id", "created_at_utc", "subject", "status", "priority", "sentiment", "category", "assigned_to",
                "gate_decision", "gate_score", "gate_override", "sla_state", "first_response_minutes", "csat_rating"])
    for t in db.scalars(select(Ticket).order_by(Ticket.id)):
        if since is not None and aware(t.created_at) < since:
            continue
        d, wf, s = decisions.get(t.id), workflows.get(t.id), surveys.get(t.id)
        first = round((aware(wf.responded_at) - aware(wf.escalated_at)).total_seconds() / 60, 1) if wf and wf.responded_at else ""
        w.writerow([t.id, aware(t.created_at).strftime("%Y-%m-%d %H:%M:%S"), safe_cell(t.subject), t.status, t.priority or "",
                    t.sentiment or "", wf.category if wf else "", safe_cell(names.get(t.assigned_agent_id, "")),
                    d.decision if d else "", round(d.score, 4) if d else "", d.override if d else "",
                    sla.state(wf) or "", first, s.rating if s else ""])
    log_action(db, admin.id, "tickets_exported", f"days={days}")
    return Response(out.getvalue().encode("utf-8-sig"), media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": 'attachment; filename="smartresolve_tickets.csv"'})
