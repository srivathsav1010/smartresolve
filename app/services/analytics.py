"""Module 8: numbers for the dashboards. Everything is computed from the tables that already exist
(tickets, gate decisions, SLA workflow, messages, CSAT); nothing here is stored or estimated."""
import json
import statistics
from collections import Counter
from datetime import timedelta

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.ai.duplicates import duplicate_links
from app.models import (
    ROLE_AGENT, CsatSurvey, GateDecision, Ticket, TicketMessage, TicketWorkflow, User, utcnow,
)
from app.services import sla
from app.services.learning import feedback_report
from app.services.assignment import STATUS_ESCALATED, aware

RESOLVED = ("resolved", "resolved_by_ai")
MAX_DAYS_SHOWN = 90  # the per-day chart never has more points than this


def _rate(part: int, whole: int) -> float | None:
    return round(part / whole, 3) if whole else None


def _minutes(a, b) -> float:
    return (aware(a) - aware(b)).total_seconds() / 60


def _local_day(dt, tz_minutes: int) -> str:
    return (aware(dt) + timedelta(minutes=tz_minutes)).date().isoformat()


def _sorted_counts(counter: Counter, order: list[str] | None = None) -> list[dict]:
    keys = [k for k in (order or []) if k in counter] + sorted((k for k in counter if k not in (order or [])), key=lambda k: (-counter[k], str(k)))
    return [{"label": k, "count": counter[k]} for k in keys]


def last_agent_author(db: Session) -> dict[int, int]:
    """ticket id -> the person who sent the last agent message (the one who gets the credit for a resolution)."""
    out: dict[int, int] = {}
    for tid, author in db.execute(select(TicketMessage.ticket_id, TicketMessage.author_id)
                                  .where(TicketMessage.author_type == "agent").order_by(TicketMessage.id)):
        if author is not None:
            out[tid] = author
    return out


def review_lists(tickets, decisions, workflows, surveys, open_now, now):
    """Use recorded events, never inferred correctness or a predicted breach."""
    gaps = {}
    low = {s.ticket_id for s in surveys if s.handled_by is None and s.rating <= 2}
    quality = []
    for ticket in sorted(tickets, key=lambda t: t.id, reverse=True):
        decision = decisions.get(ticket.id)
        if not decision:
            continue
        item = {"id": ticket.id, "subject": ticket.subject}
        if decision.decision == "auto_resolve":
            if ticket.status not in ("resolved_by_ai", "open", "processing"):
                quality.append(dict(item, reason="Reopened after AI answer"))
            elif ticket.id in low:
                quality.append(dict(item, reason="AI answer rated 1 or 2"))
        elif decision.override in ("no_draft", "ungrounded"):
            workflow = workflows.get(ticket.id)
            topic = workflow.category if workflow else "Unclassified"
            gaps.setdefault(topic, []).append(item)
    deadlines = []
    for ticket in open_now:
        wf = workflows.get(ticket.id)
        state = sla.state(wf, now)
        if state in ("at_risk", "breached"):
            deadlines.append({"id": ticket.id, "subject": ticket.subject, "state": state,
                              "minutes_left": sla.minutes_left(wf, now)})
    deadlines.sort(key=lambda row: (row["minutes_left"], row["id"]))
    recurring = [{"topic": topic, "count": len(items), "samples": items[:3]}
                 for topic, items in gaps.items() if len(items) >= 2]
    recurring.sort(key=lambda row: (-row["count"], row["topic"]))
    return {"coverage": recurring, "quality": quality, "deadlines": deadlines}


def overview(db: Session, days: int, tz_minutes: int, viewer: User) -> dict:
    now = utcnow()
    since = now - timedelta(days=days) if days else None
    tickets = [t for t in db.scalars(select(Ticket)) if since is None or aware(t.created_at) >= since]
    ids = {t.id for t in tickets}

    decisions: dict[int, GateDecision] = {}
    for d in db.scalars(select(GateDecision).order_by(GateDecision.id)):
        decisions[d.ticket_id] = d  # the last one wins
    workflows = {w.ticket_id: w for w in db.scalars(select(TicketWorkflow))}
    surveys = [s for s in db.scalars(select(CsatSurvey)) if s.ticket_id in ids]
    credit = last_agent_author(db)

    # ----- the gate: how much the AI handles on its own -----
    mine = [decisions[i] for i in ids if i in decisions]
    auto = [d for d in mine if d.decision == "auto_resolve"]
    reopened_after_ai = sum(1 for t in tickets if t.id in decisions and decisions[t.id].decision == "auto_resolve"
                            and t.status not in ("resolved_by_ai", "open", "processing"))
    reasons: Counter = Counter()
    for d in mine:
        if d.decision == "escalate":
            reasons[d.override or "score below threshold"] += 1

    # ----- SLA -----
    states: Counter = Counter()
    responses = []
    for t in tickets:
        wf = workflows.get(t.id)
        if wf is None:
            continue
        states[sla.state(wf)] += 1
        if wf.responded_at is not None:
            responses.append(_minutes(wf.responded_at, wf.escalated_at))
    judged = states["met"] + states["met_late"] + states["breached"]

    # ----- per day (events in the window, in the viewer's own day boundaries) -----
    n_days = min(days or MAX_DAYS_SHOWN, MAX_DAYS_SHOWN)
    today = _local_day(now, tz_minutes)
    labels = [(aware(now) + timedelta(minutes=tz_minutes) - timedelta(days=n_days - 1 - i)).date().isoformat() for i in range(n_days)]
    created, resolved = Counter(), Counter()
    for t in db.scalars(select(Ticket)):
        created[_local_day(t.created_at, tz_minutes)] += 1
    for d in db.scalars(select(GateDecision).where(GateDecision.decision == "auto_resolve")):
        resolved[_local_day(d.created_at, tz_minutes)] += 1
    for w in workflows.values():
        if w.resolved_at is not None:
            resolved[_local_day(w.resolved_at, tz_minutes)] += 1

    # ----- the queue right now (not limited to the period) -----
    open_now = [t for t in db.scalars(select(Ticket).where(Ticket.status == STATUS_ESCALATED))]
    queue = Counter(sla.state(workflows.get(t.id)) for t in open_now if workflows.get(t.id) is not None)
    snapshot = {
        "waiting_for_a_person": len(open_now),
        "unassigned": sum(1 for t in open_now if t.assigned_agent_id is None),
        "breached_now": queue["breached"],
        "at_risk_now": queue["at_risk"],
        "being_processed": db.scalar(select(func.count()).select_from(Ticket).where(Ticket.status.in_(("open", "processing")))) or 0,
    }

    # ----- agents (admins see everyone; an agent sees only their own row) -----
    rows = []
    for agent in db.scalars(select(User).where(User.role == ROLE_AGENT).order_by(User.id)):
        if viewer.role == ROLE_AGENT and agent.id != viewer.id:
            continue
        mine_open = [t for t in open_now if t.assigned_agent_id == agent.id]
        done = [t for t in tickets if t.status == "resolved" and credit.get(t.id, t.assigned_agent_id) == agent.id]
        resp = [_minutes(workflows[t.id].responded_at, workflows[t.id].escalated_at) for t in tickets
                if t.assigned_agent_id == agent.id and t.id in workflows and workflows[t.id].responded_at is not None]
        ratings = [s.rating for s in surveys if s.handled_by == agent.id]
        q = Counter(sla.state(workflows.get(t.id)) for t in mine_open if workflows.get(t.id) is not None)
        rows.append({
            "median_reply_min": round(statistics.median(resp), 1) if resp else None,
            "reply_samples": len(resp),
            "agent_id": agent.id, "name": agent.name, "open_now": len(mine_open),
            "at_risk_now": q["at_risk"], "breached_now": q["breached"], "resolved": len(done),
            "avg_first_response_min": round(statistics.mean(resp), 1) if resp else None,
            "csat_average": round(statistics.mean(ratings), 2) if ratings else None, "csat_responses": len(ratings),
        })

    ratings_all = [s.rating for s in surveys]
    scored_escalations = [d.score for d in mine if d.decision == "escalate"
                          and not json.loads(d.signals_json or "{}").get("score_skipped")]
    duplicates = len(duplicate_links(db, tickets))
    return {
        "feedback": feedback_report(db, auto, surveys),
        "review": review_lists(tickets, decisions, workflows, surveys, open_now, now),
        "period_days": days, "generated_at": now.isoformat(),
        "totals": {
            "tickets": len(tickets),
            "answered_by_ai": sum(1 for t in tickets if t.status == "resolved_by_ai"),
            "resolved_by_agent": sum(1 for t in tickets if t.status == "resolved"),
            "with_an_agent": sum(1 for t in tickets if t.status == STATUS_ESCALATED),
            "being_processed": sum(1 for t in tickets if t.status in ("open", "processing")),
            "possible_duplicates": duplicates,
        },
        "gate": {
            "decided": len(mine), "auto_resolved": len(auto), "escalated": len(mine) - len(auto),
            "ai_resolution_rate": _rate(len(auto), len(mine)),
            "reopened_after_ai_answer": reopened_after_ai,
            "ai_answer_rejected_rate": _rate(reopened_after_ai, len(auto)),
            "avg_score_auto": round(statistics.mean(d.score for d in auto), 3) if auto else None,
            "avg_score_escalated": round(statistics.mean(scored_escalations), 3) if scored_escalations else None,
            "escalation_reasons": _sorted_counts(reasons),
        },
        "sla": {
            "states": dict(states), "compliance_rate": _rate(states["met"], judged),
            "avg_first_response_min": round(statistics.mean(responses), 1) if responses else None,
            "median_first_response_min": round(statistics.median(responses), 1) if responses else None,
        },
        "by_status": _sorted_counts(Counter(t.status for t in tickets), ["open", "processing", "resolved_by_ai", "escalated", "resolved"]),
        "by_priority": _sorted_counts(Counter(t.priority or "Unclassified" for t in tickets), ["Critical", "High", "Medium", "Low", "Unclassified"]),
        "by_sentiment": _sorted_counts(Counter(t.sentiment or "Unclassified" for t in tickets), ["Negative", "Neutral", "Positive", "Unclassified"]),
        "by_category": _sorted_counts(Counter(workflows[t.id].category for t in tickets if t.id in workflows)),
        "per_day": [{"date": d, "created": created[d], "resolved": resolved[d]} for d in labels],
        "today": today,
        "snapshot": snapshot,
        "csat": {"responses": len(ratings_all), "average": round(statistics.mean(ratings_all), 2) if ratings_all else None},
        "agents": rows,
    }


def for_customer(db: Session, user: User) -> dict:
    mine = list(db.scalars(select(Ticket).where(Ticket.customer_id == user.id)))
    ids = {t.id for t in mine}
    rated = {s.ticket_id for s in db.scalars(select(CsatSurvey).where(CsatSurvey.customer_id == user.id))}
    # Choose the first public reply by message ID, including when timestamps tie.
    first_ids = (select(func.min(TicketMessage.id))
                 .join(Ticket, Ticket.id == TicketMessage.ticket_id)
                 .where(Ticket.customer_id == user.id, TicketMessage.author_type.in_(("ai", "agent")))
                 .group_by(TicketMessage.ticket_id))
    opened = {t.id: t.created_at for t in mine}
    replies = db.execute(select(TicketMessage.ticket_id, TicketMessage.created_at)
                         .where(TicketMessage.id.in_(first_ids)))
    first_reply = [_minutes(when, opened[tid]) for tid, when in replies if tid in opened]
    return {
        "tickets": len(mine),
        "by_status": _sorted_counts(Counter(t.status for t in mine), ["open", "processing", "resolved_by_ai", "escalated", "resolved"]),
        "answered_by_ai": sum(1 for t in mine if t.status == "resolved_by_ai"),
        "resolved_by_agent": sum(1 for t in mine if t.status == "resolved"),
        "waiting_for_agent": sum(1 for t in mine if t.status == STATUS_ESCALATED),
        "awaiting_your_rating": sum(1 for t in mine if t.status in RESOLVED and t.id not in rated),
        "ratings_given": len(rated & ids),
        "avg_first_reply_min": round(statistics.mean(first_reply), 1) if first_reply else None,
    }
