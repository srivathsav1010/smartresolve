"""Staff-only case signals. Customer statements are reports, never billing records."""
import json
import re

from sqlalchemy import select

from app.ai.duplicates import order_references
from app.ai.intents import analyze
from app.models import AuditLog, User

# Keep these checks aligned with the immediate feedback in copilot.js.
_SECRET = r"(?:passwords?|passcodes?|otps?|pin|cvv|cvc|verification codes?|one[ -]time (?:codes?|passwords?)|security codes?)"
_CARD = re.compile(r"\b(?:\d[ -]?){12,18}\d\b")
_VALUE = re.compile(r"\b" + _SECRET + r"\s*(?:(?:is\b|[:=])\s*\S+|\d{3,10}\b)", re.I)
_REQUEST = re.compile(
    r"\b(?:send|share|provide|tell|reply with|give|confirm|what is|what's|forward|paste|disclose|supply|need)\b"
    r"[^.!?]{0,50}?\b(?:" + _SECRET + r"|(?:full )?card number)\b(?![ -]reset\b)", re.I)
_SAFE = re.compile(r"\b(?:never|don't|do not|avoid|should not|shouldn't|won't|will not)(?: please| ever)? $", re.I)


def sensitive_reply(text):
    s = " ".join(text.replace("\u2019", "'").split())
    if _CARD.search(s) or _VALUE.search(s):
        return True
    for match in _REQUEST.finditer(s):
        if _SAFE.search(s[max(0, match.start() - 32):match.start()]):
            continue
        if re.search(r"\blast (?:four|4) digits\b[^.!?]*card number$", match.group(), re.I):
            continue
        return True
    return False


_ACTIONS = {
    "Account security": "Prioritize account protection and verify the reported activity with the security team.",
    "Duplicate payment": "Check the payment records before deciding whether a refund is due.",
    "Payment failure": "Check the payment error before suggesting another attempt.",
    "Account access": "Check which sign-in step failed and share the approved recovery steps.",
    "Subscription cancellation": "Verify the subscription and explain when cancellation takes effect.",
    "Invoice": "Locate the purchase and check how to retrieve its receipt.",
    "Order delivery": "Check the latest shipment status against the promised delivery date.",
    "Product return": "Check the return window and the condition of the item.",
    "Refund": "Review the order and confirm refund eligibility before promising payment.",
    "Email change": "Explain the profile update and the verification step.",
    "Delivery enquiry": "Verify delivery coverage and fees for the destination.",
}
_ORDER = {"Duplicate payment", "Order delivery", "Refund", "Invoice", "Product return"}


def case_context(ticket, messages):
    updates = [ticket.subject, ticket.description]
    for m in messages:
        if m.author_type == "customer":
            updates.append(m.text)
        elif m.reopen_reason:
            updates.append(m.reopen_reason)
    topics, refs, status = [], [], None
    for text in updates:
        for topic in analyze("", text)["labels"]:
            if topic in _ACTIONS and topic not in topics:
                topics.append(topic)
        for ref in sorted(order_references(text)):
            if ref not in refs:
                refs.append(ref)
        # A later clarification can supersede an earlier report of a pending charge.
        state_text = re.sub(r"\bneither (?:charge|transaction|payment) is pending\b", "", text, flags=re.I)
        if re.search(r"\b(?:still pending|is pending|are pending|not (?:yet )?completed|authorization hold)\b", state_text, re.I):
            status = "Pending charge reported"
        elif re.search(r"\b(?:both|two)\b[^.!?\n]{0,60}\b(?:completed|posted|settled)\b", text, re.I):
            status = "Both charges reported complete"
    if "Account security" in topics:
        topics.remove("Account security")
        topics.insert(0, "Account security")
    facts, missing, questions = [], [], []
    safe = []
    if refs:
        # Do not reflect long payment-like sequences in generated UI.
        safe = [ref.upper() if sum(c.isdigit() for c in ref) < 12 else "[masked]" for ref in refs]
        facts.append("Order " + ", ".join(safe))
    if status and "Duplicate payment" in topics:
        facts.append(status)
    if "Account security" not in topics:
        if set(topics) & _ORDER and not refs:
            missing.append("Order reference")
            questions.append("Could you share the order reference for this purchase?")
        if "Duplicate payment" in topics and not status:
            missing.append("Charge status")
            questions.append("Do both charges show as completed, or is either one pending?")
        if "Payment failure" in topics and not re.search(r"\berror (?:code|message) (?:is |was )?\S+", " ".join(updates), re.I):
            missing.append("Payment error")
            questions.append("What error appeared at checkout? Please leave out card and account details.")
    actions = list(dict.fromkeys(_ACTIONS[t] for t in topics))
    if len(refs) > 1:
        actions.insert(0, "Check which order is affected before acting on multiple references.")
    summary = " and ".join(topics) if topics else "Unclassified request"
    count = len(updates) - 2
    if count:
        summary += f" with {count} customer update" + ("s" if count > 1 else "")
    return {"references": safe, "summary": summary, "topics": topics, "facts": facts, "missing": missing,
            "question": " ".join(questions), "has_order": bool(refs),
            "actions": actions or ["Review the latest message and verify the applicable support policy."]}


def timeline(db, ticket, messages):
    events = [(ticket.created_at, "Ticket opened")]
    names = {"customer": "Customer replied", "agent": "Agent replied", "ai": "Assistant answered"}
    for m in messages:
        label = names.get(m.author_type)
        if m.reopen_reason is not None:
            label = "Customer reopened the ticket"
        elif m.system_event == "handoff":
            label = "Escalated to support"
        elif m.system_event == "confirmed":
            label = "Customer confirmed resolution"
        if label:
            events.append((m.created_at, label))
    assignments = []
    rows = db.execute(select(AuditLog.created_at, AuditLog.detail)
                      .where(AuditLog.action == "ticket_assigned", AuditLog.created_at >= ticket.created_at)
                      .order_by(AuditLog.id))
    for when, detail in rows:
        try:
            entry = json.loads(detail)
        except ValueError:
            continue
        if not isinstance(entry, dict) or entry.get("ticket_id") != ticket.id:
            continue
        uid = entry.get("agent_id")
        assignments.append((when, uid if isinstance(uid, int) else None))
    if assignments:
        ids = {uid for _, uid in assignments if uid is not None}
        names = dict(db.execute(select(User.id, User.name).where(User.id.in_(ids))).all())
        for index, (when, uid) in enumerate(assignments):
            events.append((when, ("Reassigned to " if index else "Assigned to ") + names.get(uid, "support")))
    return [{"at": at, "label": label} for at, label in sorted(events, key=lambda e: e[0].replace(tzinfo=None))]
