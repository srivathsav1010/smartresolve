from datetime import datetime, timezone

from sqlalchemy import DateTime, Float, ForeignKey, Integer, LargeBinary, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base

ROLE_CUSTOMER = "customer"
ROLE_AGENT = "agent"
ROLE_ADMIN = "admin"
ALL_ROLES = (ROLE_CUSTOMER, ROLE_AGENT, ROLE_ADMIN)


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(100))
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(String(255))
    role: Mapped[str] = mapped_column(String(20), default=ROLE_CUSTOMER)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    tickets: Mapped[list["Ticket"]] = relationship(
        back_populates="customer", foreign_keys="Ticket.customer_id"
    )


class Ticket(Base):
    """A support ticket.

    priority / sentiment / assigned_agent_id are filled in by later steps
    (AI classification and auto-assignment). In step 1 they stay empty.
    """

    __tablename__ = "tickets"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    customer_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    subject: Mapped[str] = mapped_column(String(200))
    description: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(30), default="open")
    priority: Mapped[str | None] = mapped_column(String(20), nullable=True)
    sentiment: Mapped[str | None] = mapped_column(String(20), nullable=True)
    assigned_agent_id: Mapped[int | None] = mapped_column(ForeignKey("users.id"), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    customer: Mapped[User] = relationship(back_populates="tickets", foreign_keys=[customer_id])


class AuditLog(Base):
    """Every important action is recorded here (used for AI decisions from step 5)."""

    __tablename__ = "audit_log"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    actor_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    action: Mapped[str] = mapped_column(String(60), index=True)
    detail: Mapped[str] = mapped_column(Text, default="")


class TicketEmbedding(Base):
    """Vector of a ticket (for duplicate detection) and the duplicate verdict.

    A separate table, so the tickets table is unchanged and existing databases keep working.
    `model` records which embedding engine made the vector; vectors from different engines are
    never compared with each other.
    """

    __tablename__ = "ticket_embeddings"

    ticket_id: Mapped[int] = mapped_column(ForeignKey("tickets.id"), primary_key=True)
    model: Mapped[str] = mapped_column(String(100))
    dim: Mapped[int] = mapped_column(Integer)
    vector: Mapped[bytes] = mapped_column(LargeBinary)
    duplicate_of_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    duplicate_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class KBArticle(Base):
    """One knowledge-base article. The vector is stored with it (see TicketEmbedding)."""

    __tablename__ = "kb_articles"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    title: Mapped[str] = mapped_column(String(300))
    content: Mapped[str] = mapped_column(Text)
    category: Mapped[str] = mapped_column(String(100), default="")
    source: Mapped[str] = mapped_column(String(200), default="manual")
    model: Mapped[str] = mapped_column(String(100), default="")
    dim: Mapped[int] = mapped_column(Integer, default=0)
    vector: Mapped[bytes] = mapped_column(LargeBinary, default=b"")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class ReplyDraft(Base):
    """An AI-drafted reply for a ticket, with the evidence it was based on."""

    __tablename__ = "reply_drafts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    ticket_id: Mapped[int] = mapped_column(ForeignKey("tickets.id"), index=True)
    text: Mapped[str] = mapped_column(Text, default="")
    no_answer: Mapped[bool] = mapped_column(Integer, default=0)
    reason: Mapped[str] = mapped_column(String(200), default="")
    sources_json: Mapped[str] = mapped_column(Text, default="[]")
    top_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    llm_model: Mapped[str] = mapped_column(String(100), default="")
    seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_by: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


REOPEN_NOTE = "The customer says the problem is not solved."
CONFIRMED_NOTE = "The customer confirmed that this solved the problem."
HUMAN_NOTE = "Thank you. Your request has been passed to a support agent, who will reply as soon as possible."


class TicketMessage(Base):
    """What the customer can read on a ticket: AI replies, agent replies, system notes."""

    __tablename__ = "ticket_messages"

    @property
    def system_event(self) -> str | None:
        if self.author_type == "system":
            return {CONFIRMED_NOTE: "confirmed", HUMAN_NOTE: "handoff"}.get(self.text)
        return None

    @property
    def reopen_reason(self) -> str | None:
        """Read existing reopen notes. Empty string means reopened without a comment."""
        if self.author_type != "system":
            return None
        if self.text == REOPEN_NOTE:
            return ""
        prefix = REOPEN_NOTE + " Reason: "
        return self.text[len(prefix):] if self.text.startswith(prefix) else None

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    ticket_id: Mapped[int] = mapped_column(ForeignKey("tickets.id"), index=True)
    author_type: Mapped[str] = mapped_column(String(20))  # "ai" | "agent" | "customer" | "system"
    author_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    text: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class GateDecision(Base):
    """The confidence gate's decision for a ticket, with every number behind it."""

    __tablename__ = "gate_decisions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    ticket_id: Mapped[int] = mapped_column(ForeignKey("tickets.id"), index=True)
    decision: Mapped[str] = mapped_column(String(20))  # "auto_resolve" | "escalate"
    score: Mapped[float] = mapped_column(Float)
    threshold: Mapped[float] = mapped_column(Float)
    override: Mapped[str] = mapped_column(String(40), default="")  # why the score was not used, if so
    reason: Mapped[str] = mapped_column(String(400), default="")
    signals_json: Mapped[str] = mapped_column(Text, default="{}")
    draft_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class AgentProfile(Base):
    """Skills and capacity of an agent. An agent without a profile is a generalist with default capacity."""

    __tablename__ = "agent_profiles"

    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), primary_key=True)
    skills_json: Mapped[str] = mapped_column(Text, default="[]")  # categories, e.g. ["Billing and Payments"]
    max_open: Mapped[int] = mapped_column(Integer, default=5)
    active: Mapped[bool] = mapped_column(Integer, default=1)


class TicketWorkflow(Base):
    """What happens to a ticket once a human is needed: its category, who it was assigned to and why,
    and the SLA clock (first response). A separate table, so older databases keep working."""

    __tablename__ = "ticket_workflow"

    ticket_id: Mapped[int] = mapped_column(ForeignKey("tickets.id"), primary_key=True)
    category: Mapped[str] = mapped_column(String(100), default="General")
    category_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    assignment_reason: Mapped[str] = mapped_column(String(300), default="")
    assigned_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    escalated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    sla_priority: Mapped[str] = mapped_column(String(20), default="Medium")
    due_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    responded_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    warned_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    breached_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class Notification(Base):
    """An in-app notification for one user (assignment, SLA warning, SLA breach)."""

    __tablename__ = "notifications"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    kind: Mapped[str] = mapped_column(String(30))
    ticket_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    text: Mapped[str] = mapped_column(String(400))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    read_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class CannedResponse(Base):
    """A ready-made reply an agent can insert (Module 7). Never deleted, only deactivated."""

    __tablename__ = "canned_responses"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    title: Mapped[str] = mapped_column(String(120))
    category: Mapped[str] = mapped_column(String(50), default="General")
    body: Mapped[str] = mapped_column(Text)
    active: Mapped[bool] = mapped_column(Integer, default=1)
    created_by: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class CsatSurvey(Base):
    """The customer's 1-5 rating of a resolved ticket (one per ticket; the customer may change it)."""

    __tablename__ = "csat_surveys"

    ticket_id: Mapped[int] = mapped_column(ForeignKey("tickets.id"), primary_key=True)
    customer_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    rating: Mapped[int] = mapped_column(Integer)
    comment: Mapped[str] = mapped_column(String(1000), default="")
    handled_by: Mapped[int | None] = mapped_column(Integer, nullable=True)  # agent id; None = the AI assistant
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

# Internal collaboration is deliberately separate from customer-visible messages.
class StaffNote(Base):
    __tablename__ = "staff_notes"
    id: Mapped[int] = mapped_column(primary_key=True)
    ticket_id: Mapped[int] = mapped_column(ForeignKey("tickets.id"), index=True)
    author_id: Mapped[int] = mapped_column(ForeignKey("users.id"))
    text: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class TicketTag(Base):
    __tablename__ = "ticket_tags"
    ticket_id: Mapped[int] = mapped_column(ForeignKey("tickets.id"), primary_key=True)
    tag: Mapped[str] = mapped_column(String(30), primary_key=True)


class RelatedTicket(Base):
    __tablename__ = "related_tickets"
    # Store a pair once, in ascending order.
    left_id: Mapped[int] = mapped_column(ForeignKey("tickets.id"), primary_key=True)
    right_id: Mapped[int] = mapped_column(ForeignKey("tickets.id"), primary_key=True)
