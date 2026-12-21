from datetime import datetime
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

# Whitespace is trimmed BEFORE the length rules, so "   " is empty and is rejected.
Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=2, max_length=100)]
Subject = Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=200)]
Description = Annotated[str, StringConstraints(strip_whitespace=True, min_length=10, max_length=5000)]
ReplyText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=2, max_length=5000)]
Reason = Annotated[str, StringConstraints(strip_whitespace=True, max_length=500)]

EMAIL_PATTERN = r"^[^@\s]+@[^@\s]+\.[^@\s]+$"


class RegisterIn(BaseModel):
    name: Name
    email: str = Field(pattern=EMAIL_PATTERN, max_length=255)
    password: str = Field(min_length=8, max_length=128)


class AdminCreateUserIn(RegisterIn):
    role: str = Field(pattern="^(customer|agent|admin)$")


class LoginIn(BaseModel):
    email: str = Field(min_length=1, max_length=255)
    password: str = Field(min_length=1, max_length=128)


class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    email: str
    role: str


class TicketIn(BaseModel):
    subject: Subject
    description: Description


class TicketOut(BaseModel):
    tags: list[str] = Field(default_factory=list)
    model_config = ConfigDict(from_attributes=True)

    id: int
    customer_id: int
    subject: str
    description: str
    status: str
    priority: str | None
    sentiment: str | None
    assigned_agent_id: int | None
    created_at: datetime
    possible_duplicate: bool = False
    duplicate_of_id: int | None = None  # shown to agents/admins only
    duplicate_score: float | None = None  # shown to agents/admins only
    # Module 6 (agents/admins only)
    category: str | None = None
    assigned_agent_name: str | None = None
    assignment_reason: str | None = None
    sla_state: str | None = None  # running | at_risk | breached | met | met_late
    sla_due_at: datetime | None = None
    sla_minutes_left: float | None = None


class SimilarOut(BaseModel):
    ticket_id: int
    subject: str
    status: str
    priority: str | None
    score: float


class AuditOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    created_at: datetime
    actor_id: int | None
    action: str
    detail: str


class KBArticleIn(BaseModel):
    title: str = Field(min_length=3, max_length=300)
    content: str = Field(min_length=20, max_length=4000)
    category: str = Field(default="", max_length=100)


class KBArticleOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    title: str
    category: str
    source: str
    created_at: datetime


class KBArticleFull(KBArticleOut):
    content: str


class KBSearchIn(BaseModel):
    query: str = Field(min_length=2, max_length=2000)
    top_k: int = Field(default=3, ge=1, le=10)


class KBHit(BaseModel):
    id: int
    title: str
    category: str
    score: float
    snippet: str


class DraftOut(BaseModel):
    agent_text: str = ""
    id: int
    ticket_id: int
    text: str
    no_answer: bool
    reason: str
    sources: list[dict]
    cited_ids: list[int]
    top_score: float | None
    llm_model: str
    seconds: float | None
    created_at: datetime


class MessageOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    author_type: str
    text: str
    reopen_reason: str | None = None
    system_event: str | None = None
    created_at: datetime


class ReopenIn(BaseModel):
    reason: Reason = ""


class GateOut(BaseModel):
    ticket_id: int
    decision: str
    score: float
    threshold: float
    override: str
    reason: str
    signals: dict
    created_at: datetime


class AgentOut(BaseModel):
    user_id: int
    name: str
    email: str
    skills: list[str]
    max_open: int
    active: bool
    open_tickets: int


class AgentIn(BaseModel):
    skills: list[str] = Field(default_factory=list, max_length=20)
    max_open: int = Field(default=5, ge=1, le=50)
    active: bool = True


class AssignIn(BaseModel):
    agent_id: int
    force: bool = False  # admin may exceed the agent's capacity on purpose


class CustomerReplyIn(BaseModel):
    text: ReplyText


class AgentReplyIn(BaseModel):
    text: ReplyText
    resolve: bool = False


class NotificationOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    kind: str
    ticket_id: int | None
    text: str
    created_at: datetime
    read_at: datetime | None


# ---------- Module 7 ----------
CannedTitle = Annotated[str, StringConstraints(strip_whitespace=True, min_length=2, max_length=120)]
CannedBody = Annotated[str, StringConstraints(strip_whitespace=True, min_length=5, max_length=2000)]
CannedCategory = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=50)]
Comment = Annotated[str, StringConstraints(strip_whitespace=True, max_length=1000)]


class CannedIn(BaseModel):
    title: CannedTitle
    category: CannedCategory = "General"
    body: CannedBody
    active: bool = True


class CannedOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    title: str
    category: str
    body: str
    active: bool


class CsatIn(BaseModel):
    rating: int = Field(ge=1, le=5)
    comment: Comment = ""


class CsatOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    ticket_id: int
    rating: int
    comment: str
    created_at: datetime
