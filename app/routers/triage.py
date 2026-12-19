from fastapi import APIRouter, Depends

from app.ai.triage import triage_ticket
from app.deps import require_roles
from app.models import ROLE_ADMIN, ROLE_AGENT, User
from app.schemas import TicketIn

router = APIRouter(prefix="/triage", tags=["triage"])


@router.post("/preview")
def preview(data: TicketIn, _: User = Depends(require_roles(ROLE_AGENT, ROLE_ADMIN))):
    """Shows what the AI would decide for a text, without creating a ticket."""
    return triage_ticket(data.subject, data.description).to_dict()
