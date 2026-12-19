from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.database import get_db
from app.deps import log_action, require_roles
from app.models import ROLE_ADMIN, AuditLog, User
from app.schemas import AdminCreateUserIn, AuditOut, UserOut
from app.security import hash_password

router = APIRouter(prefix="/admin", tags=["admin"])


@router.post("/users", response_model=UserOut, status_code=status.HTTP_201_CREATED)
def create_user(
    data: AdminCreateUserIn,
    admin: User = Depends(require_roles(ROLE_ADMIN)),
    db: Session = Depends(get_db),
):
    email = data.email.strip().lower()
    if db.scalar(select(User).where(User.email == email)):
        raise HTTPException(status.HTTP_409_CONFLICT, "Email already registered")
    user = User(
        name=data.name.strip(),
        email=email,
        password_hash=hash_password(data.password),
        role=data.role,
    )
    db.add(user)
    try:
        db.commit()
    except IntegrityError:  # two sign-ups with the same email at the same moment
        db.rollback()
        raise HTTPException(status.HTTP_409_CONFLICT, "Email already registered") from None
    db.refresh(user)
    log_action(db, admin.id, "user_created_by_admin", f"user_id={user.id} role={user.role}")
    return user


@router.get("/users", response_model=list[UserOut])
def list_users(
    _: User = Depends(require_roles(ROLE_ADMIN)),
    db: Session = Depends(get_db),
):
    return list(db.scalars(select(User).order_by(User.id)))


@router.get("/audit-log", response_model=list[AuditOut])
def audit_log(
    limit: int = 100,
    _: User = Depends(require_roles(ROLE_ADMIN)),
    db: Session = Depends(get_db),
):
    limit = max(1, min(limit, 500))
    return list(db.scalars(select(AuditLog).order_by(AuditLog.id.desc()).limit(limit)))
