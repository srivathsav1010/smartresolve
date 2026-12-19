from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.database import get_db
from app.deps import get_current_user, log_action
from app.models import ROLE_CUSTOMER, User
from app.schemas import LoginIn, RegisterIn, TokenOut, UserOut
from app.security import create_token, hash_password, verify_password
from app.services import loginguard

DUMMY_HASH = hash_password("not-a-real-password")

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post("/register", response_model=UserOut, status_code=status.HTTP_201_CREATED)
def register(data: RegisterIn, db: Session = Depends(get_db)):
    """Public sign-up. Always creates a CUSTOMER; agents and admins are created by an admin."""
    email = data.email.strip().lower()
    if db.scalar(select(User).where(User.email == email)):
        raise HTTPException(status.HTTP_409_CONFLICT, "Email already registered")
    user = User(
        name=data.name.strip(),
        email=email,
        password_hash=hash_password(data.password),
        role=ROLE_CUSTOMER,
    )
    db.add(user)
    try:
        db.commit()
    except IntegrityError:  # two sign-ups with the same email at the same moment
        db.rollback()
        raise HTTPException(status.HTTP_409_CONFLICT, "Email already registered") from None
    db.refresh(user)
    log_action(db, user.id, "user_registered", f"email={email}")
    return user


@router.post("/login", response_model=TokenOut)
def login(data: LoginIn, request: Request, db: Session = Depends(get_db)):
    email = data.email.strip().lower()
    ip = request.client.host if request.client else "unknown"
    wait = loginguard.retry_after(email, ip)
    if wait:
        raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, "Too many failed attempts. Try again later.",
                            headers={"Retry-After": str(wait)})
    user = db.scalar(select(User).where(User.email == email))
    # Always do the same amount of hashing work, so the response time does not reveal which emails exist.
    ok = verify_password(data.password, user.password_hash if user else DUMMY_HASH)
    if user is None or not ok:
        loginguard.record_failure(email, ip)
        log_action(db, user.id if user else None, "login_failed", f"email={email[:100]}")
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Incorrect email or password")
    loginguard.clear(email, ip)
    log_action(db, user.id, "login_ok", f"role={user.role}")
    return TokenOut(access_token=create_token(user.id, user.role))


@router.get("/me", response_model=UserOut)
def me(user: User = Depends(get_current_user)):
    return user
