"""Change a user's password from the command line (the demo passwords must be changed before real use).

    python -m app.set_password admin@smartresolve.local

You are asked for the new password twice (it is not shown). Minimum 8 characters, and it must not be one of the
published demo passwords. The change is written to the audit log (never the password itself)."""
import getpass
import sys

from sqlalchemy import select

from app.database import SessionLocal, init_db
from app.deps import log_action
from app.models import User
from app.security import hash_password

DEMO_PASSWORDS = {"Admin@12345", "Agent@12345", "Customer@12345"}


def set_password(db, email: str, new: str) -> None:
    user = db.scalar(select(User).where(User.email == email.strip().lower()))
    if user is None:
        raise ValueError(f"No user with email {email!r}.")
    if len(new) < 8:
        raise ValueError("The password must have at least 8 characters.")
    if new in DEMO_PASSWORDS:
        raise ValueError("That is one of the published demo passwords. Choose a different one.")
    user.password_hash = hash_password(new)
    db.commit()
    log_action(db, None, "password_changed_cli", f"user_id={user.id}")


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        raise SystemExit("Usage: python -m app.set_password user@example.com")
    first, second = getpass.getpass("New password: "), getpass.getpass("Repeat it: ")
    if first != second:
        raise SystemExit("The two passwords differ. Nothing was changed.")
    init_db()
    db = SessionLocal()
    try:
        set_password(db, args[0], first)
    except ValueError as exc:
        raise SystemExit(str(exc))
    finally:
        db.close()
    print(f"Password changed for {args[0]}. Existing logins stay valid until they expire (60 minutes).")


if __name__ == "__main__":
    main()
