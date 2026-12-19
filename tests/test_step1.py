from datetime import timedelta

import jwt

from app.config import ALGORITHM, SECRET_KEY
from app.models import AuditLog, utcnow
from app.security import hash_password, verify_password
from tests.conftest import register_customer

TICKET = {"subject": "Payment deducted twice", "description": "I was charged twice for order 48213."}


# ---------- security helpers ----------
def test_password_hash_and_verify():
    stored = hash_password("Secret123!")
    assert stored != "Secret123!"
    assert verify_password("Secret123!", stored)
    assert not verify_password("wrong", stored)
    assert not verify_password("anything", "not-a-valid-hash")


def test_hash_is_salted():
    assert hash_password("same") != hash_password("same")


# ---------- registration and login ----------
def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_register_creates_customer_even_if_role_is_sent(client):
    r = client.post(
        "/auth/register",
        json={"name": "Eve", "email": "Eve@Test.com", "password": "Passw0rd!x", "role": "admin"},
    )
    assert r.status_code == 201
    body = r.json()
    assert body["role"] == "customer"  # role in the request must be ignored
    assert body["email"] == "eve@test.com"  # normalised to lower case
    assert "password" not in body and "password_hash" not in body


def test_duplicate_email_rejected(client):
    register_customer(client, "dup@test.com")
    r = client.post(
        "/auth/register", json={"name": "Dup", "email": "DUP@test.com", "password": "Passw0rd!x"}
    )
    assert r.status_code == 409


def test_register_validation(client):
    bad = [
        {"name": "A", "email": "a@test.com", "password": "Passw0rd!x"},  # name too short
        {"name": "Alice", "email": "not-an-email", "password": "Passw0rd!x"},
        {"name": "Alice", "email": "a@test.com", "password": "short"},  # password too short
    ]
    for payload in bad:
        assert client.post("/auth/register", json=payload).status_code == 422


def test_login_wrong_password_and_unknown_user(client):
    register_customer(client, "bob@test.com")
    r1 = client.post("/auth/login", json={"email": "bob@test.com", "password": "wrong-password"})
    r2 = client.post("/auth/login", json={"email": "nobody@test.com", "password": "whatever123"})
    assert r1.status_code == 401 and r2.status_code == 401
    assert r1.json() == r2.json()  # same message, so attackers cannot tell which emails exist


def test_me_requires_token(client):
    assert client.get("/auth/me").status_code == 401
    assert client.get("/auth/me", headers={"Authorization": "Bearer garbage"}).status_code == 401


def test_me_returns_current_user(client):
    headers = register_customer(client, "me@test.com")
    r = client.get("/auth/me", headers=headers)
    assert r.status_code == 200 and r.json()["email"] == "me@test.com"


def test_expired_token_rejected(client, db_session):
    headers = register_customer(client, "old@test.com")
    user_id = client.get("/auth/me", headers=headers).json()["id"]
    expired = jwt.encode(
        {"sub": str(user_id), "role": "customer", "exp": utcnow() - timedelta(minutes=1)},
        SECRET_KEY,
        algorithm=ALGORITHM,
    )
    assert client.get("/auth/me", headers={"Authorization": f"Bearer {expired}"}).status_code == 401


def test_token_signed_with_other_key_rejected(client):
    register_customer(client, "forged@test.com")
    forged = jwt.encode(
        {"sub": "1", "role": "admin", "exp": utcnow() + timedelta(minutes=5)},
        "some-other-secret-key-that-is-long-enough-123",
        algorithm=ALGORITHM,
    )
    assert client.get("/auth/me", headers={"Authorization": f"Bearer {forged}"}).status_code == 401


# ---------- tickets and role-based access ----------
def test_customer_can_create_and_list_own_tickets(client):
    headers = register_customer(client, "c1@test.com")
    r = client.post("/tickets", json=TICKET, headers=headers)
    assert r.status_code == 201
    t = r.json()
    assert t["status"] == "open"
    # Module 2: new tickets are classified automatically
    assert t["priority"] in ("Low", "Medium", "High", "Critical")
    assert t["sentiment"] in ("Positive", "Neutral", "Negative")
    mine = client.get("/tickets/mine", headers=headers).json()
    assert [x["id"] for x in mine] == [t["id"]]


def test_ticket_validation(client):
    headers = register_customer(client, "c2@test.com")
    assert client.post("/tickets", json={"subject": "Hi", "description": "too short"}, headers=headers).status_code == 422


def test_tickets_require_login(client):
    assert client.post("/tickets", json=TICKET).status_code == 401
    assert client.get("/tickets/mine").status_code == 401


def test_customer_cannot_see_other_customers_ticket(client):
    h1 = register_customer(client, "owner@test.com")
    h2 = register_customer(client, "other@test.com")
    ticket_id = client.post("/tickets", json=TICKET, headers=h1).json()["id"]
    assert client.get(f"/tickets/{ticket_id}", headers=h1).status_code == 200
    assert client.get(f"/tickets/{ticket_id}", headers=h2).status_code == 404
    assert client.get("/tickets/mine", headers=h2).json() == []


def test_customer_cannot_list_all_tickets(client):
    headers = register_customer(client, "nolist@test.com")
    assert client.get("/tickets", headers=headers).status_code == 403


def test_agent_and_admin_can_list_all_tickets(client, agent_headers, admin_headers):
    h = register_customer(client, "someone@test.com")
    client.post("/tickets", json=TICKET, headers=h)
    assert len(client.get("/tickets", headers=agent_headers).json()) == 1
    assert len(client.get("/tickets", headers=admin_headers).json()) == 1


def test_agent_can_read_any_ticket_but_not_create(client, agent_headers):
    h = register_customer(client, "own@test.com")
    tid = client.post("/tickets", json=TICKET, headers=h).json()["id"]
    assert client.get(f"/tickets/{tid}", headers=agent_headers).status_code == 200
    assert client.post("/tickets", json=TICKET, headers=agent_headers).status_code == 403


def test_missing_ticket_is_404(client, agent_headers):
    assert client.get("/tickets/9999", headers=agent_headers).status_code == 404


# ---------- admin area ----------
def test_admin_endpoints_blocked_for_customers_and_agents(client, agent_headers):
    cust = register_customer(client, "plain@test.com")
    for headers in (cust, agent_headers):
        assert client.get("/admin/users", headers=headers).status_code == 403
        assert client.get("/admin/audit-log", headers=headers).status_code == 403
        r = client.post(
            "/admin/users",
            json={"name": "Hacker", "email": "h@test.com", "password": "Passw0rd!x", "role": "admin"},
            headers=headers,
        )
        assert r.status_code == 403


def test_admin_can_create_agent_who_can_then_login(client, admin_headers):
    r = client.post(
        "/admin/users",
        json={"name": "New Agent", "email": "newagent@test.com", "password": "Agent@12345", "role": "agent"},
        headers=admin_headers,
    )
    assert r.status_code == 201 and r.json()["role"] == "agent"
    r = client.post("/auth/login", json={"email": "newagent@test.com", "password": "Agent@12345"})
    assert r.status_code == 200


def test_admin_cannot_create_invalid_role(client, admin_headers):
    r = client.post(
        "/admin/users",
        json={"name": "Odd Role", "email": "odd@test.com", "password": "Passw0rd!x", "role": "superuser"},
        headers=admin_headers,
    )
    assert r.status_code == 422


def test_admin_lists_users_without_password_data(client, admin_headers):
    users = client.get("/admin/users", headers=admin_headers).json()
    assert len(users) >= 1
    assert all("password" not in u and "password_hash" not in u for u in users)


# ---------- audit log ----------
def test_audit_log_records_actions(client, admin_headers, db_session):
    h = register_customer(client, "audit@test.com")
    client.post("/tickets", json=TICKET, headers=h)
    client.post("/auth/login", json={"email": "audit@test.com", "password": "wrong-password"})
    actions = {a["action"] for a in client.get("/admin/audit-log", headers=admin_headers).json()}
    assert {"user_registered", "login_ok", "ticket_created", "login_failed"} <= actions
    assert db_session.query(AuditLog).count() >= 4


def test_audit_log_never_stores_passwords(client, admin_headers):
    register_customer(client, "nopw@test.com", password="UniquePass#789")
    client.post("/auth/login", json={"email": "nopw@test.com", "password": "AnotherWrong#456"})
    dump = str(client.get("/admin/audit-log", headers=admin_headers).json())
    assert "UniquePass#789" not in dump and "AnotherWrong#456" not in dump
