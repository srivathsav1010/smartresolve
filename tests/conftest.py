import os
from pathlib import Path

# Tests must never download models or depend on a model file on disk.
os.environ["SMARTRESOLVE_SENTIMENT_BACKEND"] = "lexicon"
os.environ["SMARTRESOLVE_EMBEDDING_BACKEND"] = "hashing"
os.environ["SMARTRESOLVE_PIPELINE"] = "off"  # module 5 tests switch it on
os.environ["SMARTRESOLVE_PRIORITY_MODEL"] = str(Path(__file__).parent / "no_such_model.joblib")

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.database import Base, get_db
from app.main import app
from app.models import ROLE_ADMIN, ROLE_AGENT, User
from app.security import hash_password


@pytest.fixture(autouse=True)
def fresh_ai_services():
    """Every test starts with freshly chosen AI engines."""
    from app.ai.embeddings import reset_embedder
    from app.ai.llm import reset_llm
    from app.ai.priority import reset_priority_service
    from app.ai.sentiment import reset_sentiment_service

    from app.services import loginguard

    loginguard.reset()
    reset_priority_service()
    reset_sentiment_service()
    reset_embedder()
    reset_llm()
    yield
    reset_priority_service()
    reset_sentiment_service()
    reset_embedder()
    reset_llm()


@pytest.fixture()
def db_session():
    """A fresh in-memory database for every test."""
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    from app import models  # noqa: F401

    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    session = Session()
    yield session
    session.close()


@pytest.fixture()
def client(db_session):
    def override_get_db():
        yield db_session

    app.dependency_overrides[get_db] = override_get_db
    from app import database as _database
    from app.services import pipeline as _pipeline

    _saved = (_database.open_session, _pipeline.CLOSE_SESSION, _database.CLOSE_SESSION)
    _database.CLOSE_SESSION = False
    _database.open_session = lambda: db_session  # background work uses the test database
    _pipeline.CLOSE_SESSION = False
    # Not using "with TestClient(app)" so the real startup (file database) does not run.
    yield TestClient(app)
    app.dependency_overrides.clear()
    _database.open_session, _pipeline.CLOSE_SESSION, _database.CLOSE_SESSION = _saved


def make_user(db, email, role, password="Passw0rd!x", name="Test User"):
    user = User(name=name, email=email, password_hash=hash_password(password), role=role)
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


def login(client, email, password="Passw0rd!x"):
    r = client.post("/auth/login", json={"email": email, "password": password})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


@pytest.fixture()
def admin_headers(client, db_session):
    make_user(db_session, "admin@test.com", ROLE_ADMIN)
    return login(client, "admin@test.com")


@pytest.fixture()
def agent_headers(client, db_session):
    make_user(db_session, "agent@test.com", ROLE_AGENT)
    return login(client, "agent@test.com")


def register_customer(client, email, password="Passw0rd!x", name="Cust Omer"):
    r = client.post("/auth/register", json={"name": name, "email": email, "password": password})
    assert r.status_code == 201, r.text
    return login(client, email, password)
