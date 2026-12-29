"""Exercise the local application using only temporary synthetic demo data."""
import os
import secrets
import subprocess
import sys
import tempfile
from pathlib import Path


def check(expected_engine, temporary_db):
    from fastapi.testclient import TestClient
    from app.config import DATABASE_URL

    if DATABASE_URL != temporary_db:
        raise RuntimeError("Smoke checks require the temporary demo database")

    from app.ai.llm import set_llm
    from app.main import app
    from app.seed import DEMO_USERS

    class OfflineLLM:
        model = "offline-smoke"

        def chat(self, messages):
            return "NO_ANSWER"

    set_llm(OfflineLLM())
    agents = {}
    with TestClient(app) as client:
        assert client.get("/").status_code == 200
        health = client.get("/health").json()
        assert health["priority_engine"] == expected_engine, health
        assert client.get("/openapi.json").json()["info"]["version"] == health["version"]
        assert client.get("/tickets").status_code == 401
        for _, email, password, role in DEMO_USERS:
            auth = client.post("/auth/login", json={"email": email, "password": password})
            assert auth.status_code == 200, role
            headers = {"Authorization": "Bearer " + auth.json()["access_token"]}
            user = client.get("/auth/me", headers=headers).json()
            assert user["role"] == role
            if role == "admin":
                admin = headers
                assert len(client.get("/kb", headers=headers).json()) >= 1
            elif role == "agent":
                agents[user["id"]] = headers
            elif role == "customer":
                customer = headers
            overview = client.get("/analytics/overview", headers=headers)
            assert overview.status_code == (403 if role == "customer" else 200)
        created = client.post("/tickets", headers=customer, json={
            "subject": "Card statement",
            "description": "I see two completed charges for the same purchase on my card and I am furious.",
        })
        assert created.status_code == 201, created.text
        path = f"/tickets/{created.json()['id']}"
        ticket = client.get(path, headers=admin).json()
        assert ticket["status"] == "escalated", ticket
        agent = agents[ticket["assigned_agent_id"]]
        reply = "We have reviewed both transactions for this demo order."
        result = client.post(path + "/reply", headers=agent, json={"text": reply, "resolve": True})
        assert result.is_success, result.text
        assert client.get(path + "/messages", headers=customer).json()[-1]["text"] == reply
        for headers in (customer, admin):
            assert client.get(path, headers=headers).json()["status"] == "resolved"
        print("Smoke checks passed", health)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as tmp:
        env = dict(os.environ, SMARTRESOLVE_DB="sqlite:///" + (Path(tmp) / "demo.db").as_posix(),
                   SMARTRESOLVE_SECRET=secrets.token_hex(32), SMARTRESOLVE_OLLAMA_AUTOSTART="0",
                   SMARTRESOLVE_EMBEDDING_BACKEND="hashing", SMARTRESOLVE_SENTIMENT_BACKEND="lexicon",
                   SMARTRESOLVE_PIPELINE="on", HF_HUB_OFFLINE="1")
        for args in [["-m", "app.seed"], ["-m", "app.kb.cli", "import-json", "kb/sample_articles.json"]]:
            subprocess.run([sys.executable, "-B", *args], cwd=root, env=env, check=True)
        for filename, engine in [("priority.joblib", "tfidf-logreg+rules"),
                                 ("priority-neighbors.joblib", "tfidf-logreg-neighbors+rules"),
                                 ("priority-coverage.joblib", "tfidf-logreg-coverage+rules")]:
            env["SMARTRESOLVE_PRIORITY_MODEL"] = str(root / "models" / filename)
            subprocess.run([sys.executable, "-B", "-c", "import sys; from scripts.smoke import check; check(*sys.argv[1:])",
                            engine, env["SMARTRESOLVE_DB"]], cwd=root, env=env, check=True)
