"""Exercise the local application using only temporary synthetic demo data."""
import os
import secrets
import subprocess
import sys
import tempfile
from pathlib import Path


def check():
    from fastapi.testclient import TestClient
    from app.main import app
    from app.seed import DEMO_USERS

    with TestClient(app) as client:
        assert client.get("/").status_code == 200
        health = client.get("/health").json()
        assert health["priority_engine"] == "tfidf-logreg+rules", health
        assert client.get("/openapi.json").json()["info"]["version"] == health["version"]
        assert client.get("/tickets").status_code == 401
        for _, email, password, role in DEMO_USERS:
            auth = client.post("/auth/login", json={"email": email, "password": password})
            assert auth.status_code == 200, role
            headers = {"Authorization": "Bearer " + auth.json()["access_token"]}
            assert client.get("/auth/me", headers=headers).json()["role"] == role
            if role == "admin":
                assert len(client.get("/kb", headers=headers).json()) >= 1
            overview = client.get("/analytics/overview", headers=headers)
            assert overview.status_code == (403 if role == "customer" else 200)
        print("Smoke checks passed", health)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as tmp:
        env = dict(os.environ, SMARTRESOLVE_DB="sqlite:///" + (Path(tmp) / "demo.db").as_posix(),
                   SMARTRESOLVE_SECRET=secrets.token_hex(32), SMARTRESOLVE_OLLAMA_AUTOSTART="0",
                   SMARTRESOLVE_EMBEDDING_BACKEND="hashing", SMARTRESOLVE_SENTIMENT_BACKEND="lexicon",
                   SMARTRESOLVE_PRIORITY_MODEL=str(root / "models/priority.joblib"), HF_HUB_OFFLINE="1")
        for args in [["-m", "app.seed"], ["-m", "app.kb.cli", "import-json", "kb/sample_articles.json"],
                     ["-c", "from scripts.smoke import check; check()"]]:
            subprocess.run([sys.executable, "-B", *args], cwd=root, env=env, check=True)
