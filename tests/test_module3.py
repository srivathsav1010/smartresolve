import json

import numpy as np

from app.ai.duplicates import check_and_store, similar_to_ticket
from app.ai.embeddings import HashingEmbedder, TransformerEmbedder, get_embedder
from app.ai.priority import HybridPriority, get_priority_service
from app.ai.triage import triage_ticket
from app.models import Ticket, TicketEmbedding
from tests.conftest import register_customer

A = {"subject": "Payment deducted twice", "description": "I was charged twice for order 48213, please refund one payment."}
A_PARAPHRASE = {"subject": "Payment deducted twice", "description": "I was charged twice for order 48213, please refund the extra payment."}
OTHER = {"subject": "Change my email", "description": "How can I update the email address stored on my profile page?"}


# ---------- Module 2c: hybrid priority ----------
class _FakeModel:
    name = "fake-ml"

    def __init__(self, label, conf=0.7):
        self.label, self.conf = label, conf

    def predict(self, text):
        return self.label, self.conf


def test_rules_escalate_over_model_for_danger_phrases():
    engine = HybridPriority(_FakeModel("Low"))
    label, conf, why = engine.predict_ex("Account hacked. Someone used my card for fraud.")
    assert (label, why) == ("Critical", "rules-escalation")
    label, _, why = engine.predict_ex("Order problem. I was charged twice for it.")
    assert (label, why) == ("High", "rules-escalation")


def test_rules_never_lower_the_model_priority():
    # Model says Critical; a "Low" style phrase must not reduce it, and High rules must not lower Critical.
    engine = HybridPriority(_FakeModel("Critical"))
    assert engine.predict_ex("How do I change my email?")[::2] == ("Critical", "model")
    assert engine.predict_ex("I was charged twice")[::2] == ("Critical", "model")


def test_model_decides_when_no_danger_phrase():
    engine = HybridPriority(_FakeModel("Medium", 0.66))
    assert engine.predict_ex("The page layout looks odd on my phone.") == ("Medium", 0.66, "model")


def test_hybrid_name_and_triage_reports_reason(monkeypatch):
    from app.ai import priority as pr

    pr._service = HybridPriority(_FakeModel("Low"))
    try:
        d = triage_ticket("Fraud", "My account was hacked and money is gone.").to_dict()
        assert d["priority_decided_by"] == "rules-escalation"
        assert d["priority_engine"] == "fake-ml+rules"
        assert d["base_priority"] == "Critical"
    finally:
        pr.reset_priority_service()


def test_rules_alone_report_rules_as_decider():
    assert get_priority_service().name == "rules"
    assert triage_ticket("Help", "How do I change my email address?").priority_decided_by == "rules"


# ---------- embeddings ----------
def test_hashing_embedder_is_stable_and_normalised():
    e = HashingEmbedder()
    v1, v2 = e.encode(["I was charged twice"]), e.encode(["I was charged twice"])
    assert np.allclose(v1, v2)
    assert abs(float(np.linalg.norm(v1[0])) - 1.0) < 1e-5
    assert float(np.linalg.norm(e.encode([""])[0])) == 0.0  # empty text -> zero vector, no crash


def test_hashing_similarity_ranks_related_above_unrelated():
    e = HashingEmbedder()
    a, b, c = e.encode([
        "I was charged twice for order 48213",
        "charged twice for my order 48213 please refund",
        "How do I change my email address",
    ])
    assert float(a @ b) > float(a @ c) + 0.3


def test_transformer_embedder_with_fake_loader():
    import pytest

    torch = pytest.importorskip("torch")  # needs the AI libraries (skipped where torch is not installed)

    class Tok:
        def __call__(self, texts, **kw):
            n = len(texts)
            return {"attention_mask": torch.ones(n, 3, dtype=torch.long), "input_ids": torch.ones(n, 3, dtype=torch.long)}

    class Model:
        def __call__(self, **batch):
            n = batch["input_ids"].shape[0]

            class Out:
                last_hidden_state = torch.arange(n * 3 * 4, dtype=torch.float32).reshape(n, 3, 4) + 1

            return Out()

    emb = TransformerEmbedder("fake/mini-model", loader=lambda name: (Tok(), Model()))
    out = emb.encode(["a", "b"])
    assert out.shape == (2, 4) and emb.dim == 4
    assert np.allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-5)
    assert emb.name == "mini-model" and emb.kind == "embedding"


def test_auto_backend_falls_back_to_hashing(monkeypatch):
    from app.ai import embeddings as em

    monkeypatch.setenv("SMARTRESOLVE_EMBEDDING_BACKEND", "auto")
    monkeypatch.setattr(em, "_load_hf", lambda name: (_ for _ in ()).throw(OSError("offline")))
    em.reset_embedder()
    assert get_embedder().name == "hashing-v1"


def test_strict_transformer_backend_raises(monkeypatch):
    import pytest
    from app.ai import embeddings as em

    monkeypatch.setenv("SMARTRESOLVE_EMBEDDING_BACKEND", "transformer")
    monkeypatch.setattr(em, "_load_hf", lambda name: (_ for _ in ()).throw(OSError("offline")))
    em.reset_embedder()
    with pytest.raises(OSError):
        get_embedder()


# ---------- duplicate detection through the API ----------
def test_first_ticket_is_not_a_duplicate_and_repeat_is(client, agent_headers):
    c1 = register_customer(client, "d1@test.com")
    c2 = register_customer(client, "d2@test.com")
    first = client.post("/tickets", json=A, headers=c1).json()
    second = client.post("/tickets", json=A_PARAPHRASE, headers=c2).json()
    unrelated = client.post("/tickets", json=OTHER, headers=c2).json()
    flags = {t["id"]: t["possible_duplicate"] for t in client.get("/tickets", headers=agent_headers).json()}
    assert flags[first["id"]] is False and flags[second["id"]] is True and flags[unrelated["id"]] is False
    # customers never see the flag (it is computed across all customers)
    assert second["possible_duplicate"] is False and first["possible_duplicate"] is False


def test_customer_does_not_see_which_ticket_matched_but_staff_do(client, agent_headers):
    c1 = register_customer(client, "p1@test.com")
    c2 = register_customer(client, "p2@test.com")
    first = client.post("/tickets", json=A, headers=c1).json()
    second = client.post("/tickets", json=A_PARAPHRASE, headers=c2).json()
    assert second["duplicate_of_id"] is None and second["duplicate_score"] is None  # customer view
    mine = client.get("/tickets/mine", headers=c2).json()[0]
    assert mine["possible_duplicate"] is False and mine["duplicate_of_id"] is None
    staff_view = client.get(f"/tickets/{second['id']}", headers=agent_headers).json()
    assert staff_view["duplicate_of_id"] == first["id"] and staff_view["duplicate_score"] > 0.6
    listed = {t["id"]: t for t in client.get("/tickets", headers=agent_headers).json()}
    assert listed[second["id"]]["duplicate_of_id"] == first["id"]


def test_duplicate_is_logged_in_audit_log(client, admin_headers):
    c1 = register_customer(client, "a1@test.com")
    client.post("/tickets", json=A, headers=c1)
    client.post("/tickets", json=A_PARAPHRASE, headers=c1)
    rows = [r for r in client.get("/admin/audit-log", headers=admin_headers).json() if r["action"] == "duplicate_detected"]
    assert len(rows) == 1
    detail = json.loads(rows[0]["detail"])
    assert detail["is_duplicate"] is True and detail["engine"] == "hashing-v1"


def test_threshold_can_be_changed_by_environment(client, monkeypatch):
    monkeypatch.setenv("SMARTRESOLVE_DUPLICATE_THRESHOLD", "0.999")
    c1 = register_customer(client, "t1@test.com")
    client.post("/tickets", json=A, headers=c1)
    assert client.post("/tickets", json=A_PARAPHRASE, headers=c1).json()["possible_duplicate"] is False


def test_similar_endpoint_roles_and_content(client, agent_headers):
    c1 = register_customer(client, "s1@test.com")
    first = client.post("/tickets", json=A, headers=c1).json()
    second = client.post("/tickets", json=A_PARAPHRASE, headers=c1).json()
    client.post("/tickets", json=OTHER, headers=c1)
    assert client.get(f"/tickets/{second['id']}/similar", headers=c1).status_code == 403
    assert client.get("/tickets/9999/similar", headers=agent_headers).status_code == 404
    rows = client.get(f"/tickets/{second['id']}/similar", headers=agent_headers).json()
    assert rows[0]["ticket_id"] == first["id"] and rows[0]["score"] >= rows[-1]["score"]


def test_duplicate_check_failure_never_loses_ticket(client, admin_headers, monkeypatch):
    from app.routers import tickets as router

    def boom(*a, **k):
        raise RuntimeError("embedding exploded")

    monkeypatch.setattr(router, "check_and_store", boom)
    c1 = register_customer(client, "f1@test.com")
    r = client.post("/tickets", json=A, headers=c1)
    assert r.status_code == 201 and r.json()["priority"] is not None
    actions = [x["action"] for x in client.get("/admin/audit-log", headers=admin_headers).json()]
    assert "duplicate_check_failed" in actions


def test_vectors_from_other_engines_are_not_compared(client, db_session):
    c1 = register_customer(client, "e1@test.com")
    first = client.post("/tickets", json=A, headers=c1).json()
    rec = db_session.get(TicketEmbedding, first["id"])
    rec.model = "some-other-engine"
    db_session.commit()
    second = client.post("/tickets", json=A_PARAPHRASE, headers=c1).json()
    assert second["possible_duplicate"] is False


def test_a_ticket_is_never_a_duplicate_of_a_later_ticket(client, db_session):
    c1 = register_customer(client, "o1@test.com")
    first = client.post("/tickets", json=A, headers=c1).json()
    client.post("/tickets", json=A_PARAPHRASE, headers=c1)
    # Re-checking the first ticket later must not mark it as a duplicate of the second.
    ticket = db_session.get(Ticket, first["id"])
    assert check_and_store(db_session, ticket).is_duplicate is False


def test_similar_to_ticket_recomputes_when_no_vector(client, db_session):
    c1 = register_customer(client, "r1@test.com")
    first = client.post("/tickets", json=A, headers=c1).json()
    second = client.post("/tickets", json=A_PARAPHRASE, headers=c1).json()
    db_session.delete(db_session.get(TicketEmbedding, second["id"]))
    db_session.commit()
    ids = [i for i, _ in similar_to_ticket(db_session, db_session.get(Ticket, second["id"]))]
    assert ids[0] == first["id"]


def test_old_tickets_without_vectors_still_list_fine(client, db_session, agent_headers):
    c1 = register_customer(client, "n1@test.com")
    t = client.post("/tickets", json=A, headers=c1).json()
    db_session.delete(db_session.get(TicketEmbedding, t["id"]))
    db_session.commit()
    assert client.get("/tickets", headers=agent_headers).json()[0]["possible_duplicate"] is False


def test_reindex_marks_duplicates_in_order(db_session, monkeypatch):
    from app.ai import reindex
    from tests.conftest import make_user

    user = make_user(db_session, "re@test.com", "customer")
    for body in (A, A_PARAPHRASE, OTHER):
        db_session.add(Ticket(customer_id=user.id, subject=body["subject"], description=body["description"]))
    db_session.commit()
    monkeypatch.setattr(reindex, "SessionLocal", lambda: db_session)
    monkeypatch.setattr(reindex, "init_db", lambda: None)
    monkeypatch.setattr(db_session, "close", lambda: None)
    reindex.main()
    flags = {r.ticket_id: r.duplicate_of_id for r in db_session.query(TicketEmbedding)}
    assert flags == {1: None, 2: 1, 3: None}


# ---------- web page and health ----------
def test_home_page_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "SmartResolve" in r.text


def test_health_reports_embedding_engine(client):
    body = client.get("/health").json()
    assert body["module"] >= 3 and body["embedding_engine"] == "hashing-v1"
