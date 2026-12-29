import pytest

from scripts import run_local


@pytest.mark.parametrize("name", ["improved", "neighbors", "coverage"])
def test_bundled_model_loads_without_training_files(monkeypatch, name):
    monkeypatch.setenv("SMARTRESOLVE_PRIORITY_MODEL", "unused")
    assert run_local.MODELS[name].parent == run_local.ROOT / "models"
    assert run_local.select_model(name) == name
    engine = run_local.priority.get_priority_service()
    if name in ("neighbors", "coverage"):
        assert engine.name == f"tfidf-logreg-{name}+rules"
    assert set(engine.model.classes) == {"Low", "Medium", "High", "Critical"}
    assert engine.predict("Someone else used my saved card yesterday.")[0] == "Critical"


@pytest.fixture
def models(tmp_path, monkeypatch):
    monkeypatch.setenv("SMARTRESOLVE_PRIORITY_MODEL", "unused")
    monkeypatch.setitem(run_local.MODELS, "improved", tmp_path / "candidate.joblib")
    return run_local.MODELS


def test_missing_candidate_uses_original(models):
    assert run_local.select_model("improved") == "original"
    assert run_local.priority.get_priority_service().predict("My account was hacked")[0] == "Critical"


def test_broken_candidate_falls_back(models):
    models["improved"].write_bytes(b"invalid")
    assert run_local.select_model("improved") == "original"


def test_explicit_candidate(models):
    models["improved"].write_bytes(models["original"].read_bytes())
    assert run_local.select_model("improved") == "improved"


def test_missing_both_stops(models, monkeypatch, tmp_path):
    monkeypatch.setitem(models, "original", tmp_path / "absent.joblib")
    with pytest.raises(SystemExit, match="No working priority model"):
        run_local.select_model("improved")
