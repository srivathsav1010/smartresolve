import json
import random

import pytest

from app.ai import sentiment as sentiment_mod
from app.ai.labels import PRIORITIES, normalize_priority, normalize_sentiment, raise_priority
from app.ai.priority import MLPriority, RulePriority, get_priority_service
from app.ai.sentiment import LexiconSentiment, TransformerSentiment, get_sentiment_service
from app.ai.train_priority import parse_label_map, train
from app.ai.triage import triage_ticket
from tests.conftest import register_customer


@pytest.mark.parametrize("message", [
    "I can see another customer's invoices in my dashboard.",
    "Our confidential records are now publicly accessible.",
    "Anyone can download our private files.",
    "People who are not signed in can browse the clinic register with names and diagnoses.",
    "Our courier app lists addresses and door codes for customers belonging to an unrelated shop.",
    "Logged-out visitors can read the payroll records.",
    "Our dashboard displays orders from another merchant.",
    "The export includes patient names from a different clinic.",
    "Can you help? Unauthenticated users can open confidential invoices.",
    "Anyone can search our employee records.",
    "Can you check if sharing is enabled? Our portal shows invoices from another tenant.",
    "I'm logged into someone else's profile.",
    "I end up in another user's account.",
    "Someone else has replaced my recovery email.",
    "Our files were encrypted. They demand payment to unlock them.",
    "All users are getting HTTP 502 errors.",
    "Every branch in Europe receives a 503.",
    "How do I avoid phishing emails? I clicked one and my account was hacked.",
    "How can I prevent fraud? Someone has reset my password.",
    "An unfamiliar session is messaging all my clients.",
    "An unknown device keeps posting links from my account.",
    "An attacker has taken control of our admin account.",
    "A former contractor seized our administrator account and removed my team.",
    "I found payments that we did not approve on today's statement.",
    "The charges I didn’t authorize keep showing up.",
    "More purchases I never made appeared this morning.",
    "No depot can dispatch any parcels.",
    "All warehouses are unable to process orders.",
    "Every tenant in both data centers is returning gateway errors.",
    "All requests are receiving HTTP 504.",
    "Our production database and all our backups have been erased.",
    "All my projects were deleted without warning.",
    "How do I prevent this? Our live database and every snapshot have been wiped.",
    "We used to have a test environment but every region is returning gateway timeouts.",
    "My contacts are getting requests for money from my profile. I didn't send them.",
    "The portal displays another patient's lab results.",
    "Someone replaced my payout account with their own.",
    "Visitors can open our payroll spreadsheet without signing in.",
    "Do you have a fraud prevention guide? Someone changed our settlement account to theirs.",
    "Is there an outage schedule? All users are getting HTTP 503.",
    "Security training. How can I avoid scams? My account was hacked.",
    "The service is running normally but the banner still says outage. Our website is down.",
])
def test_active_incidents_force_handoff_even_with_a_grounded_draft(message):
    from app.ai import gate
    from app.ai.priority import HybridPriority

    class LowModel:
        name = "test"

        def predict(self, text):
            return "Low", .94

    priority, confidence, reason = HybridPriority(LowModel()).predict_ex(message)
    assert (priority, reason) == ("Critical", "rules-escalation")
    result = gate.decide(top_score=1, embedder_kind="transformer", priority_confidence=confidence,
                         final_priority=priority, sentiment="Neutral", sentiment_confidence=1,
                         grounding=1, has_draft=True)
    assert (result.decision, result.override) == (gate.ESCALATE, "priority")


@pytest.mark.parametrize("message", [
    "Are my files encrypted when stored?",
    "I sent requests for money from my profile to my contacts.",
    "What if the portal displays another patient's test results?",
    "I replaced my payout account with my new one.",
    "Visitors cannot download our payroll spreadsheet without signing in.",
    "Can we download a fraud prevention checklist?",
    "Where can I find the outage schedule?",
    "Do you offer a lesson on how to recognize a scam?",
    "The site is working normally but the banner still says outage.",
    "I changed my recovery email yesterday.",
    "Can anyone see my private documents?",
    "Can people without accounts browse the clinic register?",
    "Logged out users cannot read payroll records.",
    "The app lists addresses for customers at our shop.",
    "The dashboard no longer displays orders from another merchant.",
    "Anyone can browse the help center. How do I update my medical records?",
    "Is there a way to confirm whether anyone can read our payroll records?",
    "Please check if our export includes invoices from another account.",
    "Anyone can search our employee directory for office extensions.",
    "An unfamiliar session appeared in my login history.",
    "I took over the admin account from my manager as planned.",
    "What if someone took over my account?",
    "How should I report payments I never made if that happens?",
    "I made the purchase but my card shows two charges.",
    "The payment I never received was reversed.",
    "My local warehouse cannot dispatch my order. All other sites work.",
    "No warehouse can accept my oversized shipment.",
    "One tenant is returning gateway errors.",
    "All requests are succeeding except for a single timeout.",
    "What happens if the entire database was deleted?",
    "Please delete all my files and backups next month.",
    "The production database and every backup have not been wiped.",
    "During a drill all requests are receiving HTTP 503.",
    "Please check if every tenant is returning gateway errors.",
    "All users can sign in. Only my desktop gets a 503.",
    "Every customer no longer gets a 503.",
    "How do I spot phishing messages?",
    "Security tips. Can you share advice on how to prevent fraud?",
    "Phishing prevention. How can we recognize phishing attacks?",
    "Login advice. What is the best way to protect my account from phishing?",
    "Training materials. Can we download a brochure on preventing fraud for our team?",
])
def test_general_questions_and_partial_failures_do_not_trigger_critical(message):
    assert RulePriority().predict(message)[0] != "Critical"


@pytest.mark.parametrize("label, expected", [("Medium", "Low"), ("High", "High"), ("Critical", "Critical")])
def test_prevention_question_respects_model_risk(monkeypatch, label, expected):
    from app.ai import triage
    from app.ai.priority import HybridPriority

    class Model:
        name = "test"

        def predict(self, text):
            return label, .42

    monkeypatch.setattr(triage, "get_priority_service", lambda: HybridPriority(Model()))
    result = triage_ticket("Security question", "How can I recognize phishing emails?")
    assert result.final_priority == expected
    assert result.priority_decided_by == ("prevention" if label == "Medium" else "model")


@pytest.mark.parametrize("label, score, mood, message, final, reason", [
    ("Medium", .46, "Positive", "Excellent service from the team!", "Low", "praise"),
    ("High", .43, "Neutral", "Would you consider adding offline mode?", "Low", "information"),
    ("High", .43, "Neutral", "Would you consider adding urgent alerts?", "High", "model"),
    ("High", .43, "Neutral", "Can visitors see payroll records?", "High", "model"),
    ("High", .43, "Neutral", "Please fix my delivery instructions.", "Medium", "correction"),
    ("High", .43, "Negative", "I am upset about my delivery instructions.", "High", "model"),
    ("High", .82, "Neutral", "Please fix my delivery instructions.", "High", "model"),
    ("Medium", .45, "Neutral", "Authenticator codes are rejected every time.", "High", "rules-escalation"),
    ("Medium", .45, "Neutral", "Payment went through but no order appeared.", "High", "rules-escalation"),
    ("Medium", .43, "Positive", "Your instructions were helpful. Thank you!", "Low", "praise"),
    ("Medium", .43, "Neutral", "What time does the store close?", "Low", "opening-hours"),
    ("Medium", .43, "Neutral", "What are your business hours? My order is missing.", "Medium", "model"),
    ("High", .34, "Neutral", "Are your branches open on holidays?", "High", "model"),
    ("Medium", .45, "Neutral", "Can I edit my billing address?", "Low", "self-service"),
    ("Medium", .60, "Neutral", "Can I edit my billing address?", "Medium", "model"),
    ("Medium", .41, "Neutral", "Update my email after a password reset", "Medium", "model"),
    ("Medium", .41, "Negative", "Update my email", "High", "model"),
    ("Medium", .41, "Negative", "Please send me a receipt", "Medium", "model"),
    ("Medium", .41, "Positive", "Great service but I am locked out", "High", "rules-escalation"),
    ("Medium", .41, "Positive", "Amazing service. Someone hacked my account", "Critical", "rules-escalation"),
    ("Medium", .41, "Positive", "Great support. Please investigate this.", "Medium", "model"),
    ("Medium", .41, "Positive", "Great support. End my plan.", "Medium", "model"),
    ("High", .42, "Positive", "Great support", "High", "model"),
    ("Critical", .42, "Neutral", "Update my email", "Critical", "model"),
    ("Low", .48, "Neutral", "Please erase my personal data", "Medium", "account-action"),
    ("Low", .48, "Negative", "Please cancel my plan", "Medium", "account-action"),
    ("Low", .48, "Negative", "I am furious. Cancel my plan!", "Medium", "model"),
])
def test_priority_refinement(monkeypatch, label, score, mood, message, final, reason):
    from app.ai import triage
    from app.ai.priority import HybridPriority

    class Model:
        name = "test"

        def predict(self, text):
            return label, score

    class Mood:
        name = "transformer"

        def predict(self, text):
            return mood, .9

    monkeypatch.setattr(triage, "get_priority_service", lambda: HybridPriority(Model()))
    monkeypatch.setattr(triage, "get_sentiment_service", Mood)
    result = triage_ticket("Feedback", message)
    assert (result.final_priority, result.priority_decided_by) == (final, reason)
    if reason != "rules-escalation":
        assert result.to_dict()["original_priority"] == label
        assert result.priority_confidence == score


@pytest.mark.parametrize("report, expected", [
    ("My entire order history has disappeared", "Critical"),
    ("All our projects are missing", "Critical"),
    ("The sign-in page shows a certificate warning", "High"),
    ("The login page is not secure", "High"),
    ("Please delete my entire account history", "Medium"),
    ("My whole account history is not missing", "Medium"),
    ("The login page is secure", "Medium"),
])
def test_reported_loss_and_login_risk(report, expected):
    assert RulePriority().predict(report)[0] == expected


@pytest.mark.parametrize("subject, message, expected, priority", [
    ("Cancel my plan", "Please tell me how to cancel my subscription.", "Neutral", "Low"),
    ("Invoice", "Could you send me a receipt?", "Neutral", "Medium"),
    ("Cancel my plan", "I am frustrated by the service.", "Negative", "High"),
    ("Cancel my plan", "I’m not happy with the service.", "Negative", "High"),
    ("Cancel my plan", "I suspect fraud.", "Negative", "Critical"),
    ("Cancel my plan", "I need a refund.", "Negative", "High"),
    ("Password reset email", "I still cannot sign in.", "Negative", "High"),
])
def test_routine_request_guard(monkeypatch, subject, message, expected, priority):
    from app.ai import triage

    class NegativeModel:
        name = "transformer"

        def predict(self, text):
            return "Negative", 0.96

    monkeypatch.setattr(triage, "get_priority_service", RulePriority)
    monkeypatch.setattr(triage, "get_sentiment_service", NegativeModel)
    result = triage_ticket(subject, message)
    assert (result.sentiment, result.final_priority) == (expected, priority)
    assert result.raw_sentiment == "Negative"
    assert result.raw_sentiment_confidence == 0.96
    assert result.sentiment_confidence == (0.5 if expected == "Neutral" else 0.96)


@pytest.mark.parametrize("message, raw, score, expected", [
    ("Please update the delivery instructions.", "Negative", .61, "Neutral"),
    ("I am furious about the shipping label.", "Negative", .61, "Negative"),
    ("The shipping label is wrong.", "Negative", .95, "Negative"),
    ("Thanks for fixing my profile.", "Neutral", .60, "Positive"),
    ("Thanks for fixing that but I am still blocked.", "Neutral", .60, "Neutral"),
])
def test_support_mood_keeps_risk_signals(message, raw, score, expected):
    adjust = sentiment_mod.support_sentiment
    assert adjust(message, raw, score, "Medium")[0] == expected
    assert adjust(message, raw, score, "Critical") == (raw, score)


@pytest.mark.parametrize("subject, body, raw, priority, mood", [
    ("Planned maintenance", "Where can I find the outage calendar?", "Neutral", "Low", "Neutral"),
    ("Status banner", "The site is working normally but the banner still says outage.", "Negative", "Medium", "Neutral"),
    ("Planned maintenance", "Where can I find the outage calendar? The site is down.", "Negative", "Critical", "Negative"),
])
def test_status_context(monkeypatch, subject, body, raw, priority, mood):
    from app.ai import triage
    from app.ai.priority import HybridPriority
    from types import SimpleNamespace

    model = SimpleNamespace(name="test", predict=lambda text: ("High", .42))
    engine = SimpleNamespace(name="transformer", predict=lambda text: (raw, .68))
    monkeypatch.setattr(triage, "get_priority_service", lambda: HybridPriority(model))
    monkeypatch.setattr(triage, "get_sentiment_service", lambda: engine)
    result = triage_ticket(subject, body)
    assert (result.final_priority, result.sentiment) == (priority, mood)
    assert (result.raw_sentiment, result.raw_sentiment_confidence) == (raw, .68)


# ---------- labels ----------
def test_raise_priority_one_level_and_cap():
    assert raise_priority("Low") == "Medium"
    assert raise_priority("Medium") == "High"
    assert raise_priority("High") == "Critical"
    assert raise_priority("Critical") == "Critical"


def test_normalize_priority_labels():
    assert normalize_priority(" HIGH ") == "High"
    assert normalize_priority("Urgent") == "Critical"
    assert normalize_priority("normal") == "Medium"
    assert normalize_priority("whatever") is None
    assert normalize_priority(None) is None
    assert normalize_priority("p0", {"p0": "Critical"}) == "Critical"


def test_normalize_sentiment_labels():
    assert normalize_sentiment("negative") == "Negative"
    assert normalize_sentiment("LABEL_0") == "Negative"
    assert normalize_sentiment("LABEL_2") == "Positive"
    assert normalize_sentiment("mixed") is None


# ---------- lexicon sentiment ----------
@pytest.mark.parametrize(
    "text,expected",
    [
        ("I was charged twice and this is really frustrating", "Negative"),
        ("This is unacceptable, the worst service ever", "Negative"),
        ("Thanks, great support, the problem is resolved", "Positive"),
        ("How do I change my email address?", "Neutral"),
        ("I am not happy with the delay", "Negative"),  # negation flips "happy"
        ("", "Neutral"),
    ],
)
def test_lexicon_sentiment(text, expected):
    label, conf = LexiconSentiment().predict(text)
    assert label == expected
    assert 0.0 <= conf <= 1.0


# ---------- transformer sentiment (mocked: no download in tests) ----------
def test_transformer_sentiment_maps_labels_with_mock_pipeline():
    seen = {}

    def factory(name):
        seen["name"] = name
        return lambda text, **kw: [{"label": "negative", "score": 0.93}]

    engine = TransformerSentiment(model_name="fake/model", pipeline_factory=factory)
    assert seen["name"] == "fake/model"
    assert engine.predict("bad") == ("Negative", 0.93)


def test_transformer_sentiment_handles_nested_and_old_style_labels():
    factory = lambda name: (lambda text, **kw: [[{"label": "LABEL_2", "score": 0.8}]])
    assert TransformerSentiment("m", factory).predict("x") == ("Positive", 0.8)


def test_transformer_sentiment_unknown_label_raises():
    factory = lambda name: (lambda text, **kw: [{"label": "angry", "score": 0.9}])
    with pytest.raises(ValueError):
        TransformerSentiment("m", factory).predict("x")


def test_auto_backend_falls_back_to_lexicon_when_transformer_fails(monkeypatch):
    monkeypatch.setenv("SMARTRESOLVE_SENTIMENT_BACKEND", "auto")

    def boom(*a, **k):
        raise RuntimeError("model not installed")

    monkeypatch.setattr(sentiment_mod, "TransformerSentiment", boom)
    assert get_sentiment_service().name == "lexicon"


def test_strict_transformer_backend_raises_real_errors(monkeypatch):
    monkeypatch.setenv("SMARTRESOLVE_SENTIMENT_BACKEND", "transformer")

    def boom(*a, **k):
        raise RuntimeError("model not installed")

    monkeypatch.setattr(sentiment_mod, "TransformerSentiment", boom)
    with pytest.raises(RuntimeError):
        get_sentiment_service()


# ---------- rule priority ----------
@pytest.mark.parametrize(
    "text,expected",
    [
        ("We suffered a data breach and customer records leaked", "Critical"),
        ("The whole system is down since morning", "Critical"),
        ("Payment failed and I was charged twice", "High"),
        ("How do I change my display name?", "Low"),
        ("My dashboard looks a bit different today", "Medium"),  # no rule matches -> default
    ],
)
def test_rule_priority(text, expected):
    label, conf = RulePriority().predict(text)
    assert label == expected
    assert conf < 0.7  # rule engine must never look very confident


def test_priority_service_uses_rules_when_model_file_missing():
    assert get_priority_service().name == "rules"


def test_priority_service_falls_back_when_model_file_is_corrupt(monkeypatch, tmp_path):
    bad = tmp_path / "bad.joblib"
    bad.write_text("this is not a model")
    monkeypatch.setenv("SMARTRESOLVE_PRIORITY_MODEL", str(bad))
    assert get_priority_service().name == "rules"


# ---------- training script ----------
def _write_csv(path, rows):
    import csv

    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["subject", "body", "priority"])
        w.writerows(rows)


def _separable_rows(n_per_class=40):
    vocab = {
        "Low": ["question", "information", "wondering", "how", "feature", "suggestion"],
        "Medium": ["slow", "sometimes", "intermittent", "minor", "glitch", "display"],
        "High": ["refund", "charged", "payment", "failed", "locked", "invoice"],
        "Critical": ["breach", "outage", "hacked", "fraud", "down", "dataloss"],
    }
    rng = random.Random(1)
    rows = []
    for label, words in vocab.items():
        for _ in range(n_per_class):
            body = " ".join(rng.choice(words) for _ in range(8))
            rows.append([f"{label} ticket {rng.choice(words)}", body, label.lower()])
    rng.shuffle(rows)
    return rows


def test_training_pipeline_learns_and_model_is_usable(tmp_path):
    csv_path = tmp_path / "t.csv"
    _write_csv(csv_path, _separable_rows())
    out, rep = tmp_path / "m.joblib", tmp_path / "r.json"
    m = train(csv_path, ["subject", "body"], "priority", out, rep)
    assert m["accuracy"] > 0.9 and m["better_than_baseline"] is True
    assert m["rows_used"] == 160 and out.exists() and rep.exists()
    saved = json.loads(rep.read_text())
    assert saved["confusion_matrix"]["labels"] == PRIORITIES

    engine = MLPriority(out)
    label, conf = engine.predict("breach outage hacked fraud down")
    assert label == "Critical" and 0.0 < conf <= 1.0
    # same text format as triage ("subject. body")
    assert engine.predict("question. information wondering how")[0] == "Low"


def test_training_audits_high_predictions_and_split_overlap(tmp_path):
    path = tmp_path / "sample.csv"
    rows = [["invoice request", "copy please", "low"]] * 20
    rows += [["payment problem", "charged twice", "high"]] * 20
    _write_csv(path, rows + [[" ", "", "high"]])
    model = tmp_path / "candidate.joblib"
    metrics = train(path, ["subject", "body"], "priority", model,
                    tmp_path / "metrics.json", regularization_c=4.0)
    assert metrics["rows_used"] == 40
    assert metrics["test_rows_in_training"] == 8
    assert metrics["comparison_to_default"] == {
        "default_accuracy": 1.0, "default_high_caught": 4, "default_false_high": 0,
        "high_lost": 0, "high_gained": 0,
    }
    assert metrics["high_review"] == {"actual": 4, "caught": 4, "false_high": 0, "missed": 0}
    assert any("No Critical" in w for w in metrics["warnings"])
    assert any("identical text" in w for w in metrics["warnings"])
    assert MLPriority(model).pipeline.named_steps["clf"].C == 4


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf")])
def test_training_rejects_invalid_regularization(value):
    with pytest.raises(ValueError, match="finite"):
        train("unused.csv", ["text"], "label", regularization_c=value)


def test_clean_training_excludes_all_conflicting_copies(tmp_path):
    path = tmp_path / "source.csv"
    rows = _separable_rows(20)
    _write_csv(path, rows + [rows[0], ["Same", "text!", "low"], ["SAME", " text", "high"]])
    metrics = train(path, ["subject", "body"], "priority", tmp_path / "model", tmp_path / "report",
                    clean_duplicates=True)
    assert metrics["rows_used"] == len(rows)
    assert metrics["data_quality"] == dict(cleaned=True, conflicting_groups=1,
                                          conflicting_rows=2, redundant_rows=1, normalized_test_overlap=0)


def test_critical_examples_are_separate_and_validated(tmp_path):
    path, extra = tmp_path / "base.csv", tmp_path / "critical.csv"
    rows = _separable_rows(20)
    base = [row for row in rows if row[-1] != "critical"]
    critical = [row for row in rows if row[-1] == "critical"]
    _write_csv(path, base)
    _write_csv(extra, critical)
    args = path, ["subject", "body"], "priority", tmp_path / "model", tmp_path / "report"
    metrics = train(*args, critical_csv=extra)
    assert metrics["data_quality"]["base_test"]["rows"] == 12
    assert metrics["critical_review"]["actual"] == 4
    assert metrics["rows_train"] == 64 and metrics["rows_test"] == 16
    assert metrics["test_rows_in_training"] == 0
    assert "Critical" in MLPriority(tmp_path / "model").classes
    for bad in [critical[0], [*base[0][:2], "critical"], ["other", "message", "low"],
                ["", "", "critical"], ["test", "unknown", ""]]:
        _write_csv(extra, critical + [bad])
        with pytest.raises(ValueError, match="Critical supplement"):
            train(*args, critical_csv=extra)


def test_source_weights_balance_each_nonempty_training_group():
    import pandas as pd
    from app.ai.train_priority import _source_weights

    labels = pd.Series(["Low", "Low", "Critical", "High", "Low", "Low"], index=[5, 2, 15, 7, 20, 6])
    weights = _source_weights(labels, [15, 20])
    assert weights.index.equals(labels.index)
    assert weights.mean() == pytest.approx(1)
    assert weights.loc[[5, 2, 6]].sum() == pytest.approx(1.5)
    assert weights.loc[[15, 7, 20]].tolist() == pytest.approx([1.5] * 3)


def test_combined_training_preserves_separate_test_sets(tmp_path):
    source, domain = tmp_path / "base.csv", tmp_path / "domain.csv"
    base = [row for row in _separable_rows(20) if row[-1] != "critical"]
    supplement = [["domain " + s, b, p] for s, b, p in _separable_rows(10)]
    _write_csv(source, base)
    _write_csv(domain, supplement)
    args = source, ["subject", "body"], "priority", tmp_path / "model", tmp_path / "report"
    metrics = train(*args, domain_csv=domain, clean_duplicates=True)
    assert metrics["rows_train"] == 80 and metrics["rows_test"] == 20
    assert metrics["supplement_rows"] == 40
    quality = metrics["data_quality"]
    assert quality["normalized_test_overlap"] == 0
    assert quality["base_test"]["rows"] == 12
    assert quality["supplement_test"]["rows"] == 8
    assert quality["supplement_test"]["class_counts"] == {p: 2 for p in PRIORITIES}
    assert set(MLPriority(tmp_path / "model").classes) == set(PRIORITIES)
    balanced = train(*args, domain_csv=domain, balance_sources=True, regularization_c=2)
    assert balanced["balance_sources"] and balanced["rows_test"] == metrics["rows_test"]
    assert balanced["data_quality"]["supplement_test"]["class_counts"] == {p: 2 for p in PRIORITIES}
    assert MLPriority(tmp_path / "model").pipeline.named_steps["clf"].class_weight is None
    with pytest.raises(ValueError, match="requires --domain-csv"):
        train(*args, balance_sources=True)
    with pytest.raises(ValueError, match="only one supplement"):
        train(*args, critical_csv=domain, domain_csv=domain)
    missing_critical = [row for row in supplement if row[-1] != "critical"]
    for invalid in [missing_critical, supplement + [supplement[0]],
                    supplement + [[base[0][0].upper(), base[0][1] + "!", "high"]],
                    supplement + [["new", "unknown", "invalid"]], supplement + [["", "", "low"]]]:
        _write_csv(domain, invalid)
        with pytest.raises(ValueError, match="Domain supplement"):
            train(*args, domain_csv=domain)


def test_training_rejects_label_leakage(tmp_path):
    path = tmp_path / "source.csv"
    _write_csv(path, _separable_rows(10))
    with pytest.raises(ValueError, match="label cannot"):
        train(path, ["subject", "priority"], "priority")


@pytest.mark.parametrize("seed", range(12))
def test_training_flags_labels_unrelated_to_text(tmp_path, seed):
    """Random labels must never be reported as a working classifier (checked on 12 datasets;
    a fixed 2-point margin used to fail 9 out of 40 such datasets)."""
    rng = random.Random(seed)
    words = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu".split()
    rows = [
        [" ".join(rng.choices(words, k=3)), " ".join(rng.choices(words, k=10)), rng.choice(["low", "medium", "high", "critical"])]
        for _ in range(500)
    ]
    csv_path = tmp_path / "random.csv"
    _write_csv(csv_path, rows)
    m = train(csv_path, ["subject", "body"], "priority", tmp_path / "m.joblib", tmp_path / "r.json")
    assert m["better_than_baseline"] is False
    assert m["model_saved"] is False and not (tmp_path / "m.joblib").exists()
    assert m["required_margin_over_baseline"] >= 0.02


def test_training_drops_unknown_labels_and_warns(tmp_path):
    rows = _separable_rows(30) + [["x", "y", "banana"], ["z", "w", ""]]
    csv_path = tmp_path / "t.csv"
    _write_csv(csv_path, rows)
    m = train(csv_path, ["subject", "body"], "priority", tmp_path / "m.joblib", tmp_path / "r.json")
    assert m["rows_used"] == 120
    assert any("Dropped 2" in w for w in m["warnings"])
    assert any("banana" in w for w in m["warnings"])


def test_training_warns_when_dataset_is_small(tmp_path):
    csv_path = tmp_path / "small.csv"
    _write_csv(csv_path, _separable_rows(10))
    m = train(csv_path, ["subject", "body"], "priority", tmp_path / "m.joblib", tmp_path / "r.json")
    assert any("not reliable" in w for w in m["warnings"])


def test_training_reports_wrong_column_names(tmp_path):
    csv_path = tmp_path / "t.csv"
    _write_csv(csv_path, _separable_rows(10))
    with pytest.raises(ValueError, match="not found"):
        train(csv_path, ["nope"], "priority", tmp_path / "m.joblib", tmp_path / "r.json")


def test_extra_label_map_is_used(tmp_path):
    rows = [[f"s{i}", f"b{i} word{i % 3}", "p0" if i % 2 else "p9"] for i in range(60)]
    csv_path = tmp_path / "t.csv"
    _write_csv(csv_path, rows)
    m = train(
        csv_path, ["subject", "body"], "priority", tmp_path / "m.joblib", tmp_path / "r.json",
        extra_label_map=parse_label_map("p0:Critical,p9:Low"),
    )
    assert set(m["class_counts"]) == {"Critical", "Low"}


def test_parse_label_map_rejects_bad_targets():
    assert parse_label_map("a:low, b:critical") == {"a": "Low", "b": "Critical"}
    with pytest.raises(SystemExit):
        parse_label_map("a:banana")


# ---------- triage rule: negative sentiment raises priority ----------
def test_negative_sentiment_raises_priority_one_level():
    r = triage_ticket("Slow dashboard", "The dashboard is slow and I am frustrated, this is terrible")
    assert r.sentiment == "Negative"
    assert r.base_priority == "Medium" and r.final_priority == "High" and r.priority_raised is True


def test_neutral_sentiment_keeps_priority():
    r = triage_ticket("Dashboard looks different", "The dashboard layout changed this morning")
    assert r.sentiment == "Neutral" and r.priority_raised is False
    assert r.final_priority == r.base_priority


def test_critical_stays_critical_when_negative():
    r = triage_ticket("Data breach", "We had a data breach and this is unacceptable")
    assert r.base_priority == "Critical" and r.final_priority == "Critical"
    assert r.priority_raised is False


def test_triage_result_reports_engines():
    d = triage_ticket("Hello there", "How do I change my email address?").to_dict()
    assert d["priority_engine"] == "rules" and d["sentiment_engine"] == "lexicon"


# ---------- API integration ----------
def test_ticket_gets_priority_and_sentiment_and_audit_entry(client, admin_headers):
    h = register_customer(client, "ai1@test.com")
    r = client.post(
        "/tickets",
        json={"subject": "Payment deducted twice", "description": "I was charged twice, this is really frustrating."},
        headers=h,
    )
    assert r.status_code == 201
    t = r.json()
    assert t["sentiment"] == "Negative"
    assert t["priority"] == "High"  # rule baseline "High" (charged twice); negative sentiment cannot push it into Critical

    logs = client.get("/admin/audit-log", headers=admin_headers).json()
    triaged = [json.loads(x["detail"]) for x in logs if x["action"] == "ticket_triaged"]
    assert len(triaged) == 1
    d = triaged[0]
    assert d["ticket_id"] == t["id"] and d["base_priority"] == "High" and d["final_priority"] == "High"
    assert d["priority_raised"] is False and d["sentiment"] == "Negative"


def test_ticket_survives_ai_failure_and_failure_is_logged(client, admin_headers, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("model crashed")

    monkeypatch.setattr("app.routers.tickets.triage_ticket", boom)
    h = register_customer(client, "ai2@test.com")
    r = client.post(
        "/tickets",
        json={"subject": "Something broke", "description": "Please help me with my account."},
        headers=h,
    )
    assert r.status_code == 201  # the ticket must never be lost
    t = r.json()
    assert t["priority"] is None and t["sentiment"] is None
    logs = client.get("/admin/audit-log", headers=admin_headers).json()
    failed = [x for x in logs if x["action"] == "triage_failed"]
    assert len(failed) == 1 and "model crashed" in failed[0]["detail"]
    assert len(client.get("/tickets/mine", headers=h).json()) == 1


def test_preview_endpoint_roles(client, agent_headers):
    body = {"subject": "Login problem", "description": "I cannot login and I am angry about it"}
    cust = register_customer(client, "ai3@test.com")
    assert client.post("/triage/preview", json=body).status_code == 401
    assert client.post("/triage/preview", json=body, headers=cust).status_code == 403
    r = client.post("/triage/preview", json=body, headers=agent_headers)
    assert r.status_code == 200
    out = r.json()
    assert out["sentiment"] == "Negative" and out["final_priority"] in PRIORITIES
    assert client.get("/tickets/mine", headers=cust).json() == []  # preview creates nothing


def test_health_reports_engines(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["priority_engine"] == "rules" and body["sentiment_engine"] == "lexicon"


def test_raise_priority_cap():
    assert raise_priority("Medium", cap="High") == "High"
    assert raise_priority("High", cap="High") == "High"
    assert raise_priority("Critical", cap="High") == "Critical"
    assert raise_priority("High") == "Critical"


def test_negative_sentiment_never_creates_critical():
    r = triage_ticket("Reset email not arriving", "I have been waiting 20 minutes and this is really frustrating.")
    assert r.sentiment == "Negative" and r.final_priority != "Critical"
