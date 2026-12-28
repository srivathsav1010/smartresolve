"""Fit local candidates only. Never read the final test split or replace the live bundle."""
import csv
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/phase18"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def texts(rows):
    return [r["subject"] + ". " + (r.get("body") or r["description"]) for r in rows]


def compare():
    train, val = (read(DATA / name) for name in ("train.csv", "validation.csv"))
    incidents = read(ROOT / "eval/incident_probes.csv")
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=50000)
    x = vectorizer.fit_transform(texts(train))
    y = [r["priority"] for r in train]
    weights = compute_sample_weight("balanced", y)
    expected = [r["priority"] for r in val]
    baseline = joblib.load(ROOT / "models/priority.joblib")["pipeline"]
    models = {"active": baseline}
    for name, clf in {
        "logreg": LogisticRegression(max_iter=1000, random_state=42),
        "linear_svm": LinearSVC(random_state=42, max_iter=3000),
        "multinomial_nb": MultinomialNB(alpha=0.1, fit_prior=False),
    }.items():
        clf.fit(x, y, sample_weight=weights)
        models[name] = Pipeline([("tfidf", vectorizer), ("clf", clf)])
        # SVM margins are not probabilities. Do not export a serving bundle.
        joblib.dump(models[name], DATA / (name + ".candidate.joblib"))
    for name, model in models.items():
        predicted = list(model.predict(texts(val)))
        probes = model.predict(texts(incidents))
        print(name, "accuracy %.3f macro-F1 %.3f critical predictions %d" % (
            accuracy_score(expected, predicted),
            f1_score(expected, predicted, labels=sorted(set(expected)), average="macro"),
            predicted.count("Critical")), "incident probes TP/FP",
            sum(p == "Critical" and r["priority"] == "Critical" for p, r in zip(probes, incidents)),
            sum(p == "Critical" and r["priority"] != "Critical" for p, r in zip(probes, incidents)), flush=True)


def sentiment():
    from app.ai.triage import triage_ticket
    seen = set()
    correct = 0
    for name in ("domain_holdout", "triage_holdout", "incident_probes"):
        for row in read(ROOT / f"eval/{name}.csv"):
            pair = row["subject"], row["description"]
            if pair in seen or not row["sentiment"]:
                continue
            seen.add(pair)
            result = triage_ticket(*pair)
            correct += result.sentiment == row["sentiment"]
    print("Development sentiment", result.sentiment_engine, correct, len(seen))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        compare()
        sentiment()
