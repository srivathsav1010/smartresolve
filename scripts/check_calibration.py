"""Laptop experiment. Compare class weights and temperatures without changing live models."""
import argparse
from collections import Counter
from copy import deepcopy

import joblib
import numpy as np
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits

from app.ai.priority import MLPriority
from scripts.compare_priority import DATA, ROOT, read, texts


def scores(model, x, labels, temperature):
    probabilities = softmax(model.decision_function(x) / temperature, axis=1)
    prediction = model.classes_[probabilities.argmax(axis=1)]
    return {
        "accuracy": round(accuracy_score(labels, prediction), 4),
        "macro_f1": round(f1_score(labels, prediction, labels=sorted(set(labels)), average="macro"), 4),
        "log_loss": round(log_loss(labels, probabilities, labels=model.classes_), 4),
    }


def candidates():
    train = read(DATA / "train.csv") + read(DATA / "supplement.csv")
    live = MLPriority(ROOT / "models/priority-improved.joblib")
    vec, current = live.pipeline.steps[0][1], live.pipeline.steps[1][1]
    yield "bundled", vec, current
    x = vec.transform(texts(train))
    labels = [r["priority"] for r in train]
    balanced = compute_sample_weight("balanced", labels)
    print("Training labels", Counter(labels))
    for weight, power in ((4, .5), (8, 1), (8, .5)):
        # Keep the rare Critical class fully weighted in every experiment.
        sample = np.where(np.array(labels) == "Critical", balanced, balanced ** power)
        sample *= np.array([weight if r["source"] == "new" else 1 for r in train])
        clf = LogisticRegression(C=current.C, max_iter=500, random_state=42)
        clf.fit(x, labels, sample_weight=sample)
        yield f"new={weight} balance={power}", vec, clf


def export_candidate(vec, model):
    # Dividing logits by a positive temperature preserves the winning class.
    calibrated = deepcopy(model)
    calibrated.coef_ /= 1.25
    calibrated.intercept_ /= 1.25
    output = DATA / "priority-calibrated.joblib"
    joblib.dump(dict(pipeline=Pipeline([("tfidf", vec), ("clf", calibrated)]),
                     classes=list(calibrated.classes_),
                     meta=dict(newer_weight=8, temperature=1.25, experimental=True)), output)
    print("Experimental model", output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", action="store_true", help="Write the Block 19 candidate under data/phase18")
    args = parser.parse_args()
    rows = read(DATA / "validation.csv")
    labels = [r["priority"] for r in rows]
    for name, vec, model in candidates():
        if args.export and name == "new=8 balance=1":
            export_candidate(vec, model)
            return
        x = vec.transform(texts(rows))
        for temperature in (1, 1.25, 1.5):
            print(name, temperature, scores(model, x, labels, temperature), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
