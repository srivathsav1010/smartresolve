"""Select a lightweight priority model on validation data only."""
from collections import Counter

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits

from scripts.compare_priority import DATA, read, texts


def train():
    original = read(DATA / "train.csv")
    newer = read(DATA / "supplement.csv")
    val = read(DATA / "validation.csv")
    expected = [r["priority"] for r in val]
    best = -1
    for pool in [original + newer, [r for r in original if r["source"] == "curated"] + newer]:
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True, max_features=50000)
        x = vec.fit_transform(texts(pool))
        y = [r["priority"] for r in pool]
        valid = vec.transform(texts(val))
        weights = compute_sample_weight("balanced", y)
        for importance in ([1, 4] if len(pool) > len(original) else [1]):
            sample = weights * np.array([importance if r["source"] == "new" else 1 for r in pool])
            for c in (1, 4):
                clf = LogisticRegression(C=c, max_iter=500, random_state=42)
                clf.fit(x, y, sample_weight=sample)
                pred = clf.predict(valid)
                acc = accuracy_score(expected, pred)
                score = f1_score(expected, pred, labels=["Low", "Medium", "High"], average="macro")
                print(len(pool), importance, c, round(acc, 4), round(score, 4), Counter(pred), flush=True)
                if score > best:
                    best = score
                    bundle = dict(pipeline=Pipeline([("tfidf", vec), ("clf", clf)]),
                                  classes=list(clf.classes_),
                                  meta=dict(rows_train=len(pool), validation_accuracy=acc,
                                            validation_macro_f1=score, newer_weight=importance, C=c))
                    joblib.dump(bundle, DATA / "selected.joblib")


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        train()
