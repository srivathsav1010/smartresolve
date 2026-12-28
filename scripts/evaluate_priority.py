"""Evaluate frozen classifiers with identical local sentiment and escalation rules."""
import argparse
from collections import Counter
from time import perf_counter
from unittest.mock import patch

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

from app.ai import triage
from app.ai.labels import PRIORITIES
from app.ai.priority import MLPriority, HybridPriority
from scripts.compare_priority import DATA, ROOT, read, texts


def metrics(truth, predictions):
    labels = [p for p in PRIORITIES if p in truth]
    scores = classification_report(truth, predictions, labels=labels, zero_division=0, output_dict=True)
    print("correct", sum(a == b for a, b in zip(truth, predictions)), "/", len(truth),
          "macro F1", round(scores["macro avg"]["f1-score"], 4))
    print("Rows actual, columns predicted", PRIORITIES)
    print(confusion_matrix(truth, predictions, labels=PRIORITIES))
    for label in labels:
        print(label, *(round(scores[label][k], 3) for k in ("precision", "recall", "f1-score")))


def evaluate(rows, engines):
    truth = [r["priority"] for r in rows]
    print("labels", Counter(truth), flush=True)
    final = {name: [] for name in engines}
    times = []
    for row in rows:
        start = perf_counter()
        for name, engine in engines.items():
            with patch.object(triage, "get_priority_service", return_value=engine):
                result = triage.triage_ticket(row["subject"], row.get("body") or row["description"])
            final[name].append(result.final_priority)
            if name == "baseline":
                times.append(perf_counter() - start)
    print("baseline triage median/p95 ms", np.percentile(times, [50, 95]) * 1000)
    for name, engine in engines.items():
        print(name, "raw")
        metrics(truth, engine.model.pipeline.predict(texts(rows)))
        print(name, "triage")
        metrics(truth, final[name])
    print("done", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["validation", "test", "development"], default="validation")
    split = parser.parse_args().split
    engines = {"baseline": HybridPriority(MLPriority(ROOT / "models/priority.joblib")),
               "selected": HybridPriority(MLPriority(DATA / "selected.joblib"))}
    print(engines["selected"].meta, flush=True)
    start = perf_counter()
    sentiment = triage.get_sentiment_service()
    print(sentiment.name, "load seconds", perf_counter()-start, flush=True)
    if sentiment.name != "transformer":
        raise RuntimeError("Full evaluation requires the local sentiment model")
    from functools import lru_cache
    with patch.object(sentiment, "predict", lru_cache(maxsize=2)(sentiment.predict)):
        if split == "development":
            for f in ("incident_probes", "block10_final", "triage_holdout", "domain_holdout"):
                print(f)
                evaluate(read(ROOT / "eval" / (f + ".csv")), engines)
        else:
            evaluate(read(DATA / (split + ".csv")), engines)
