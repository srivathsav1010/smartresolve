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
    correct = sum(a == b for a, b in zip(truth, predictions))
    print("correct", correct, "/", len(truth), f"({correct / len(truth):.2%})",
          "macro F1", round(scores["macro avg"]["f1-score"], 4))
    print("Rows actual, columns predicted", PRIORITIES)
    print(confusion_matrix(truth, predictions, labels=PRIORITIES))
    for label in labels:
        print(label, *(round(scores[label][k], 3) for k in ("precision", "recall", "f1-score")))


def evaluate(rows, engines):
    truth = [r["priority"] for r in rows]
    print("labels", Counter(truth), flush=True)
    final = {name: [] for name in engines}
    changes = {name: Counter() for name in engines}
    times = {name: [] for name in engines}
    for row in rows:
        # Warm the shared mood cache once per row so timings are comparable.
        triage.get_sentiment_service().predict(f"{row['subject'].strip()}. {(row.get('body') or row['description']).strip()}")
        for name, engine in engines.items():
            with patch.object(triage, "get_priority_service", return_value=engine):
                start = perf_counter()
                result = triage.triage_ticket(row["subject"], row.get("body") or row["description"])
                times[name].append(perf_counter() - start)
            final[name].append(result.final_priority)
            counts = changes[name]
            if row.get("sentiment"):
                counts["mood labeled"] += 1
                counts["mood correct"] += int(result.sentiment == row["sentiment"])
            if row["priority"] == "High" and result.final_priority in ("High", "Critical"):
                counts["High retained or escalated"] += 1
            if result.priority_decided_by == "neighbors":
                counts["neighbor decisions"] += 1
            if result.priority_raised:
                counts["mood raises"] += 1
                if result.base_priority == row["priority"]:
                    counts["correct to incorrect"] += 1
                if result.final_priority == row["priority"]:
                    counts["incorrect to correct"] += 1
            if result.final_priority == "Critical":
                counts["Critical predictions"] += 1
                if row["priority"] == "Critical":
                    counts["Critical hits"] += 1
    for name, engine in engines.items():
        print(name, "triage median/p95 ms (shared sentiment cache)", np.percentile(times[name], [50, 95]) * 1000)
        print(name, "raw")
        metrics(truth, engine.model.pipeline.predict(texts(rows)))
        print(name, "triage")
        print("Decision counts", dict(changes[name]))
        if "Critical" not in truth and changes[name]["Critical predictions"]:
            print("No Critical labels in this split. All Critical predictions count as exact-match errors.")
        metrics(truth, final[name])
    print("done", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["validation", "test", "development", "scenarios", "extra_check"], default="validation")
    parser.add_argument("--calibrated", action="store_true",
                        help="Also score the local candidate from scripts.check_calibration --export")
    parser.add_argument("--neighbors", action="store_true", help="Also score the bundled neighbor model")
    parser.add_argument("--coverage", action="store_true", help="Also score the bundled fallback index")
    parser.add_argument("--expanded", action="store_true", help="Also score the combined training index")
    args = parser.parse_args()
    split = args.split
    engines = {"baseline": HybridPriority(MLPriority(ROOT / "models/priority.joblib")),
               "selected": HybridPriority(MLPriority(ROOT / "models/priority-improved.joblib"))}
    if args.calibrated:
        engines["calibrated"] = HybridPriority(MLPriority(DATA / "priority-calibrated.joblib"))
    if args.neighbors:
        engines["neighbors"] = HybridPriority(MLPriority(ROOT / "models/priority-neighbors.joblib"))
    if args.coverage:
        engines["coverage"] = HybridPriority(MLPriority(ROOT / "models/priority-coverage.joblib"))
    if args.expanded:
        engines["expanded"] = HybridPriority(MLPriority(DATA / "priority-expanded.joblib"))
    print(engines["selected"].meta, flush=True)
    start = perf_counter()
    sentiment = triage.get_sentiment_service()
    print(sentiment.name, "load seconds", perf_counter()-start, flush=True)
    if sentiment.name != "transformer":
        raise RuntimeError("Full evaluation requires the local sentiment model")
    from functools import lru_cache
    with patch.object(sentiment, "predict", lru_cache(maxsize=2)(sentiment.predict)):
        if split == "scenarios":
            rows = read(ROOT / "eval/support_scenarios.csv")
            for group, subset in (("Development", rows[:20]), ("Reserved", rows[20:])):
                print(group, "synthetic support scenarios")
                evaluate(subset, engines)
        elif split == "development":
            for f in ("incident_probes", "block10_final", "triage_holdout", "domain_holdout"):
                print(f)
                evaluate(read(ROOT / "eval" / (f + ".csv")), engines)
        else:
            evaluate(read(DATA / (split + ".csv")), engines)
