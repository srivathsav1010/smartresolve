"""Build a local supplemental index without reading validation or test rows."""
import argparse
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from app.ai.neighbor_priority import ExpandedPriority, NeighborPriority
from scripts.compare_priority import DATA, ROOT, read, texts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--expanded", action="store_true", help="Include cleaned v400 examples")
    mode.add_argument("--coverage", action="store_true", help="Use v400 only when the bundled index has no match")
    args = parser.parse_args()
    expanded = args.expanded or args.coverage
    rows = read(DATA / "supplement.csv")
    if expanded:
        rows.extend(read(DATA / "extra_train.csv"))
    source = DATA / ("priority-neighbors.joblib" if expanded else "priority-calibrated.joblib")
    bundle = joblib.load(ROOT / "models/priority-neighbors.joblib" if args.coverage else source)
    labels = [r["priority"] for r in rows]
    if len(rows) < 3 or set(labels) != {"Low", "Medium", "High"}:
        raise ValueError("Expected a three-class training supplement")
    vec = TfidfVectorizer(min_df=2, sublinear_tf=True, max_features=70000, dtype=np.float32)
    matrix = vec.fit_transform(texts(rows))
    classifier = ExpandedPriority if expanded else NeighborPriority
    bundle["pipeline"] = classifier(bundle["pipeline"], vec, matrix, labels)
    if expanded:
        bundle["meta"]["expanded"] = True
    bundle["meta"]["neighbor_rows"] = len(rows)
    output = DATA / ("priority-expanded.joblib" if expanded else "priority-neighbors.joblib")
    if args.coverage:
        bundle["pipeline"].fallback_only = True
        bundle["meta"]["fallback_only"] = True
        output = DATA / "priority-coverage.joblib"
    joblib.dump(bundle, output, compress=3)
    print(output, len(rows), "training examples")


if __name__ == "__main__":
    main()
