"""Train the priority classifier from a CSV file.

Example (Windows PowerShell, inside D:\\smartresolve with the environment active):

  python -m app.ai.train_priority --csv data\\datasets\\tickets.csv ^
      --text-cols "Ticket Subject" "Ticket Description" --label-col "Ticket Priority"

The model saved is the one that was evaluated: it is trained on the training split only,
and every reported number comes from the held-out test split it never saw.
"""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from app.ai.labels import PRIORITIES, normalize_priority
from app.config import DEFAULT_PRIORITY_MODEL_PATH, DEFAULT_PRIORITY_REPORT_PATH

MIN_CLASS_ROWS = 5
SMALL_DATASET_WARNING = 200


def read_csv(path, sep=","):
    import pandas as pd

    try:
        return pd.read_csv(path, sep=sep, encoding="utf-8")
    except UnicodeDecodeError:
        return pd.read_csv(path, sep=sep, encoding="latin-1")


def train(
    csv_path,
    text_cols,
    label_col,
    out_path=DEFAULT_PRIORITY_MODEL_PATH,
    report_path=DEFAULT_PRIORITY_REPORT_PATH,
    extra_label_map=None,
    test_size=0.2,
    seed=42,
    sep=",",
    force_save=False,
) -> dict:
    import joblib
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline

    df = read_csv(csv_path, sep=sep)
    missing = [c for c in [*text_cols, label_col] if c not in df.columns]
    if missing:
        raise ValueError(f"Column(s) not found in the CSV: {missing}. Columns are: {list(df.columns)}")

    warnings = []
    n_total = len(df)

    # Same text format that triage uses at run time: "subject. description"
    text = df[text_cols].fillna("").astype(str).agg(". ".join, axis=1).str.strip()
    labels = df[label_col].map(lambda v: normalize_priority(v, extra_label_map))

    # Newer pandas turns None into NaN, so test with isna() (not "is None").
    unmapped_raw = sorted({str(v) for v in df.loc[labels.isna(), label_col]})
    keep = labels.notna() & (text.str.len() > 0)
    dropped = int((~keep).sum())
    if dropped:
        warnings.append(f"Dropped {dropped} row(s) with empty text or an unrecognised priority label.")
        if unmapped_raw:
            warnings.append(f"Unrecognised label values (add them with --label-map): {unmapped_raw[:10]}")
    text, labels = text[keep], labels[keep]

    counts = labels.value_counts()
    rare = [c for c, n in counts.items() if n < MIN_CLASS_ROWS]
    if rare:
        warnings.append(f"Removed class(es) with fewer than {MIN_CLASS_ROWS} rows: {rare}")
        mask = ~labels.isin(rare)
        text, labels = text[mask], labels[mask]
    if labels.nunique() < 2:
        raise ValueError("Need at least two priority classes with enough rows to train a model.")
    if len(labels) < SMALL_DATASET_WARNING:
        warnings.append(
            f"Only {len(labels)} usable rows. Results from such a small dataset are not reliable."
        )

    X_train, X_test, y_train, y_test = train_test_split(
        text, labels, test_size=test_size, random_state=seed, stratify=labels
    )

    pipeline = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=50000)),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]
    )
    pipeline.fit(X_train, y_train)

    predicted = pipeline.predict(X_test)
    classes = [c for c in PRIORITIES if c in set(labels)]
    accuracy = float(accuracy_score(y_test, predicted))
    macro_f1 = float(f1_score(y_test, predicted, average="macro"))
    majority_label = y_train.value_counts().idxmax()
    baseline = float((y_test == majority_label).mean())
    # The model must beat "always guess the most common class" by more than chance can explain:
    # at least 2 standard errors (and never less than 2 points). A fixed small margin wrongly
    # reported about 1 in 5 pure-noise datasets as a success when tested.
    standard_error = (baseline * (1 - baseline) / max(len(y_test), 1)) ** 0.5
    required_margin = max(0.02, 2 * standard_error)
    better = accuracy > baseline + required_margin

    metrics = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "csv": str(csv_path),
        "text_columns": list(text_cols),
        "label_column": label_col,
        "rows_in_file": n_total,
        "rows_used": int(len(labels)),
        "rows_train": int(len(y_train)),
        "rows_test": int(len(y_test)),
        "class_counts": {k: int(v) for k, v in labels.value_counts().items()},
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "majority_class_baseline_accuracy": round(baseline, 4),
        "required_margin_over_baseline": round(required_margin, 4),
        "better_than_baseline": bool(better),
        "classification_report": classification_report(y_test, predicted, output_dict=True, zero_division=0),
        "confusion_matrix": {
            "labels": classes,
            "matrix": confusion_matrix(y_test, predicted, labels=classes).tolist(),
        },
        "warnings": warnings,
    }

    out_path, report_path = Path(out_path), Path(report_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    saved = bool(better or force_save)
    if saved:
        joblib.dump(
            {
                "pipeline": pipeline,
                "classes": list(pipeline.classes_),
                "meta": {k: metrics[k] for k in ("trained_at", "rows_train", "accuracy", "macro_f1")},
            },
            out_path,
        )
    metrics["model_saved"] = saved
    report_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    metrics["model_path"] = str(out_path) if saved else None
    metrics["report_path"] = str(report_path)
    return metrics


def print_summary(m: dict) -> None:
    print("\n=== Priority model training summary ===")
    print(f"Rows in file / used : {m['rows_in_file']} / {m['rows_used']}")
    print(f"Train / test rows   : {m['rows_train']} / {m['rows_test']}")
    print(f"Class counts        : {m['class_counts']}")
    print(f"Accuracy            : {m['accuracy']:.4f}")
    print(f"Macro F1            : {m['macro_f1']:.4f}")
    print(f"Majority-class guess: {m['majority_class_baseline_accuracy']:.4f}  (accuracy of always guessing the most common class)")
    print(f"Margin needed       : +{m['required_margin_over_baseline']:.4f} above that guess, to rule out luck")
    labels = m["confusion_matrix"]["labels"]
    print(f"Confusion matrix (rows = true, columns = predicted), order {labels}:")
    for lab, row in zip(labels, m["confusion_matrix"]["matrix"]):
        print(f"  {lab:<9}{row}")
    for w in m["warnings"]:
        print(f"WARNING: {w}")
    if m["better_than_baseline"]:
        print("RESULT: the model is clearly better than always guessing the most common class.")
    else:
        print(
            "RESULT: the model is NOT clearly better than always guessing the most common class.\n"
            "        This usually means the priority labels in this file are not related to the ticket\n"
            "        text. Do not present these numbers as a working classifier; try another dataset."
        )
    if m["model_saved"]:
        print(f"Model saved  : {m['model_path']}")
    else:
        print("Model NOT saved: it failed the check (use --force-save only for experiments).")
    print(f"Report saved : {m['report_path']}\n")


def parse_label_map(text: str | None) -> dict:
    if not text:
        return {}
    out = {}
    for pair in text.split(","):
        raw, _, target = pair.partition(":")
        target = target.strip().capitalize()
        if target not in PRIORITIES:
            raise SystemExit(f"--label-map target must be one of {PRIORITIES}, got {target!r}")
        out[raw.strip().lower()] = target
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description="Train the SmartResolve priority classifier.")
    p.add_argument("--csv", required=True)
    p.add_argument("--text-cols", nargs="+", required=True, help="one or more text columns (joined)")
    p.add_argument("--label-col", required=True)
    p.add_argument("--label-map", help='extra labels, e.g. "p0:Critical,trivial:Low"')
    p.add_argument("--sep", default=",")
    p.add_argument("--force-save", action="store_true", help="save even if the check fails")
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default=str(DEFAULT_PRIORITY_MODEL_PATH))
    p.add_argument("--report", default=str(DEFAULT_PRIORITY_REPORT_PATH))
    a = p.parse_args(argv)
    try:
        metrics = train(
            a.csv, a.text_cols, a.label_col, a.out, a.report,
            parse_label_map(a.label_map), a.test_size, a.seed, a.sep, a.force_save,
        )
    except (ValueError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}")
        sys.exit(1)
    print_summary(metrics)


if __name__ == "__main__":
    main()
