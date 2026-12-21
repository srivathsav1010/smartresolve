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


def text_keys(text):
    """Ignore case, punctuation and repeated whitespace for duplicate checks."""
    return text.str.casefold().str.replace(r"[^\w]+", " ", regex=True).str.strip()


def _source_weights(labels, domain_indices):
    """Give each observed (source, priority) pair equal total weight, with mean weight one."""
    groups = labels.groupby([labels.index.isin(domain_indices), labels])
    return len(labels) / (groups.ngroups * groups.transform("size"))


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
    regularization_c=1.0,
    clean_duplicates=False,
    critical_csv=None,
    domain_csv=None,
    balance_sources=False,
) -> dict:
    from math import isfinite

    if not isfinite(regularization_c) or regularization_c <= 0:
        raise ValueError("C must be finite and greater than zero.")
    import joblib
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline

    df = read_csv(csv_path, sep=sep)
    if label_col in text_cols:
        raise ValueError("The priority label cannot be a text feature.")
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
    keep = labels.notna() & text.str.contains(r"\w")
    dropped = int((~keep).sum())
    if dropped:
        warnings.append(f"Dropped {dropped} row(s) with empty text or an unrecognised priority label.")
        if unmapped_raw:
            warnings.append(f"Unrecognised label values (add them with --label-map): {unmapped_raw[:10]}")
    text, labels = text[keep], labels[keep]

    keys = text_keys(text)
    conflicts = labels.groupby(keys).transform("nunique") > 1
    repeated = keys.duplicated() & ~conflicts
    quality = {
        "cleaned": clean_duplicates,
        "conflicting_groups": int(keys[conflicts].nunique()),
        "conflicting_rows": int(conflicts.sum()),
        "redundant_rows": int(repeated.sum()),
    }
    if conflicts.any() or repeated.any():
        action = "Excluded" if clean_duplicates else "Found"
        warnings.append(f"{action} {conflicts.sum()} rows with conflicting labels and "
                        f"{repeated.sum()} redundant copies after text normalization.")
    if clean_duplicates:
        valid = ~(conflicts | repeated)
        text, labels = text[valid], labels[valid]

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
    base_test_size = len(X_test)
    if balance_sources and not domain_csv:
        raise ValueError("Source balancing requires --domain-csv.")
    if critical_csv and domain_csv:
        raise ValueError("Choose only one supplement.")
    supplement = critical_csv or domain_csv
    if supplement:
        import pandas as pd

        if critical_csv and "Critical" in labels.values:
            raise ValueError("Use the Critical supplement only when the base data lacks Critical.")
        extra = read_csv(supplement, sep=sep)
        if not {*text_cols, label_col}.issubset(extra.columns):
            raise ValueError("The supplement must use the same text and label columns.")
        extra.index = range(n_total, n_total + len(extra))
        examples = extra[text_cols].fillna("").astype(str).agg(". ".join, axis=1).str.strip()
        targets = extra[label_col].map(lambda v: normalize_priority(v, extra_label_map))
        extra_keys = text_keys(examples)
        invalid_text = extra_keys.eq("").any() or extra_keys.duplicated().any() or extra_keys.isin(keys).any()
        if domain_csv:
            if invalid_text or targets.isna().any() or any((targets == c).sum() < MIN_CLASS_ROWS for c in PRIORITIES):
                raise ValueError("Domain supplement requires unique nonempty tickets disjoint from the base, "
                                 "with recognized labels and at least five rows per priority.")
        elif len(extra) < MIN_CLASS_ROWS or not targets.eq("Critical").fillna(False).all() or invalid_text:
            raise ValueError("Critical supplement requires at least five unique nonempty Critical examples disjoint from base data.")
        # Split separately so the original test tickets stay identical across trials.
        add_train, add_test = train_test_split(examples, test_size=test_size, random_state=seed,
                                               stratify=targets if domain_csv else None)
        X_train = pd.concat([X_train, add_train])
        X_test = pd.concat([X_test, add_test])
        y_train = pd.concat([y_train, targets.loc[add_train.index]])
        y_test = pd.concat([y_test, targets.loc[add_test.index]])
        labels = pd.concat([labels, targets])
        keys = pd.concat([keys, extra_keys])
        warnings.append("Check for source-specific wording before deploying a model trained with a supplement.")

    pipeline = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=50000)),
            ("clf", LogisticRegression(C=regularization_c, max_iter=1000,
                                       class_weight=None if balance_sources else "balanced")),
        ]
    )
    # Weight only training rows. Neither test source influences the weights.
    fit_options = {}
    if balance_sources:
        weights = _source_weights(y_train, add_train.index)
        fit_options["clf__sample_weight"] = weights.to_numpy()
    pipeline.fit(X_train, y_train, **fit_options)

    predicted = pipeline.predict(X_test)
    if supplement:
        base_expected = y_test.iloc[:base_test_size]
        base_pred = predicted[:base_test_size]
        quality["base_test"] = {
            "rows": base_test_size,
            "accuracy": float(accuracy_score(base_expected, base_pred)),
            "high_caught": int(((base_pred == "High") & (base_expected == "High")).sum()),
            "false_high": int(((base_pred == "High") & (base_expected != "High")).sum()),
            "high_to_low": int(((base_pred == "Low") & (base_expected == "High")).sum()),
            "predicted_critical": int((base_pred == "Critical").sum()),
        }
        extra_expected = y_test.iloc[base_test_size:]
        extra_pred = predicted[base_test_size:]
        quality["supplement_test"] = {
            "rows": len(extra_expected),
            "accuracy": float(accuracy_score(extra_expected, extra_pred)),
            "class_counts": {k: int(v) for k, v in extra_expected.value_counts().items()},
            "critical_caught": int(((extra_pred == "Critical") & (extra_expected == "Critical")).sum()),
        }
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
    overlap = int(X_test.isin(X_train).sum())
    quality["normalized_test_overlap"] = int(keys.loc[X_test.index].isin(keys.loc[X_train.index]).sum())
    if overlap:
        warnings.append(f"{overlap} test rows have identical text in training. Accuracy may be inflated.")
    if "Critical" not in classes:
        warnings.append("No Critical class in training. Check Critical routing separately with the hybrid rules.")
    comparison = None
    if regularization_c != 1.0 and "High" in classes:
        # Reuse the exact same split and vocabulary. No deployed model is loaded or changed.
        from sklearn.base import clone

        vectorizer = pipeline.named_steps["tfidf"]
        default = clone(pipeline.named_steps["clf"]).set_params(C=1.0)
        default.fit(vectorizer.transform(X_train), y_train,
                    sample_weight=fit_options.get("clf__sample_weight"))
        previous = default.predict(vectorizer.transform(X_test))
        high = y_test == "High"
        comparison = {
            "default_accuracy": float(accuracy_score(y_test, previous)),
            "default_high_caught": int((high & (previous == "High")).sum()),
            "default_false_high": int((~high & (previous == "High")).sum()),
            "high_lost": int((high & (previous == "High") & (predicted != "High")).sum()),
            "high_gained": int((high & (previous != "High") & (predicted == "High")).sum()),
        }
        if comparison["high_lost"]:
            warnings.append(f"Missed {comparison['high_lost']} High tickets caught by the default C=1 model.")

    metrics = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "csv": str(csv_path),
        "text_columns": list(text_cols),
        "label_column": label_col,
        "rows_in_file": n_total,
        "critical_csv": str(critical_csv) if critical_csv else None,
        "domain_csv": str(domain_csv) if domain_csv else None,
        "balance_sources": balance_sources,
        "supplement_rows": len(extra) if supplement else 0,
        "rows_used": int(len(labels)),
        "rows_train": int(len(y_train)),
        "rows_test": int(len(y_test)),
        "seed": seed,
        "test_size": test_size,
        "regularization_c": regularization_c,
        "comparison_to_default": comparison,
        "test_rows_in_training": overlap,
        "data_quality": quality,
        "critical_review": {
            "actual": int((y_test == "Critical").sum()),
            "caught": int(((predicted == "Critical") & (y_test == "Critical")).sum()),
            "false_critical": int(((predicted == "Critical") & (y_test != "Critical")).sum()),
        },
        "high_review": {
            "actual": int((y_test == "High").sum()),
            "caught": int(((predicted == "High") & (y_test == "High")).sum()),
            "false_high": int(((predicted == "High") & (y_test != "High")).sum()),
            "missed": int(((predicted != "High") & (y_test == "High")).sum()),
        },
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
                "meta": {k: metrics[k] for k in ("trained_at", "rows_train", "accuracy", "macro_f1", "regularization_c")},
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
    print(f"Base / added / used : {m['rows_in_file']} / {m['supplement_rows']} / {m['rows_used']}")
    print(f"Train / test rows   : {m['rows_train']} / {m['rows_test']}")
    print(f"Class counts        : {m['class_counts']}")
    print(f"Accuracy            : {m['accuracy']:.4f}")
    print(f"Macro F1            : {m['macro_f1']:.4f}")
    high = m["high_review"]
    print(f"High predictions    : {high['caught']}/{high['actual']} caught, {high['false_high']} false High")
    critical = m["critical_review"]
    if critical["actual"]:
        print(f"Critical predictions: {critical['caught']}/{critical['actual']} caught, {critical['false_critical']} false Critical")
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
    p.add_argument("--c", type=float, default=1.0, help="Inverse regularization strength for logistic regression")
    p.add_argument("--clean-duplicates", action="store_true",
                   help="Drop conflicting groups and keep one copy of consistently labelled tickets before splitting")
    p.add_argument("--out")
    supplements = p.add_mutually_exclusive_group()
    supplements.add_argument("--critical-csv", help="Separate Critical examples for a base dataset without that class")
    supplements.add_argument("--domain-csv", help="Four-priority supplement with its own stratified test split")
    p.add_argument("--balance-sources", action="store_true",
                   help="Give each source and priority pair equal training weight (requires --domain-csv)")
    p.add_argument("--report")
    a = p.parse_args(argv)
    suffix = ("-clean" if a.clean_duplicates else "") + (f"-c{a.c:g}" if a.c != 1.0 else "")
    if a.critical_csv:
        suffix += "-four-class"
    if a.domain_csv:
        suffix += "-combined"
    if a.balance_sources:
        suffix += "-balanced"
    a.out = a.out or Path(DEFAULT_PRIORITY_MODEL_PATH).with_name(f"priority{suffix}.joblib")
    a.report = a.report or Path(DEFAULT_PRIORITY_REPORT_PATH).with_name(f"priority_metrics{suffix}.json")
    try:
        metrics = train(
            a.csv, a.text_cols, a.label_col, a.out, a.report,
            parse_label_map(a.label_map), a.test_size, a.seed, a.sep, a.force_save,
            regularization_c=a.c, clean_duplicates=a.clean_duplicates, critical_csv=a.critical_csv,
            domain_csv=a.domain_csv, balance_sources=a.balance_sources,
        )
    except (ValueError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}")
        sys.exit(1)
    print_summary(metrics)


if __name__ == "__main__":
    main()
