"""Prepare unused English v400 examples from the same pinned noncommercial dataset."""
import csv
import hashlib
from collections import Counter

from scripts.prepare_priority import FILES, OUT, ROOT, inputs, prepare, rows


def records():
    path = OUT / "public.csv"
    if hashlib.sha256(path.read_bytes()).hexdigest() != FILES[1][1]:
        raise ValueError("Unexpected dataset revision")
    # Reserve all prior sources, including examples rejected from the original splits.
    for _, row in inputs():
        yield "reserved", {"body": row.get("body") or row.get("description")}
    for path_eval in (ROOT / "eval").glob("*.csv"):
        for row in rows(path_eval):
            for field in ("description", "body", "text", "other"):
                if row.get(field):
                    yield "reserved", {"body": row[field]}
    for row in rows(path):
        if row["language"] == "en" and row["version"] == "400":
            yield "v400", row


def split_extra(chosen):
    # Assign a fixed, label-independent 10% to a separate transfer check.
    parts = {"extra_train": [], "extra_check": []}
    for key, record in sorted(chosen.items()):
        bucket = int(hashlib.sha256(key.encode()).hexdigest(), 16) % 10
        parts["extra_check" if bucket == 0 else "extra_train"].append(record)
    return parts


def main():
    chosen, _ = prepare(records())
    for name, part in split_extra(chosen).items():
        path = OUT / (name + ".csv")
        if path.exists() and [tuple(r.values()) for r in rows(path)] != part:
            raise ValueError(f"Refusing to replace a different split at {path}")
        if not path.exists():
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["source", "subject", "body", "priority"])
                writer.writerows(part)
        print(name, len(part), Counter(r[-1] for r in part))


if __name__ == "__main__":
    main()
