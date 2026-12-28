"""Offline priority data preparation only. Run from the repository root."""
import csv
import hashlib
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/phase18"
# Tobi-Bueck, Customer Support Tickets, CC BY-NC 4.0 (academic use).
# https://creativecommons.org/licenses/by-nc/4.0/
BASE = ("https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets/"
        "resolve/ddf1c81a5475992c4fa6752bf1e8b4e31f07bbeb/")
FILES = [
    ("dataset-tickets-multi-lang-4-20k.csv",
     "9be3bf810584fe01e8e83383e83dfd33f4c3910938ecad03ef151da79d8f0635"),
    ("aa_dataset-tickets-multi-lang-5-2-50-version.csv",
     "f187c090e59581c2bbf3aa1377c8db4dd647464ecf2ae51bf8966e42e0ed6bc0"),
]
LABELS = ("Low", "Medium", "High", "Critical")


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def source(index, path):
    name, digest = FILES[index]
    if not path.exists():
        raise FileNotFoundError(f"Download {BASE}{name} to {path}")
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected dataset revision: {path}")
    for row in rows(path):
        if row["language"] == "en" and (index == 0 or row["version"] in {"51", "52"}):
            yield row


def clean(text):
    text = unicodedata.normalize("NFKC", text or "")
    text = re.sub(r"\S+@\S+|https?://\S+|www\.\S+", "[contact]", text, flags=re.I)
    text = re.sub(r"(?<!\w)\+?(?:\d[ ().-]*){8,}\d", "[number]", text)
    return " ".join(text.split())


def key(body):
    return " ".join(re.findall(r"[^\W_]+", re.sub(r"\d+", "0", body.casefold())))


def prepare(records):
    # Group by body even when subjects differ. Reject the entire conflicting group.
    groups = defaultdict(list)
    for origin, row in records:
        body = clean(row.get("body") or row.get("description"))
        label = (row.get("priority") or "").strip().title()
        k = key(body)
        if k:
            groups[k].append((origin, clean(row.get("subject")), body, label))

    # Rare-token prefix index for word-set Jaccard >= 0.85. A match must
    # share a prefix token because it covers >=85% of each token set.
    freq = Counter(token for k in groups for token in set(k.split()))
    postings = defaultdict(list)
    chosen = {}
    counts = Counter()
    for k, items in groups.items():
        origins = {x[0] for x in items}
        labels = {x[3] for x in items}
        if "reserved" in origins or len(origins) > 1:
            counts["reserved_or_cross_source"] += len(items)
        elif len(labels) != 1 or not labels.issubset(LABELS):
            counts["label_conflict_or_invalid"] += len(items)
        elif len(k.split()) < 3:
            counts["too_short"] += len(items)
        else:
            chosen[k] = min(items, key=lambda x: (-len(x[1]), x))
            counts["exact_duplicates"] += len(items) - 1

    excluded = set()
    indexed = {}
    for k in groups:
        tokens = set(k.split())
        n = len(tokens)
        prefix = sorted(tokens, key=lambda t: (freq[t], t))[:n * 15 // 100 + 1]
        low, high = (85 * n + 99) // 100, 100 * n // 85
        for other in {x for t in prefix for x in postings[t] if low <= len(indexed[x]) <= high}:
            previous = indexed[other]
            if 185 * len(tokens & previous) >= 85 * (n + len(previous)):
                # Drop both so no template is shared with old data or another split.
                excluded.update((k, other))
        indexed[k] = tokens
        for token in prefix:
            postings[token].append(k)
    counts["near_duplicates"] = len(excluded.intersection(chosen))
    return {k: v for k, v in chosen.items() if k not in excluded}, counts


def split(chosen, size=450):
    result = {"train": [], "validation": [], "test": [], "supplement": []}
    pool = defaultdict(list)
    for k, row in chosen.items():
        if row[0] == "new":
            pool[row[-1]].append((k, row))
        else:
            result["train"].append(row)
    total = sum(map(len, pool.values()))
    if total < 2 * size or set(pool) != set(LABELS[:3]):
        raise ValueError("Insufficient fresh three-class examples")
    # Allocate proportionally, assigning remainders to the largest fractions.
    quota = {c: size * len(v) // total for c, v in pool.items()}
    for c in sorted(pool, key=lambda c: (-(size * len(pool[c]) % total), c))[:size-sum(quota.values())]:
        quota[c] += 1
    for c, items in pool.items():
        items.sort(key=lambda x: hashlib.sha256(x[0].encode()).digest())
        n = quota[c]
        if not n or len(items) < 2*n:
            raise ValueError(f"Insufficient fresh cases for {c}")
        for name, part in (("test", items[:n]), ("validation", items[n:2*n])):
            result[name].extend(row for _, row in part)
        result["supplement"].extend(row for _, row in items[2*n:])
    return {name: sorted(records) for name, records in result.items()}


def inputs():
    # Keep the original exclusion list fixed when adding later regression suites.
    for filename in ("block10_final", "block10m", "block15", "domain_holdout",
                     "incident_probes", "tickets_labelled", "triage_holdout"):
        path = ROOT / "eval" / (filename + ".csv")
        for row in rows(path):
            yield "reserved", {"body": row.get("description") or row.get("text")}
            if row.get("other"):
                yield "reserved", {"body": row["other"]}
    for name in ("critical_examples", "domain_priority"):
        for row in rows(ROOT / f"training/{name}.csv"):
            yield "curated", row
    for row in source(0, ROOT / "data/datasets/hf_tickets" / FILES[0][0]):
        yield "original", row
    for row in source(1, OUT / "public.csv"):
        yield "new", row


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    chosen, counts = prepare(inputs())
    parts = split(chosen)
    print("Excluded", counts)
    for name, records in parts.items():
        path = OUT / f"{name}.csv"
        if path.exists() and name in {"test", "validation"}:
            if [tuple(row.values()) for row in rows(path)] != records:
                raise ValueError(f"Refusing to change frozen split {name}")
            continue
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["source", "subject", "body", "priority"])
            writer.writerows(records)
        print(name, len(records), Counter(r[-1] for r in records), Counter(r[0] for r in records))


if __name__ == "__main__":
    main()
