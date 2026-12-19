"""Plain, dependency-free metrics so every number in the report can be checked by hand."""
from math import sqrt


def confusion(y_true: list[str], y_pred: list[str], labels: list[str]) -> list[list[int]]:
    """rows = true label, columns = predicted label"""
    idx = {l: i for i, l in enumerate(labels)}
    m = [[0] * len(labels) for _ in labels]
    for t, p in zip(y_true, y_pred):
        if t in idx and p in idx:
            m[idx[t]][idx[p]] += 1
    return m


def accuracy(y_true, y_pred) -> float:
    return sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true) if y_true else 0.0


def wilson(correct: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval for a proportion. With few tickets it is WIDE, which is the honest message."""
    if n == 0:
        return 0.0, 0.0
    p = correct / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, centre - half), min(1.0, centre + half)


def per_class(y_true, y_pred, labels) -> dict:
    out = {}
    for l in labels:
        tp = sum(t == l and p == l for t, p in zip(y_true, y_pred))
        fp = sum(t != l and p == l for t, p in zip(y_true, y_pred))
        fn = sum(t == l and p != l for t, p in zip(y_true, y_pred))
        prec = tp / (tp + fp) if tp + fp else None
        rec = tp / (tp + fn) if tp + fn else None
        f1 = 2 * prec * rec / (prec + rec) if prec and rec else (0.0 if (tp + fn) else None)
        out[l] = {"support": tp + fn, "precision": prec, "recall": rec, "f1": f1}
    return out


def macro_f1(stats: dict) -> float:
    vals = [s["f1"] for s in stats.values() if s["f1"] is not None and s["support"] > 0]
    return sum(vals) / len(vals) if vals else 0.0


def within_one(y_true, y_pred, order: list[str]) -> float:
    rank = {l: i for i, l in enumerate(order)}
    pairs = [(rank[t], rank[p]) for t, p in zip(y_true, y_pred) if t in rank and p in rank]
    return sum(abs(a - b) <= 1 for a, b in pairs) / len(pairs) if pairs else 0.0


def pair_metrics(scores: list[float], is_dup: list[bool], threshold: float) -> dict:
    tp = sum(s >= threshold and d for s, d in zip(scores, is_dup))
    fp = sum(s >= threshold and not d for s, d in zip(scores, is_dup))
    fn = sum(s < threshold and d for s, d in zip(scores, is_dup))
    prec = tp / (tp + fp) if tp + fp else None
    rec = tp / (tp + fn) if tp + fn else None
    f1 = 2 * prec * rec / (prec + rec) if prec and rec else 0.0
    return {"threshold": threshold, "tp": tp, "fp": fp, "fn": fn, "precision": prec, "recall": rec, "f1": f1}


def gate_metrics(rows: list[dict]) -> dict:
    """rows: {"expect": "answer"|"escalate", "decision": "auto_resolve"|"escalate"}.
    unsafe_auto_resolve_rate = tickets that SHOULD go to a human but the AI answered anyway (the error that matters).
    ai_resolution_rate = answerable tickets the AI resolved (a miss here is only slower, never harmful)."""
    esc = [r for r in rows if r["expect"] == "escalate"]
    ans = [r for r in rows if r["expect"] == "answer"]
    unsafe = sum(r["decision"] == "auto_resolve" for r in esc)
    resolved = sum(r["decision"] == "auto_resolve" for r in ans)
    return {
        "n_should_escalate": len(esc), "unsafe_auto_resolved": unsafe,
        "unsafe_auto_resolve_rate": unsafe / len(esc) if esc else None,
        "n_answerable": len(ans), "answerable_resolved": resolved,
        "ai_resolution_rate": resolved / len(ans) if ans else None,
    }
