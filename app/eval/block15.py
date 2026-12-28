"""Reproducible offline checks for request rules, independent of the live database."""
import csv
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from app.ai.duplicates import compatible, signature
from app.ai.intents import analyze
from app.services.learning import feedback_theme, sentiment_path

CASES = Path(__file__).resolve().parents[2] / "eval" / "block15.csv"


def predict(task, text, other):
    if task == "priority":
        from app.ai.priority import RulePriority
        return RulePriority().predict(text)[0]
    if task == "policy":
        from app.ai.grounding import _policy_supported
        return "yes" if _policy_supported(text, other) else "no"
    if task == "gate":
        from app.ai.gate import decide
        return decide(top_score=1, embedder_kind="embedding", priority_confidence=1,
                      final_priority=other, sentiment="Neutral", sentiment_confidence=1,
                      grounding=1, has_draft=bool(text), reply=text, primary_article=text).decision
    if task == "compatible":
        return "yes" if compatible(signature(text, ""), signature(other, "")) else "no"
    if task == "routing":
        request = analyze(text, "")
        return "multiple" if request["multiple"] else request["category"]
    if task == "theme":
        return feedback_theme(text)
    if task == "mood":
        ticket = SimpleNamespace(subject="", description=text)
        update = SimpleNamespace(author_type="customer", text=other)
        return sentiment_path(ticket, [update])["direction"]
    raise ValueError(f"Unknown task {task}")


def evaluate(path=CASES):
    counts, passed, failures = Counter(), Counter(), []
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            key, task = row["id"], row["task"]
            if not key or key in seen:
                raise ValueError(f"Missing or repeated case ID {key}")
            seen.add(key)
            counts[task] += 1
            got = predict(task, row["text"], row["other"])
            if got == row["expected"]:
                passed[task] += 1
            else:
                failures.append({"id": key, "expected": row["expected"], "actual": got})
    if not seen:
        raise ValueError("No benchmark cases")
    return {"total": len(seen), "passed": sum(passed.values()), "failures": failures,
            "tasks": {k: {"passed": passed[k], "total": n} for k, n in counts.items()}}


if __name__ == "__main__":
    result = evaluate()
    print(json.dumps(result, indent=2))
    raise SystemExit(int(bool(result["failures"])))
