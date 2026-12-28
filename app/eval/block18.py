"""Offline regression checks, including the original 27 scenarios."""
import json

from app.eval.block15 import CASES, evaluate


def run():
    result = evaluate()
    extra = evaluate(CASES.with_name("block18.csv"))
    for field in ("total", "passed"):
        result[field] += extra[field]
    result["failures"].extend(extra["failures"])
    for task, counts in extra["tasks"].items():
        target = result["tasks"].setdefault(task, {"total": 0, "passed": 0})
        for field in counts:
            target[field] += counts[field]
    return result


if __name__ == "__main__":
    report = run()
    print(json.dumps(report, indent=2))
    raise SystemExit(int(bool(report["failures"])))
