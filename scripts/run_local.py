"""Start the laptop app with either bundled priority classifier."""
import argparse
import os
from pathlib import Path

import uvicorn

from app.ai import priority


ROOT = Path(__file__).resolve().parents[1]
MODELS = {"original": ROOT / "models/priority.joblib",
          "improved": ROOT / "models/priority-improved.joblib"}


def select_model(requested):
    for name in dict.fromkeys([requested, "original"]):
        os.environ["SMARTRESOLVE_PRIORITY_MODEL"] = str(MODELS[name])
        priority.reset_priority_service()
        engine = priority.get_priority_service()
        if isinstance(engine, priority.HybridPriority):
            try:
                engine.predict("Account settings. Change my email address.")
                return name
            except Exception as exc:
                print(f"Priority prediction failed for {name}: {exc}")
        if name == "improved":
            print("Improved model unavailable. Trying the original model.")
    raise SystemExit("No working priority model. Check models/priority.joblib and dependencies.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, default="original")
    parser.add_argument("--check", action="store_true", help="Verify model loading without starting the server")
    args = parser.parse_args()
    active = select_model(args.model)
    print(f"Active priority model: {active} ({MODELS[active].name})", flush=True)
    if not args.check:
        uvicorn.run("app.main:app", host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
