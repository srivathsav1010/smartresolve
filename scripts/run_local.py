"""Start the laptop app with a bundled classifier or a local calibration experiment."""
import argparse
import os
from pathlib import Path

import uvicorn

from app.ai import priority


ROOT = Path(__file__).resolve().parents[1]
MODELS = {"original": ROOT / "models/priority.joblib",
          "improved": ROOT / "models/priority-improved.joblib",
          "calibrated": ROOT / "data/phase18/priority-calibrated.joblib",
          "neighbors": ROOT / "models/priority-neighbors.joblib",
          "coverage": ROOT / "models/priority-coverage.joblib",
          "expanded": ROOT / "data/phase18/priority-expanded.joblib"}


def configure_laptop(offline=False):
    # Set limits before importing sklearn, torch and the app's numpy modules.
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(key, "2")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if offline:
        os.environ["HF_HUB_OFFLINE"] = "1"


def select_model(requested):
    if requested == "expanded" and not MODELS[requested].is_file():
        raise SystemExit("Run python -m scripts.expand_priority then python -m scripts.train_neighbors --expanded.")
    if requested == "neighbors" and not MODELS[requested].is_file():
        raise SystemExit("Missing models/priority-neighbors.joblib. Restore the bundled model or try --model improved.")
    if requested == "calibrated" and not MODELS[requested].is_file():
        raise SystemExit("Local candidate missing. Run python -m scripts.check_calibration --export first.")
    for name in dict.fromkeys([requested, "original"]):
        os.environ["SMARTRESOLVE_PRIORITY_MODEL"] = str(MODELS[name])
        priority.reset_priority_service()
        engine = priority.get_priority_service()
        if isinstance(engine, priority.HybridPriority):
            try:
                engine.predict("How do I change my email address and verify the new address in account settings?")
                return name
            except Exception as exc:
                print(f"Priority prediction failed for {name}: {exc}")
        if name in ("calibrated", "neighbors", "expanded", "coverage"):
            raise SystemExit(f"The local {name} model could not be loaded. Try --model improved.")
        if name == "improved":
            print("Improved model unavailable. Trying the original model.")
    raise SystemExit("No working priority model. Check models/priority.joblib and dependencies.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, default="original")
    parser.add_argument("--check", action="store_true", help="Verify model loading without starting the server")
    parser.add_argument("--offline", action="store_true", help="Use cached Hugging Face models without network checks")
    args = parser.parse_args()
    configure_laptop(args.offline)
    active = select_model(args.model)
    print(f"Active priority model: {active} ({MODELS[active].name})", flush=True)
    if not args.check:
        uvicorn.run("app.main:app", host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
