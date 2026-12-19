"""Settings. Override with environment variables when needed."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

def load_secret(env_value: str | None, path: Path) -> str:
    """The token-signing secret. Set SMARTRESOLVE_SECRET to choose your own; otherwise a random one is
    generated on first start and kept in data/secret.key (so there is no publicly known default key)."""
    if env_value:
        return env_value
    try:
        existing = path.read_text(encoding="utf-8").strip()
        if len(existing) >= 32:
            return existing
    except OSError:
        pass
    import secrets

    value = secrets.token_hex(32)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value, encoding="utf-8")
    except OSError:
        pass  # read-only disk: the key then lasts until the server restarts (everyone logs in again)
    return value


SECRET_KEY = load_secret(os.getenv("SMARTRESOLVE_SECRET"), BASE_DIR / "data" / "secret.key")
ALGORITHM = "HS256"
TOKEN_MINUTES = int(os.getenv("SMARTRESOLVE_TOKEN_MINUTES", "60"))
DATABASE_URL = os.getenv("SMARTRESOLVE_DB", "sqlite:///./smartresolve.db")

# ---- Module 2: AI settings (defaults; the AI code reads the environment again at use time) ----
SENTIMENT_MODEL_NAME = "cardiffnlp/twitter-roberta-base-sentiment-latest"
DEFAULT_PRIORITY_MODEL_PATH = BASE_DIR / "models" / "priority.joblib"
DEFAULT_PRIORITY_REPORT_PATH = BASE_DIR / "reports" / "priority_metrics.json"

# ---- Module 3: duplicate detection ----
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
# Cosine-similarity thresholds. Different engines score on different scales, so each has its own.
# Tune the "embedding" one with `python -m app.ai.warmup` (it prints example scores).
DUPLICATE_THRESHOLD_EMBEDDING = 0.65
DUPLICATE_THRESHOLD_HASHING = 0.60

# ---- Module 4: knowledge base + local LLM (Ollama) ----
OLLAMA_URL = os.getenv("SMARTRESOLVE_OLLAMA_URL", "http://127.0.0.1:11434")
LLM_MODEL = os.getenv("SMARTRESOLVE_LLM_MODEL", "qwen2.5:3b")
LLM_TIMEOUT_SECONDS = float(os.getenv("SMARTRESOLVE_LLM_TIMEOUT", "180"))
KB_TOP_K = 3
# Minimum similarity for an article to be given to the LLM. Different engines score on different scales.
KB_MIN_SCORE_EMBEDDING = 0.40
KB_MIN_SCORE_HASHING = 0.15
# An article must also score at least this fraction of the BEST article's score, so weak extras
# (which confuse a small model) are dropped.
KB_RELATIVE_CUTOFF = 0.6
MAX_REPLY_WORDS = 140

# ---- Module 5: confidence gate ----
# score = w_retrieval*retrieval + w_classifier*classifier + w_grounding*grounding - sentiment_penalty
GATE_WEIGHTS = {"retrieval": 0.45, "classifier": 0.10, "grounding": 0.45}
# Negative sentiment raises priority one level but never into Critical: Critical comes only from
# the model/rules (hacked, fraud, outage...). Otherwise an ordinary complaint would always be
# escalated and the AI could never answer it.
NEGATIVE_RAISE_CAP = "High"
GATE_NEGATIVE_PENALTY = 0.15          # multiplied by the sentiment model's confidence when Negative
GATE_THRESHOLD = 0.70                 # score at or above this -> auto-resolve (unless an override applies)
GATE_ALWAYS_ESCALATE = ("Critical",)  # these final priorities always go to a human
# Every sentence of the reply must be supported by the knowledge base; one unsupported sentence
# sends the ticket to a human whatever the score is (a high score must never hide an invented claim).
GATE_MIN_GROUNDING = 1.0
# The best article's similarity is divided by this reference to get a 0..1 retrieval signal.
RETRIEVAL_REFERENCE_EMBEDDING = 0.80
RETRIEVAL_REFERENCE_HASHING = 0.50
# A reply sentence counts as "supported" if it is at least this similar to a sentence of a given article.
SUPPORT_THRESHOLD_EMBEDDING = 0.55
SUPPORT_THRESHOLD_HASHING = 0.30
# Second path: a sentence is also supported at this lower similarity if most of its content words appear in the
# articles AND every number in it appears there too.
SUPPORT_LOW_EMBEDDING = 0.40
SUPPORT_LOW_HASHING = 0.20
MIN_CONTAINMENT = 0.6           # for the lower-similarity path
MIN_CONTAINMENT_SEMANTIC = 0.5  # even a highly similar sentence needs this share of its words in the articles

# ---- Module 6: assignment and SLA ----
DEFAULT_MAX_OPEN = 5                      # tickets an agent may hold at once (per-agent value overrides)
# First-response target in minutes, by priority. Clock starts when the ticket goes to a human.
# SMARTRESOLVE_SLA_SCALE multiplies these (e.g. 0.05 to see a breach within minutes in a demo).
SLA_FIRST_RESPONSE_MINUTES = {"Critical": 15, "High": 60, "Medium": 240, "Low": 480}
SLA_WARN_FRACTION = 0.75                  # "at risk" once this share of the time has passed
STUCK_TICKET_MINUTES = 10                 # an "open"/"processing" ticket older than this is picked up again
LOGIN_MAX_FAILURES = 5                    # failed logins per account and address ...
LOGIN_WINDOW_SECONDS = 600                # ... within this window lock further attempts until it passes
GENERAL_CATEGORY = "General"              # used when no KB article is similar enough
