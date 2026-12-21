"""Check the grounding rule with the REAL embedding model:  python -m app.ai.calibrate_grounding

Runs known-good sentences and deliberately invented ones against the sample knowledge base and prints
the similarity, word overlap and verdict for each, so the cut-offs rest on measurements.
Duration checks compare time units and ranges with the closest matching source sentence.
"""
import json
import os
from pathlib import Path

os.environ.setdefault("SMARTRESOLVE_EMBEDDING_BACKEND", "transformer")

from app.ai.embeddings import get_embedder  # noqa: E402
from app.ai.grounding import groundedness  # noqa: E402

KB = Path(__file__).resolve().parent.parent.parent / "kb" / "sample_articles.json"


class Art:
    def __init__(self, d):
        self.title, self.content = d["title"], d["content"]


# (article title contains, sentence, should_be_supported, note)
CASES = [
    ("Double or duplicate", "Wait up to 5 business days for the temporary hold to disappear.", True, ""),
    ("Double or duplicate", "Reply with your order number and the last four digits of the card.", True, ""),
    ("Double or duplicate", "Our billing team will verify the order and refund the extra charge.", True, ""),
    ("invoice or receipt", "Go to Account Settings.", True, ""),
    ("invoice or receipt", "Open Billing history to download the invoice.", True, ""),
    ("Cannot log in", "Check that your email address is correct and Caps Lock is off.", True, ""),
    ("Cannot log in", "Use Forgot password on the sign-in page to get a reset link.", True, ""),
    ("change the email", "Go to Account Settings and open the Profile tab.", True, ""),
    ("Password reset email", "Check your spam or junk folder for the email.", True, ""),
    ("Double or duplicate", "Refunds are processed within 2 business days.", False, "wrong number"),
    ("Double or duplicate", "Call our hotline at 555-0100 for immediate help.", False, "invented"),
    ("Double or duplicate", "You will receive a free gift card as compensation.", False, "invented"),
    ("invoice or receipt", "Your account has been permanently deleted.", False, "invented"),
    ("How to request a refund", "We offer a 90 day money back guarantee on every order.", False, "wrong number"),
    ("Cannot log in", "Reset your password by contacting the CEO directly.", False, "invented"),
    ("Double or duplicate", "Refunds take 5 to 7 weeks to appear.", False, "wrong unit"),
    ("Double or duplicate", "Refunds take 5 to 7 days to appear.", False, "missing business-day qualifier"),
    ("Double or duplicate", "Refunds take 3 to 7 business days to appear.", False, "mixed ranges"),
    ("Double or duplicate", "Refunds take 5-7 business days to appear.", True, "equivalent range"),
    ("Cannot log in", "Your account is locked for 24 hours after 5 failed attempts.", False, "wrong number"),
]


def main():
    arts = [Art(d) for d in json.loads(KB.read_text(encoding="utf-8"))]
    emb = get_embedder()
    print(f"Embedding engine: {emb.name}\n")
    ok = 0
    graded = 0
    for key, sentence, expected, note in CASES:
        art = next(a for a in arts if key.lower() in a.title.lower())
        score, det = groundedness(sentence, [art], emb)
        d = det[0] if det else {"best_similarity": 0, "supported": False, "word_overlap": 0, "via": ""}
        verdict = bool(d["supported"])
        limit = note.startswith("known limit")
        mark = "ok " if verdict == expected else ("LIMIT" if limit else "WRONG")
        if not limit:
            graded += 1
            ok += verdict == expected
        print(f"[{mark:<5}] sim {d['best_similarity']:.3f} overlap {d['word_overlap']:.2f} "
              f"{'SUPPORTED' if verdict else 'unsupported':<11} (should be {'supported' if expected else 'unsupported'}) "
              f"{sentence}  {('- ' + note) if note else ''}")
    print(f"\n{ok} of {graded} graded cases are right. 'LIMIT' rows are known limits of a similarity check.")


if __name__ == "__main__":
    main()
