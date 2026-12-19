"""Downloads the AI models once and proves they work:  python -m app.ai.warmup
Sentiment model: about 500 MB. Embedding model (duplicate detection): about 90 MB.
Both go into the Hugging Face cache (HF_HOME)."""
import os
import time

os.environ["SMARTRESOLVE_SENTIMENT_BACKEND"] = "transformer"  # strict: show real errors
os.environ["SMARTRESOLVE_EMBEDDING_BACKEND"] = "transformer"

from app.ai.sentiment import get_sentiment_service  # noqa: E402

SAMPLES = [
    "I was charged twice for my order and this is really frustrating.",
    "Thank you, the issue was resolved quickly. Great support!",
    "How do I change the email address on my account?",
]


def main():
    print("Loading the sentiment model (first run downloads it, please wait)...")
    start = time.time()
    service = get_sentiment_service()
    print(f"Loaded engine '{service.name}' in {time.time() - start:.1f} s\n")
    for text in SAMPLES:
        label, conf = service.predict(text)
        print(f"{label:<9} {conf:.3f}  <-  {text}")

    # ---- Module 3: embedding model + example similarity scores (used to choose the threshold) ----
    from app.ai.embeddings import get_embedder

    print("\nLoading the embedding model (about 90 MB on first run)...")
    start = time.time()
    emb = get_embedder()
    print(f"Loaded engine '{emb.name}' in {time.time() - start:.1f} s\n")
    pairs = [
        ("I was charged twice for my order.", "You billed my card two times for the same order."),
        ("I cannot log in to my account.", "Unable to sign in, my login keeps failing."),
        ("I was charged twice for my order.", "How do I change my email address?"),
        ("The app crashes when I open it.", "Please send me an invoice for last month."),
    ]
    print("Similarity scores (1.0 = identical meaning, near 0 = unrelated):")
    for a, b in pairs:
        va, vb = emb.encode([a, b])
        print(f"  {float(va @ vb):.3f}  <-  {a!r}  vs  {b!r}")
    print("\nWarm-up finished.")


if __name__ == "__main__":
    main()
