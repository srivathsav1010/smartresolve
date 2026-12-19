"""Knowledge base: add articles (with vectors) and search them by meaning."""
import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.ai.embeddings import get_embedder
from app.models import KBArticle

MAX_CONTENT_CHARS = 4000


def article_text(title: str, content: str) -> str:
    return f"{title.strip()}. {content.strip()}"


def add_articles(db: Session, items: list[dict], source: str = "manual", batch_size: int = 32) -> list[KBArticle]:
    """items: [{"title", "content", "category"?}]. Empty items are skipped. Returns the saved articles."""
    embedder = get_embedder()
    clean = []
    for it in items:
        title = str(it.get("title") or "").strip()[:300]
        content = str(it.get("content") or "").strip()[:MAX_CONTENT_CHARS]
        if title and content:
            clean.append((title, content, str(it.get("category") or "").strip()[:100]))
    saved = []
    for start in range(0, len(clean), batch_size):
        chunk = clean[start:start + batch_size]
        vectors = embedder.encode([article_text(t, c) for t, c, _ in chunk])
        for (title, content, category), vec in zip(chunk, vectors):
            art = KBArticle(
                title=title, content=content, category=category, source=source[:200],
                model=embedder.name, dim=int(len(vec)), vector=np.asarray(vec, dtype=np.float32).tobytes(),
            )
            db.add(art)
            saved.append(art)
        db.commit()
    return saved


def search(db: Session, query: str, top_k: int = 3) -> list[tuple[KBArticle, float]]:
    """Best-matching articles (same embedding engine only), best first: [(article, cosine score)]."""
    embedder = get_embedder()
    qvec = embedder.encode([query])[0]
    arts = list(db.scalars(select(KBArticle).where(KBArticle.model == embedder.name)))
    arts = [a for a in arts if a.dim == len(qvec)]
    if not arts:
        return []
    matrix = np.vstack([np.frombuffer(a.vector, dtype=np.float32) for a in arts])
    scores = matrix @ qvec
    order = np.argsort(-scores)[:top_k]
    return [(arts[i], float(scores[i])) for i in order]


def reindex(db: Session) -> int:
    """Recompute all article vectors with the current engine (after changing the engine)."""
    embedder = get_embedder()
    arts = list(db.scalars(select(KBArticle)))
    for start in range(0, len(arts), 32):
        chunk = arts[start:start + 32]
        vectors = embedder.encode([article_text(a.title, a.content) for a in chunk])
        for a, vec in zip(chunk, vectors):
            a.model, a.dim = embedder.name, int(len(vec))
            a.vector = np.asarray(vec, dtype=np.float32).tobytes()
        db.commit()
    return len(arts)
