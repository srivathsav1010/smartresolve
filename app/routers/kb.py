from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database import get_db
from app.deps import log_action, require_roles
from app.kb import store
from app.models import ROLE_ADMIN, ROLE_AGENT, KBArticle, User
from app.schemas import KBArticleFull, KBArticleIn, KBArticleOut, KBHit, KBSearchIn

router = APIRouter(prefix="/kb", tags=["knowledge base"])


@router.get("", response_model=list[KBArticleOut])
def list_articles(
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    _: User = Depends(require_roles(ROLE_AGENT, ROLE_ADMIN)),
    db: Session = Depends(get_db),
):
    return list(db.scalars(select(KBArticle).order_by(KBArticle.id).limit(limit).offset(offset)))


@router.post("/search", response_model=list[KBHit])
def search_articles(
    data: KBSearchIn,
    _: User = Depends(require_roles(ROLE_AGENT, ROLE_ADMIN)),
    db: Session = Depends(get_db),
):
    """Meaning-based search, with similarity scores (also useful to tune the relevance cut-off)."""
    return [
        KBHit(id=a.id, title=a.title, category=a.category, score=round(score, 4), snippet=a.content[:160])
        for a, score in store.search(db, data.query, top_k=data.top_k)
    ]


@router.get("/{article_id}", response_model=KBArticleFull)
def get_article(
    article_id: int,
    _: User = Depends(require_roles(ROLE_AGENT, ROLE_ADMIN)),
    db: Session = Depends(get_db),
):
    art = db.get(KBArticle, article_id)
    if art is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Article not found")
    return art


@router.post("", response_model=KBArticleOut, status_code=status.HTTP_201_CREATED)
def create_article(
    data: KBArticleIn,
    admin: User = Depends(require_roles(ROLE_ADMIN)),
    db: Session = Depends(get_db),
):
    art = store.add_articles(db, [data.model_dump()], source=f"manual:{admin.email}")[0]
    log_action(db, admin.id, "kb_article_created", f"article_id={art.id}")
    return art


@router.delete("/{article_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_article(
    article_id: int,
    admin: User = Depends(require_roles(ROLE_ADMIN)),
    db: Session = Depends(get_db),
):
    art = db.get(KBArticle, article_id)
    if art is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Article not found")
    db.delete(art)
    db.commit()
    log_action(db, admin.id, "kb_article_deleted", f"article_id={article_id}")
