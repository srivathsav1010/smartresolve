"""Knowledge-base tools.

  python -m app.kb.cli import-json kb\\sample_articles.json
  python -m app.kb.cli import-csv data\\datasets\\tickets_en.csv --title-col subject --content-col answer --category-col queue --limit 300
  python -m app.kb.cli search "I was charged twice"
  python -m app.kb.cli reindex
  python -m app.kb.cli stats
"""
import argparse
import json
import sys

from app.database import SessionLocal, init_db
from app.kb import store
from app.models import KBArticle


def cmd_import_json(db, a):
    with open(a.path, encoding="utf-8") as f:
        items = json.load(f)
    # Re-importing the expanded demo catalog must preserve staff edits.
    if a.path.replace(chr(92), "/").split("/")[-1] == "sample_articles.json":
        existing = {title.strip().casefold() for (title,) in db.query(KBArticle.title)}
        items = [item for item in items if item["title"].strip().casefold() not in existing]
    saved = store.add_articles(db, items, source=f"json:{a.path.split(chr(92))[-1].split('/')[-1]}")
    print(f"Imported {len(saved)} article(s) from {a.path}.")


def cmd_import_csv(db, a):
    import pandas as pd

    df = pd.read_csv(a.path, encoding="utf-8")
    if a.language_col and a.language:
        df = df[df[a.language_col] == a.language]
    for col in (a.title_col, a.content_col):
        if col not in df.columns:
            print(f"ERROR: column {col!r} not found. Columns are: {list(df.columns)}")
            sys.exit(1)
    df = df.dropna(subset=[a.title_col, a.content_col]).drop_duplicates(subset=[a.content_col])
    if a.limit:
        df = df.head(a.limit)
    items = [
        {"title": r[a.title_col], "content": r[a.content_col], "category": r[a.category_col] if a.category_col else ""}
        for _, r in df.iterrows()
    ]
    print(f"Embedding {len(items)} article(s); this can take a minute...")
    saved = store.add_articles(db, items, source=f"csv:{a.path.split(chr(92))[-1].split('/')[-1]}")
    print(f"Imported {len(saved)} article(s).")


def cmd_search(db, a):
    rows = store.search(db, a.query, top_k=a.top_k)
    if not rows:
        print("No articles (or none made with the current embedding engine). Try: python -m app.kb.cli reindex")
    for art, score in rows:
        print(f"{score:.3f}  #{art.id}  [{art.category}] {art.title}\n        {art.content[:140]}")


def cmd_reindex(db, a):
    print(f"Re-indexed {store.reindex(db)} article(s).")


def cmd_stats(db, a):
    total = db.query(KBArticle).count()
    models = {m for (m,) in db.query(KBArticle.model).distinct()}
    print(f"{total} article(s); embedding engines used: {sorted(models) or '-'}")


def main(argv=None):
    p = argparse.ArgumentParser(description="SmartResolve knowledge-base tools")
    sub = p.add_subparsers(dest="cmd", required=True)
    j = sub.add_parser("import-json"); j.add_argument("path"); j.set_defaults(fn=cmd_import_json)
    c = sub.add_parser("import-csv"); c.add_argument("path")
    c.add_argument("--title-col", required=True); c.add_argument("--content-col", required=True)
    c.add_argument("--category-col"); c.add_argument("--limit", type=int, default=0)
    c.add_argument("--language-col"); c.add_argument("--language")
    c.set_defaults(fn=cmd_import_csv)
    s = sub.add_parser("search"); s.add_argument("query"); s.add_argument("--top-k", type=int, default=3)
    s.set_defaults(fn=cmd_search)
    sub.add_parser("reindex").set_defaults(fn=cmd_reindex)
    sub.add_parser("stats").set_defaults(fn=cmd_stats)
    a = p.parse_args(argv)
    init_db()
    db = SessionLocal()
    try:
        a.fn(db, a)
    finally:
        db.close()


if __name__ == "__main__":
    main()
