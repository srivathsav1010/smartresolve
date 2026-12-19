"""Retrieval-Augmented Generation: find KB articles, then let the LLM answer ONLY from them.

Safety rules built in:
  * If no article is similar enough, the LLM is not called at all (nothing to ground an answer on).
  * The LLM is told to reply exactly NO_ANSWER when the articles do not contain the answer.
  * Every draft records which articles it was based on and their similarity scores.
"""
import json
import os
import re
import time
from dataclasses import dataclass, field

from sqlalchemy.orm import Session

from app.ai.embeddings import get_embedder
from app.ai.llm import get_llm
from app.config import KB_MIN_SCORE_EMBEDDING, KB_MIN_SCORE_HASHING, KB_RELATIVE_CUTOFF, KB_TOP_K, MAX_REPLY_WORDS
from app.kb import store

SYSTEM_PROMPT = (
    "You are a customer support assistant. Reply to the customer's ticket using ONLY the "
    "knowledge-base articles provided.\n"
    "Rules:\n"
    "- Never use outside knowledge. Never invent policies, prices, links, phone numbers or time limits "
    "that are not in the articles.\n"
    "- Use only the parts of the articles that answer THIS ticket. Do not copy unrelated steps, and never "
    "mix time limits that belong to different situations.\n"
    "- If the articles do not contain enough information to resolve the ticket, reply with exactly: NO_ANSWER\n"
    "- Give all required actions in order as short numbered steps, including final confirmation or "
    "verification when required. Preserve conditions, exceptions and waiting periods with their actions.\n"
    "- At most 100 words. If the full procedure cannot fit, reply with exactly NO_ANSWER.\n"
    "- Reuse the article's own words for each step (same button names, same verbs). Do not add steps, "
    "buttons or explanations that the article does not state.\n"
    "- End with the article you used, like [KB-3]."
)
AUTO_REPLY_RULE = (
    "\n- If resolving the request requires staff intervention or more information from the customer, "
    "reply with exactly NO_ANSWER. Do not ask the customer to send details in a closed ticket."
)
_CITE = re.compile(r"\[KB-(\d+)\]")


def min_score() -> float:
    env = os.getenv("SMARTRESOLVE_KB_MIN_SCORE")
    if env:
        return float(env)
    return KB_MIN_SCORE_HASHING if get_embedder().kind == "hashing" else KB_MIN_SCORE_EMBEDDING


@dataclass
class Draft:
    text: str = ""
    no_answer: bool = True
    reason: str = ""
    sources: list = field(default_factory=list)  # [{"id", "title", "score"}] given to the LLM
    cited_ids: list = field(default_factory=list)
    top_score: float | None = None
    llm_model: str = ""
    seconds: float = 0.0

    def to_dict(self) -> dict:
        return {
            "text": self.text, "no_answer": self.no_answer, "reason": self.reason, "sources": self.sources,
            "cited_ids": self.cited_ids, "top_score": self.top_score, "llm_model": self.llm_model,
            "seconds": round(self.seconds, 2),
        }

    def sources_json(self) -> str:
        return json.dumps({"given": self.sources, "cited_ids": self.cited_ids})


def build_messages(subject: str, description: str, articles: list) -> list[dict]:
    context = "\n\n".join(f"[KB-{a.id}] {a.title}\n{a.content}" for a, _ in articles)
    user = (
        f"KNOWLEDGE-BASE ARTICLES:\n{context}\n\n"
        f"CUSTOMER TICKET\nSubject: {subject}\nMessage: {description}\n\nYour reply:"
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def draft_reply(db: Session, subject: str, description: str, *, for_agent: bool = False) -> Draft:
    start = time.time()
    query = f"{subject.strip()}. {description.strip()}"
    found = store.search(db, query, top_k=KB_TOP_K)
    draft = Draft(top_score=found[0][1] if found else None)
    best = found[0][1] if found else 0.0
    relevant = [(a, s) for a, s in found if s >= min_score() and s >= KB_RELATIVE_CUTOFF * best]
    draft.sources = [{"id": a.id, "title": a.title, "score": round(s, 4)} for a, s in relevant]
    if not relevant:
        draft.reason = "No knowledge-base article is similar enough to ground an answer."
        draft.seconds = time.time() - start
        return draft

    llm = get_llm()
    draft.llm_model = getattr(llm, "model", "")
    messages = build_messages(subject, description, relevant)
    if not for_agent:
        messages[0]["content"] += AUTO_REPLY_RULE
    raw = llm.chat(messages).strip()  # may raise LLMUnavailable
    draft.seconds = time.time() - start
    if not raw or "NO_ANSWER" in raw:
        draft.reason = "The model found no answer in the retrieved articles."
        return draft
    given = {a.id for a, _ in relevant}
    draft.cited_ids = sorted({int(i) for i in _CITE.findall(raw) if int(i) in given})
    draft.text, draft.no_answer = raw, False
    notes = []
    if not draft.cited_ids:
        notes.append("The reply cites no article; treat it with extra care.")
    if len(raw.split()) > MAX_REPLY_WORDS:
        notes.append(f"The reply is long ({len(raw.split())} words); shorten it before sending.")
    draft.reason = " ".join(notes)
    return draft
