"""Groundedness: how much of a drafted reply is supported by the knowledge-base articles it was given.

Every sentence of the reply is compared (by meaning) with every sentence of those articles.
A sentence is "supported" if its best match reaches the support threshold, OR reaches a lower threshold
while (almost) all its content words also appear in the articles. A sentence whose words are mostly NOT in the articles is never supported, however similar the topic.
A sentence with a number that is in neither
the articles nor the customer's ticket is never supported. The score is the share of
supported sentences. Greetings, thanks and similar polite filler are ignored. The unsupported
sentences are returned so a person can see exactly what was not backed by the knowledge base.

This is a similarity check, not proof of truth: a sentence that reuses an article's words but
changes a fact (for example a number) can still pass. That is one reason the gate never trusts it alone.
"""
import os
import re

from app.ai.embeddings import _STOP
from app.config import (
    MIN_CONTAINMENT,
    MIN_CONTAINMENT_SEMANTIC,
    SUPPORT_LOW_EMBEDDING,
    SUPPORT_LOW_HASHING,
    SUPPORT_THRESHOLD_EMBEDDING,
    SUPPORT_THRESHOLD_HASHING,
)

_CITE = re.compile(r"\s*[\[(]\s*KB[-\s]?\d+(?:\s*[,;]\s*(?:KB[-\s]?)?\d+)*\s*[\])]", re.IGNORECASE)
_NUMBERING = re.compile(r"^\s*(\d+[.)](?!\d)|[-*•])\s*")
_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
# Polite filler is ignored, but only when the WHOLE sentence is filler: the phrase must start the sentence
# at a word boundary, the sentence must be short, and it must contain no number (a number is a claim).
_FILLER = re.compile(
    r"^(hello|hi|hey|dear|thank you|thanks|please let (us|me) know|let (us|me) know|"
    r"if you (still )?(need|have|require) (any )?(further|more|other|additional|anything)|"
    r"we apologi[sz]e|i apologi[sz]e|(i'?m |i am |we'?re |we are )?sorry|i understand|"
    r"best regards|kind regards|regards|sincerely|hope (this|that) helps|have a (great|nice|good|wonderful)|"
    r"feel free to)\b",
    re.IGNORECASE,
)
MAX_FILLER_WORDS = 14
_CLAUSE = re.compile(r"\s*(?:[,;:]|\bthen\b|\band then\b)\s*", re.IGNORECASE)
MIN_CLAUSE_WORDS = 3


def _is_filler(sentence: str) -> bool:
    if any(c.isdigit() for c in sentence):
        return False
    return len(sentence.split()) <= MAX_FILLER_WORDS and _FILLER.match(sentence) is not None


def sentences(text: str, drop_filler: bool = True) -> list[str]:
    """Split into sentences. For a reply (drop_filler=True) only polite filler and fragments with no
    content word at all are dropped; every sentence that makes a claim is checked."""
    out = []
    for part in _SPLIT.split(_CITE.sub("", text or "")):
        part = _NUMBERING.sub("", part).strip()
        if not part:
            continue
        if drop_filler and not _DURATION.search(part) and (
            _is_filler(part) or (len(content_words(part)) < 2 and not any(c.isdigit() for c in part))
        ):
            continue
        out.append(part)
    return out


def source_units(title: str, content: str) -> list[str]:
    """What a reply sentence may be matched against: the title, each article sentence, and each clause
    of those sentences. Clauses matter because a reply often turns "invoices are listed under Account
    Settings, then Billing history" into two short steps; a short step is not similar to the whole
    long sentence, but it is to the clause it came from."""
    units = [title]
    for sent in sentences(content, drop_filler=False):
        units.append(sent)
        parts = [p.strip() for p in _CLAUSE.split(sent) if len(p.split()) >= MIN_CLAUSE_WORDS]
        if len(parts) > 1:
            units.extend(parts)
    return units


def support_threshold(embedder) -> float:
    env = os.getenv("SMARTRESOLVE_SUPPORT_THRESHOLD")
    if env:
        return float(env)
    return SUPPORT_THRESHOLD_HASHING if embedder.kind == "hashing" else SUPPORT_THRESHOLD_EMBEDDING


_TOKEN = re.compile(r"[a-z0-9]+")


def _stem(word: str) -> str:
    return word[:-1] if len(word) > 3 and word.endswith("s") else word  # settings -> setting, days -> day


# Neutral instruction verbs that carry no fact. A correct paraphrase ("Click 'Change email'" for
# "choose 'Change email'") should not be penalised for them. Names, numbers and policies still count.
_NEUTRAL = {"click", "tap", "press", "start", "begin", "simply"}


_NUMBER_WORDS = {
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
    "fifteen", "twenty", "thirty", "forty", "fifty", "sixty", "ninety", "hundred", "thousand", "half", "twice",
    "weekly", "daily", "monthly", "yearly",
}


_QUANTITY = r"(?:\d+(?:\.\d+)?|zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty|thirty|forty|fifty|sixty|ninety)"
_DURATION = re.compile(
    rf"\b(?:(?P<low>{_QUANTITY})(?:\s+to\s+|\s*[-–—]\s*))?(?P<high>{_QUANTITY})"
    r"(?:\s+|-)(?:(?P<kind>business|working|calendar)[ -]+)?"
    r"(?P<unit>second|minute|hour|day|week|month|year)s?\b", re.I,
)


def _durations(text: str, *, source: bool = False) -> set[tuple]:
    """Keep the range, day qualifier and unit together, including in a multi-policy article."""
    periods = set()
    text = text.casefold()
    for match in _DURATION.finditer(text):
        low, high, kind, unit = match.groups()
        if kind == "working":
            kind = "business"
        # "Up to 5 business days" can express the upper bound of "3 to 5 business days".
        if not low and text[:match.start()].rstrip().endswith("up to"):
            low = "max"
        periods.add((low, high, kind, unit))
        if source:
            periods.add(("max", high, kind, unit))
    return periods


def _is_number(w: str) -> bool:
    return any(c.isdigit() for c in w) or w in _NUMBER_WORDS


def content_words(text: str) -> list[str]:
    return [_stem(w) for w in _TOKEN.findall((text or "").lower()) if w not in _STOP and w not in _NEUTRAL]


def low_threshold(embedder, high: float) -> float:
    env = os.getenv("SMARTRESOLVE_SUPPORT_LOW")
    low = float(env) if env else (SUPPORT_LOW_HASHING if embedder.kind == "hashing" else SUPPORT_LOW_EMBEDDING)
    return min(low, high)


def lexical_check(sentence: str, vocab: set[str]) -> tuple[float, bool]:
    """(share of content words found in the articles, every number found?)"""
    words = content_words(sentence)
    if not words:
        return 1.0, True
    found = [w for w in words if w in vocab]
    numbers_ok = all(w in vocab for w in words if _is_number(w))
    return len(found) / len(words), numbers_ok


# Similar wording can conceal a reversed policy or a changed percentage.
_POLICY_NEGATION = re.compile(
    r"\b(?:cannot|(?:ca|wo|do|does|is|are|should|must|could|would)n['’]t|never|not|"
    r"prohibited|forbidden|non[- ]?refundable|ineligible)\b", re.I)
_PERCENT = re.compile(r"(?<![\d.])\d+(?:\.\d+)?\s*(?:%|percent\b)", re.I)


def _policy_supported(sentence: str, source: str) -> bool:
    def rates(text):
        return {re.match(r"[\d.]+", m[0])[0] for m in _PERCENT.finditer(text)}
    return (rates(sentence) <= rates(source)
            and bool(_POLICY_NEGATION.search(sentence)) == bool(_POLICY_NEGATION.search(source)))


def groundedness(reply: str, articles: list, embedder, ticket_text: str = "") -> tuple[float, list[dict]]:
    """articles: KB article objects (title, content). Returns (score 0..1, per-sentence details).
    ticket_text: the customer's own words; numbers they wrote (an order number) may be repeated in the reply."""
    reply_sents = sentences(reply)
    source_sents = []
    for a in articles:
        source_sents.extend(source_units(a.title, a.content))
    if not reply_sents or not source_sents:
        return 0.0, []
    vecs = embedder.encode(reply_sents + source_sents)
    reply_vecs, source_vecs = vecs[: len(reply_sents)], vecs[len(reply_sents):]
    similarities = reply_vecs @ source_vecs.T
    source_periods = [_durations(s, source=True) for s in source_sents]
    thr = support_threshold(embedder)
    low = low_threshold(embedder, thr)
    vocab = {w for a in articles for w in content_words(f"{a.title} {a.content}")}
    number_vocab = vocab | {w for w in content_words(ticket_text) if _is_number(w)}
    # An exact sentence wins a similarity tie with a title such as "Cannot log in".
    exact = {unit.casefold(): idx for idx, unit in enumerate(source_sents)}
    details = []
    for sent, row in zip(reply_sents, similarities):
        best = exact.get(sent.casefold(), int(row.argmax()))
        b = row[best]
        periods_ok = _durations(sent) <= source_periods[best]
        containment, _ = lexical_check(sent, vocab)
        numbers_ok = all(w in number_vocab for w in content_words(sent) if _is_number(w))
        policy_ok = _policy_supported(sent, source_sents[best])
        if not numbers_ok or not periods_ok or not policy_ok:
            supported, via = False, ""
        elif b >= thr and containment >= MIN_CONTAINMENT_SEMANTIC:
            supported, via = True, "semantic"
        elif b >= low and containment >= MIN_CONTAINMENT:
            supported, via = True, "semantic+lexical"
        else:
            supported, via = False, ""
        details.append({
            "sentence": sent, "best_similarity": round(float(b), 4), "supported": bool(supported),
            "word_overlap": round(containment, 2), "numbers_found": bool(numbers_ok), "via": via,
            "durations_supported": periods_ok, "policy_supported": policy_ok,
        })
    score = sum(d["supported"] for d in details) / len(details)
    return float(score), details
