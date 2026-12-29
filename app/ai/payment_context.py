"""Customer-reported payment facts shared by matching, drafting and staff review."""
import re

_REF = re.compile(r"\border\b\s*(?:(?:id|number|reference|ref|no\.?)(?=\s|[:#])\s*)?(?:is\s+)?[:#-]?\s*"
                  r"(?=[a-z0-9-]*\d)([a-z0-9][a-z0-9-]{1,39})\b(?![-/])", re.I)

_CORRECTION = re.compile(r"\b(?:correction|actually|correct (?:order|reference)|instead|i meant)\b", re.I)


def order_refs(text):
    return set({ref.casefold(): ref for ref in _REF.findall(text)}.values())


def corrected_order(text):
    return bool(_CORRECTION.search(text) and len(order_refs(text)) == 1)


COMPLETE = re.compile(
    r"\b(?:both|two) (?:transactions|charges|payments) (?:are |have been |were )?(?:now )?"
    r"(?:(?:showing|shown|listed|marked) as |show as )?(?:completed|posted|settled)\b"
    r"|\btwo (?:completed|posted|settled) (?:charges|payments|transactions)\b", re.I
)
_CONFLICT = re.compile(
    r"\b(?:pending|reversed|failed|declined|voided|cancelled|canceled|only one|"
    r"not (?:yet )?(?:both|completed|posted|settled)|no longer|incorrect|wrong|"
    r"refunded|disputed|mistake|different order|another order)\b", re.I
)


def both_complete(text: str) -> bool:
    status = re.sub(r"\bneither (?:transaction|charge|payment) is pending\b", "", text, flags=re.I)
    return bool(COMPLETE.search(status) and not _CONFLICT.search(status))


def charge_state(text):
    cleaned = re.sub(r"\bneither (?:transaction|charge|payment) is pending\b", "", text, flags=re.I)
    if re.search(r"\b(?:reversed|refunded|voided|cancelled|canceled|declined)\b", cleaned, re.I):
        return "Review charge status"
    if re.search(r"\b(?:still pending|is pending|are pending|not (?:yet )?completed|authorization hold)\b", cleaned, re.I):
        return "Pending charge reported"
    if both_complete(cleaned):
        return "Both charges reported complete"
    return None


def payment_memory(updates):
    """Keep bounded facts across agent turns, excluding the original free text."""
    refs = set()
    correction = False
    state = None
    for text in updates:
        if corrected_order(text):
            if refs != {r.upper() for r in order_refs(text)}:
                state = None
            refs.clear()
            correction = True
        refs.update(r.upper() for r in order_refs(text) if sum(c.isdigit() for c in r) < 12)
        state = charge_state(text) or state
    facts = ["Order " + ref for ref in sorted(refs)[:2]]
    if correction and len(refs) == 1:
        facts[0] = "Correction, " + facts[0]
    if state:
        facts.append({"Both charges reported complete": "Both charges are completed.",
                      "Pending charge reported": "One charge is pending.",
                      "Review charge status": "Charge status disputed."}[state])
    return facts
