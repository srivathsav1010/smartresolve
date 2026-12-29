"""Business impact signals independent of the customer's tone."""
import re


_PLANNING = re.compile(
    r"(?:(?:planning|contingency plan|maintenance planning|business continuity|"
    r"planned maintenance|maintenance|payments|orders|question)\. )?"
    r"(?:what if|what (?:should|can) (?:we|i) do if|what happens if) "
    r"(?:we|our team|our customers) (?:cannot|can't|are unable to) "
    r"(?:process|accept|take|submit|dispatch|ship) (?:payments|orders|shipments)"
    r"(?: during (?:scheduled |planned )?(?:maintenance|a drill))?[?. ]*"
)
_CATALOG = re.compile(
    r"(?:(?:information|pricing|catalog(?:ue)?|brochure|products|question)\. )?"
    r"(?:(?:could|can|would) you (?:please )?|please )"
    r"(?:send|share|provide) (?:me |us )?(?:with )?(?:a |the |your )?"
    r"(?:product |service )?(?:catalog(?:ue)?|brochure|price list)[?. ]*"
)


def routine_intent(text: str) -> str | None:
    """Recognize complete requests only. Any added incident leaves triage in control."""
    t = " ".join(text.lower().replace("’", "'").split())
    if _PLANNING.fullmatch(t):
        return "contingency-question"
    if _CATALOG.fullmatch(t):
        return "catalog-request"
    return None


_BLOCKED = re.compile(
    r"\b(?:we|our (?:team|staff|users|customers)|all (?:staff|users|customers)) "
    r"(?:cannot|can't|are unable to|can no longer) "
    r"(?:process|accept|submit|release|take|complete|receive|dispatch|ship) "
    r"(?:(?:any|new|our|customer|the|online) ){0,2}"
    r"(?:payments|payroll|transactions|orders|shipments|invoices|wages)\b"
    r"|\b(?:no one|nobody) can (?:sign in|log in|place orders|check out|take payments)\b"
)
_DUPLICATE = re.compile(
    r"\b(?:two|both) (?:completed|posted|settled) (?:charges|payments|transactions) "
    r"(?:for|on) (?:one|a single|the same) (?:order|purchase|item)\b"
    r"|\b(?:i was|i have been|we were|we have been) (?:billed twice|debited twice|double charged)\b"
)
_QUALIFIED = re.compile(
    r"\b(?:if|unless|whether|suppose|hypothetical|example|simulation|drill|"
    r"used to|previously|resolved|fixed|can now|now works|no longer an issue|"
    r"not true|not the case|incorrectly|false alarm|training|test environment|"
    r"no (?:errors?|issues?|problems?)|without (?:errors?|issues?|problems?))\b"
)
_INFORMATION = re.compile(
    r"\b(?:inquir(?:y|ing|e) (?:about|on|regarding)|(?:more|further|detailed|comprehensive) (?:information|details) "
    r"(?:on|about|regarding)|learn more about|(?:send|share|provide) (?:me |us )?"
    r"(?:your |the )?(?:catalog(?:ue)?|brochure|pricing|documentation)|what (?:plans|features) do you offer)\b"
)
_FAULT = re.compile(
    r"\b(?:errors?|fail(?:s|ed|ures?)?|problems?|issues?|crash(?:es|ed)?|"
    r"discrepanc(?:y|ies)|incorrect|malfunction\w*|missing|unable|cannot|can't|"
    r"broken|does not work|not working|lost|stopped|interrupted|delays?|"
    r"blocked|invalid|rejected|inconsisten\w*|integrat\w*|implement\w*|troubleshoot\w*)\b"
)
_SENSITIVE = re.compile(
    r"\b(?:urgent\w*|deadline|payment\w*|security|sensitive|confidential|"
    r"unauthori[sz]ed|access|medical|billing|charged|cancel\w*|delete|refund\w*|"
    r"outage|payroll|password|immediately|fraud|overdue|suspended|breach|"
    r"down|risk|broken|unable|not|still|expires|dispute|complaint)\b"
)


def impact_priority(text: str, priority: str, margin: float | None, mood: str) -> tuple[str, str] | None:
    """Return an override and its reason, or None to retain the existing decision."""
    if priority not in ("Low", "Medium"):
        return None
    t = " ".join(text.lower().replace("’", "'").split())
    if not _QUALIFIED.search(t) and (_BLOCKED.search(t) or _DUPLICATE.search(t)):
        return "High", "business-impact"
    if margin is None or margin > .15:
        return None
    fault = _FAULT.search(t)
    if (priority == "Low" and fault and not _QUALIFIED.search(t) and not _INFORMATION.search(t)
            and not re.search(r"\b(?:how (?:can|do|to)|prevent|avoid|what if|tips for)\b", t)):
        return "Medium", "reported-fault"
    if (priority == "Medium" and mood in ("Neutral", "Positive") and _INFORMATION.search(t)
            and not fault and not _SENSITIVE.search(t)):
        return "Low", "information"
    return None
