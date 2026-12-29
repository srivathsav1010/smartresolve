"""Priority: Low / Medium / High / Critical.

Two engines:
  * MLPriority   : TF-IDF + Logistic Regression trained by `python -m app.ai.train_priority`.
  * RulePriority : transparent keyword rules. Used alone when no trained model file exists.
                   Its confidence is a fixed low heuristic, so the confidence gate (Module 5)
                   will not trust it much.
  * HybridPriority (Module 2c): the trained model decides, but the rules may RAISE the priority
                   when a clear danger phrase appears (fraud, hacked, outage ... -> Critical;
                   charged twice, locked out ... -> at least High). Rules never lower a priority.
                   Decisions distinguish model, neighbors and rules-escalation.
"""
import logging
import os
import re
from pathlib import Path

from app.config import DEFAULT_PRIORITY_MODEL_PATH

logger = logging.getLogger(__name__)

CRITICAL_PHRASES = [
    "data breach", "security breach", "hacked", "unauthorized", "unauthorised", "fraud", "fraudulent", "outage",
    "system is down", "site is down", "website is down", "production down", "data loss", "lost all",
    "compromised", "stolen", "stole", "phishing", "identity theft", "scam", "ransomware",
    "without my permission", "without permission", "without my authorization", "without my authorisation",
]
HIGH_PHRASES = [
    "charged twice", "double charged", "payment failed", "failed payment", "not working", "cannot login",
    "cant login", "cant log in", "cannot log in", "can not log in", "unable to log in", "unable to login",
    "locked out", "refund", "urgent", "asap", "deadline",
]
LOW_PHRASES = [
    "how do i", "how to", "question", "feature request", "suggestion", "wondering", "information",
    "change my", "update my",
]


def _compile(phrases: list[str]) -> re.Pattern:
    """Whole-word phrase match: 'hacked' must not match inside another word, 'how to' not inside 'show tomorrow'."""
    return re.compile(r"(?<![a-z0-9])(?:" + "|".join(re.escape(p) for p in phrases) + r")(?![a-z0-9])")


_CRITICAL, _HIGH, _LOW = _compile(CRITICAL_PHRASES), _compile(HIGH_PHRASES), _compile(LOW_PHRASES)
_ACCESS_ADVICE = re.compile(
    r"\b(?:how (?:can|do|should) (?:i|we)|how to|best practices|guidance|"
    r"recommendations|request advice)\b"
)
_ACCESS_PREVENTION = re.compile(
    r"\b(?:prevent|protect against|safeguard against) unauthori[sz]ed access\b"
)
_INCIDENT_CONTEXT = re.compile(
    r"\b(?:attempts?|incidents?|breach|suspect\w*|detected|reported|again|further|"
    r"more|after|already|alerts?|observed|ongoing|attack\w*|intruder|someone|"
    r"exposed|leak\w*|happened|occurred|failed|unable|cannot|cant|"
    r"lost|gone|missing|withdrawn|transferred|stranger|suspicious|unknown|"
    r"changed|used|took|stopped|didnt|couldnt|did not|yesterday|today)\b"
)


def _critical_phrase(text: str) -> bool:
    if not _CRITICAL.search(text):
        return False
    if _ACCESS_ADVICE.search(text) and not _INCIDENT_CONTEXT.search(text):
        # Only remove the preventive mention. Other danger phrases still count.
        text = _ACCESS_PREVENTION.sub("", text)
    return bool(_CRITICAL.search(text))
# Only exempt a complete prevention question. Any extra incident narrative
# leaves the normal danger checks in force, even in another sentence.
_PREVENTION = re.compile(
    r"(?:(?:account safety|security tips|phishing prevention|fraud prevention|"
    r"phishing|account security|security awareness|security question|login advice|"
    r"training materials?|security training)[.?!]+ )?"
    r"(?:(?:where can (?:i|we) (?:read|find)|do you have|can you share) "
    r"(?:(?:your|a|any) )?(?:guide|tips|advice|resources) (?:on |about )?(?:how to )?"
    r"|how (?:can i|can we|do i|do we|to) |what is the (?:best|recommended) way to "
    r"|can (?:i|we) (?:download|get) (?:a )?(?:poster|guide|brochure) (?:on|about) )"
    r"(?:avoid|prevent|preventing|spot|recognize|recognise|identify|protect (?:myself|my account|our accounts) from) "
    r"(?:phishing(?: emails?| messages?| attacks?)?|fraud|scams?|identity theft|ransomware|"
    r"(?:a |future )?(?:data|security) breach(?:es)?)"
    r"(?: for (?:our|my) (?:team|office|staff))?[.?! ]*"
)


_EDUCATIONAL_REQUEST = re.compile(
    r"(?:(?:(?:scam|fraud|security|phishing) (?:awareness|booklet|training)|"
    r"(?:payment|account) safety tips)[.?!]+ )?"
    r"(?:(?:where can|can) (?:i|we) (?:download|find|get) (?:your |a |the )?"
    r"(?:ransomware|phishing|fraud|scam) prevention (?:checklist|guide|poster|leaflet)"
    r"(?: for (?:a |our )?(?:school |team )?(?:presentation|workshop|training))?"
    r"|(?:do you (?:provide|offer) (?:a )?(?:short )?(?:lesson|course|guide)"
    r"(?: for (?:new )?(?:members|staff|employees))? on "
    r"|(?:at our (?:next )?workshop )?we want to explain )"
    r"how to (?:spot|avoid|recognize|recognise|prevent) (?:a |card )?(?:scams?|fraud|phishing)"
    r"(?:[.] do you have a (?:leaflet|guide|poster))?)[.?! ]*"
)
_OUTAGE_SCHEDULE = re.compile(
    r"(?:(?:planned maintenance|maintenance schedule|service planning|outage schedule)[.?!]+ )?"
    r"(?:(?:is there an|where can i find the|can i subscribe to the) outage (?:calendar|schedule)"
    r"|(?:when is|how long is) the (?:next |upcoming )?(?:planned|scheduled) outage)"
    r"(?: i can subscribe to)?(?: for next (?:week|month|quarter|year))?[.?! ]*"
)
_STALE_STATUS = re.compile(
    r"(?:status (?:widget|banner|page)[.?!]+ )?the (?:service|site|system) is "
    r"(?:running|working) normally[,]? but the (?:widget|banner|status page) still "
    r"(?:says|shows) outage(?:[.] please (?:correct|update) the (?:notice|status))?[.?! ]*"
)


def schedule_question(text: str) -> bool:
    return bool(_OUTAGE_SCHEDULE.fullmatch(" ".join(text.lower().split())))


def stale_notice(text: str) -> bool:
    return bool(_STALE_STATUS.fullmatch(" ".join(text.lower().split())))


def prevention_question(text: str) -> bool:
    t = " ".join(text.lower().split())
    return bool(_PREVENTION.fullmatch(t) or _EDUCATIONAL_REQUEST.fullmatch(t))


_TAKEOVER = re.compile(
    r"\b(?:someone(?: else)?|an intruder|a stranger|another person) (?:has )?"
    r"(?:changed|replaced|reset|updated) my (?:recovery (?:email|address|phone)|"
    r"password|login email|sign-in email)\b"
)
_EXPOSURE = re.compile(
    r"\b(?:i (?:land|end up) in|im logged into|i am logged into|it logs me into) "
    r"(?:someone elses|(?:another|a different) (?:persons|users|customers)) (?:account|profile)\b"
    r"|\b(?:i can see|i can access|i see|shows?|displays?) (?:me )?"
    r"(?:(?:the )?(?:names?|addresses|invoices?|records?|details|orders?|data)"
    r"(?: and (?:home )?addresses)? (?:of|for) (?:other|another) (?:customers?|users?)"
    r"|(?:other|another) (?:customers?|users?) (?:invoices?|orders?|records?|addresses|data|details))\b"
    r"|\b(?:private|confidential|internal) (?:files|documents|records|invoices|data) "
    r"(?:(?:are|is) (?:now )?(?:publicly (?:visible|accessible)|visible to anyone|public)"
    r"|can be (?:opened|viewed|accessed|downloaded) by anyone)\b"
    r"|\banyone can (?:open|see|view|access|download) (?:my|our) (?:private|confidential) "
    r"(?:files|documents|records|invoices|data)\b"
)
# Require affirmative access, a sensitive object and an unintended audience.
# Keep each match inside one short clause so unrelated sentences cannot combine.
_PRIVATE_OBJECT = (
    r"(?:patient|clinic|medical|health) (?:register|directory)|"
    r"(?:patient|clinic|medical|health|payroll|employee|customer|client|private|confidential) "
    r"(?:records?|files?|data|documents?|details|information|invoices?|reports?)"
    r"|diagnoses|door codes?|home addresses|bank details|card numbers?"
)
_PUBLIC_ACCESS = re.compile(
    r"\b(?:anyone|(?:people|users|visitors) (?:who are not signed in|without accounts?|"
    r"without logging in)|unauthenticated (?:users|visitors)|logged[- ]out (?:users|visitors)) "
    r"can (?:still )?(?:browse|access|download|read|view|see|open|search) "
    r"(?:(?:the|my|our|all|your) ){0,2}(?:" + _PRIVATE_OBJECT + r")\b"
)
_CROSS_ORGANIZATION = re.compile(
    r"\b(?:lists|shows|displays|includes|contains|reveals|i can see|i can access) "
    r"(?:(?:the|my|our|all|customer|client|delivery|shipping) ){0,2}"
    r"(?:" + _PRIVATE_OBJECT + r"|addresses|invoices|orders|records|patient names)"
    r"(?: and (?:door codes|phone numbers|addresses|names|emails))? "
    r"(?:for|from|of|belonging to) "
    r"(?:(?:customers|users|patients|clients) (?:at|from|of|belonging to) )?"
    r"(?:another|an unrelated|a different|other) "
    r"(?:shops?|stores?|companies|company|businesses|business|accounts?|tenants?|"
    r"organizations?|organisations?|clinics?|workspaces?|merchants?)\b"
)
_UNCONFIRMED = re.compile(
    r"\b(?:whether|what if|check if|confirm if|find out if|no longer|used to|"
    r"make sure|ensure|prevent|hypothetically|suppose|imagine)\b"
)


# Match an incident in one clause. A login alert alone, a duplicate bill or
# trouble at one branch is not enough to trigger these Critical rules.
_ACCOUNT_ABUSE = re.compile(
    r"\b(?:unknown|unfamiliar|unrecognized|unrecognised) (?:session|device|login) "
    r"(?:(?:is|keeps|has been) )?(?:posting|sending|messaging|deleting|transferring)\b"
    r"|\b(?:seized|hijacked|(?:someone|an intruder|a stranger|an attacker|a former employee) "
    r"(?:took|has taken) (?:control of|over)) (?:my|our|the) "
    r"(?:(?:administrator|admin|owner|business|company) )?(?:account|profile)\b"
)
_IMPERSONATION = re.compile(
    r"\b(?:friends|contacts|clients|followers) are (?:getting|receiving) "
    r"(?:requests for (?:cash|money)|payment requests) from my (?:handle|account|profile)"
    r"(?:[.,!] | but | and )i (?:didnt send|did not send|never sent|have not sent|havent sent)\b"
)
_WRONG_PATIENT = re.compile(
    r"\b(?:i (?:get|see|can see|received)|shows?|displays?) (?:me )?"
    r"(?:a strangers|someone elses|(?:another|a different) patients) "
    r"(?:(?:lab|test|blood test) results?|medical records?|prescriptions?)\b"
)
_PAYOUT_DIVERSION = re.compile(
    r"\b(?:someone|a stranger|an intruder) (?:has )?(?:swapped|changed|replaced) "
    r"(?:our|my) (?:settlement|payout|bank) account (?:for|with|to) (?:theirs|their own)\b"
)
_PAYROLL_EXPOSURE = re.compile(
    r"\b(?:i|he|she|they|anyone|visitors|users|guests|a stranger) (?:can|could) "
    r"(?:still )?(?:download|open|read|view|access) "
    r"(?:(?:our|the|entire|staff|employee) ){0,3}(?:salary|payroll) (?:spreadsheet|files?|reports?) "
    r"without (?:a login|logging in|signing in|authentication)\b"
)
_UNRECOGNIZED_PAYMENT = re.compile(
    r"\b(?:purchases?|payments?|transactions?|charges?|withdrawals?) (?:that )?"
    r"(?:i|we) (?:never (?:made|authori[sz]ed|approved|initiated)|"
    r"(?:did not|didnt) (?:make|authori[sz]e|approve|initiate))\b"
)
_DISPATCH_FAILURE = re.compile(
    r"\bno (?:warehouse|depot|branch|location|store) can (?:accept|process|dispatch|ship) "
    r"(?:a single|any) (?:shipments?|orders?|parcels?|deliveries|delivery)\b"
    r"|\ball (?:warehouses|depots|branches|stores) (?:are unable to|cannot|cant) "
    r"(?:accept|process|dispatch|ship) (?:any )?(?:shipments|orders|parcels)\b"
)
_SERVICE_FAILURE = re.compile(
    r"\b(?:every (?:tenant|region|site|request)|all (?:tenants|regions|sites|requests)) "
    r"(?:(?:in|across) (?:[a-z]+ ){1,4})?"
    r"(?:returns?|(?:is|are) returning|receives?|(?:is|are) receiving) "
    r"(?:a )?(?:bad gateway|gateway (?:errors?|timeouts?)|(?:http )?50[0234])\b"
)
_DESTROYED_DATA = re.compile(
    r"\b(?:(?:live |production )?database and (?:every|all(?: our| the)?) "
    r"(?:snapshots?|backups?)|(?:entire|whole) (?:production |live )?database|"
    r"all (?:our |my )?(?:records|backups|files|projects|data)) "
    r"(?:has been|have been|was|were) (?:wiped|erased|destroyed|deleted)\b"
)
_HYPOTHETICAL = re.compile(
    r"\b(?:if|supposing|in case|in a drill|for example|during a drill|simulation|"
    r"what happens when|what would happen|how to handle)\b"
)
_FUTURE_CONDITION = re.compile(r" (?:if (?:that|this|it) (?:ever )?happens|during a drill)\b")
_UNRECOGNIZED_ACTIVITY = re.compile(
    r"\b(?:i (?:dont|do not) recogni[sz]e (?:this |these |the |a )?"
    r"(?:card transactions?|withdrawals?|purchases? on my (?:card|account)|logins? (?:to|on) my account)"
    r"|(?:someone else|a stranger) (?:is using|used|has used) my (?:saved )?card"
    r"|my (?:recovery email|password) (?:was|has been) changed,? (?:and )?i didnt (?:do|request) (?:it|this))\b"
)


_INCIDENT_REPORTS = (
    _UNRECOGNIZED_ACTIVITY,
    _WRONG_PATIENT, _PAYOUT_DIVERSION, _PAYROLL_EXPOSURE,
    _ACCOUNT_ABUSE, _UNRECOGNIZED_PAYMENT, _DISPATCH_FAILURE, _SERVICE_FAILURE, _DESTROYED_DATA,
)


def _reported_incident(text: str) -> bool:
    for clause in re.split(r"[.?!;\n]|\b(?:but|however)\b", text):
        for pattern in (_PUBLIC_ACCESS, _CROSS_ORGANIZATION):
            match = pattern.search(clause)
            if match and not _UNCONFIRMED.search(clause, 0, match.start()):
                return True
        for pattern in _INCIDENT_REPORTS:
            match = pattern.search(clause)
            if (match and not _UNCONFIRMED.search(clause, 0, match.start())
                    and not _HYPOTHETICAL.search(clause, 0, match.start())
                    and not _FUTURE_CONDITION.match(clause, match.end())):
                return True
    return False


_ENCRYPTED = re.compile(r"\b(?:files|folders?|documents|drives?|data) (?:have been|has been|are|were|is|was) encrypted\b")
_RANSOM = re.compile(r"\b(?:ransom|demands? (?:a )?payment|pay to (?:unlock|recover|decrypt)|pay (?:in )?bitcoin)\b")
_WIDESPREAD_FAILURE = re.compile(
    r"\b(?:every (?:customer|user|region|branch)|all (?:customers|users|regions|branches))"
    r"(?: (?:across|in|at) (?:[a-z]+ ){1,3}| )"
    r"(?:(?:is|are) )?(?:gets?|receives?|sees?|getting|seeing|receiving) "
    r"(?:an? )?(?:http )?(?:50[0234]|service unavailable)\b"
)


def _active_incident(t: str) -> bool:
    return bool(_TAKEOVER.search(t) or _EXPOSURE.search(t) or _WIDESPREAD_FAILURE.search(t)
                or _reported_incident(t) or _IMPERSONATION.search(t)
                or (_ENCRYPTED.search(t) and _RANSOM.search(t)))


# Require a reported loss, so a request to delete personal data doesn't qualify.
_TOTAL_LOSS = re.compile(
    r"\b(?:(?:whole|entire)|all (?:of )?(?:my|our|the)) "
    r"(?:(?:account|order|transaction) history|data|files|projects|records) "
    r"(?:(?:has|have) (?:vanished|disappeared)|(?:is|are) (?:gone|missing))\b"
)
_UNSAFE_LOGIN = re.compile(
    r"\b(?:login|log in|sign[- ]in) (?:page|screen|form|connection) "
    r"(?:is (?:not secure|insecure|unsafe)|shows (?:a )?(?:security|certificate) warning)\b"
)
_BLOCKED_ACCESS = re.compile(
    r"\b(?:authenticator|backup|verification) codes (?:are rejected|keep failing) "
    r"(?:on every attempt|every time)\b"
    r"|\b(?:bank took the money|payment went through|money was deducted) "
    r"but (?:checkout (?:failed|returned an error)|no order)\b"
)


_BLOCKED_TASK = re.compile(
    r"\b(?:(?:cannot|cant|unable to) (?:submit|complete|file|release|issue|send|dispatch|process|pay|upload|"
    r"register|print|access|sign in|log in|open|approve|ship|finish)"
    r"|(?:blocked|prevented) from (?:submitting|completing|filing|releasing|issuing|sending|dispatching|"
    r"processing|paying|uploading|registering|printing|accessing|signing in|logging in|opening|approving|shipping|finishing))\b"
)
_IMMINENT = re.compile(
    r"\b(?:in|within) (?:the next )?(?:(?:an?|one|two|three|five|ten|fifteen|twenty|"
    r"thirty|sixty|[1-9]\d?) (?:minutes?|mins?)|(?:an|one|two|three|[1-6]) (?:hours?|hrs?))\b"
    r"|\b(?:cutoff|cut-off|deadline|closes|due|expires|starts) (?:is )?(?:today|tonight)\b"
)


def time_blocked(text: str) -> bool:
    """Require both an actual blocked task and a near-term time constraint."""
    for clause in re.split(r"[.!?;\n]", normalise(text)):
        match = _BLOCKED_TASK.search(clause)
        if (match and _IMMINENT.search(clause)
                and not re.search(r"\b(?:not blocked|not prevented|resolved|fixed|can now|no longer)\b", clause)
                and not _HYPOTHETICAL.search(clause, 0, match.start())
                and not _UNCONFIRMED.search(clause, 0, match.start())):
            return True
    return False


def normalise(text: str) -> str:
    """Lower case; curly apostrophes and the apostrophe itself removed (can't -> cant)."""
    return (text or "").lower().replace("\u2019", "'").replace("\u2018", "'").replace("'", "")


class RulePriority:
    name = "rules"

    def predict(self, text: str) -> tuple[str, float]:
        t = " ".join(normalise(text).split())
        if prevention_question(t) or _OUTAGE_SCHEDULE.fullmatch(t):
            return "Low", 0.55
        if _STALE_STATUS.fullmatch(t):
            return "Medium", 0.4
        if _critical_phrase(t) or _TOTAL_LOSS.search(t) or _active_incident(t):
            return "Critical", 0.6
        if _HIGH.search(t) or _UNSAFE_LOGIN.search(t) or _BLOCKED_ACCESS.search(t) or time_blocked(t):
            return "High", 0.55
        if _LOW.search(t):
            return "Low", 0.55
        return "Medium", 0.4


class MLPriority:
    name = "tfidf-logreg"

    def __init__(self, path: str | Path):
        import joblib

        bundle = joblib.load(path)
        self.pipeline = bundle["pipeline"]
        self.classes = list(bundle["classes"])
        self.meta = bundle.get("meta", {})
        if self.meta.get("neighbor_rows"):
            self.name = "tfidf-logreg-neighbors"
        if self.meta.get("expanded"):
            self.name = "tfidf-logreg-expanded"
        if self.meta.get("fallback_only"):
            self.name = "tfidf-logreg-coverage"

    def predict_details(self, text: str) -> tuple[str, float, str, float | None]:
        """Expose a Low/Medium margin separately from the reply gate confidence."""
        if self.meta.get("neighbor_rows"):
            scores, matched, confidence = self.pipeline.decision(text or "")
        else:
            scores = self.pipeline.predict_proba([text or ""])[0]
            matched, confidence = False, float(scores.max())
        ordered = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
        first = ordered[0]
        margin = None
        if len(ordered) > 1 and {self.classes[first], self.classes[ordered[1]]} == {"Low", "Medium"}:
            margin = float(scores[first] - scores[ordered[1]])
        return self.classes[first], confidence, "neighbors" if matched else "model", margin

    def predict_ex(self, text: str) -> tuple[str, float, str]:
        return self.predict_details(text)[:3]

    def predict(self, text: str) -> tuple[str, float]:
        label, confidence, _ = self.predict_ex(text)
        return label, confidence

    def prior_medium(self, text: str):
        """Recover the original Medium path when it could escalate on negative mood."""
        scores, matched, confidence = self.pipeline.baseline.decision(text)
        if self.classes[int(scores.argmax())] == "Medium":
            return "Medium", confidence, "neighbors" if matched else "model"
        return None


class HybridPriority:
    """Trained model + rule escalation. See the module docstring."""

    def __init__(self, model, rules=None):
        self.model = model
        self.rules = rules or RulePriority()
        self.name = f"{model.name}+rules"
        self.meta = getattr(model, "meta", {})

    def predict_details(self, text: str) -> tuple[str, float, str, float | None]:
        from app.ai.labels import PRIORITIES

        if isinstance(self.model, MLPriority):
            label, conf, reason, margin = self.model.predict_details(text)
        else:
            label, conf, reason = predict_with_reason(self.model, text)
            margin = None
        rule_label, rule_conf = self.rules.predict(text)
        # Only danger rules (Critical/High) may escalate; the "Low" and default rules are ignored here.
        if rule_label in ("Critical", "High") and PRIORITIES.index(rule_label) > PRIORITIES.index(label):
            return rule_label, rule_conf, "rules-escalation", None
        return label, conf, "neighbors" if reason == "neighbors" else "model", margin

    def predict_ex(self, text: str) -> tuple[str, float, str]:
        return self.predict_details(text)[:3]

    def predict(self, text: str) -> tuple[str, float]:
        label, conf, _ = self.predict_ex(text)
        return label, conf


def predict_with_reason(engine, text: str) -> tuple[str, float, str]:
    """Works with every engine: returns (priority, confidence, decided_by)."""
    if hasattr(engine, "predict_ex"):
        return engine.predict_ex(text)
    label, conf = engine.predict(text)
    return label, conf, "model" if isinstance(engine, MLPriority) else "rules"


_service = None


def get_priority_service():
    """Trained model + rule escalation if the file exists, otherwise the rule baseline alone.
    Model path: env SMARTRESOLVE_PRIORITY_MODEL (default models/priority.joblib)."""
    global _service
    if _service is not None:
        return _service
    path = Path(os.getenv("SMARTRESOLVE_PRIORITY_MODEL", str(DEFAULT_PRIORITY_MODEL_PATH)))
    if path.exists():
        try:
            _service = HybridPriority(MLPriority(path))
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not load priority model %s (%s). Using rules.", path, exc)
            _service = RulePriority()
    else:
        logger.warning("No trained priority model at %s. Using the rule baseline.", path)
        _service = RulePriority()
    logger.info("Priority engine: %s", _service.name)
    return _service


def reset_priority_service() -> None:
    global _service
    _service = None
