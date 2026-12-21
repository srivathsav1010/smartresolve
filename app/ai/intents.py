"""Conservative English request signals. Unrecognized text stays with KB retrieval."""
import re

from app.config import GENERAL_CATEGORY


# Order expresses routing precedence, independent of the existing priority classifier.
_RULES = [
    ("Account security", "Customer Service",
     r"(?:hacked|compromised) my account|account (?:has been |was |is )?(?:hacked|compromised)|unauthori[sz]ed (?:payments?|transactions?|access)"),
    ("Duplicate payment", "Billing and Payments",
     r"(?:charged|billed|debited|deducted|paid) (?:me )?twice|(?:double|duplicate) (?:payments?|charges?)|"
     r"two (?:completed |posted |identical )?(?:payments|charges) for (?:one|the same|a single) (?:order|purchase|item)"),
    ("Payment failure", "Billing and Payments",
     r"(?:payment|card|transaction) (?:was |is |has been )?(?:failed|declined|rejected)|cannot pay"),
    ("Account access", "Technical Support",
     r"(?:cannot|can't|unable to|can not) (?:access (?:my |the )?account|(?:log|sign) ?in)|locked out|password reset"),
    ("Subscription cancellation", "Customer Service",
     r"(?:cancel(?:ing|ling)?|end|terminate) (?:my |the |a )?(?:annual |monthly |paid )?(?:subscription|membership|plan)|subscription cancellation"),
    ("Email change", "Customer Service",
     r"(?:change|update|replace|changing|updating|replacing) (?:my |the )?(?:registered |account )?email|email address change"),
    ("Invoice", "Billing and Payments", r"(?:invoice|receipt)s?"),
    ("Order delivery", "Returns and Exchanges",
     r"(?:order|parcel|package|delivery|shipment) (?:is |was |has )?(?:late|delayed|missing|not arrived|not delivered)|where is my (?:order|package)"),
    ("Product return", "Returns and Exchanges",
     r"(?:return|exchange) (?:my |the |an? |this )?(?:item|order|product|purchase)"),
    ("Refund", "Billing and Payments", r"refunds?|money back"),
    ("Delivery enquiry", GENERAL_CATEGORY,
     r"(?:ship|deliver|shipping|delivery) (?:products? |orders? )?to|(?:delivery|shipping) (?:charges|costs?|fees|destinations)"),
]
_PATTERNS = [(name, category, re.compile(r"\b(?:" + pattern + r")\b")) for name, category, pattern in _RULES]
_NEGATED = re.compile(r"(?:don't|do not|never|not|no)(?: want to| need to| need| want| a| an)? $")


def analyze(subject: str, description: str) -> dict:
    text = " ".join(f"{subject}. {description}".lower().replace("\u2019", "'").split())
    hits = {}
    for name, category, pattern in _PATTERNS:
        if any(not _NEGATED.search(text[max(0, m.start() - 24):m.start()]) for m in pattern.finditer(text)):
            hits[name] = category
    # A remedy for the same charge or return isn't a second task.
    if "Duplicate payment" in hits or "Product return" in hits:
        hits.pop("Refund", None)
    if "Order delivery" in hits or "Product return" in hits:
        hits.pop("Delivery enquiry", None)
    labels = list(hits)
    if re.search(r"\b(?:complaint|unacceptable|extremely angry|very disappointed)\b", text):
        labels.append("Complaint")
    return {"labels": labels, "category": next(iter(hits.values()), None), "multiple": len(hits) > 1}
