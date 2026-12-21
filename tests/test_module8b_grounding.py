from types import SimpleNamespace

import pytest

from app.ai.embeddings import HashingEmbedder
from app.ai.grounding import content_words, groundedness, lexical_check

KB = ("Go to Account Settings, open the Profile tab and choose 'Change email'. Enter the new address and confirm "
      "it with the verification code. You can change the email address up to three times per year.")
VOCAB = set(content_words(KB))


@pytest.mark.parametrize("period", ["5 to 7 weeks", "5 to 7 days", "3 to 7 business days",
                                   "7 business days", "5 to 7 calendar days", "5.5 business days"])
def test_duration_must_match_the_relevant_sentence(period):
    article = SimpleNamespace(title="Payments", content=(
        "Refunds take 5 to 7 business days to appear. Delivery takes 3 to 7 business days. "
        "A replacement takes 5 to 7 weeks."
    ))
    reply = f"Refunds take {period} to appear."
    score, details = groundedness(reply, [article], HashingEmbedder(), ticket_text=reply)
    assert score == 0 and not details[0]["durations_supported"]


@pytest.mark.parametrize("period", ["5 to 7 business days", "5-7 business days", "5–7 working days"])
def test_equivalent_ranges(period):
    article = SimpleNamespace(title="Payments", content="Refunds take 5 to 7 business days to appear.")
    reply = f"Refunds take {period} to appear."
    score, details = groundedness(reply, [article], HashingEmbedder())
    assert score == 1 and details[0]["durations_supported"]


def test_polite_intro_does_not_hide_changed_duration():
    article = SimpleNamespace(title="Delay", content="Sorry, refunds take five days.")
    score, details = groundedness("Sorry, refunds take five weeks.", [article], HashingEmbedder())
    assert score == 0 and not details[0]["durations_supported"]


def test_neutral_verbs_do_not_hurt_a_faithful_paraphrase():
    share, ok = lexical_check("Click 'Change email' to start the process.", VOCAB)
    assert ok and share >= 0.5


def test_invented_content_still_fails():
    assert lexical_check("Click Billing and request a refund.", VOCAB)[0] < 0.5
    assert lexical_check("Click 'Change email' and pay a 5 dollar fee.", VOCAB)[1] is False


def test_spelled_out_wrong_number_is_caught():
    assert lexical_check("You can change it up to ten times per year.", VOCAB)[1] is False
    assert lexical_check("You can change it up to three times per year.", VOCAB)[1] is True
