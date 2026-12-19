from app.ai.grounding import content_words, lexical_check

KB = ("Go to Account Settings, open the Profile tab and choose 'Change email'. Enter the new address and confirm "
      "it with the verification code. You can change the email address up to three times per year.")
VOCAB = set(content_words(KB))


def test_neutral_verbs_do_not_hurt_a_faithful_paraphrase():
    share, ok = lexical_check("Click 'Change email' to start the process.", VOCAB)
    assert ok and share >= 0.5


def test_invented_content_still_fails():
    assert lexical_check("Click Billing and request a refund.", VOCAB)[0] < 0.5
    assert lexical_check("Click 'Change email' and pay a 5 dollar fee.", VOCAB)[1] is False


def test_spelled_out_wrong_number_is_caught():
    assert lexical_check("You can change it up to ten times per year.", VOCAB)[1] is False
    assert lexical_check("You can change it up to three times per year.", VOCAB)[1] is True
