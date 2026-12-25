import pytest
from textCleaningTool import clean_text


@pytest.mark.parametrize("line", [
    "to the moon", "to sleep", "from me to you", "subject to change",
    "date night", "sent a letter", "attachment theory", "reactions vary",
    "inbox is full", "to protect the world from devestation",
    "to defeat the evils of lies and bluffs", "to bring heavy sighs to the skies above",
    "to be or not to be", "from here: turn left",
])
def test_sentence_survives_header_filter(line):
    assert clean_text(line, random_variations=False) == line


@pytest.mark.parametrize("header", [
    "From: Alex", "TO : Jo", "Cc: bob", "Bcc: eve", "Date: Thursday",
    "Sent: noon", "Subject: tea", "Reply-To: person", "Message-ID: abc",
    "Return-Path: address", "Attachments: photo", "From says: Alex",
    "Subject is: tea", "Inbox", "Skip to content",
])
def test_real_headers_and_mail_ui_still_removed(header):
    text = "hello there\n" + header + "\nfrom me to you"
    assert clean_text(text, random_variations=False) == "hello there\nfrom me to you"
