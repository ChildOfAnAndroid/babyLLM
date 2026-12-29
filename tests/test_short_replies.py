import pytest
from phone.discord_bot.bot import BABYBOT_DISCORD
from school.staffroom.librarian import LIBRARIAN
from textCleaningTool import clean_text


@pytest.mark.parametrize("reply", [
    "0", "1", "2", "3", "26", "99", "1!", "2?", "123", "1 2 3",
    ":)", "(:", ":(", ";)", ":3", "<3", "♡", "♥", "❤️", "🙂", "😭",
    "🥹", "👍🏽", "❤️‍🔥", "👩‍🚀", "1️⃣", "!!", "?!", "!", "?", ":-)",
])
def test_short_turn_survives_cleaning_and_admission(reply):
    bot = BABYBOT_DISCORD.__new__(BABYBOT_DISCORD)
    bot.command_prefix = "!"
    bot.is_bot_identity = lambda name: name == "babyllm"
    for prefix in ("", "charis: ", "babyllm: "):
        line = prefix + reply
        assert clean_text(line, random_variations=False) == line
        assert LIBRARIAN.prepare_training_message(line) == line
        assert bot._sanitise_training_buffer_text(line) == line
        assert bot._is_brief_conversational_line(line)
        assert bot._should_accept_line(line, [])
        assert bot._should_accept_line(line, [], for_training_buffer=True)


def test_short_turn_boundaries():
    assert clean_text("1\n:)\n2\n❤️\n3", random_variations=False) == "1\n:)\n2\n❤️\n3"
    for junk in ("--", "##", "|", "=", "/", "[]", "\x01", "\u200b", "From: bob", "1 of 2"):
        assert not clean_text(junk, random_variations=False)
    bot = BABYBOT_DISCORD.__new__(BABYBOT_DISCORD)
    for junk in ("123456789", "12:30", "+44123456789", "⚡" * 25):
        assert not bot._is_brief_conversational_line(junk)


def test_distinct_choices_reach_both_buffers(monkeypatch):
    from collections import deque
    bot = BABYBOT_DISCORD.__new__(BABYBOT_DISCORD)
    bot.command_prefix = "!"
    bot.is_bot_identity = lambda name: name == "babyllm"
    bot.buffer, bot.training_buffer = deque(), deque()
    bot.rollingContextSize = bot.training_buffer_size = 50
    bot._save_training_buffer = lambda: None
    monkeypatch.setattr("random.random", lambda: .99)
    for reply in ("1", "2", "3", ":)", ":(", "❤️", "26"):
        assert bot._buffer_add(reply, speaker_hint="charis")
        assert bot.buffer[-1] == bot.training_buffer[-1] == "charis: " + reply
    assert not bot._buffer_add("26", speaker_hint="charis")
