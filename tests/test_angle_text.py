import pytest
from phone.discord_bot.bot import BABYBOT_DISCORD
from school.staffroom.librarian import LIBRARIAN
from textCleaningTool import clean_text


@pytest.mark.parametrize("line", [
    "a < b > c", "a<b>c", "3 < 5 > 2", "2 < 3", "x <= y >= z",
    "love <3 you >.<", "<3 and >.<", "<3 >_<", ">.<", ">_<", ">:)",
    "look <3 and >.<", "a <tiny snail> appears", "a <b> c",
    "love <3 you >.< again <3", "<hello>", "<3", "hello <3",
])
def test_angle_text_survives(line):
    bot = BABYBOT_DISCORD.__new__(BABYBOT_DISCORD)
    bot.command_prefix = "!"
    assert clean_text(line, random_variations=False) == line
    assert LIBRARIAN.prepare_training_message(line) == line
    assert bot._normalise_buffer_ingest_text(line) == line
    assert bot._sanitise_training_buffer_text(line) == line


@pytest.mark.parametrize("line", [
    "<b>hello</b> there", "<em>hello</em> there", "hello<br/>there",
    'hello <span class="red">there</span>', "hello <span>there</span>",
    "hello <!-- hidden --> there", "hello <unk> there", "hello <@123> there",
    "hello <#123> there", "hello <t:123:R> there", "hello <img alt='pic'> there",
    "hello <custom-tag>there</custom-tag>", "hello &lt;br&gt; there",
])
def test_markup_still_removed(line):
    assert clean_text(line, random_variations=False) == "hello there"


def test_quote_and_emoji_are_still_recognised():
    bot = BABYBOT_DISCORD.__new__(BABYBOT_DISCORD)
    assert bot._normalise_buffer_ingest_text(">> quoted text") == "quoted text"
    assert clean_text("hello <:blob:123456789012345678>", random_variations=False) == "hello :blob:"


@pytest.mark.parametrize("reply", [
    "a < b > c", "3 < 5 > 2", "love <3 you >.<", "<3 >_<", "hey >_<", ">.<", ">_<", ">:)",
])
def test_angle_replies_reach_chat_buffer(reply):
    bot = BABYBOT_DISCORD.__new__(BABYBOT_DISCORD)
    bot.command_prefix = "!"
    bot.is_bot_identity = lambda name: name == "babyllm"
    line = "babyllm: " + reply
    assert bot._sanitise_bot_buffer_text(line) == line
    assert bot._should_accept_line(line, [], for_training_buffer=True)
