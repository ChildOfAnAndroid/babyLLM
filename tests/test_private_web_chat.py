"""Exercise the real private routes without importing Baby's live MPS entrypoint."""
import ast
import asyncio
import hashlib
import importlib
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]
# Distinct package names keep these lightweight imports separate from the live
# bot package and from other tests. All loaded implementation files are real.
_PREFIX = "_baby_private_chat_tests"
for _suffix, _path in (("", ROOT), (".phone", ROOT / "phone"),
                       (".phone.discord_bot", ROOT / "phone/discord_bot"),
                       (".phone.discord_bot.platforms", ROOT / "phone/discord_bot/platforms")):
    _package = ModuleType(_PREFIX + _suffix)
    _package.__path__ = [str(_path)]
    sys.modules.setdefault(_package.__name__, _package)
web_adapter = importlib.import_module(_PREFIX + ".phone.discord_bot.platforms.web_adapter")
WebAdapter = web_adapter.WebAdapter


def test_private_chat_requires_secret_and_keeps_website_speech_unchanged(tmp_path, monkeypatch):
    path = tmp_path / "token"
    path.write_text("a" * 64)
    path.chmod(0o600)
    monkeypatch.setenv("BBY_PRIVATE_CHAT_TOKEN_FILE", str(path))
    bot = SimpleNamespace(_web_speech_text="existing", _web_speaking=True,
                          has_explicit_web_opt_out=lambda _: False)
    adapter = WebAdapter(bot)
    calls = []
    def fake_run(coro, timeout):
        calls.append(timeout)
        coro.close()
        return "baby reply"
    monkeypatch.setattr(adapter, "_run_on_bot_loop", fake_run)
    client = adapter.app.test_client()
    assert client.post('/api/private/say', json={'text': 'private'}).status_code == 401
    headers = {'Authorization': 'Bearer ' + 'a' * 64}
    assert client.post('/api/private/say', headers=headers, json={'text': '!command'}).status_code == 400
    response = client.post('/api/private/say', headers=headers, json={'text': 'private'})
    assert response.json == {'status': 'ok', 'reply': 'baby reply'}
    assert calls == [185]
    assert bot._web_speech_text == 'existing' and bot._web_speaking is True
    path.chmod(0o644)
    assert client.post('/api/private/say', headers=headers, json={'text': 'private'}).status_code == 503


def test_private_chat_is_off_until_explicitly_configured(monkeypatch):
    monkeypatch.setenv('BBY_PRIVATE_CHAT_TOKEN_FILE', '')
    assert WebAdapter(SimpleNamespace()).app.test_client().post('/api/private/say').status_code == 404


def test_private_chat_uses_babys_existing_message_and_generation_paths(monkeypatch):
    messages = []
    class Bot:
        generation_queue = object()
        async def handle_platform_message(self, message):
            messages.append((message.platform, message.author_id, message.content))
    async def enqueue(bot, request):
        await request[3]((None, 'my favorite color is gray'))
    monkeypatch.setattr(web_adapter, 'try_queue_generation', enqueue)
    adapter = WebAdapter(Bot())
    result = asyncio.run(adapter._handle_web_chat_async(author='private_bridge', text='hello', raw_data={}))
    assert messages == [('web', 'private_bridge', 'hello')]
    assert result == 'my favorite color is gray'


def test_visitor_name_reaches_chat_and_respects_opt_out(tmp_path,monkeypatch):
    import asyncio
    from tools.visits import visitor_name
    token=tmp_path/'key'
    token.write_text('b'*64)
    token.chmod(0o600)
    monkeypatch.setenv('BBY_PRIVATE_CHAT_TOKEN_FILE',str(token))
    blocked=set()
    adapter=WebAdapter(SimpleNamespace(has_explicit_web_opt_out=blocked.__contains__))
    async def chat(author,text,raw_data):
        return [author,text]
    monkeypatch.setattr(adapter,'_handle_web_chat_async',chat)
    monkeypatch.setattr(adapter,'_run_on_bot_loop',lambda coro,timeout:asyncio.run(coro))
    client=adapter.app.test_client()
    def send(name):
        return client.post('/api/private/say',headers={'Authorization':'Bearer '+'b'*64},json={'text':'hello','author':name})
    for model,name in [('qwen3.8-antislop:27b-q4_K_M','qwen'),('qwen3-coder:30b','qwen'),('gemma4:31b','gemma'),('Geepy','geepy'),('Charis','charis')]:
        assert send(visitor_name(model)).json['reply']==[name,'hello']
    assert send('a: b').status_code==400
    for name in ('private_bridge','qwen'):
        blocked.add(name)
        assert send('Qwen').status_code==403
        blocked.clear()


def _prompt_cog():
    """Use the actual generation suffix methods, without importing the model."""
    tree = ast.parse((ROOT / "phone/discord_bot/cog.py").read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef)
               and node.name == "babyBot_DISCORD_COG")
    namespace = {}
    for name in ("_ensure_baby_prompt_suffix",):
        method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == name)
        exec(compile(ast.Module(body=[method], type_ignores=[]), str(ROOT / "phone/discord_bot/cog.py"), "exec"), namespace)
    cog = SimpleNamespace()
    for name, method in namespace.items():
        if name.startswith("_ensure"):
            setattr(cog, name, method.__get__(cog))
    return cog


@pytest.fixture
def private_reply(tmp_path, monkeypatch):
    token = tmp_path / "token"
    token.write_text("a" * 64)
    token.chmod(0o600)
    monkeypatch.setenv("BBY_PRIVATE_CHAT_TOKEN_FILE", str(token))
    calls = {"generations": [], "messages": [], "replies": [], "fetches": []}
    raw_channel = {"id": "111", "guild_id": "222", "type": 0,
                   "permission_overwrites": [{"id": "222", "type": 0, "allow": "0", "deny": "1024"}]}
    digest = hashlib.sha256(json.dumps([("222", 0, "0", "1024")], separators=(",", ":")).encode()).hexdigest()
    data = {"channel_id": "111", "guild_id": "222", "parent_message_id": "333",
            "access_digest": digest,
            "parent_content": "**Archive reply**\n\nThey found the missing recording.",
            "subject": "Archive reply", "excerpt": "They found the missing recording and will send it tomorrow.",
            "context": "Charis has been looking for this."}
    permissions = SimpleNamespace(view_channel=True, read_message_history=True,
                                  send_messages=True, send_messages_in_threads=True)
    guild = SimpleNamespace(id=222, me=SimpleNamespace(id=999))
    channel = SimpleNamespace(id=111, guild=guild, permissions_for=lambda _: permissions)
    parent = SimpleNamespace(id=333, channel=channel, guild=guild,
                             author=SimpleNamespace(id=888, bot=True), content=data["parent_content"])

    async def fetch(message_id):
        calls["fetches"].append(message_id)
        return parent

    async def reply(content, **kwargs):
        calls["replies"].append((content, kwargs))
        return SimpleNamespace(id=444, author=SimpleNamespace(id=999), channel=channel,
                               reference=SimpleNamespace(message_id=333))

    channel.fetch_message = fetch
    parent.reply = reply

    async def handle(message):
        calls["messages"].append(message)

    async def raw_channel_read(channel_id):
        assert channel_id == 111
        return raw_channel

    bot = SimpleNamespace(user=SimpleNamespace(id=999), get_channel=lambda _: channel,
                          http=SimpleNamespace(get_channel=raw_channel_read),
                          cog=_prompt_cog(), librarian=SimpleNamespace(tokenizer=SimpleNamespace(encode=list)),
                          chatWindowMAX=350, generation_queue=object(), handle_platform_message=handle,
                          has_explicit_web_opt_out=lambda _: False,
                          _web_speaking=True, _web_speech_text="existing public speech")

    async def enqueue(bot, request):
        calls["generations"].append(request)
        message = await request[0].reply("baby has a thought")
        await request[3]((message, "baby has a thought"))
        return True

    monkeypatch.setattr(web_adapter, "try_queue_generation", enqueue)
    adapter = WebAdapter(bot)
    monkeypatch.setattr(adapter, "_run_on_bot_loop", lambda coro, timeout: asyncio.run(coro))
    return SimpleNamespace(adapter=adapter, client=adapter.app.test_client(), bot=bot, parent=parent, raw_channel=raw_channel,
                           channel=channel, permissions=permissions, calls=calls, data=data,
                           headers={"Authorization": "Bearer " + "a" * 64})


def test_private_discord_reply_uses_baby_identity_exact_parent_and_real_generation(private_reply):
    f = private_reply
    response = f.client.post("/api/private/discord-reply", headers=f.headers, json=f.data)
    assert response.status_code == 200
    assert response.json["status"] == "ok"
    assert {key: response.json[key] for key in ("message_id", "author_id", "parent_message_id", "channel_id")} == {
        "message_id": "444", "author_id": "999", "parent_message_id": "333", "channel_id": "111"}
    assert f.calls["fetches"] == [333, 333]
    assert len(f.calls["generations"]) == 1
    ctx, prompt, budget, _ = f.calls["generations"][0]
    assert ctx.platform == "web" and ctx.author.name == "private_bridge" and budget == 50
    assert "They found the missing recording" in prompt
    assert f.calls["messages"][0].content == prompt
    content, options = f.calls["replies"][0]
    assert content == "baby has a thought" and options["mention_author"] is False
    assert options["allowed_mentions"].to_dict() == {"parse": []}
    assert f.bot._web_speech_text == "existing public speech" and f.bot._web_speaking is True
    assert 0 < response.json["input_tokens"] <= response.json["context_window"]


def test_private_discord_reply_requires_existing_secret_and_loopback(private_reply):
    f = private_reply
    assert f.client.post("/api/private/discord-reply", json=f.data).status_code == 401
    assert f.client.post("/api/private/discord-reply", headers=f.headers, json=f.data,
                         environ_overrides={"REMOTE_ADDR": "192.0.2.1"}).status_code == 403
    assert not f.calls["generations"] and not f.calls["replies"]


@pytest.mark.parametrize("changes", [
    {"channel_id": "0"}, {"channel_id": "１２３"}, {"guild_id": 222},
    {"parent_message_id": "18446744073709551616"}, {"parent_content": "x" * 2001},
    {"subject": "x" * 601}, {"excerpt": ""}, {"excerpt": "x" * 8001},
    {"context": "x" * 2001}, {"extra_destination": "444"},
    {"access_digest": "a" * 63}, {"access_digest": "g" * 64},
])
def test_private_discord_reply_rejects_bad_payload_before_generation(private_reply, changes):
    f = private_reply
    response = f.client.post("/api/private/discord-reply", headers=f.headers, json={**f.data, **changes})
    assert response.status_code == 400
    assert not f.calls["generations"] and not f.calls["replies"]


@pytest.mark.parametrize("change", ["content", "self", "human", "channel", "guild", "permissions"])
def test_private_discord_reply_rejects_unverified_parent(private_reply, change):
    f = private_reply
    if change == "content":
        f.parent.content = "edited"
    elif change == "self":
        f.parent.author.id = f.bot.user.id
    elif change == "human":
        f.parent.author.bot = False
    elif change == "channel":
        f.channel.id = 9999
    elif change == "guild":
        f.channel.guild.id = 9999
    else:
        f.permissions.send_messages = False
    response = f.client.post("/api/private/discord-reply", headers=f.headers, json=f.data)
    assert response.json == {"status": "not_sent", "reason": "parent_unverified"}
    assert not f.calls["generations"] and not f.calls["replies"]


def test_private_discord_reply_checks_parent_again_after_generation(private_reply, monkeypatch):
    f = private_reply
    original = web_adapter.try_queue_generation

    async def enqueue(bot, request):
        result = await original(bot, request)
        f.parent.content = "changed while Baby was thinking"
        return result

    monkeypatch.setattr(web_adapter, "try_queue_generation", enqueue)
    response = f.client.post("/api/private/discord-reply", headers=f.headers, json=f.data)
    assert response.json == {"status": "not_sent", "reason": "parent_changed"}
    assert len(f.calls["generations"]) == 1 and not f.calls["replies"]


def test_private_discord_reply_rechecks_raw_permission_digest_after_generation(private_reply, monkeypatch):
    f = private_reply
    original = web_adapter.try_queue_generation

    async def enqueue(bot, request):
        result = await original(bot, request)
        f.raw_channel["permission_overwrites"].append({"id": "777", "type": 0, "allow": "1024", "deny": "0"})
        return result

    monkeypatch.setattr(web_adapter, "try_queue_generation", enqueue)
    response = f.client.post("/api/private/discord-reply", headers=f.headers, json=f.data)
    assert response.json == {"status": "not_sent", "reason": "parent_changed"}
    assert len(f.calls["generations"]) == 1 and not f.calls["replies"]


def test_private_discord_reply_rejects_public_channel_even_with_matching_digest(private_reply):
    f = private_reply
    f.raw_channel["permission_overwrites"][0]["deny"] = "0"
    f.data["access_digest"] = hashlib.sha256(json.dumps([("222", 0, "0", "0")], separators=(",", ":")).encode()).hexdigest()
    response = f.client.post("/api/private/discord-reply", headers=f.headers, json=f.data)
    assert response.json == {"status": "not_sent", "reason": "parent_unverified"}
    assert not f.calls["generations"] and not f.calls["replies"]


def test_private_discord_reply_does_not_publish_pressure_or_error_strings(private_reply, monkeypatch):
    f = private_reply

    async def enqueue(bot, request):
        await request[3]((None, "overloaded; try again"))
        return False

    monkeypatch.setattr(web_adapter, "try_queue_generation", enqueue)
    response = f.client.post("/api/private/discord-reply", headers=f.headers, json=f.data)
    assert response.json == {"status": "not_sent", "reason": "generation_unavailable"}
    assert not f.calls["replies"]


def test_private_discord_reply_never_falls_back_or_retries_an_uncertain_send(private_reply):
    f = private_reply

    async def uncertain(*args, **kwargs):
        f.calls["replies"].append(args)
        raise TimeoutError("response lost")

    f.parent.reply = uncertain
    response = f.client.post("/api/private/discord-reply", headers=f.headers, json=f.data)
    assert response.json == {"status": "unknown", "reason": "reply_delivery_uncertain"}
    assert len(f.calls["replies"]) == 1


def test_private_discord_reply_requires_complete_discord_receipt(private_reply):
    f = private_reply

    async def missing_reference(*args, **kwargs):
        return SimpleNamespace(id=444, author=f.bot.user, channel=f.channel)

    f.parent.reply = missing_reference
    response = f.client.post("/api/private/discord-reply", headers=f.headers, json=f.data)
    assert response.json == {"status": "unknown", "reason": "reply_delivery_uncertain"}


def test_cancelled_private_generation_cannot_send_a_late_reply(private_reply, monkeypatch):
    f = private_reply
    queued = []

    async def enqueue(bot, request):
        queued.append(request)
        return True

    async def timed_request():
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(f.adapter._handle_private_discord_reply_async(f.data), timeout=0.01)
        request = queued[0]
        message = await request[0].reply("late thought")
        await request[3]((message, "late thought"))

    monkeypatch.setattr(web_adapter, "try_queue_generation", enqueue)
    asyncio.run(timed_request())
    assert not f.calls["replies"]


def test_private_prompt_fits_actual_suffix_window_and_preserves_source_beginning(private_reply):
    f = private_reply
    f.bot.chatWindowMAX = 269
    data = {**f.data, "excerpt": "The important discovery is at the beginning. " + "Later detail. " * 300}
    prompt, metadata = f.adapter._pack_private_reply_prompt(data)
    prepared = f.bot.cog._ensure_baby_prompt_suffix(prompt)
    assert len(f.bot.librarian.tokenizer.encode(prepared)) == metadata["input_tokens"] <= 269
    assert "Archive reply" in prompt and "The important discovery is at the beginning." in prompt
    assert "What do you think, baby?" in prompt
    assert metadata["context_truncated"] is True


def test_private_discord_reply_respects_existing_private_optout(private_reply):
    f = private_reply
    f.bot.has_explicit_web_opt_out = lambda author: author == "private_bridge"
    response = f.client.post("/api/private/discord-reply", headers=f.headers, json=f.data)
    assert response.status_code == 403 and response.json["status"] == "opted_out"
    assert not f.calls["generations"] and not f.calls["replies"]


def test_private_discord_reply_rechecks_optout_after_parent_refresh(private_reply):
    f = private_reply
    f.bot.has_explicit_web_opt_out = lambda author: (
        author == "private_bridge" and len(f.calls["fetches"]) == 2
    )
    response = f.client.post("/api/private/discord-reply", headers=f.headers, json=f.data)
    assert len(f.calls["generations"]) == 1
    assert f.calls["fetches"] == [333, 333]
    assert not f.calls["replies"]
    assert response.status_code == 403 and response.json["status"] == "opted_out"
