from types import SimpleNamespace

from phone.discord_bot.platforms.web_adapter import WebAdapter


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
    import asyncio
    from phone.discord_bot.platforms import web_adapter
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
