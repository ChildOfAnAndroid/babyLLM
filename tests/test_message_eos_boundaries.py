"""Regression coverage for chat EOS versus internal BPE newline boundaries.

Methods are compiled from their actual source so this small test can run
without importing the full Discord bot, GPU model, or remote services.
"""
from __future__ import annotations

import ast
import copy
import io
import random
import sys
from collections import deque
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from types import MethodType, ModuleType, SimpleNamespace
from typing import Optional
from unittest.mock import patch

from utils.text_rendering import decode_bpe_whitespace, render_token_text

ROOT = Path(__file__).resolve().parents[1]
EOS = "reserved_eos_for_tests"


def method_from_source(relative_path: str, method_name: str, namespace: dict):
    source_path = ROOT / relative_path
    parsed = ast.parse(source_path.read_text(encoding="utf-8"), str(source_path))
    found = [
        node
        for cls in parsed.body
        if isinstance(cls, ast.ClassDef)
        for node in cls.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == method_name
    ]
    assert len(found) == 1, f"Expected one {method_name} in {relative_path}"
    method_node = copy.deepcopy(found[0])
    method_node.decorator_list = []
    module = ast.fix_missing_locations(ast.Module(body=[method_node], type_ignores=[]))
    scope = dict(namespace)
    scope.update(render_token_text=render_token_text, decode_bpe_whitespace=decode_bpe_whitespace)
    exec(compile(module, str(source_path), "exec"), scope)
    return scope[method_name]


def fake_config():
    config = ModuleType("config")
    config.eos_replacement_token_str = EOS
    config.enable_train_append_eos = True
    return config


class FakeLibrarian:
    def __init__(self):
        self.tokenToIndex = {EOS: 1}
        self._dynamic_tokens = []
        self._training_token_count_estimate = 0
        self.tokenize_training_message = MethodType(
            method_from_source(
                "school/staffroom/librarian.py",
                "tokenize_training_message",
                {},
            ),
            self,
        )

    def tokenize_training_text(self, messages):
        return [
            token
            for message in messages
            for token in self.tokenize_training_message(message)
        ]

    def tokenizeText(self, text):
        # A deterministic stand-in for the byte-level BPE newline marker.
        return ["Ċ" if character == "\n" else character for character in text]


def tokenize_bot_messages(text, *, context_eos_probability=1.0):
    librarian = FakeLibrarian()
    librarian.prepare_training_message = lambda value: value
    librarian.tokenize_training_text = MethodType(
        method_from_source(
            "school/staffroom/librarian.py",
            "tokenize_training_text",
            {
                "enable_train_append_eos": True,
                "eos_replacement_token_str": EOS,
                "eos_append_probability": context_eos_probability,
                "enable_train_prepend_sos": False,
                "sos_replacement_token_str": None,
                "sos_prepend_probability": 1.0,
                "random": random,
            },
        ),
        librarian,
    )
    method = method_from_source("phone/discord_bot/bot.py", "_tokenize_training_text", {})
    with patch.dict(sys.modules, {"config": fake_config()}):
        with redirect_stdout(io.StringIO()):
            return method(SimpleNamespace(librarian=librarian), text)


def test_two_chat_messages_have_two_eos_and_keep_internal_newline():
    tokens = tokenize_bot_messages(["hello\nthere", "another message"])
    assert tokens.count("Ċ") == 1
    assert tokens.count(EOS) == 2
    assert tokens.index("Ċ") < tokens.index(EOS)
    assert tokens[-1] == EOS


def test_raw_multiline_context_is_one_sample_not_two_messages():
    tokens = tokenize_bot_messages("hello\nthere", context_eos_probability=1.0)
    assert tokens.count("Ċ") == 1
    assert tokens.count(EOS) == 1
    assert tokens[-1] == EOS


def test_context_probability_is_only_applied_once_at_sample_end():
    tokens = tokenize_bot_messages("hello\nthere", context_eos_probability=0.0)
    assert tokens.count("Ċ") == 1
    assert EOS not in tokens


def test_chat_snippet_keeps_message_boundaries_without_splitting_paragraphs():
    method = method_from_source(
        "phone/discord_bot/bot.py",
        "_build_chat_training_snippet",
        {
            "Optional": Optional,
            "training_chat_mix_max_lines": 12,
            "training_chat_mix_max_chars": 1200,
        },
    )
    fake_bot = SimpleNamespace(
        buffer=deque(),
        _normalise_buffer_ingest_text=lambda text: text.strip(),
    )
    original_messages = ["first line\nsecond line", "third line"]
    selected = method(
        fake_bot, original_messages, max_chars=1200, as_messages=True
    )
    assert selected == original_messages
    assert tokenize_bot_messages(selected).count(EOS) == 2


def test_dynamic_buffer_closes_each_message_once_without_flattening():
    librarian = FakeLibrarian()
    method = method_from_source(
        "school/staffroom/librarian.py", "add_training_text", {}
    )
    with patch.dict(sys.modules, {"config": fake_config()}):
        assert method(librarian, "hello\nthere") > 0
        assert method(librarian, "later") > 0
    assert librarian._dynamic_tokens.count("Ċ") == 1
    assert librarian._dynamic_tokens.count(EOS) == 2


def test_tutor_terminal_uses_visible_bpe_markers_not_literal_newlines():
    method = method_from_source(
        "school/staffroom/calligraphist.py",
        "S_renderTerminalText",
        {
            "eos_replacement_token_str": EOS,
            "eos_token_str": "<EOS>",
            "sos_replacement_token_str": None,
            "sos_token_str": "<SOS>",
        },
    )
    calligraphist = SimpleNamespace(
        counsellor=SimpleNamespace(infodump=lambda _name: nullcontext())
    )
    result = method(calligraphist, f"first\nsecond\t{EOS}")
    assert result == "firstĊsecondĉ<EOS>"
    assert "\n" not in result


def test_chat_response_decodes_bpe_newline_while_trace_keeps_marker():
    source = (ROOT / "phone/discord_bot/cog.py").read_text(encoding="utf-8")
    assert 'decode_bpe_whitespace(decoded_generated_text)' in source
    assert 'render_token_text(eos_preview_text, token_view=True)' in source
    assert decode_bpe_whitespace("helloĊthereĉ_literal_") == "hello\nthere\t_literal_"
    assert '"text": list(self.buffer)' in (
        ROOT / "phone/discord_bot/bot.py"
    ).read_text(encoding="utf-8")


def test_chat_cue_preserves_spelling_without_style_instructions():
    path = "phone/discord_bot/cog.py"
    suffix = method_from_source(path, "_ensure_baby_prompt_suffix", {})
    source = (ROOT / path).read_text().lower()
    assert "british_english_prompt_hint" not in source
    assert "use british english spellings" not in source
    message = "charis: favorite colour, favourite color"
    for ending in ("", "\nbabyllm: "):
        assert suffix(SimpleNamespace(), message + ending) == message + "\nbabyllm: "


def test_hard_eos_stops_before_minimum_and_preserves_partial_reply():
    source = ast.parse((ROOT / 'phone/discord_bot/cog.py').read_text())
    block = next(
        node for node in ast.walk(source)
        if isinstance(node, ast.If)
        and ast.unparse(node.test) == 'eos_id is not None and nextTokenID == eos_id'
    )
    # Exercise the actual stop branch inside a sampling loop without loading a model.
    loop = ast.For(
        target=ast.Name(id='nextTokenID', ctx=ast.Store()),
        iter=ast.Name(id='samples', ctx=ast.Load()),
        body=[copy.deepcopy(block), ast.parse('responseSeqId.append(nextTokenID)').body[0]],
        orelse=[],
    )
    code = compile(ast.fix_missing_locations(ast.Module(body=[loop], type_ignores=[])), '<EOS stop>', 'exec')
    for samples, expected in [([1, 2], []), ([2, 1, 3], [2]), ([2] * 8 + [1, 3], [2] * 8)]:
        scope = dict(samples=samples, eos_id=1, responseSeqId=[], min_tokens_before_stop=8,
                     eos_hits_before_min=0, stopped_on_hard_eos=False, stop_reason='budget')
        with redirect_stdout(io.StringIO()):
            exec(code, scope)
        assert scope['responseSeqId'] == expected
        assert scope['stopped_on_hard_eos'] is True
        assert scope['stop_reason'] == 'hard_eos'


def test_empty_reply_retries_stop_on_success_or_after_ten_retries():
    import asyncio

    source = ast.parse((ROOT / 'phone/discord_bot/cog.py').read_text())
    block = next(
        node for node in ast.walk(source)
        if isinstance(node, ast.If)
        and any(isinstance(child, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == 'max_empty_retries'
            for target in child.targets
        ) for child in node.body)
    )
    generate_helper = next(
        node for node in ast.walk(source)
        if isinstance(node, ast.AsyncFunctionDef) and node.name == 'generate'
    )
    function = ast.AsyncFunctionDef(
        name='retry', args=ast.arguments(posonlyargs=[], args=[], kwonlyargs=[], kw_defaults=[], defaults=[]),
        body=[
            copy.deepcopy(generate_helper),
            ast.parse("babyllm_text = ''").body[0],
            copy.deepcopy(block),
            ast.parse('return babyllm_text').body[0],
        ],
        decorator_list=[],
    )
    code = compile(ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[])), '<EOS retries>', 'exec')

    class Typing:
        async def __aenter__(self): return self
        async def __aexit__(self, *args): return False

    for success_at, expected_calls in [(3, 3), (None, 10)]:
        calls = []
        async def generate(*args):
            calls.append(args)
            return ('hello' if len(calls) == success_at else '', None)
        scope = dict(capture=False, self=SimpleNamespace(_generate_response_async=generate),
                     ctx=SimpleNamespace(typing=Typing), prompt_text='hello', num_tokens_to_gen=20,
                     discord=SimpleNamespace(errors=SimpleNamespace(DiscordServerError=type('ServerError', (Exception,), {}))))
        exec(code, scope)
        with redirect_stdout(io.StringIO()):
            result = asyncio.run(scope['retry']())
        assert len(calls) == expected_calls
        assert result == ('hello' if success_at else '')


def test_saved_logs_preserve_whitespace_and_strip_ansi():
    import re
    namespace = dict(eos_replacement_token_str=EOS, eos_token_str='<EOS>',
                     sos_replacement_token_str=None, sos_token_str='<SOS>', re=re)
    holder = SimpleNamespace(counsellor=SimpleNamespace(infodump=lambda _: nullcontext()))
    holder.S_renderTerminalText = MethodType(method_from_source(
        'school/staffroom/calligraphist.py', 'S_renderTerminalText', namespace), holder)
    strip = method_from_source('school/staffroom/calligraphist.py', 'S_stripForLogging', namespace)
    assert strip(holder, f'\033[31mfirst\nsecond\t{EOS}\033[0m') == 'first\nsecond\t<EOS>'
    assert holder.S_renderTerminalText('first\nsecond') == 'firstĊsecond'


def test_shared_renderer_preserves_caller_specific_token_markers():
    assert decode_bpe_whitespace('ĠaĊbĉ_▁', markers='ĠĊ') == ' a\nbĉ_▁'
    assert render_token_text('Ċ_▁\n\t', token_view=True) == 'Ċ_▁Ċĉ'
    renderer = method_from_source('phone/discord_bot/bot.py', '_terminal_render_text',
        dict(eos_replacement_token_str=EOS, eos_token_str='<EOS>',
             sos_replacement_token_str=None, sos_token_str='<SOS>'))
    assert renderer(SimpleNamespace(), f'hello\nthere {EOS}') == 'hello\nthere <EOS>'
