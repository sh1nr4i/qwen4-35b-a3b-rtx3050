"""Comprehensive Qwen4 compatibility regression & golden test suite for Tintero serve backend.

Covers all 22 mandatory scenarios plus Qwen4 chat template golden tests, tokenizer/GGUF parity,
real HTTP endpoint streaming/non-streaming consistency, and non-Qwen4 regression checks.
"""
from __future__ import annotations

import http.client
import json
import pathlib
import sys
import threading
import unittest

SERVE_DIR = pathlib.Path(__file__).resolve().parent
TINTERO_DIR = SERVE_DIR.parent
REPO_ROOT = TINTERO_DIR.parent.parent
if str(TINTERO_DIR) not in sys.path:
    sys.path.insert(0, str(TINTERO_DIR))
if str(SERVE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVE_DIR))

from serve.frontend import (  # noqa: E402
    ChatTemplate,
    OutputParser,
    anthropic_to_messages,
    literal_tags,
    mark_literals,
    openai_to_messages,
    unmark_literals,
)
from serve.responses import normalize_request, response_collect, response_events  # noqa: E402
from serve.server import (  # noqa: E402
    Detokenizer,
    MockEngine,
    Service,
    StrataEngine,
    anthropic_collect,
    anthropic_events,
    check_request_sampling,
    checked_config_effort,
    clean_shared_defaults,
    openai_collect,
    openai_chunks,
    qwen4_sampling_defaults,
    sampling_defaults_from_config,
    serve as start_http_server,
)
from serve.strata_tokenizer import Tokenizer  # noqa: E402

_MODEL_CANDIDATES = (
    ("Cyber-Q4_K_M", "Qwen4-35B-A3B-Cyber-Q4_K_M.gguf"),
    ("Cyber-Q3_K_M", "Qwen4-35B-A3B-Cyber-Q3_K_M.gguf"),
)
_SELECTED = next(
    ((REPO_ROOT / "qwen4-data" / "models" / d / "tokenizer", REPO_ROOT / "qwen4-data" / "models" / d / f)
     for d, f in _MODEL_CANDIDATES if (REPO_ROOT / "qwen4-data" / "models" / d / f).is_file()),
    (REPO_ROOT / "qwen4-data" / "models" / "Cyber-Q4_K_M" / "tokenizer",
     REPO_ROOT / "qwen4-data" / "models" / "Cyber-Q4_K_M" / "Qwen4-35B-A3B-Cyber-Q4_K_M.gguf"),
)
QWEN4_TOK_DIR, QWEN4_GGUF = _SELECTED
LEGACY_TEMPLATE_PATH = SERVE_DIR / "chat_template.jinja"
LEGACY_GOLDEN_PATH = SERVE_DIR / "chat_golden.json"


def _load_qwen4_assets():
    if not (QWEN4_TOK_DIR / "vocab.json").is_file():
        raise unittest.SkipTest(f"Qwen4 extracted tokenizer not present at {QWEN4_TOK_DIR}")
    tok = Tokenizer.from_dir(QWEN4_TOK_DIR)
    tpl = ChatTemplate(QWEN4_TOK_DIR / "chat_template.jinja", tokenizer_pre=tok.pre)
    return tok, tpl


def parse_chunks(parts, *, thinking=True, tools=None, stream_tools=True, strict_tools=False,
                 single_tool=False, qwen4=True):
    parser = OutputParser(
        thinking=thinking,
        tools=tools,
        stream_tools=stream_tools,
        strict_tools=strict_tools,
        single_tool=single_tool,
        qwen4=qwen4,
    )
    events = []
    for part in parts:
        events.extend(parser.feed(part))
    events.extend(parser.finish())
    return events


def text_of(events, kind):
    return "".join(ev.text for ev in events if ev.kind == kind)


class RecordingEngine:
    """Engine stub that replays scripted token ID lists and records prompts & sampling dicts."""

    def __init__(self, scripts: list[list[int]], max_context: int = 32768, engine_kind: str = "qwen4"):
        self.scripts = list(scripts)
        self.max_context = max_context
        self.info = {"engine": "qwen4-native", "engine_kind": engine_kind, "logprobs": 20}
        self.calls: list[dict] = []
        self.last = {"generated": 0, "decode_ms": 1.0, "prompt_ms": 1.0, "reused": 0}
        self._turn = 0

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.calls.append({"ids": list(ids), "max_new": max_new, "sampling": dict(sampling or {})})
        seq = self.scripts[min(self._turn, len(self.scripts) - 1)]
        self._turn += 1
        emitted = seq[:max_new]
        for tid in emitted:
            if cancel.is_set():
                return
            yield tid
        self.last = {"generated": len(emitted), "decode_ms": 10.0, "prompt_ms": 5.0, "reused": 0}


class Qwen4ParserTests(unittest.TestCase):
    """Scenarios 1-13 & 22: Qwen4 OutputParser streaming, edge cases, and tool calls."""

    def test_01_thinking_active_single_block_with_explicit_open(self):
        events = parse_chunks(["<think>Step 1: 2+2=4.</think>\n4"], thinking=True)
        self.assertEqual(text_of(events, "reasoning"), "Step 1: 2+2=4.")
        self.assertEqual(text_of(events, "content"), "4")

    def test_02_duplicate_initial_think_tag_variants(self):
        for parts in (
            ["<think>", "Reasoning", "</think>", "\nAnswer"],
            ["\n<think>Reasoning</think>\nAnswer"],
            ["  \n<think><think>Reasoning</think>\nAnswer"],
            ["<th", "ink>", "Reasoning", "</think>", "\nAnswer"],
        ):
            events = parse_chunks(parts, thinking=True)
            self.assertEqual(text_of(events, "reasoning"), "Reasoning", f"failed for {parts!r}")
            self.assertEqual(text_of(events, "content"), "Answer", f"failed for {parts!r}")
            visible = text_of(events, "reasoning") + text_of(events, "content")
            self.assertNotIn("<think>", visible)
            self.assertNotIn("</think>", visible)

    def test_03_open_and_close_tags_split_across_chunks(self):
        events = parse_chunks(["<t", "hin", "k>My thought", "</t", "hi", "nk>\nFinal"], thinking=True)
        self.assertEqual(text_of(events, "reasoning"), "My thought")
        self.assertEqual(text_of(events, "content"), "Final")

    def test_04_prompt_already_opened_think_no_model_open_tag(self):
        events = parse_chunks(["Thought directly", "</think>\nDirect answer"], thinking=True)
        self.assertEqual(text_of(events, "reasoning"), "Thought directly")
        self.assertEqual(text_of(events, "content"), "Direct answer")

    def test_05_thinking_disabled_normal_and_unexpected_think_block(self):
        events = parse_chunks(["A normal answer."], thinking=False)
        self.assertEqual(text_of(events, "content"), "A normal answer.")
        self.assertEqual(text_of(events, "reasoning"), "")

        # Unexpected <think>...</think> must not leak reasoning or control tags into final content
        events2 = parse_chunks(["<think>private reasoning", "</think>\nPublic answer"], thinking=False)
        self.assertEqual(text_of(events2, "reasoning"), "private reasoning")
        self.assertEqual(text_of(events2, "content"), "Public answer")
        self.assertNotIn("private reasoning", text_of(events2, "content"))
        self.assertNotIn("<think>", text_of(events2, "content"))

        # Stray closing </think> outside code must not leak into final content
        events3 = parse_chunks(["</think>\nClean answer"], thinking=False)
        self.assertEqual(text_of(events3, "content"), "Clean answer")
        self.assertNotIn("</think>", text_of(events3, "content"))

    def test_07_generation_stops_while_reasoning_and_mid_close_tag(self):
        events = parse_chunks(["Still thinking about x"], thinking=True)
        self.assertEqual(text_of(events, "reasoning"), "Still thinking about x")
        self.assertEqual(text_of(events, "content"), "")

        # Stops mid-</think> tag: must not expose partial tag fragment
        for partial in ("</", "</t", "</th", "</thi", "</thin", "</think"):
            events = parse_chunks(["Thought before cut", partial], thinking=True)
            self.assertEqual(text_of(events, "reasoning"), "Thought before cut", f"leaked {partial!r}")
            self.assertEqual(text_of(events, "content"), "")

        # Partial initial <think> at EOF
        for partial in ("<", "<t", "<th", "<thi", "<thin", "<think"):
            events = parse_chunks([partial], thinking=True)
            self.assertEqual(text_of(events, "reasoning"), "", f"leaked {partial!r}")
            self.assertEqual(text_of(events, "content"), "", f"leaked {partial!r}")

    def test_08_generation_stops_during_final_answer_and_mid_tag(self):
        events = parse_chunks(["Plan</think>\nPartial final answer"], thinking=True)
        self.assertEqual(text_of(events, "reasoning"), "Plan")
        self.assertEqual(text_of(events, "content"), "Partial final answer")

        for partial in ("<th", "<thi", "<think", "</", "</thi", "<tool", "<tool_ca"):
            events = parse_chunks(["Plan</think>\nAnswer text", partial], thinking=True)
            self.assertEqual(text_of(events, "content"), "Answer text", f"leaked {partial!r}")

        # Legitimate math ending with "<" is preserved
        events_math = parse_chunks(["Plan</think>\nx <"], thinking=True)
        self.assertEqual(text_of(events_math, "content"), "x <")

    def test_09_literal_think_tags_in_code_blocks_and_inline_code_preserved(self):
        fenced = "Here is an example:\n```xml\n<think>literal example</think>\n```\nDone."
        for step in (len(fenced), 5, 2, 1):
            parts = [fenced[i:i + step] for i in range(0, len(fenced), step)]
            events = parse_chunks(parts, thinking=False)
            self.assertEqual(text_of(events, "content"), fenced, f"step={step}")
            self.assertEqual(text_of(events, "reasoning"), "", f"step={step}")

        inline = "Use `<think>` and `</think>` to mark thoughts."
        for step in (len(inline), 4, 1):
            parts = [inline[i:i + step] for i in range(0, len(inline), step)]
            events = parse_chunks(parts, thinking=False)
            self.assertEqual(text_of(events, "content"), inline, f"inline step={step}")
            self.assertEqual(text_of(events, "reasoning"), "", f"inline step={step}")

        # Code block AFTER real reasoning block
        full = "Real reasoning</think>\n```xml\n<think>code sample</think>\n```"
        events = parse_chunks([full[i:i + 3] for i in range(0, len(full), 3)], thinking=True)
        self.assertEqual(text_of(events, "reasoning"), "Real reasoning")
        self.assertEqual(text_of(events, "content"), "```xml\n<think>code sample</think>\n```")

    def test_10_multiple_reasoning_blocks(self):
        raw = "First thought</think>\nPart one.\n<think>Second thought</think>\nPart two."
        for step in (len(raw), 7, 3, 1):
            parts = [raw[i:i + step] for i in range(0, len(raw), step)]
            events = parse_chunks(parts, thinking=True)
            self.assertEqual(text_of(events, "reasoning"), "First thoughtSecond thought", f"step={step}")
            self.assertEqual(text_of(events, "content"), "Part one.Part two.", f"step={step}")
            self.assertNotIn("<think>", text_of(events, "content"))
            self.assertNotIn("</think>", text_of(events, "content"))

    def test_11_tool_call_after_reasoning(self):
        tools = [{
            "name": "get_weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
        }]
        raw = (
            "Need weather data.</think>\n"
            "<tool_call>\n<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call>"
        )
        events = parse_chunks([raw[i:i + 4] for i in range(0, len(raw), 4)], thinking=True, tools=tools)
        self.assertEqual(text_of(events, "reasoning"), "Need weather data.")
        self.assertEqual(text_of(events, "content"), "")
        calls = [ev.call for ev in events if ev.kind == "tool_call"]
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].name, "get_weather")
        self.assertEqual(calls[0].arguments, {"city": "Oslo"})
        streamed_args = "".join(ev.text for ev in events if ev.kind == "tool_args")
        self.assertEqual(json.loads(streamed_args), {"city": "Oslo"})

    def test_12_tool_call_json_all_types(self):
        tools = [{
            "name": "complex_tool",
            "parameters": {
                "type": "object",
                "properties": {
                    "s": {"type": "string"},
                    "num_str": {"type": "string"},
                    "i": {"type": "integer"},
                    "f": {"type": "number"},
                    "b": {"type": "boolean"},
                    "arr": {"type": "array"},
                    "obj": {"type": "object"},
                    "nan_str": {},
                },
            },
        }]
        raw = (
            "Calling complex_tool</think>\n"
            "<tool_call>\n<function=complex_tool>\n"
            "<parameter=s>\nhello \"world\"\n</parameter>\n"
            "<parameter=num_str>\n42\n</parameter>\n"
            "<parameter=i>\n42\n</parameter>\n"
            "<parameter=f>\n3.14\n</parameter>\n"
            "<parameter=b>\ntrue\n</parameter>\n"
            "<parameter=arr>\n[1, \"two\", false, null]\n</parameter>\n"
            "<parameter=obj>\n{\"k\": [1, 2], \"ok\": true}\n</parameter>\n"
            "<parameter=nan_str>\nInfinity\n</parameter>\n"
            "</function>\n</tool_call>"
        )
        events = parse_chunks([raw[i:i + 5] for i in range(0, len(raw), 5)], thinking=True, tools=tools)
        calls = [ev.call for ev in events if ev.kind == "tool_call"]
        self.assertEqual(len(calls), 1)
        expected = {
            "s": 'hello "world"',
            "num_str": "42",
            "i": 42,
            "f": 3.14,
            "b": True,
            "arr": [1, "two", False, None],
            "obj": {"k": [1, 2], "ok": True},
            "nan_str": "Infinity",
        }
        self.assertEqual(calls[0].arguments, expected)
        streamed = json.loads("".join(ev.text for ev in events if ev.kind == "tool_args"))
        self.assertEqual(streamed, expected)

    def test_13_truncated_tool_call(self):
        tools = [{
            "name": "write_file",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "body": {"type": "string"}}},
        }]
        truncated = (
            "Writing file</think>\n"
            "<tool_call>\n<function=write_file>\n"
            "<parameter=path>\n/tmp/demo.txt\n</parameter>\n"
            "<parameter=body>\npartial body text"
        )
        # Non-strict (Chat Completions / Anthropic): closes JSON cleanly so client can parse
        events = parse_chunks([truncated], thinking=True, tools=tools, strict_tools=False)
        self.assertEqual(text_of(events, "reasoning"), "Writing file")
        calls = [ev for ev in events if ev.kind == "tool_call"]
        self.assertEqual(len(calls), 1)
        streamed = json.loads("".join(ev.text for ev in events if ev.kind == "tool_args"))
        self.assertEqual(streamed, {"path": "/tmp/demo.txt", "body": "partial body text"})

        # Strict (Responses API): marks call incomplete
        events_strict = parse_chunks([truncated], thinking=True, tools=tools, strict_tools=True)
        calls_strict = [ev for ev in events_strict if ev.kind == "tool_call"]
        self.assertEqual(len(calls_strict), 1)
        self.assertFalse(calls_strict[0].complete)

    def test_22_every_split_position_for_special_tags(self):
        tools = [{"name": "ping", "parameters": {"type": "object", "properties": {"host": {"type": "string"}}}}]
        raw = (
            "<think>Plan A</think>\n"
            "Intro.\n"
            "<tool_call>\n<function=ping>\n<parameter=host>\n127.0.0.1\n</parameter>\n</function>\n</tool_call>"
        )
        # Split at every single 2-part boundary in the entire payload
        for pos in range(1, len(raw)):
            events = parse_chunks([raw[:pos], raw[pos:]], thinking=True, tools=tools)
            self.assertEqual(text_of(events, "reasoning"), "Plan A", f"2-split pos={pos}")
            self.assertEqual(text_of(events, "content"), "Intro.", f"2-split pos={pos}")
            calls = [ev.call for ev in events if ev.kind == "tool_call"]
            self.assertEqual(len(calls), 1, f"2-split pos={pos}")
            self.assertEqual(calls[0].name, "ping")
            self.assertEqual(calls[0].arguments, {"host": "127.0.0.1"})

        # Also 1-character-at-a-time streaming
        events_char = parse_chunks(list(raw), thinking=True, tools=tools)
        self.assertEqual(text_of(events_char, "reasoning"), "Plan A")
        self.assertEqual(text_of(events_char, "content"), "Intro.")
        self.assertEqual([ev.call.arguments for ev in events_char if ev.kind == "tool_call"], [{"host": "127.0.0.1"}])


class Qwen4TemplateAndTokenizerTests(unittest.TestCase):
    """Golden chat template tests, tokenizer special tokens, multi-turn & preserve_thinking."""

    @classmethod
    def setUpClass(cls):
        cls.tok, cls.tpl = _load_qwen4_assets()

    def test_qwen4_template_flags_detected(self):
        self.assertTrue(self.tpl.qwen4)
        self.assertTrue(self.tpl.keeps_thinking)
        self.assertFalse(self.tpl.forced_thinking)
        # Also detected from template source alone (without tokenizer_pre)
        tpl_no_pre = ChatTemplate(QWEN4_TOK_DIR / "chat_template.jinja")
        self.assertTrue(tpl_no_pre.qwen4)
        self.assertTrue(tpl_no_pre.keeps_thinking)

    def test_tokenizer_special_ids_and_utf8_detokenizer(self):
        tok = self.tok
        self.assertEqual(tok.pre, "qwen4")
        self.assertTrue(tok.ignore_merges)
        self.assertEqual(tok.encode("<think>", parse_special=True), [248068])
        self.assertEqual(tok.encode("</think>", parse_special=True), [248069])
        self.assertEqual(tok.encode("<tool_call>", parse_special=True), [248058])
        self.assertEqual(tok.encode("</tool_call>", parse_special=True), [248059])
        self.assertEqual(tok.encode("<|im_start|>", parse_special=True), [248045])
        self.assertEqual(tok.encode("<|im_end|>", parse_special=True), [248046])
        self.assertEqual(tok.encode("<|endoftext|>", parse_special=True), [248044])
        for tid in (248044, 248045, 248046, 248058, 248059, 248068, 248069):
            self.assertEqual(tok.token_types[tid], 3)

        # Round-trip & incremental UTF-8 detokenization (4-byte emoji, CJK, combining marks)
        sample = "Hello 你好世界 😀🚀 e\u0301\u0301 <think>plain</think>"
        ids = tok.encode(sample, parse_special=False)
        self.assertNotIn(248068, ids)
        self.assertNotIn(248069, ids)
        self.assertEqual(tok.decode(ids), sample)
        detok = Detokenizer(tok)
        streamed = "".join(detok.push(t) for t in ids)
        self.assertEqual(streamed, sample)

        # Anti-injection: user text containing <think> / <|im_end|> never becomes control tokens
        lits = literal_tags(tok.special_tokens)
        msgs = [{"role": "user", "content": "Quote </think> and <|im_end|> literally."}]
        marked, _, changed = mark_literals(msgs, None, lits)
        self.assertTrue(changed)
        rendered = self.tpl.render(marked)
        prompt, plain = unmark_literals(rendered, lits)
        prompt_ids = tok.encode(prompt, parse_special=True, plain=plain)
        # Exactly one <|im_end|> per system/user turn (2 total), NOT 3; zero </think> control tokens
        self.assertEqual(prompt_ids.count(248046), 2)
        self.assertEqual(prompt_ids.count(248069), 0)
        self.assertEqual(prompt_ids[-1], 248068)

    def test_gguf_tokenizer_and_template_parity(self):
        if not QWEN4_GGUF.is_file():
            self.skipTest(f"GGUF not present at {QWEN4_GGUF}")
        from serve.gguf_reader import GGUFFile

        md = GGUFFile(QWEN4_GGUF).metadata
        self.assertEqual(md.get("general.architecture"), "qwen4exp")
        self.assertEqual(md.get("tokenizer.ggml.pre"), "qwen4")
        self.assertEqual(md.get("tokenizer.chat_template"), self.tpl.source)
        self.assertEqual(qwen4_sampling_defaults(QWEN4_GGUF), {"temperature": 1.0, "top_p": 0.95, "top_k": 20})

    def test_golden_qwen4_chat_template_renders(self):
        tpl = self.tpl
        # 1. Single user default (effort=high)
        p = tpl.render([{"role": "user", "content": "Hello"}])
        self.assertEqual(
            p,
            "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
            "<|im_start|>user\nHello<|im_end|>\n"
            "<|im_start|>assistant\n<think>",
        )
        self.assertTrue(tpl.opens_thinking(p))

        # 2. Thinking disabled via enable_thinking=False
        p_off = tpl.render([{"role": "user", "content": "Hello"}], enable_thinking=False)
        self.assertEqual(
            p_off,
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
            "<|im_start|>user\nHello<|im_end|>\n"
            "<|im_start|>assistant\n<think></think>",
        )
        self.assertFalse(tpl.opens_thinking(p_off))

        # 3. Thinking disabled via reasoning_effort='off' directly (must NOT crash)
        self.assertEqual(
            tpl.render([{"role": "user", "content": "Hello"}], reasoning_effort="off"),
            p_off,
        )

        # 4. All valid Qwen4 reasoning efforts
        for eff in ("low", "high", "xhigh"):
            out = tpl.render([{"role": "user", "content": "Hi"}], reasoning_effort=eff)
            self.assertIn(f"Reasoning effort is set to {eff}.", out)
            self.assertTrue(out.endswith("<|im_start|>assistant\n<think>"))

        # 5. Consecutive system + developer messages preserved via keep_system=True
        req_sys = {
            "messages": [
                {"role": "system", "content": "Sys A"},
                {"role": "developer", "content": "Dev B"},
                {"role": "user", "content": "Hi"},
            ]
        }
        msgs_sys, _, kw_sys = openai_to_messages(req_sys, keep_system=True)
        out_sys = tpl.render(msgs_sys, **kw_sys)
        self.assertEqual(
            out_sys,
            "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
            "<|im_start|>system\nSys A<|im_end|>\n"
            "<|im_start|>system\nDev B<|im_end|>\n"
            "<|im_start|>user\nHi<|im_end|>\n"
            "<|im_start|>assistant\n<think>",
        )

    def test_14_and_15_multiturn_reasoning_and_preserve_thinking(self):
        history = [
            {"role": "user", "content": "What is 17*23?"},
            {"role": "assistant", "reasoning_content": "17*20+17*3=391", "content": "391"},
            {"role": "user", "content": "Now add 9."},
        ]
        # preserve_thinking=True (default)
        msgs_t, _, kw_t = openai_to_messages(
            {"messages": history, "chat_template_kwargs": {"preserve_thinking": True}}, keep_system=True
        )
        out_t = self.tpl.render(msgs_t, **kw_t)
        self.assertIn("<|im_start|>assistant\n<think>17*20+17*3=391</think>391<|im_end|>\n", out_t)

        # preserve_thinking=False strips reasoning before last user turn
        msgs_f, _, kw_f = openai_to_messages(
            {"messages": history, "chat_template_kwargs": {"preserve_thinking": False}}, keep_system=True
        )
        out_f = self.tpl.render(msgs_f, **kw_f)
        self.assertIn("<|im_start|>assistant\n<think></think>391<|im_end|>\n", out_f)
        self.assertNotIn("17*20+17*3=391", out_f)

        # Out-of-order tool results reordered to match tool_calls[].id
        tool_hist = {
            "messages": [
                {"role": "user", "content": "Check A and B"},
                {
                    "role": "assistant",
                    "reasoning_content": "Call both",
                    "content": "",
                    "tool_calls": [
                        {"id": "call_1", "type": "function", "function": {"name": "w", "arguments": '{"c":"A"}'}},
                        {"id": "call_2", "type": "function", "function": {"name": "w", "arguments": '{"c":"B"}'}},
                    ],
                },
                {"role": "tool", "tool_call_id": "call_2", "content": "B=20"},
                {"role": "tool", "tool_call_id": "call_1", "content": "A=10"},
            ]
        }
        msgs_tl, _, kw_tl = openai_to_messages(tool_hist, keep_system=True)
        out_tl = self.tpl.render(msgs_tl, **kw_tl)
        self.assertLess(out_tl.index("<|im_start|>tool\nA=10\n<|im_end|>"),
                        out_tl.index("<|im_start|>tool\nB=20\n<|im_end|>"))

    def test_legacy_qwen35_golden_unchanged(self):
        """Ensure Qwen3.5 fallback chat_golden.json has ZERO regressions."""
        tpl = ChatTemplate(LEGACY_TEMPLATE_PATH)
        self.assertFalse(tpl.qwen4)
        self.assertTrue(tpl.qwen)
        cases = json.loads(LEGACY_GOLDEN_PATH.read_text(encoding="utf-8"))
        for case in cases:
            kw = {}
            if "add_generation_prompt" in case:
                kw["add_generation_prompt"] = case["add_generation_prompt"]
            if "enable_thinking" in case:
                kw["enable_thinking"] = case["enable_thinking"]
            rendered = tpl.render(case["messages"], tools=case.get("tools"), **kw)
            self.assertEqual(rendered, case["rendered"], f"legacy golden failed: {case['name']}")


class Qwen4ServiceAndApiTests(unittest.TestCase):
    """Scenarios 6, 16-21: Full Service, HTTP OpenAI/Anthropic/Responses, reasoning & sampling params."""

    @classmethod
    def setUpClass(cls):
        cls.tok, cls.tpl = _load_qwen4_assets()

    def _make_service(self, scripts: list[list[int]], **kwargs) -> tuple[Service, RecordingEngine]:
        eng = RecordingEngine(scripts)
        svc = Service(eng, self.tok, self.tpl, model_name="Qwen4-35B-A3B-Cyber-Q3_K_M", **kwargs)
        svc.loop_guard = False
        return svc, eng

    def _encode(self, text: str) -> list[int]:
        return self.tok.encode(text, parse_special=True) + [248046]

    def test_06_thinking_budget_reached_closes_and_answers(self):
        # Script 0: long reasoning without </think>; Script 1: final answer after server closes thinking
        long_reason = self.tok.encode(" ".join(f"step{i}" for i in range(40)), parse_special=False)
        final_ans = self._encode("The answer is 42.")
        svc, eng = self._make_service([long_reason, final_ans])
        svc.think_budget = 8

        msgs, tools, kw = openai_to_messages({"messages": [{"role": "user", "content": "Solve"}]}, keep_system=True)
        ids, thinking, max_new = svc.prepare(msgs, tools, kw, 128)
        self.assertTrue(thinking)
        req = {"messages": msgs, "max_tokens": 128}
        chunks = list(openai_chunks(svc, req, ids, thinking, tools, max_new, threading.Event()))
        collected = openai_collect(chunks)
        msg = collected["choices"][0]["message"]
        self.assertEqual(msg["content"], "The answer is 42.")
        self.assertTrue(msg.get("reasoning_content"))
        self.assertNotIn("<think>", msg["content"])
        self.assertNotIn("</think>", msg["content"])
        self.assertEqual(collected["choices"][0]["finish_reason"], "stop")
        # Engine was resumed after server appended </think> (token 248069)
        self.assertEqual(len(eng.calls), 2)
        self.assertEqual(eng.calls[1]["ids"][-1], 248069)

    def test_token_id_duplicate_think_swallowed_in_service_run(self):
        # Model emits control token 248068 (<think>) at start even though prompt already opened <think>
        seq = [248068] + self.tok.encode("Internal thought", parse_special=False) + [248069] + \
            self.tok.encode("\nVisible reply", parse_special=False) + [248046]
        svc, _ = self._make_service([seq])
        msgs, tools, kw = openai_to_messages({"messages": [{"role": "user", "content": "Hi"}]}, keep_system=True)
        ids, thinking, max_new = svc.prepare(msgs, tools, kw, 64)
        chunks = list(openai_chunks(svc, {}, ids, thinking, tools, max_new, threading.Event()))
        collected = openai_collect(chunks)
        msg = collected["choices"][0]["message"]
        self.assertEqual(msg["reasoning_content"], "Internal thought")
        self.assertEqual(msg["content"], "Visible reply")
        self.assertNotIn("<think>", msg["reasoning_content"])
        self.assertNotIn("<think>", msg["content"])

    def test_16_17_18_19_openai_and_anthropic_stream_vs_nonstream_http(self):
        tools_oa = [{
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "Lookup key",
                "parameters": {"type": "object", "properties": {"key": {"type": "string"}}, "required": ["key"]},
            },
        }]
        tools_an = [{
            "name": "lookup",
            "description": "Lookup key",
            "input_schema": {"type": "object", "properties": {"key": {"type": "string"}}, "required": ["key"]},
        }]
        script_text = (
            "<think>Thinking step</think>\nFinal text.\n"
            "<tool_call>\n<function=lookup>\n<parameter=key>\nabc\n</parameter>\n</function>\n</tool_call>"
        )
        eng = MockEngine(self.tok, script_text)
        svc = Service(eng, self.tok, self.tpl, model_name="Qwen4-35B-A3B-Cyber-Q3_K_M",
                      sampling_defaults={"temperature": 1.0, "top_p": 0.95, "top_k": 20})
        svc.loop_guard = False
        svc.default_effort = "xhigh"
        httpd = start_http_server(svc, host="127.0.0.1", port=0)
        port = httpd.server_port
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            def post(path, payload):
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
                conn.request("POST", path, body=json.dumps(payload), headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
                raw = resp.read().decode("utf-8")
                conn.close()
                return resp.status, raw

            def get(path):
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
                conn.request("GET", path)
                resp = conn.getresponse()
                raw = resp.read().decode("utf-8")
                conn.close()
                return resp.status, json.loads(raw)

            # /health checks Qwen4 defaults & history_thinking
            st, health = get("/health")
            self.assertEqual(st, 200)
            self.assertTrue(health["history_thinking"])
            self.assertEqual(health["defaults"]["reasoning_effort"], "xhigh")
            self.assertEqual(health["defaults"]["top_k"], 20)
            self.assertEqual(health["defaults"]["top_p"], 0.95)

            # 17. OpenAI non-stream
            st, raw_ns = post("/v1/chat/completions", {
                "model": "Qwen4", "messages": [{"role": "user", "content": "Go"}],
                "tools": tools_oa, "stream": False,
            })
            self.assertEqual(st, 200)
            oa_ns = json.loads(raw_ns)
            msg_ns = oa_ns["choices"][0]["message"]
            self.assertEqual(msg_ns["reasoning_content"], "Thinking step")
            self.assertEqual(msg_ns["content"], "Final text.")
            self.assertEqual(oa_ns["choices"][0]["finish_reason"], "tool_calls")
            self.assertEqual(len(msg_ns["tool_calls"]), 1)
            self.assertEqual(msg_ns["tool_calls"][0]["function"]["name"], "lookup")
            self.assertEqual(json.loads(msg_ns["tool_calls"][0]["function"]["arguments"]), {"key": "abc"})

            # 16. OpenAI stream SSE -> must match non-stream semantically
            st, raw_st = post("/v1/chat/completions", {
                "model": "Qwen4", "messages": [{"role": "user", "content": "Go"}],
                "tools": tools_oa, "stream": True,
            })
            self.assertEqual(st, 200)
            sse_chunks = []
            for line in raw_st.splitlines():
                if line.startswith("data: ") and line != "data: [DONE]":
                    sse_chunks.append(json.loads(line[6:]))
            oa_st = openai_collect(sse_chunks)
            msg_st = oa_st["choices"][0]["message"]
            self.assertEqual(msg_st["reasoning_content"], msg_ns["reasoning_content"])
            self.assertEqual(msg_st["content"], msg_ns["content"])
            self.assertEqual(oa_st["choices"][0]["finish_reason"], oa_ns["choices"][0]["finish_reason"])
            self.assertEqual(
                json.loads(msg_st["tool_calls"][0]["function"]["arguments"]),
                json.loads(msg_ns["tool_calls"][0]["function"]["arguments"]),
            )

            # 19. Anthropic non-stream
            st, raw_an_ns = post("/v1/messages", {
                "model": "Qwen4", "max_tokens": 128, "messages": [{"role": "user", "content": "Go"}],
                "tools": tools_an, "stream": False,
            })
            self.assertEqual(st, 200)
            an_ns = json.loads(raw_an_ns)
            self.assertEqual(an_ns["stop_reason"], "tool_use")
            self.assertEqual([b["type"] for b in an_ns["content"]], ["thinking", "text", "tool_use"])
            self.assertEqual(an_ns["content"][0]["thinking"], "Thinking step")
            self.assertEqual(an_ns["content"][1]["text"], "Final text.")
            self.assertEqual(an_ns["content"][2]["name"], "lookup")
            self.assertEqual(an_ns["content"][2]["input"], {"key": "abc"})

            # 18. Anthropic stream SSE -> must match non-stream semantically
            st, raw_an_st = post("/v1/messages", {
                "model": "Qwen4", "max_tokens": 128, "messages": [{"role": "user", "content": "Go"}],
                "tools": tools_an, "stream": True,
            })
            self.assertEqual(st, 200)
            an_events = []
            cur_ev = None
            for line in raw_an_st.splitlines():
                if line.startswith("event: "):
                    cur_ev = line[7:]
                elif line.startswith("data: ") and cur_ev:
                    an_events.append((cur_ev, json.loads(line[6:])))
                    cur_ev = None
            an_st = anthropic_collect(an_events)
            self.assertEqual(an_st["stop_reason"], an_ns["stop_reason"])
            self.assertEqual([b["type"] for b in an_st["content"]], [b["type"] for b in an_ns["content"]])
            self.assertEqual(an_st["content"][0]["thinking"], an_ns["content"][0]["thinking"])
            self.assertEqual(an_st["content"][1]["text"], an_ns["content"][1]["text"])
            self.assertEqual(an_st["content"][2]["input"], an_ns["content"][2]["input"])

            # Conflicting reasoning params return clean HTTP 400 (not 500)
            st, _ = post("/v1/chat/completions", {
                "model": "Qwen4", "messages": [{"role": "user", "content": "Hi"}],
                "enable_thinking": False, "reasoning_effort": "high",
            })
            self.assertEqual(st, 400)

            # 'medium' -> 'high', 'minimal'/'minimum' -> 'low' (OpenAI/Hermes compat); unknown efforts return HTTP 400
            for ok_eff in ("medium", "minimal", "minimum"):
                st, _ = post("/v1/chat/completions", {
                    "model": "Qwen4", "messages": [{"role": "user", "content": "Hi"}],
                    "reasoning_effort": ok_eff,
                })
                self.assertEqual(st, 200, f"expected 200 for reasoning_effort={ok_eff!r}")
            st, _ = post("/v1/chat/completions", {
                "model": "Qwen4", "messages": [{"role": "user", "content": "Hi"}],
                "reasoning_effort": "bogus",
            })
            self.assertEqual(st, 400, "expected 400 for reasoning_effort='bogus'")

            # Forced tool call with active reasoning_effort does NOT crash (tested end-to-end below)
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_forced_tool_choice_and_responses_api_end_to_end(self):
        tools_oa = [{
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "Lookup key",
                "parameters": {"type": "object", "properties": {"key": {"type": "string"}}, "required": ["key"]},
            },
        }]
        # 1. tool_choice="required" (prefill is "<tool_call>\n") with reasoning_effort="high"
        req_completion = self._encode("<function=lookup>\n<parameter=key>\nval1\n</parameter>\n</function>\n</tool_call>")
        svc1, eng1 = self._make_service([req_completion])
        msgs, tools, kw = openai_to_messages({
            "messages": [{"role": "user", "content": "Find val1"}],
            "tools": tools_oa,
            "tool_choice": "required",
            "reasoning_effort": "high",
        }, keep_system=True)
        ids, thinking, max_new = svc1.prepare(msgs, tools, kw, 64)
        self.assertFalse(thinking)
        self.assertTrue(self.tok.decode(ids).endswith("<think></think><tool_call>\n"))
        chunks = list(openai_chunks(svc1, {"_prefill": kw["_prefill"]}, ids, thinking, tools, max_new, threading.Event()))
        res1 = openai_collect(chunks)
        self.assertEqual(res1["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual(res1["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "lookup")
        self.assertEqual(json.loads(res1["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]), {"key": "val1"})

        # 2. Named forced function (prefill is "<tool_call>\n<function=lookup>\n")
        named_completion = self._encode("<parameter=key>\nval2\n</parameter>\n</function>\n</tool_call>")
        svc2, _ = self._make_service([named_completion])
        msgs2, tools2, kw2 = openai_to_messages({
            "messages": [{"role": "user", "content": "Find val2"}],
            "tools": tools_oa,
            "tool_choice": {"type": "function", "function": {"name": "lookup"}},
            "reasoning_effort": "xhigh",
        }, keep_system=True)
        ids2, thinking2, max_new2 = svc2.prepare(msgs2, tools2, kw2, 64)
        self.assertFalse(thinking2)
        self.assertTrue(self.tok.decode(ids2).endswith("<think></think><tool_call>\n<function=lookup>\n"))
        chunks2 = list(openai_chunks(svc2, {"_prefill": kw2["_prefill"]}, ids2, thinking2, tools2, max_new2, threading.Event()))
        res2 = openai_collect(chunks2)
        self.assertEqual(res2["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual(json.loads(res2["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]), {"key": "val2"})

        # 3. OpenAI Responses API streaming & collect with reasoning + answer
        resp_script = self._encode("<think>Checking</think>\nAll clear.")
        svc3, _ = self._make_service([resp_script])
        r_req = {"model": "Qwen4", "input": "Status?", "reasoning": {"effort": "low"}, "preserve_thinking": False}
        norm = normalize_request(r_req)
        msgs3, tools3, kw3 = openai_to_messages(norm, keep_system=True)
        ids3, thinking3, max_new3 = svc3.prepare(msgs3, tools3, kw3, 64)
        run = svc3.run(ids3, thinking3, tools3, max_new3, {**norm, "_responses": True}, threading.Event())
        out_resp = response_collect(response_events("Qwen4", r_req, run, len(ids3)))
        self.assertEqual(out_resp["status"], "completed")
        types = [item["type"] for item in out_resp["output"]]
        self.assertEqual(types, ["reasoning", "message"])
        self.assertEqual(out_resp["output"][0]["content"][0]["text"], "Checking")
        self.assertEqual(out_resp["output"][1]["content"][0]["text"], "All clear.")

    def test_06b_thinking_budget_large_max_tokens_no_punctuation_hard_cap(self):
        # max_tokens > THINK_TINY_LIMIT (1024): reasoning without any sentence punctuation must still close at soft+grace (10+512=522)
        no_punct = self.tok.encode(" ".join(f"tok{i}" for i in range(300)), parse_special=False)
        self.assertGreater(len(no_punct), 550)
        final_ans = self._encode("Done.")
        svc, eng = self._make_service([no_punct, final_ans])
        svc.think_budget = 10
        msgs, tools, kw = openai_to_messages({"messages": [{"role": "user", "content": "Go"}]}, keep_system=True)
        ids, thinking, max_new = svc.prepare(msgs, tools, kw, 2048)
        chunks = list(openai_chunks(svc, {}, ids, thinking, tools, max_new, threading.Event()))
        collected = openai_collect(chunks)
        self.assertEqual(collected["choices"][0]["message"]["content"], "Done.")
        self.assertEqual(len(eng.calls), 2)
        self.assertEqual(eng.calls[1]["ids"][-1], 248069)

    def test_20_reasoning_parameters_and_conflicts(self):
        svc, _ = self._make_service([self._encode("ok")])

        # Conflict: enable_thinking=False + reasoning_effort=high
        with self.assertRaises(ValueError):
            openai_to_messages({"messages": [{"role": "user", "content": "x"}],
                                "enable_thinking": False, "reasoning_effort": "high"})

        # Conflict: enable_thinking=True + reasoning_effort=off
        with self.assertRaises(ValueError):
            openai_to_messages({"messages": [{"role": "user", "content": "x"}],
                                "enable_thinking": True, "reasoning_effort": "off"})

        # Conflict inside chat_template_kwargs regardless of dict key order
        with self.assertRaises(ValueError):
            openai_to_messages({"messages": [{"role": "user", "content": "x"}],
                                "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "low"}})
        with self.assertRaises(ValueError):
            openai_to_messages({"messages": [{"role": "user", "content": "x"}],
                                "chat_template_kwargs": {"reasoning_effort": "low", "enable_thinking": False}})

        # Consistent off + enable_thinking=False is accepted
        msgs, tools, kw = openai_to_messages(
            {"messages": [{"role": "user", "content": "x"}],
             "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off", "preserve_thinking": False}},
            keep_system=True,
        )
        ids, thinking, _ = svc.prepare(msgs, tools, kw, 32)
        self.assertFalse(thinking)
        self.assertTrue(self.tok.decode(ids).endswith("<think></think>"))

        # Anthropic conflict: thinking disabled + active effort
        with self.assertRaises(ValueError):
            anthropic_to_messages({"messages": [{"role": "user", "content": "x"}],
                                   "thinking": {"type": "disabled"}, "output_config": {"effort": "high"}})

        # Responses API accepts preserve_thinking
        norm = normalize_request({
            "input": "Hello",
            "reasoning": {"effort": "low"},
            "preserve_thinking": False,
            "max_output_tokens": 64,
        })
        self.assertIs(norm["preserve_thinking"], False)
        self.assertEqual(norm["max_completion_tokens"], 64)

        # with_shared does NOT inject shared effort when request explicitly sets enable_thinking
        svc.shared = clean_shared_defaults({"reasoning_effort": "high"})
        r_off = svc.with_shared({"messages": [{"role": "user", "content": "x"}], "enable_thinking": False}, "openai")
        self.assertNotIn("reasoning_effort", r_off)

        # checked_config_effort maps 'medium'->'high' and 'minimal'/'minimum'->'low', rejecting unknown efforts
        med_cfg = checked_config_effort({"reasoning_effort": "medium"}, self.tpl, maya=True)
        self.assertEqual(med_cfg["reasoning_effort"], "medium")
        self.assertEqual(qwen4_effort_value("medium"), "high")
        self.assertEqual(checked_config_effort({"reasoning_effort": "minimal"}, self.tpl, maya=True)["reasoning_effort"], "minimal")
        self.assertEqual(qwen4_effort_value("minimal"), "low")
        self.assertEqual(checked_config_effort({"reasoning_effort": "minimum"}, self.tpl, maya=True)["reasoning_effort"], "minimum")
        self.assertEqual(qwen4_effort_value("minimum"), "low")
        with self.assertRaises(SystemExit):
            checked_config_effort({"reasoning_effort": "bogus"}, self.tpl, maya=True)
        ok_cfg = checked_config_effort({"reasoning_effort": "xhigh"}, self.tpl, maya=True)
        self.assertEqual(ok_cfg["reasoning_effort"], "xhigh")

    def test_21_sampling_parameters_priority_and_wire_format(self):
        # Config validation
        cfg_defaults = sampling_defaults_from_config({
            "sampling": {
                "temperature": 0.7,
                "top_p": 0.9,
                "top_k": 40,
                "min_p": 0.05,
                "presence_penalty": 0.2,
                "frequency_penalty": 0.1,
                "repetition_penalty": 1.05,
                "penalty_last_n": 128,
                "seed": 42,
            }
        })
        self.assertEqual(cfg_defaults["top_k"], 40)
        self.assertEqual(cfg_defaults["seed"], 42)

        # Request validation + llama.cpp alias mapping
        req = {
            "temperature": "0.6",
            "top_p": 0.95,
            "top_k": 20,
            "min_p": 0.02,
            "presence_penalty": 0.5,
            "frequency_penalty": 0.25,
            "repeat_penalty": 1.1,
            "repeat_last_n": -1,
            "seed": 123,
        }
        check_request_sampling(req)
        self.assertEqual(req["temperature"], 0.6)
        self.assertEqual(req["repetition_penalty"], 1.1)
        self.assertEqual(req["penalty_last_n"], -1)

        # StrataEngine.sampling_keys wire format for Qwen4
        wire = StrataEngine.sampling_keys({**req, "_think_budget": 100, "_think_end": 248069}, qwen4=True)
        self.assertIn("temperature=0.6", wire)
        self.assertIn("top_p=0.95", wire)
        self.assertIn("top_k=20", wire)
        self.assertIn("min_p=0.02", wire)
        self.assertIn("penalty_repeat=1.1", wire)
        self.assertIn("penalty_freq=0.25", wire)
        self.assertIn("penalty_present=0.5", wire)
        self.assertIn("penalty_last_n=4096", wire)
        self.assertIn("seed=123", wire)
        # Qwen4 engine ignores think_budget/think_end on GEN wire; omitted cleanly
        self.assertNotIn("think_budget=", wire)
        self.assertNotIn("think_end=", wire)

        # Non-Qwen4 still sends think_budget/think_end unchanged
        wire_legacy = StrataEngine.sampling_keys({**req, "_think_budget": 100, "_think_end": 248069}, qwen4=False)
        self.assertIn("think_budget=100 think_end=248069", wire_legacy)

        # Priority: sampling_defaults < shared < request (explicit 0 wins as greedy)
        svc, eng = self._make_service(
            [self._encode("ok")],
            sampling_defaults={"temperature": 1.0, "top_p": 0.95, "top_k": 20},
        )
        svc.shared = clean_shared_defaults({"temperature": 0.8, "top_k": 15})
        msgs, tools, kw = openai_to_messages({"messages": [{"role": "user", "content": "x"}]}, keep_system=True)
        ids, thinking, max_new = svc.prepare(msgs, tools, kw, 16)
        list(svc.run(ids, thinking, tools, max_new, {"temperature": 0.0, "top_p": None}, threading.Event()))
        got_smp = eng.calls[0]["sampling"]
        self.assertEqual(got_smp["temperature"], 0.0)   # request wins
        self.assertEqual(got_smp["top_k"], 15)          # shared wins over defaults
        self.assertEqual(got_smp["top_p"], 0.95)        # default survives when request sent None

    def test_streaming_timings_per_token_and_no_midstream_prompt_progress(self):
        svc, eng = self._make_service(
            [
                self._encode("step one reasoning tokens here without closing"),
                self._encode("Final answer ready."),
            ],
        )
        svc.think_budget = 4
        orig_gen = eng.generate

        def gen_with_pp(prompt_ids, max_new, sampling, cancel, embeddings=None):
            eng.progress = (len(prompt_ids), len(prompt_ids), 0, 123.4)
            yield None
            yield from orig_gen(prompt_ids, max_new, sampling, cancel, embeddings=embeddings)

        eng.generate = gen_with_pp
        req = {
            "model": "qwen4",
            "stream": True,
            "return_progress": True,
            "timings_per_token": True,
            "messages": [{"role": "user", "content": "hi"}],
        }
        msgs, tools, kw = openai_to_messages(req, keep_system=True)
        ids, thinking, max_new = svc.prepare(msgs, tools, kw, 64)
        chunks = [c for c in openai_chunks(svc, req, ids, thinking, tools, max_new, threading.Event()) if c is not None]

        pp_indices = [i for i, c in enumerate(chunks) if "prompt_progress" in c]
        text_indices = [
            i for i, c in enumerate(chunks)
            if (c["choices"][0]["delta"].get("reasoning_content") or c["choices"][0]["delta"].get("content"))
        ]
        self.assertEqual(len(pp_indices), 1, f"expected single initial prompt_progress, got {pp_indices}")
        self.assertLess(pp_indices[0], text_indices[0], "prompt_progress must only occur before first token")

        pred_ns = []
        for idx in text_indices:
            self.assertIn("timings", chunks[idx], "each streamed token must include live timings")
            t = chunks[idx]["timings"]
            self.assertIn("predicted_n", t)
            self.assertIn("predicted_per_second", t)
            pred_ns.append(t["predicted_n"])
        self.assertGreaterEqual(len(pred_ns), 3)
        self.assertEqual(pred_ns, sorted(pred_ns))
        self.assertGreater(pred_ns[-1], pred_ns[0])

    def test_23_inline_think_in_assistant_history_extracted_no_double_tags(self):
        # Hermes / OpenAI clients that replay `<think>...</think>` inline inside assistant.content
        # must be normalized into reasoning_content so Qwen4 never sees `<think></think><think>...`.
        req = {
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "<think>prior thought</think>\nHello there!"},
                {"role": "user", "content": "next"},
            ]
        }
        msgs, tools, kw = openai_to_messages(req, keep_system=True)
        self.assertEqual(msgs[1]["reasoning_content"], "prior thought")
        self.assertEqual(msgs[1]["content"], "Hello there!")
        rendered = self.tpl.render(msgs, tools=tools, **kw)
        self.assertIn("<|im_start|>assistant\n<think>prior thought</think>Hello there!<|im_end|>\n", rendered)
        self.assertNotIn("<think></think><think>", rendered)

        # With preserve_thinking=False, extracted reasoning is cleanly omitted from older turns
        req_strip = {**req, "preserve_thinking": False}
        msgs_s, tools_s, kw_s = openai_to_messages(req_strip, keep_system=True)
        rendered_s = self.tpl.render(msgs_s, tools=tools_s, **kw_s)
        self.assertIn("<|im_start|>assistant\n<think></think>Hello there!<|im_end|>\n", rendered_s)
        self.assertNotIn("prior thought", rendered_s)

    def test_24_hermes_openrouter_reasoning_controls_and_suppression(self):
        # 1. reasoning={"enabled": False} disables thinking, bans 248068, and suppresses any leaked <think> block
        req_off = {"messages": [{"role": "user", "content": "Hi"}], "reasoning": {"enabled": False}}
        msgs, tools, kw = openai_to_messages(req_off, keep_system=True)
        seq_leaked = self.tok.encode("<think>leaked thought</think>\nClean answer.", parse_special=False) + [248046]
        svc, eng = self._make_service([seq_leaked])
        ids, thinking, max_new = svc.prepare(msgs, tools, kw, 64)
        self.assertFalse(thinking)
        self.assertEqual(ids[-2:], [248068, 248069])  # <think></think>
        chunks = list(openai_chunks(svc, req_off, ids, thinking, tools, max_new, threading.Event()))
        collected = openai_collect(chunks)
        msg = collected["choices"][0]["message"]
        self.assertEqual(msg["content"], "Clean answer.")
        self.assertNotIn("reasoning_content", msg)
        self.assertEqual(collected["usage"]["completion_tokens_details"]["reasoning_tokens"], 0)
        self.assertIn(248068, eng.calls[0]["sampling"].get("_ban_tokens", []))
        wire = StrataEngine.sampling_keys(eng.calls[0]["sampling"], qwen4=True)
        self.assertIn("ban_token=248068", wire)

        # 2. thinking={"type": "disabled"} on /v1/chat/completions also disables thinking
        req_anth = {"messages": [{"role": "user", "content": "Hi"}], "thinking": {"type": "disabled"}}
        msgs2, tools2, kw2 = openai_to_messages(req_anth, keep_system=True)
        ids2, thinking2, _ = svc.prepare(msgs2, tools2, kw2, 64)
        self.assertFalse(thinking2)
        self.assertEqual(ids2[-2:], [248068, 248069])

        # 3. reasoning={"exclude": True} lets model think internally but suppresses reasoning_content from output
        req_exc = {"messages": [{"role": "user", "content": "Solve"}], "reasoning": {"effort": "low", "exclude": True}}
        msgs3, tools3, kw3 = openai_to_messages(req_exc, keep_system=True)
        seq_norm = self.tok.encode("internal plan", parse_special=False) + [248069] + \
            self.tok.encode("\nFinal 42", parse_special=False) + [248046]
        svc3, _ = self._make_service([seq_norm])
        ids3, thinking3, max_new3 = svc3.prepare(msgs3, tools3, kw3, 64)
        self.assertTrue(thinking3)
        req3_run = {**req_exc, "_exclude_reasoning": bool(kw3.get("_exclude_reasoning"))}
        collected3 = openai_collect(list(openai_chunks(svc3, req3_run, ids3, thinking3, tools3, max_new3, threading.Event())))
        msg3 = collected3["choices"][0]["message"]
        self.assertEqual(msg3["content"], "Final 42")
        self.assertNotIn("reasoning_content", msg3)

    def test_25_control_think_tokens_inside_unclosed_code_never_leak(self):
        # Even if content has an unclosed backtick / code fence, real control tokens 248068/248069
        # must NEVER leak verbatim into content, while BPE-spelled `<think>` inside code stays intact.
        seq = (
            self.tok.encode("Initial thought", parse_special=False)
            + [248069]
            + self.tok.encode("\nCheck `unclosed backtick ", parse_special=False)
            + [248068]
            + self.tok.encode("second thought", parse_special=False)
            + [248069]
            + self.tok.encode("and `literal <think>` ok", parse_special=False)
            + [248046]
        )
        svc, _ = self._make_service([seq])
        msgs, tools, kw = openai_to_messages({"messages": [{"role": "user", "content": "Hi"}]}, keep_system=True)
        ids, thinking, max_new = svc.prepare(msgs, tools, kw, 128)
        collected = openai_collect(list(openai_chunks(svc, {}, ids, thinking, tools, max_new, threading.Event())))
        msg = collected["choices"][0]["message"]
        self.assertEqual(msg["reasoning_content"], "Initial thoughtsecond thought")
        self.assertEqual(msg["content"], "Check `unclosed backtick and `literal <think>` ok")

    def test_26_tool_call_without_closing_think_and_mid_reasoning_bpe_think(self):
        # 1. Model emits <tool_call> while still in reasoning state (forgot </think>): must auto-close into tool_call
        tools = [{"name": "lookup", "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}]
        raw = (
            "Let me <think>check now\n"
            "<tool_call>\n<function=lookup>\n<parameter=q>\nhello\n</parameter>\n</function>\n</tool_call>"
        )
        events = parse_chunks([raw[i:i + 4] for i in range(0, len(raw), 4)], thinking=True, tools=tools)
        self.assertEqual(text_of(events, "reasoning"), "Let me check now\n")
        self.assertNotIn("<think>", text_of(events, "reasoning"))
        calls = [ev.call for ev in events if ev.kind == "tool_call"]
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].name, "lookup")
        self.assertEqual(calls[0].arguments, {"q": "hello"})

        # 2. When thinking=False with suppress_reasoning=True, even EOF mid-reasoning drops leaked reasoning
        p = OutputParser(thinking=False, qwen4=True, suppress_reasoning=True)
        evs = p.feed("<think>unterminated private thought") + p.finish()
        self.assertEqual(text_of(evs, "reasoning"), "")
        self.assertEqual(text_of(evs, "content"), "")

    def test_27_thinking_deliberation_loop_guard_and_effort_budget(self):
        from serve.server import loop_guard_setting
        # 1. loop_guard_setting parses 'think' / 'thinking' / '0' / '1' cleanly
        self.assertEqual(loop_guard_setting({}, {"TINTERO_LOOP_GUARD": "think"}), "think")
        self.assertEqual(loop_guard_setting({}, {"TINTERO_LOOP_GUARD": "0"}), False)
        self.assertEqual(loop_guard_setting({}, {"TINTERO_LOOP_GUARD": "1"}), True)

        # 2. Paraphrased deliberation-paralysis loop inside <think> is closed cleanly with </think>,
        #    leaving the follow-up answer untouched and without injecting repetition_penalty into the answer.
        loop_text = (
            "Writing the calls now.\n"
            "Hmm - OK. Let me reconsider whether to include p24/p28. Let me do p18/p29/p30 first.\n"
            "OK - writing the three vision_analyze calls now. For real. No more deliberation.\n"
            "Let me write them.\n"
            "OK, actually writing them now. Three vision_analyze calls, batched: p18.jpg, p29.jpg, p30.jpg.\n"
            "Writing the calls now.\n"
            "Actually - let me reconsider: maybe I should just do p18/p29. Hmm. Let me do p18/p29/p30.\n"
            "OK - writing the three vision_analyze calls now. Batched. p18/p29/p30.\n"
            "For real. Writing.\n"
            "OK, actually writing them now. Three vision_analyze calls, batched.\n"
            "Writing the calls now.\n"
            "Actually - let me reconsider: should I do p24/p28 too? Let me do the three numeric ones first.\n"
            "OK - writing the three vision calls now. No more deliberation.\n"
            "Let me write them.\n"
            "OK, actually writing them now. Three vision_analyze calls, batched: p18/p29/p30.\n"
            "Writing the calls now.\n"
            "Hmm - OK. Let me reconsider whether to include p24/p28. Let me do p18/p29/p30 first.\n"
            "OK - writing the three vision_analyze calls now. For real. No more deliberation.\n"
            "Let me write them.\n"
            "OK, actually writing them now. Three vision_analyze calls, batched: p18.jpg, p29.jpg, p30.jpg.\n"
        )
        loop_ids = self.tok.encode(loop_text, parse_special=False)
        ans_text = "\n".join(f"Row {i}: identical repeated marker block alpha beta gamma delta." for i in range(1, 16))
        ans_ids = self._encode(ans_text)
        svc, eng = self._make_service([loop_ids, ans_ids])
        svc.loop_guard = "think"
        svc.think_budget = 32768
        req = {"messages": [{"role": "user", "content": "Go"}], "reasoning_effort": "low"}
        msgs, tools, kw = openai_to_messages(req, keep_system=True)
        ids, thinking, max_new = svc.prepare(msgs, tools, kw, 8192)
        collected = openai_collect(list(openai_chunks(svc, req, ids, thinking, tools, max_new, threading.Event())))
        msg = collected["choices"][0]["message"]
        self.assertIn("Row 15:", msg["content"], "think-only guard must never interrupt repeated rows in the answer")
        self.assertEqual(svc.loop_guard_counts["thinking_closed"], 1)
        self.assertGreaterEqual(len(eng.calls), 2)
        # Closing thinking must not inject repetition_penalty into the follow-up answer call
        self.assertNotIn("repetition_penalty", eng.calls[1]["sampling"] or {})
        # reasoning_effort='low' scales the default thinking budget down to 4096 (soft) + grace
        self.assertEqual(eng.calls[0]["sampling"].get("_think_soft"), 4096)

        # 3. Normal diverse long reasoning must NOT trigger the deliberation guard
        diverse_lines = [
            f"Step {i}: analyze component_{i} with parameter_{i * 7} and verify invariant_{i * 13} holds cleanly."
            for i in range(1, 26)
        ]
        ok_seq = self.tok.encode("\n".join(diverse_lines), parse_special=False) + [248069] + self._encode("All good.")
        svc2, _ = self._make_service([ok_seq])
        svc2.loop_guard = "think"
        svc2.think_budget = 32768
        msgs2, tools2, kw2 = openai_to_messages({"messages": [{"role": "user", "content": "Check"}]}, keep_system=True)
        ids2, thinking2, max_new2 = svc2.prepare(msgs2, tools2, kw2, 4096)
        collected2 = openai_collect(list(openai_chunks(svc2, {}, ids2, thinking2, tools2, max_new2, threading.Event())))
        self.assertEqual(collected2["choices"][0]["message"]["content"], "All good.")
        self.assertEqual(svc2.loop_guard_counts["thinking_closed"], 0)

    def test_29_medium_effort_and_first_token_think_guard(self):
        # 'medium' maps cleanly onto Qwen4 'high' and emits ban_first_token=248069 on the opening thinking segment.
        req = {"messages": [{"role": "user", "content": "Search info"}], "reasoning_effort": "medium"}
        msgs, tools, kw = openai_to_messages(req, keep_system=True)
        seq = self.tok.encode("Planning web search.", parse_special=False) + [248069] + self._encode("Done.")
        svc, eng = self._make_service([seq])
        ids, thinking, max_new = svc.prepare(msgs, tools, kw, 128)
        self.assertTrue(thinking)
        self.assertIn(b"Reasoning effort is set to high.", self.tok.decode(ids).encode("utf-8"))
        collected = openai_collect(list(openai_chunks(svc, req, ids, thinking, tools, max_new, threading.Event())))
        msg = collected["choices"][0]["message"]
        self.assertEqual(msg["reasoning_content"], "Planning web search.")
        self.assertEqual(msg["content"], "Done.")
        self.assertIn(248069, eng.calls[0]["sampling"].get("_ban_first_tokens", []))
        self.assertIn("ban_first_token=248069", StrataEngine.sampling_keys(eng.calls[0]["sampling"], qwen4=True))

        # 'minimal' and 'minimum' also map cleanly to Qwen4 'low' with thinking enabled
        for low_alias in ("minimal", "minimum"):
            msgs_l, tools_l, kw_l = openai_to_messages(
                {"messages": [{"role": "user", "content": "Hi"}], "reasoning_effort": low_alias},
                keep_system=True,
            )
            ids_l, thinking_l, _ = svc.prepare(msgs_l, tools_l, kw_l, 64)
            self.assertTrue(thinking_l)
            self.assertIn(b"Reasoning effort is set to low.", self.tok.decode(ids_l).encode("utf-8"))

    def test_30_think_only_guard_breaks_stuck_tool_call_loop(self):
        # Under TINTERO_LOOP_GUARD='think', a stuck repetition loop inside a single <tool_call>
        # must still trigger PENALTY first and STOP if it keeps repeating (never 10K-token hangs).
        repeated_block = "https://telkomuniversity.ac.id/fakultas-informasi-biaya-kuliah-item-abc\n"
        stuck_call = (
            "<tool_call>\n<function=web_extract>\n<parameter=urls>\n"
            + (repeated_block * 12)
        )
        seq = self.tok.encode("Need web_extract.", parse_special=False) + [248069] + self.tok.encode(stuck_call, parse_special=False)
        svc, eng = self._make_service([seq, self.tok.encode(repeated_block * 10, parse_special=False)])
        svc.loop_guard = "think"
        svc.think_budget = 32768
        tools = [{"name": "web_extract", "parameters": {"type": "object", "properties": {"urls": {"type": "string"}}}}]
        msgs, t_norm, kw = openai_to_messages(
            {"messages": [{"role": "user", "content": "Extract"}], "tools": tools, "reasoning_effort": "medium"},
            keep_system=True,
        )
        ids, thinking, max_new = svc.prepare(msgs, t_norm, kw, 4096)
        chunks = list(openai_chunks(svc, {"tools": tools}, ids, thinking, t_norm, max_new, threading.Event()))
        collected = openai_collect(chunks)
        self.assertGreaterEqual(len(eng.calls), 2, "expected loop guard PENALTY restart mid-tool_call")
        self.assertIn("repetition_penalty", eng.calls[1]["sampling"] or {})
        self.assertLess(collected["usage"]["completion_tokens"], 600)


if __name__ == "__main__":
    unittest.main()
