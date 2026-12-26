"""Unit and fake-subprocess integration tests for opt-in proactive turn precommit (#706)."""
from __future__ import annotations

import argparse
import contextlib
import gzip
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve import server  # noqa: E402
from serve import turn_precommit as tp  # noqa: E402
from serve.frontend import ChatTemplate, ToolCall  # noqa: E402
from serve.test_server import ByteTokenizer, CTX  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
QWEN_TEMPLATE = ROOT / "serve" / "chat_template.jinja"
QWEN4_TEMPLATE = ROOT / "serve" / "fixtures" / "qwen4_template.jinja"


FAKE_PRECOMMIT_ENGINE = r'''import queue, sys, threading
from pathlib import Path

args = sys.argv[1:]
def arg_val(flag, default=""):
    return args[args.index(flag) + 1] if flag in args else default

info_line = arg_val("--info", "")
log_path = arg_val("--log", "")
started_path = arg_val("--started", "")
slow_prefill = "--slow-prefill" in args
reply_ids_raw = arg_val("--reply-ids", "")
reply_ids = [int(x) for x in reply_ids_raw.split(",") if x] if reply_ids_raw else []

def record(msg):
    if log_path:
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(msg + "\n")
            fh.flush()

cmds, stop = queue.Queue(), threading.Event()
def reader():
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        record(line)
        if line == "STOP":
            stop.set()
        else:
            cmds.put(line)
    cmds.put("QUIT")

threading.Thread(target=reader, daemon=True).start()
if info_line:
    print("INFO " + info_line, flush=True)
print("READY 4096 stop", flush=True)

req_no = 0
while True:
    line = cmds.get()
    if line == "QUIT":
        break
    if not line.startswith("GEN "):
        continue
    req_no += 1
    stop.clear()
    parts = line.split()
    is_prefill = "prefill=1" in parts
    if is_prefill:
        if slow_prefill:
            if started_path:
                Path(started_path).write_text(str(req_no), encoding="utf-8")
            got_stop = stop.wait(5.0)
            finish = "cancel" if got_stop else "stop"
            print("RESUME 0", flush=True)
            print(f"DONE 0 5 1 1 {finish} 0 0 0", flush=True)
        else:
            print("RESUME 0", flush=True)
            print("DONE 0 5 1 1 stop 0 0 0", flush=True)
        continue
    for tid in reply_ids:
        print(f"T {tid}", flush=True)
    print(f"DONE {len(reply_ids)} 5 1 1 stop 0 0 0", flush=True)
'''


def _precommit_threads() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name == "turn-precommit" and t.is_alive()]


def _wait_until(predicate, timeout: float = 3.0, step: float = 0.01) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(step)
    return bool(predicate())


class _RecordingMockEngine(server.MockEngine):
    """MockEngine supporting `prefill_only` and `commit_end` while recording calls."""

    def __init__(self, tok, scripts, *, max_context: int = CTX, prefill_delay: float = 0.0):
        super().__init__(tok, scripts, max_context=max_context)
        self.prefill_calls: list[dict] = []
        self.prefill_delay = prefill_delay
        self.prefill_started = threading.Event()
        self.prefill_gate: threading.Event | None = None
        self.prefill_error: Exception | None = None
        self.info = {"prefill_commit_end": 1}
        self.last: dict = {}

    def alive(self) -> bool:
        return True

    def generate(self, ids, max_new, sampling, cancel, embeddings=None,
                 prefill_only: bool = False, commit_end: bool = False):
        if prefill_only:
            self.prefill_started.set()
            if self.prefill_error is not None:
                err = self.prefill_error
                self.prefill_error = None
                raise err
            if self.prefill_gate is not None:
                deadline = time.monotonic() + 5.0
                while not self.prefill_gate.is_set() and not cancel.is_set() and time.monotonic() < deadline:
                    time.sleep(0.005)
            elif self.prefill_delay > 0:
                deadline = time.monotonic() + self.prefill_delay
                while not cancel.is_set() and time.monotonic() < deadline:
                    time.sleep(0.005)
            cancelled = bool(cancel is not None and cancel.is_set())
            self.prefill_calls.append({
                "ids": list(ids),
                "sampling": dict(sampling or {}),
                "commit_end": bool(commit_end),
                "cancelled": cancelled,
            })
            self.last = {
                "finish": "cancel" if cancelled else "stop",
                "reused": len(ids),
                "prompt_read": 0,
            }
            if False:
                yield 0
            return
        yield from super().generate(ids, max_new, sampling, cancel, embeddings)


class _ImmutableCancel:
    """Cancel object that rejects setting `_strata_precommit_gen` (tests fallback gen storage)."""

    def __init__(self):
        self._ev = threading.Event()

    def __setattr__(self, name, value):
        if name == "_strata_precommit_gen":
            raise AttributeError("immutable _strata_precommit_gen")
        super().__setattr__(name, value)

    def is_set(self) -> bool:
        return self._ev.is_set()

    def set(self) -> None:
        self._ev.set()


class TurnPrecommitConfigTests(unittest.TestCase):
    def test_default_off_and_precedence(self):
        self.assertIs(tp.parse_proactive_turn_precommit({}, {}, {}), False)
        for val in ("1", "true", "TRUE", " yes ", "On"):
            self.assertIs(
                tp.parse_proactive_turn_precommit({}, {}, {"STRATA_PROACTIVE_TURN_PRECOMMIT": val}),
                True,
                val,
            )
        for val in ("0", "false", "no", "off", "", "invalid"):
            self.assertIs(
                tp.parse_proactive_turn_precommit({}, {}, {"STRATA_PROACTIVE_TURN_PRECOMMIT": val}),
                False,
                val,
            )

        # Config overrides env
        self.assertIs(
            tp.parse_proactive_turn_precommit(
                {"proactive_turn_precommit": False},
                {},
                {"STRATA_PROACTIVE_TURN_PRECOMMIT": "1"},
            ),
            False,
        )
        self.assertIs(
            tp.parse_proactive_turn_precommit(
                {"proactive_turn_precommit": True},
                {},
                {"STRATA_PROACTIVE_TURN_PRECOMMIT": "0"},
            ),
            True,
        )

        # CLI override wins over config and env
        self.assertIs(
            tp.parse_proactive_turn_precommit(
                {"proactive_turn_precommit": True},
                {"proactive_turn_precommit": False},
                {"STRATA_PROACTIVE_TURN_PRECOMMIT": "1"},
            ),
            False,
        )
        self.assertIs(
            tp.parse_proactive_turn_precommit(
                {"proactive_turn_precommit": False},
                {"proactive_turn_precommit": True},
                {"STRATA_PROACTIVE_TURN_PRECOMMIT": "0"},
            ),
            True,
        )
        # None in overrides falls through to config/env
        self.assertIs(
            tp.parse_proactive_turn_precommit(
                {"proactive_turn_precommit": True},
                {"proactive_turn_precommit": None},
                {},
            ),
            True,
        )

    def test_strict_boolean_validation(self):
        for bad in ("true", "1", 1, 0, None, [], {}):
            with self.subTest(cfg=bad):
                with self.assertRaises(ValueError):
                    tp.parse_proactive_turn_precommit({"proactive_turn_precommit": bad}, {}, {})
        for bad in ("true", "1", 1, 0, [], {}):
            with self.subTest(over=bad):
                with self.assertRaises(ValueError):
                    tp.parse_proactive_turn_precommit({}, {"proactive_turn_precommit": bad}, {})

    def test_cli_flags_and_model_settings_wiring(self):
        ap = argparse.ArgumentParser()
        tp.add_proactive_turn_precommit_arg(ap)
        self.assertIsNone(ap.parse_args([]).proactive_turn_precommit)
        self.assertIs(ap.parse_args(["--proactive-turn-precommit"]).proactive_turn_precommit, True)
        self.assertIs(ap.parse_args(["--no-proactive-turn-precommit"]).proactive_turn_precommit, False)

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STRATA_PROACTIVE_TURN_PRECOMMIT", None)
            self.assertIs(server.model_settings({})["proactive_turn_precommit"], False)
            self.assertIs(
                server.model_settings({"proactive_turn_precommit": True})["proactive_turn_precommit"],
                True,
            )
            self.assertIs(
                server.model_settings(
                    {"proactive_turn_precommit": True},
                    {"proactive_turn_precommit": False},
                )["proactive_turn_precommit"],
                False,
            )
        with mock.patch.dict(os.environ, {"STRATA_PROACTIVE_TURN_PRECOMMIT": "1"}):
            self.assertIs(server.model_settings({})["proactive_turn_precommit"], True)
            self.assertIs(
                server.model_settings({}, {"proactive_turn_precommit": False})["proactive_turn_precommit"],
                False,
            )

        with self.assertRaises(ValueError):
            server.model_settings({"proactive_turn_precommit": "true"})

        tok = ByteTokenizer()
        eng = _RecordingMockEngine(tok, "</think>\n\nHello.")
        svc = server.Service(eng, tok, ChatTemplate(QWEN_TEMPLATE))
        self.addCleanup(svc._turn_precommit.shutdown)
        self.assertIs(svc.proactive_turn_precommit, False)
        svc.apply_settings(server.model_settings({"proactive_turn_precommit": True}))
        self.assertIs(svc.proactive_turn_precommit, True)
        svc.apply_settings(server.model_settings({"proactive_turn_precommit": False}))
        self.assertIs(svc.proactive_turn_precommit, False)

    def test_server_runpy_run_path_imports_turn_precommit(self):
        script = (
            "import json, os, runpy, sys\n"
            "root = os.path.realpath(sys.argv[1])\n"
            "serve_dir = os.path.realpath(os.path.join(root, 'serve'))\n"
            "server_py = os.path.join(serve_dir, 'server.py')\n"
            "blocked = {\n"
            "    os.path.normcase(serve_dir),\n"
            "    os.path.normcase(root),\n"
            "    os.path.normcase(os.path.dirname(root)),\n"
            "}\n"
            "sys.path[:] = [\n"
            "    p for p in sys.path\n"
            "    if p and os.path.normcase(os.path.realpath(p)) not in blocked\n"
            "]\n"
            "sys.path.insert(0, root)\n"
            "assert '' not in sys.path\n"
            "assert all(os.path.normcase(os.path.realpath(p)) != os.path.normcase(serve_dir) for p in sys.path)\n"
            "ns = runpy.run_path(server_py, run_name='serve_runpy_import_test')\n"
            "names = (\n"
            "    'PrecommitContext',\n"
            "    'ServiceTurnPrecommitBackend',\n"
            "    'TurnPrecommitConfig',\n"
            "    'TurnPrecommitScheduler',\n"
            "    'add_proactive_turn_precommit_arg',\n"
            "    'parse_proactive_turn_precommit',\n"
            ")\n"
            "tp_mod = sys.modules['serve.turn_precommit']\n"
            "assert 'turn_precommit' not in sys.modules\n"
            "out = {}\n"
            "for name in names:\n"
            "    obj = ns[name]\n"
            "    assert obj is getattr(tp_mod, name), f'{name} identity mismatch'\n"
            "    out[name] = getattr(obj, '__module__', None)\n"
            "print(json.dumps(out))\n"
        )
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        proc = subprocess.run(
            [sys.executable, "-c", script, str(ROOT)],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"runpy.run_path(server.py) failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        bound = json.loads(proc.stdout.strip().splitlines()[-1])
        expected = {
            "PrecommitContext": "serve.turn_precommit",
            "ServiceTurnPrecommitBackend": "serve.turn_precommit",
            "TurnPrecommitConfig": "serve.turn_precommit",
            "TurnPrecommitScheduler": "serve.turn_precommit",
            "add_proactive_turn_precommit_arg": "serve.turn_precommit",
            "parse_proactive_turn_precommit": "serve.turn_precommit",
        }
        self.assertEqual(bound, expected)


class TurnPrecommitDefaultOffTests(unittest.TestCase):
    def test_default_off_zero_threads_zero_capture_zero_prefill(self):
        tok = ByteTokenizer()
        eng = _RecordingMockEngine(tok, "Thought.</think>\n\nAnswer.")
        svc = server.Service(eng, tok, ChatTemplate(QWEN_TEMPLATE))
        self.addCleanup(svc._turn_precommit.shutdown)

        self.assertIs(svc.proactive_turn_precommit, False)
        msgs = [{"role": "user", "content": "Hello"}]
        ids, thinking, max_new = svc.prepare(msgs, None, {}, max_new=64)
        self.assertIsNone(getattr(svc.embeddings, "precommit_ctx", None))
        list(svc.run(ids, thinking, None, max_new, {}, threading.Event()))
        time.sleep(0.05)
        self.assertEqual(eng.prefill_calls, [])
        self.assertEqual(_precommit_threads(), [])
        self.assertEqual(svc.turn_precommit_stats()["scheduled"], 0)


class CanonicalTokenBuildingTests(unittest.TestCase):
    def _make_service(self, template_path: Path, *, qwen4: bool = False, preserve_thinking: bool = False):
        tok = ByteTokenizer()
        eng = _RecordingMockEngine(tok, "ok", max_context=CTX)
        svc = server.Service(eng, tok, ChatTemplate(template_path))
        self.addCleanup(svc._turn_precommit.shutdown)
        if qwen4:
            svc.set_family("qwen4")
        svc.preserve_thinking = preserve_thinking
        svc.preserve_thinking_configured = True
        svc.proactive_turn_precommit = True
        return svc, tok

    def _assert_matches_turn2_prefix(
        self,
        template_path: Path,
        *,
        qwen4: bool,
        preserve_thinking: bool,
        tools: list[dict] | None,
        assistant_reasoning: str,
        assistant_text: str,
        tool_calls: list[ToolCall],
        next_turn_msg: dict,
        expect_thinking_in_warm: bool,
    ):
        svc, tok = self._make_service(template_path, qwen4=qwen4, preserve_thinking=preserve_thinking)
        msgs = [{"role": "user", "content": "Inspect main.py and summarize."}]
        kwargs = {"preserve_thinking": preserve_thinking}
        prompt_ids, _, _ = svc.prepare(msgs, tools, kwargs, max_new=128)
        ctx = svc.embeddings.precommit_ctx
        self.assertIsNotNone(ctx)

        warm_ids, reason = tp.build_precommit_token_ids(
            svc, ctx, prompt_ids, assistant_text, assistant_reasoning, tool_calls
        )
        self.assertEqual(reason, "", f"unexpected skip reason={reason!r}")
        self.assertIsNotNone(warm_ids)

        assistant_msg: dict = {"role": "assistant", "content": assistant_text}
        if assistant_reasoning:
            assistant_msg["reasoning_content"] = assistant_reasoning
        if tool_calls:
            assistant_msg["tool_calls"] = [
                {
                    "id": c.id,
                    "type": "function",
                    "function": {"name": c.name, "arguments": dict(c.arguments)},
                }
                for c in tool_calls
            ]

        turn2_ids = svc.encode_prompt(msgs + [assistant_msg, next_turn_msg], tools, kwargs, store=False)
        self.assertEqual(
            turn2_ids[:len(warm_ids)],
            warm_ids,
            f"warm_ids diverged from Turn 2 prefix on {template_path.name} "
            f"(preserve_thinking={preserve_thinking}, tool_calls={bool(tool_calls)})",
        )
        # Immediately followed by the next turn opener (<|im_start|>)
        self.assertIn(turn2_ids[len(warm_ids)], svc.turn_ids)

        warm_decoded = tok.decode(warm_ids)
        if expect_thinking_in_warm:
            self.assertIn(assistant_reasoning.strip(), warm_decoded)
        else:
            self.assertNotIn(assistant_reasoning.strip(), warm_decoded)

    def test_qwen_and_qwen4_text_turns_preserve_and_strip_thinking(self):
        for tpl, q4 in ((QWEN_TEMPLATE, False), (QWEN4_TEMPLATE, True)):
            with self.subTest(template=tpl.name, preserve=True):
                self._assert_matches_turn2_prefix(
                    tpl,
                    qwen4=q4,
                    preserve_thinking=True,
                    tools=None,
                    assistant_reasoning="  step 1: read file carefully  ",
                    assistant_text="\n\n  Here is the summary.  \n",
                    tool_calls=[],
                    next_turn_msg={"role": "user", "content": "Now explain line 42."},
                    expect_thinking_in_warm=True,
                )
            with self.subTest(template=tpl.name, preserve=False):
                self._assert_matches_turn2_prefix(
                    tpl,
                    qwen4=q4,
                    preserve_thinking=False,
                    tools=None,
                    assistant_reasoning="private chain of thought to strip",
                    assistant_text="Clean final answer.",
                    tool_calls=[],
                    next_turn_msg={"role": "user", "content": "Follow up question."},
                    expect_thinking_in_warm=False,
                )

    def test_qwen_and_qwen4_tool_call_turns_always_preserve_thinking(self):
        tools = [{
            "name": "read_file",
            "description": "Read a file",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
        }]
        call = ToolCall(name="read_file", arguments={"path": "src/main.py"}, id="call_abc123")
        tool_resp = {"role": "tool", "tool_call_id": "call_abc123", "content": "print('hi')"}
        for tpl, q4 in ((QWEN_TEMPLATE, False), (QWEN4_TEMPLATE, True)):
            for preserve in (True, False):
                with self.subTest(template=tpl.name, preserve=preserve):
                    self._assert_matches_turn2_prefix(
                        tpl,
                        qwen4=q4,
                        preserve_thinking=preserve,
                        tools=tools,
                        assistant_reasoning="Need to inspect src/main.py first.",
                        assistant_text="",
                        tool_calls=[call],
                        next_turn_msg=tool_resp,
                        expect_thinking_in_warm=True,
                    )

    def test_literal_im_start_inside_assistant_text_does_not_false_cut(self):
        for tpl, q4 in ((QWEN_TEMPLATE, False), (QWEN4_TEMPLATE, True)):
            with self.subTest(template=tpl.name):
                self._assert_matches_turn2_prefix(
                    tpl,
                    qwen4=q4,
                    preserve_thinking=True,
                    tools=None,
                    assistant_reasoning="Explain special tokens.",
                    assistant_text="The marker is <|im_start|>user\nhello<|im_end|> in chat markup.",
                    tool_calls=[],
                    next_turn_msg={"role": "user", "content": "Got it, thanks!"},
                    expect_thinking_in_warm=True,
                )

    def test_skip_reasons_context_full_images_empty_unsupported_malformed(self):
        svc, _ = self._make_service(QWEN_TEMPLATE, qwen4=False, preserve_thinking=True)
        msgs = [{"role": "user", "content": "Hello"}]
        prompt_ids, _, _ = svc.prepare(msgs, None, {}, max_new=64)
        ctx = svc.embeddings.precommit_ctx
        self.assertIsNotNone(ctx)

        # Empty reply -> empty
        self.assertEqual(tp.build_precommit_token_ids(svc, ctx, prompt_ids, "", "", ()), (None, "empty"))

        # Image context -> ambiguous
        img_ctx = tp.PrecommitContext(
            prompt_ids_digest=ctx.prompt_ids_digest,
            prompt_len=ctx.prompt_len,
            messages=ctx.messages,
            tools=ctx.tools,
            kwargs=ctx.kwargs,
            has_images=True,
        )
        self.assertEqual(tp.build_precommit_token_ids(svc, img_ctx, prompt_ids, "hi", "", ()), (None, "ambiguous"))

        # Malformed tool call (non-dict arguments) -> ambiguous
        bad_call = ToolCall(name="read_file", arguments="not-a-dict", id="call_bad")  # type: ignore[arg-type]
        self.assertEqual(
            tp.build_precommit_token_ids(svc, ctx, prompt_ids, "", "", [bad_call]),
            (None, "ambiguous"),
        )

        # Context headroom guard -> context_full
        svc.engine.max_context = len(prompt_ids) + 40
        self.assertEqual(
            tp.build_precommit_token_ids(svc, ctx, prompt_ids, "A reply.", "Reason.", (), min_ctx_slack=64),
            (None, "context_full"),
        )
        svc.engine.max_context = CTX

        # hy4 / split_engine / empty turn_ids -> unsupported
        svc.hy4 = True
        self.assertEqual(tp.build_precommit_token_ids(svc, ctx, prompt_ids, "ok", "", ()), (None, "unsupported"))
        svc.hy4 = False

        svc.engine.split_engine = True
        self.assertEqual(tp.build_precommit_token_ids(svc, ctx, prompt_ids, "ok", "", ()), (None, "unsupported"))
        svc.engine.split_engine = False

        saved_turn_ids = svc.turn_ids
        svc.turn_ids = frozenset()
        self.assertEqual(tp.build_precommit_token_ids(svc, ctx, prompt_ids, "ok", "", ()), (None, "unsupported"))
        svc.turn_ids = saved_turn_ids

        # Diverged prompt_ids -> diverged
        self.assertEqual(
            tp.build_precommit_token_ids(svc, ctx, [99, 98, 97] + list(prompt_ids), "ok", "r", ()),
            (None, "diverged"),
        )

    def test_service_run_skips_stop_sequence_length_rejected_and_unread_tool_markup(self):
        tok = ByteTokenizer()
        tools = [{"name": "ping", "parameters": {"type": "object", "properties": {}}}]

        def run_case(script: str, *, max_new: int = 256, sampling: dict | None = None,
                     use_tools: list[dict] | None = None, force: str | None = None):
            eng = _RecordingMockEngine(tok, script, max_context=CTX)
            svc = server.Service(eng, tok, ChatTemplate(QWEN_TEMPLATE))
            self.addCleanup(svc._turn_precommit.shutdown)
            svc._turn_precommit.set_config(tp.TurnPrecommitConfig(enabled=True, debounce_s=0.01))
            svc.tool_markup_retry = False
            ids, thinking, eff_max = svc.prepare(
                [{"role": "user", "content": "Go"}], use_tools, {}, max_new=max_new, force=force
            )
            with contextlib.redirect_stdout(io.StringIO()):
                evs = list(svc.run(ids, thinking, use_tools, eff_max, sampling or {}, threading.Event(),
                                   force=force, declared_only=bool(use_tools)))
            time.sleep(0.05)
            done = next(p for k, p in evs if k == "done")
            return done, eng.prefill_calls, svc.turn_precommit_stats()

        # 1. Custom stop_sequence hit -> skip
        done, calls, stats = run_case("thinking</think>\n\nHello STOP_HERE world", sampling={"stop": ["STOP_HERE"]})
        self.assertEqual(done.get("stop_sequence"), "STOP_HERE")
        self.assertEqual(calls, [])
        self.assertEqual(stats["scheduled"], 0)

        # 2. finish == "length" (hit max_new) -> skip
        done, calls, stats = run_case("thinking</think>\n\n" + "ab" * 40, max_new=20)
        self.assertEqual(done.get("finish"), "length")
        self.assertEqual(calls, [])
        self.assertEqual(stats["scheduled"], 0)

        # 3. rejected_tool_calls (undeclared tool name) -> skip
        done, calls, stats = run_case(
            "thinking</think>\n\n<tool_call>\n<function=not_declared>\n</function>\n</tool_call>",
            use_tools=tools,
        )
        self.assertTrue(done.get("rejected_tool_calls"))
        self.assertEqual(calls, [])
        self.assertEqual(stats["scheduled"], 0)

        # 4. unread_tool_markup (broken tool call markup) -> skip
        done, calls, stats = run_case(
            "thinking</think>\n\n<tool_call>\n<function=ping>\n<parameter=x>\nunclosed",
            use_tools=tools,
        )
        self.assertTrue(done.get("unread_tool_markup"))
        self.assertEqual(calls, [])
        self.assertEqual(stats["scheduled"], 0)

        # 5. Forced tool call (force != None) -> prepare skips capture
        done, calls, stats = run_case(
            "<tool_call>\n<function=ping>\n</function>\n</tool_call>",
            use_tools=tools,
            force="<tool_call>\n<function=ping>\n",
        )
        self.assertEqual(calls, [])
        self.assertEqual(stats["scheduled"], 0)

        # 6. Clean finish == "stop" -> commits!
        done, calls, stats = run_case("thinking</think>\n\nClean answer.")
        self.assertEqual(done.get("finish"), "stop")
        self.assertEqual(len(calls), 1)
        self.assertTrue(calls[0]["commit_end"])
        self.assertEqual(stats["committed"], 1)

    def test_all_16_family_templates_plus_laguna_zero_truncation_and_exact_turn2_prefix(self):
        specials = list(ByteTokenizer.SPECIALS)
        for s in (
            "<|turn>", "<turn|>", "<|thought>", "<thought|>", "<|tool_response>", "<tool_response|>",
            "[INST]", "[/INST]", "[TOOL_CALLS]", "[TOOL_RESULTS]", "[/TOOL_RESULTS]", "</s>", "<s>",
            "<|user|>", "<|assistant|>", "<|system|>", "<|end|>",
            "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>",
            "<|User|>", "<|Assistant|>", "<|end_of_sentence|>",
            "<\uff5cUser\uff5c>", "<\uff5cAssistant\uff5c>", "<\uff5cend\u2581of\u2581sentence\uff5c>",
            "<gmask>", "<sop>", "<|observation|>",
            "<|START_TURN|>", "<|END_TURN|>", "<|START_THINKING|>", "<|END_THINKING|>",
            "<|message_system|>", "<|message_user|>", "<|message_tool|>", "<|message_model|>",
            "<|content_text|>", "<|content_thought|>", "<|content_call|>", "<|content_call_result|>",
            "<|message_end|>", "<assistant>",
        ):
            if s not in specials:
                specials.append(s)

        class _MultiTok(ByteTokenizer):
            SPECIALS = specials

        fixture_path = ROOT / "serve" / "fixtures" / "family_templates.json.gz"
        with gzip.open(fixture_path, "rt", encoding="utf-8") as fh:
            families = json.load(fh)
        self.assertEqual(len(families), 16)

        tools = [{
            "name": "read_file",
            "description": "Read file",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
        }]
        call = ToolCall(name="read_file", arguments={"path": "a.py"}, id="call_123456789")
        tool_resp = {"role": "tool", "tool_call_id": "call_123456789", "name": "read_file", "content": "file body"}
        user2 = {"role": "user", "content": "Next question"}

        results: dict[tuple[str, str], tuple[bool, str]] = {}
        with tempfile.TemporaryDirectory() as td:
            for fam_name, entry in families.items():
                tpl_file = Path(td) / f"{fam_name}.jinja"
                tpl_file.write_text(entry["chat_template"], encoding="utf-8")
                tok = _MultiTok()
                tok.pre = entry.get("pre", "")
                svc = server.Service(server.MockEngine(tok, "ok", max_context=CTX), tok, ChatTemplate(tpl_file))
                self.addCleanup(svc._turn_precommit.shutdown)
                svc.proactive_turn_precommit = True

                for mode in ("text_preserve", "text_strip", "tool"):
                    msgs = [{"role": "user", "content": "Inspect a.py"}]
                    use_tools = tools if mode == "tool" else None
                    preserve = (mode != "text_strip")
                    kw = {"preserve_thinking": preserve}
                    svc.preserve_thinking = preserve
                    svc.preserve_thinking_configured = True
                    prompt_ids, _, _ = svc.prepare(msgs, use_tools, kw, max_new=64)
                    ctx = svc.embeddings.precommit_ctx
                    self.assertIsNotNone(ctx)
                    if mode == "tool":
                        warm, reason = tp.build_precommit_token_ids(
                            svc, ctx, prompt_ids, "", "Need to inspect a.py", [call]
                        )
                        asst = {
                            "role": "assistant", "content": "", "reasoning_content": "Need to inspect a.py",
                            "tool_calls": [{"id": call.id, "type": "function",
                                            "function": {"name": call.name, "arguments": dict(call.arguments)}}],
                        }
                        nxt = tool_resp
                        needle = "read_file"
                    else:
                        warm, reason = tp.build_precommit_token_ids(
                            svc, ctx, prompt_ids, "Answer here.", "My reasoning", ()
                        )
                        asst = {"role": "assistant", "content": "Answer here.", "reasoning_content": "My reasoning"}
                        nxt = user2
                        needle = "Answer here."

                    if warm is None:
                        results[(fam_name, mode)] = (False, reason)
                    else:
                        t2 = svc.encode_prompt(msgs + [asst, nxt], use_tools, kw, store=False)
                        self.assertEqual(
                            t2[:len(warm)], warm,
                            f"{fam_name}/{mode}: warm_ids is not an exact Turn-2 prefix",
                        )
                        self.assertIn(
                            needle, tok.decode(warm),
                            f"{fam_name}/{mode}: warm_ids truncated assistant reply!",
                        )
                        results[(fam_name, mode)] = (True, "")

            # Laguna synthetic template: only <assistant> is in turn_ids (<user>/<tool_response> are plain text)
            lag_tpl = (
                '{%- for m in messages -%}'
                '{%- if m.role == "user" -%}<user>{{ m.content }}</user>'
                '{%- elif m.role == "assistant" -%}<assistant>'
                '{% if preserve_thinking or loop.last %}<think>{{ m.reasoning_content or "" }}</think>{% endif %}'
                '{{ m.content }}{% if m.tool_calls %}<tool_call>{{ m.tool_calls[0].function.name }}</tool_call>{% endif %}'
                '</assistant>'
                '{%- elif m.role == "tool" -%}<tool_response>{{ m.content }}</tool_response>'
                '{%- endif -%}{%- endfor -%}'
                '{% if add_generation_prompt %}<assistant><think>{% endif %}'
            )
            lag_file = Path(td) / "laguna.jinja"
            lag_file.write_text(lag_tpl, encoding="utf-8")
            tok_l = _MultiTok()
            tok_l.pre = "laguna"
            svc_l = server.Service(server.MockEngine(tok_l, "ok", max_context=CTX), tok_l, ChatTemplate(lag_file))
            self.addCleanup(svc_l._turn_precommit.shutdown)
            svc_l.proactive_turn_precommit = True

            for mode in ("text_preserve", "text_strip", "tool"):
                msgs = [{"role": "user", "content": "Inspect a.py"}]
                use_tools = tools if mode == "tool" else None
                preserve = (mode != "text_strip")
                kw = {"preserve_thinking": preserve}
                svc_l.preserve_thinking = preserve
                svc_l.preserve_thinking_configured = True
                prompt_ids, _, _ = svc_l.prepare(msgs, use_tools, kw, max_new=64)
                ctx = svc_l.embeddings.precommit_ctx
                if mode == "tool":
                    warm, reason = tp.build_precommit_token_ids(svc_l, ctx, prompt_ids, "", "Need file", [call])
                    asst = {
                        "role": "assistant", "content": "", "reasoning_content": "Need file",
                        "tool_calls": [{"id": call.id, "type": "function",
                                        "function": {"name": call.name, "arguments": dict(call.arguments)}}],
                    }
                    nxt = tool_resp
                    needle = "read_file"
                else:
                    warm, reason = tp.build_precommit_token_ids(svc_l, ctx, prompt_ids, "Answer here.", "My reasoning", ())
                    asst = {"role": "assistant", "content": "Answer here.", "reasoning_content": "My reasoning"}
                    nxt = user2
                    needle = "Answer here."
                if warm is None:
                    results[("laguna", mode)] = (False, reason)
                else:
                    t2 = svc_l.encode_prompt(msgs + [asst, nxt], use_tools, kw, store=False)
                    self.assertEqual(t2[:len(warm)], warm, f"laguna/{mode}: mismatch vs Turn-2")
                    self.assertIn(needle, tok_l.decode(warm), f"laguna/{mode}: truncated assistant reply!")
                    results[("laguna", mode)] = (True, "")

        # Spot-check key families that previously truncated under BLOCKER #1
        for key in (
            ("gemma4", "tool"), ("gemma4", "text_strip"),
            ("nemochonk", "tool"), ("nemochonk", "text_preserve"),
            ("inkling", "tool"), ("inkling", "text_preserve"),
            ("qwen36", "text_preserve"), ("qwen36", "text_strip"), ("qwen36", "tool"),
            ("deepseek", "tool"), ("deepseek", "text_strip"),
            ("laguna", "tool"), ("laguna", "text_preserve"),
        ):
            self.assertEqual(results[key], (True, ""), f"expected OK for {key}, got {results[key]}")
        # Laguna preserve_thinking=False MUST fail closed with "ambiguous" rather than truncating!
        self.assertEqual(results[("laguna", "text_strip")], (False, "ambiguous"))

    def test_effort_position_end_no_typeerror_and_exact_turn2_prefix(self):
        svc, tok = self._make_service(QWEN_TEMPLATE, qwen4=False, preserve_thinking=True)
        svc.effort_end = True
        msgs = [{"role": "user", "content": "Explain effort_position=end."}]

        for kw, preserve in (
            ({"reasoning_effort": "low", "preserve_thinking": True}, True),
            ({"reasoning_effort": "low", "preserve_thinking": False}, False),
            ({"enable_thinking": False, "preserve_thinking": True}, True),
            ({"enable_thinking": False, "preserve_thinking": False}, False),
        ):
            with self.subTest(kw=kw):
                svc.preserve_thinking = preserve
                svc.preserve_thinking_configured = True
                prompt_ids, _, _ = svc.prepare(msgs, None, kw, max_new=64)
                ctx = svc.embeddings.precommit_ctx
                self.assertIsNotNone(ctx)
                warm_ids, reason = tp.build_precommit_token_ids(
                    svc, ctx, prompt_ids, "Short answer.", "Brief thought.", ()
                )
                self.assertEqual(reason, "")
                self.assertIsNotNone(warm_ids)
                asst = {"role": "assistant", "content": "Short answer.", "reasoning_content": "Brief thought."}
                turn2_ids = svc.encode_prompt(
                    msgs + [asst, {"role": "user", "content": "Follow up."}], None, kw, store=False
                )
                self.assertEqual(turn2_ids[:len(warm_ids)], warm_ids)
                self.assertIn(turn2_ids[len(warm_ids)], svc.turn_ids)

        # Inkling add_generation_prompt=False with enable_thinking=False must NOT append INK_TEXT_OPEN
        fixture_path = ROOT / "serve" / "fixtures" / "family_templates.json.gz"
        with gzip.open(fixture_path, "rt", encoding="utf-8") as fh:
            ink_entry = json.load(fh)["inkling"]
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "inkling.jinja"
            p.write_text(ink_entry["chat_template"], encoding="utf-8")
            tok_i = ByteTokenizer()
            tok_i.pre = ink_entry["pre"]
            svc_i = server.Service(server.MockEngine(tok_i, "ok", max_context=CTX), tok_i, ChatTemplate(p))
            self.addCleanup(svc_i._turn_precommit.shutdown)
            rendered = svc_i.render_prompt(msgs, None, {"enable_thinking": False, "add_generation_prompt": False})
            self.assertFalse(rendered.endswith(server.INK_TEXT_OPEN))

    def test_qwen4_same_prefix_precommit_and_cross_mode_prefix_identity(self):
        svc, tok = self._make_service(QWEN4_TEMPLATE, qwen4=True, preserve_thinking=True)
        svc.qwen4_same_prefix = True
        msgs = [{"role": "user", "content": "Explain Qwen4 same-prefix precommit."}]
        asst = {"role": "assistant", "content": "Short answer.", "reasoning_content": "Brief thought."}
        follow = {"role": "user", "content": "Follow up."}

        for kw_turn1, kw_turn2, preserve in (
            ({"enable_thinking": False, "preserve_thinking": False}, {"reasoning_effort": "low", "preserve_thinking": False}, False),
            ({"reasoning_effort": "low", "preserve_thinking": False}, {"enable_thinking": False, "preserve_thinking": False}, False),
            ({"enable_thinking": False, "preserve_thinking": True}, {"reasoning_effort": "low", "preserve_thinking": True}, True),
            ({"reasoning_effort": "low", "preserve_thinking": True}, {"enable_thinking": False, "preserve_thinking": True}, True),
        ):
            with self.subTest(kw_turn1=kw_turn1, kw_turn2=kw_turn2, preserve=preserve):
                svc.preserve_thinking = preserve
                svc.preserve_thinking_configured = True
                prompt_ids, _, _ = svc.prepare(msgs, None, kw_turn1, max_new=64)
                ctx = svc.embeddings.precommit_ctx
                self.assertIsNotNone(ctx)
                warm_ids, reason = tp.build_precommit_token_ids(
                    svc, ctx, prompt_ids, "Short answer.", "Brief thought.", ()
                )
                self.assertEqual(reason, "")
                self.assertIsNotNone(warm_ids)
                turn2_ids = svc.encode_prompt(msgs + [asst, follow], None, kw_turn2, store=False)
                self.assertEqual(turn2_ids[:len(warm_ids)], warm_ids)
                self.assertIn(turn2_ids[len(warm_ids)], svc.turn_ids)
                self.assertIn("Reasoning effort is set to low.", tok.decode(warm_ids))
                fake_eng = types.SimpleNamespace(turn_ids=svc.turn_ids, effort_tail_ids=())
                self.assertEqual(
                    server.StrataEngine.turn_key(fake_eng, turn2_ids),
                    f" turn_at={turn2_ids.index(next(iter(svc.turn_ids)), len(warm_ids) + 1)}",
                )

    def test_gemma4_bpe_no_dangling_turn_opener_and_turn_key_points_to_assistant(self):
        class _Gemma4BpeTok(ByteTokenizer):
            SPECIALS = [
                "<|turn>", "<turn|>", "<|thought>", "<thought|>",
                "<|tool_response>", "<tool_response|>",
            ]
            WORDS = ["model", "user"]

            def encode_marked(self, text, parse_special=False, plain=()):
                out, marks, i = [], [], 0
                base_word = 256 + len(self.SPECIALS)
                while i < len(text):
                    matched = False
                    if parse_special and not any(a <= i < b for a, b in plain):
                        for k, s in enumerate(self.SPECIALS):
                            if text.startswith(s, i):
                                out.append(256 + k)
                                i += len(s)
                                marks.append((i, len(out)))
                                matched = True
                                break
                    if matched:
                        continue
                    for k, w in enumerate(self.WORDS):
                        if text.startswith(w, i):
                            out.append(base_word + k)
                            i += len(w)
                            matched = True
                            break
                    if not matched:
                        out.extend(text[i].encode("utf-8"))
                        i += 1
                return out, marks

            def decode(self, ids, errors="replace"):
                base_word = 256 + len(self.SPECIALS)
                raw = bytearray()
                for t in ids:
                    if t >= base_word:
                        raw += self.WORDS[t - base_word].encode()
                    elif t >= 256:
                        raw += self.SPECIALS[t - 256].encode()
                    else:
                        raw.append(t)
                return raw.decode("utf-8", errors=errors)

        fixture_path = ROOT / "serve" / "fixtures" / "family_templates.json.gz"
        with gzip.open(fixture_path, "rt", encoding="utf-8") as fh:
            g4_entry = json.load(fh)["gemma4"]
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "gemma4.jinja"
            p.write_text(g4_entry["chat_template"], encoding="utf-8")
            tok = _Gemma4BpeTok()
            tok.pre = g4_entry["pre"]
            eng = _RecordingMockEngine(tok, "ok", max_context=CTX)
            svc = server.Service(eng, tok, ChatTemplate(p))
            self.addCleanup(svc._turn_precommit.shutdown)
            svc.preserve_thinking = True
            svc.preserve_thinking_configured = True
            svc.proactive_turn_precommit = True

            msgs = [{"role": "user", "content": "Hello Gemma 4."}]
            kw = {"enable_thinking": True, "preserve_thinking": True}
            prompt_ids, _, _ = svc.prepare(msgs, None, kw, max_new=64)
            ctx = svc.embeddings.precommit_ctx
            self.assertIsNotNone(ctx)

            warm_ids, reason = tp.build_precommit_token_ids(
                svc, ctx, prompt_ids, "Plain Gemma 4 reply.", "", ()
            )
            self.assertEqual(reason, "")
            self.assertIsNotNone(warm_ids)
            self.assertNotIn(warm_ids[-1], svc.turn_ids)

            asst = {"role": "assistant", "content": "Plain Gemma 4 reply."}
            turn2_ids = svc.encode_prompt(
                msgs + [asst, {"role": "user", "content": "Follow up."}], None, kw, store=False
            )
            self.assertEqual(turn2_ids[:len(warm_ids)], warm_ids)
            self.assertIn(turn2_ids[len(warm_ids)], svc.turn_ids)

            # StrataEngine.turn_key(warm_ids) must point at the assistant turn, NOT len(warm_ids) - 1
            fake_eng = types.SimpleNamespace(turn_ids=svc.turn_ids, effort_tail_ids=())
            turn_key = server.StrataEngine.turn_key(fake_eng, warm_ids)
            prompt_turn_pos = next(i for i in range(len(prompt_ids) - 1, 0, -1) if prompt_ids[i] in svc.turn_ids)
            self.assertEqual(turn_key, f" turn_at={prompt_turn_pos}")
            self.assertNotEqual(turn_key, f" turn_at={len(warm_ids) - 1}")


class SubprocessWireProtocolTests(unittest.TestCase):
    def _spawn_engine(self, *, info: str = "", reply_text: str = "thinking</think>\n\nHello!<|im_end|>",
                      extra_args: list[str] | None = None):
        tok = ByteTokenizer()
        reply_ids = tok.encode(reply_text, parse_special=True)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        script = Path(tmp.name) / "fake_precommit_engine.py"
        script.write_text(FAKE_PRECOMMIT_ENGINE, encoding="utf-8")
        log_file = Path(tmp.name) / "wire.log"
        started_file = Path(tmp.name) / "started.txt"
        cmd_args = [
            "--log", str(log_file),
            "--started", str(started_file),
            "--reply-ids", ",".join(str(x) for x in reply_ids),
        ]
        if info:
            cmd_args += ["--info", info]
        if extra_args:
            cmd_args += list(extra_args)
        real_popen = server.subprocess.Popen
        with mock.patch.object(
            server.subprocess,
            "Popen",
            lambda cmd, **kw: real_popen(
                [sys.executable, str(script), *cmd[1:]]
                if isinstance(cmd, (list, tuple)) and cmd and cmd[0] == "strata-poly"
                else cmd,
                **kw,
            ),
        ):
            eng = server.StrataEngine("strata-poly", cmd_args)
        self.addCleanup(eng.close)
        return eng, tok, log_file, started_file

    def test_restart_fresh_info_keys_includes_prefill_commit_end(self):
        self.assertIn("prefill_commit_end", server.StrataEngine._RESTART_FRESH_INFO_KEYS)

    def test_wire_emits_commit_end_when_advertised_and_omits_for_legacy_plus_cvec(self):
        # 1. Engine advertising prefill_commit_end=1 receives GEN 0 prefill=1 commit_end=1 (and cvec=0 when requested)
        eng_new, tok, log_new, _ = self._spawn_engine(
            info="all_cached=1 prefill_commit_end=1 engine=0.1.66"
        )
        svc_new = server.Service(eng_new, tok, ChatTemplate(QWEN_TEMPLATE))
        self.addCleanup(svc_new._turn_precommit.shutdown)
        svc_new._turn_precommit.set_config(tp.TurnPrecommitConfig(enabled=True, debounce_s=0.01))

        msgs = [{"role": "user", "content": "Say hello."}]
        ids, thinking, max_new = svc_new.prepare(msgs, None, {}, max_new=64, req={"cvec": False})
        with contextlib.redirect_stdout(io.StringIO()):
            list(svc_new.run(ids, thinking, None, max_new, {"cvec": False}, threading.Event()))

        self.assertTrue(_wait_until(lambda: svc_new.turn_precommit_stats()["committed"] == 1))
        gen_lines_new = [ln for ln in log_new.read_text(encoding="utf-8").splitlines() if ln.startswith("GEN ")]
        self.assertEqual(len(gen_lines_new), 2)
        self.assertIn(" cvec=0 ", gen_lines_new[0] + " ")
        self.assertIn(" prefill=1 ", gen_lines_new[1])
        self.assertIn(" commit_end=1 ", gen_lines_new[1])
        self.assertIn(" cvec=0 ", gen_lines_new[1] + " ")
        self.assertNotIn("ephemeral=1", gen_lines_new[1])

        # 2. Legacy engine WITHOUT prefill_commit_end=1 receives GEN 0 prefill=1 WITHOUT commit_end=1
        eng_old, tok_old, log_old, _ = self._spawn_engine(info="all_cached=1 engine=0.1.65")
        svc_old = server.Service(eng_old, tok_old, ChatTemplate(QWEN_TEMPLATE))
        self.addCleanup(svc_old._turn_precommit.shutdown)
        svc_old._turn_precommit.set_config(tp.TurnPrecommitConfig(enabled=True, debounce_s=0.01))

        ids2, thinking2, max_new2 = svc_old.prepare(msgs, None, {}, max_new=64)
        with contextlib.redirect_stdout(io.StringIO()):
            list(svc_old.run(ids2, thinking2, None, max_new2, {}, threading.Event()))

        self.assertTrue(_wait_until(lambda: svc_old.turn_precommit_stats()["committed"] == 1))
        gen_lines_old = [ln for ln in log_old.read_text(encoding="utf-8").splitlines() if ln.startswith("GEN ")]
        self.assertEqual(len(gen_lines_old), 2)
        self.assertIn(" prefill=1 ", gen_lines_old[1])
        self.assertNotIn("commit_end=", gen_lines_old[1])

    def test_mid_prefill_preemption_sends_fast_stop_and_unblocks_real_request(self):
        eng, tok, log_file, started_file = self._spawn_engine(
            info="all_cached=1 prefill_commit_end=1 engine=0.1.66",
            extra_args=["--slow-prefill"],
        )
        svc = server.Service(eng, tok, ChatTemplate(QWEN_TEMPLATE))
        self.addCleanup(svc._turn_precommit.shutdown)
        svc._turn_precommit.set_config(tp.TurnPrecommitConfig(enabled=True, debounce_s=0.01))

        msgs = [{"role": "user", "content": "First turn"}]
        ids, thinking, max_new = svc.prepare(msgs, None, {}, max_new=64)
        with contextlib.redirect_stdout(io.StringIO()):
            list(svc.run(ids, thinking, None, max_new, {}, threading.Event()))

        # Wait until the background precommit has entered slow prefill on the fake subprocess.
        self.assertTrue(_wait_until(lambda: started_file.exists(), timeout=3.0))

        # A real request arrives -> must send STOP quickly (~15 ms fast-poll) and run without blocking!
        t0 = time.monotonic()
        ids2, thinking2, max_new2 = svc.prepare([{"role": "user", "content": "Second turn"}], None, {}, max_new=64)
        with contextlib.redirect_stdout(io.StringIO()):
            evs = list(svc.run(ids2, thinking2, None, max_new2, {}, threading.Event()))
        elapsed_s = time.monotonic() - t0
        done = next(p for k, p in evs if k == "done")
        self.assertEqual(done["finish"], "stop")
        self.assertLess(elapsed_s, 1.5, f"real request stalled behind slow precommit: {elapsed_s:.3f}s")

        wire_lines = log_file.read_text(encoding="utf-8").splitlines()
        self.assertIn("STOP", wire_lines)
        self.assertGreaterEqual(svc.turn_precommit_stats()["preempted"], 1)

    def test_wire_emits_prefix_at_when_shared_prefix_active_and_omits_when_disabled(self):
        long_sys = "System instructions for shared prefix caching. " * 10  # > 256 bytes/tokens under ByteTokenizer
        msgs = [
            {"role": "system", "content": long_sys},
            {"role": "user", "content": "Say hello."},
        ]

        # 1. prefix_at=1 and shared_prefix_mib=512 -> emits prefix_at=<end> on precommit GEN
        eng_on, tok_on, log_on, _ = self._spawn_engine(
            info="all_cached=1 prefill_commit_end=1 prefix_at=1 shared_prefix_mib=512 engine=0.1.66"
        )
        svc_on = server.Service(eng_on, tok_on, ChatTemplate(QWEN_TEMPLATE))
        self.addCleanup(svc_on._turn_precommit.shutdown)
        svc_on._turn_precommit.set_config(tp.TurnPrecommitConfig(enabled=True, debounce_s=0.01))
        ids_on, thinking_on, max_on = svc_on.prepare(msgs, None, {}, max_new=64)
        expected_sys_end = svc_on._system_turn_end(ids_on)
        self.assertIsNotNone(expected_sys_end)
        self.assertGreaterEqual(expected_sys_end, 256)
        with contextlib.redirect_stdout(io.StringIO()):
            list(svc_on.run(ids_on, thinking_on, None, max_on, {}, threading.Event()))
        self.assertTrue(_wait_until(lambda: svc_on.turn_precommit_stats()["committed"] == 1))
        gen_on = [ln for ln in log_on.read_text(encoding="utf-8").splitlines() if ln.startswith("GEN ")]
        self.assertEqual(len(gen_on), 2)
        self.assertIn(" prefill=1 ", gen_on[1])
        self.assertIn(" commit_end=1 ", gen_on[1])
        self.assertIn(f" prefix_at={expected_sys_end} ", gen_on[1])

        # 2. shared_prefix_mib=0 -> omits prefix_at=
        eng_zero, tok_zero, log_zero, _ = self._spawn_engine(
            info="all_cached=1 prefill_commit_end=1 prefix_at=1 shared_prefix_mib=0 engine=0.1.66"
        )
        svc_zero = server.Service(eng_zero, tok_zero, ChatTemplate(QWEN_TEMPLATE))
        self.addCleanup(svc_zero._turn_precommit.shutdown)
        svc_zero._turn_precommit.set_config(tp.TurnPrecommitConfig(enabled=True, debounce_s=0.01))
        ids_z, thinking_z, max_z = svc_zero.prepare(msgs, None, {}, max_new=64)
        with contextlib.redirect_stdout(io.StringIO()):
            list(svc_zero.run(ids_z, thinking_z, None, max_z, {}, threading.Event()))
        self.assertTrue(_wait_until(lambda: svc_zero.turn_precommit_stats()["committed"] == 1))
        gen_zero = [ln for ln in log_zero.read_text(encoding="utf-8").splitlines() if ln.startswith("GEN ")]
        self.assertEqual(len(gen_zero), 2)
        self.assertIn(" commit_end=1 ", gen_zero[1])
        self.assertNotIn("prefix_at=", gen_zero[1])

        # 3. prefix_at absent from INFO -> omits prefix_at=
        eng_no, tok_no, log_no, _ = self._spawn_engine(
            info="all_cached=1 prefill_commit_end=1 shared_prefix_mib=512 engine=0.1.66"
        )
        svc_no = server.Service(eng_no, tok_no, ChatTemplate(QWEN_TEMPLATE))
        self.addCleanup(svc_no._turn_precommit.shutdown)
        svc_no._turn_precommit.set_config(tp.TurnPrecommitConfig(enabled=True, debounce_s=0.01))
        ids_n, thinking_n, max_n = svc_no.prepare(msgs, None, {}, max_new=64)
        with contextlib.redirect_stdout(io.StringIO()):
            list(svc_no.run(ids_n, thinking_n, None, max_n, {}, threading.Event()))
        self.assertTrue(_wait_until(lambda: svc_no.turn_precommit_stats()["committed"] == 1))
        gen_no = [ln for ln in log_no.read_text(encoding="utf-8").splitlines() if ln.startswith("GEN ")]
        self.assertEqual(len(gen_no), 2)
        self.assertIn(" commit_end=1 ", gen_no[1])
        self.assertNotIn("prefix_at=", gen_no[1])

    def test_loaded_cvec_state_pinned_across_debounce_toggle(self):
        orig_cvec = dict(server.CVEC_STATE)
        self.addCleanup(server.CVEC_STATE.update, orig_cvec)

        # When loaded=False, prepare() leaves cvec=None so default wire protocol is unchanged
        server.CVEC_STATE.update(loaded=False, enabled=True)
        eng, tok, log_file, _ = self._spawn_engine(
            info="all_cached=1 prefill_commit_end=1 engine=0.1.66"
        )
        svc = server.Service(eng, tok, ChatTemplate(QWEN_TEMPLATE))
        self.addCleanup(svc._turn_precommit.shutdown)
        svc._turn_precommit.set_config(tp.TurnPrecommitConfig(enabled=True, debounce_s=0.08))
        msgs = [{"role": "user", "content": "Pin cvec state"}]
        svc.prepare(msgs, None, {}, max_new=64)
        self.assertIsNone(svc.embeddings.precommit_ctx.cvec)
        svc.drop_embeddings()

        # When loaded=True & enabled=True, prepare() pins cvec=1 even if UI flips enabled=False during debounce
        server.CVEC_STATE.update(loaded=True, enabled=True)
        ids, thinking, max_new = svc.prepare(msgs, None, {}, max_new=64)
        self.assertEqual(svc.embeddings.precommit_ctx.cvec, 1)
        with contextlib.redirect_stdout(io.StringIO()):
            list(svc.run(ids, thinking, None, max_new, {}, threading.Event()))
        # Flip global UI toggle OFF while precommit is waiting in debounce
        server.CVEC_STATE["enabled"] = False
        self.assertTrue(_wait_until(lambda: svc.turn_precommit_stats()["committed"] == 1))

        gen_lines = [ln for ln in log_file.read_text(encoding="utf-8").splitlines() if ln.startswith("GEN ")]
        self.assertEqual(len(gen_lines), 2)
        self.assertIn(" prefill=1 ", gen_lines[1])
        self.assertIn(" commit_end=1 ", gen_lines[1])
        self.assertIn(" cvec=1 ", gen_lines[1] + " ")
        self.assertNotIn(" cvec=0 ", gen_lines[1] + " ")

    def test_wire_forwards_extra_marks_when_radix_prefix_enabled(self):
        msgs = [{"role": "user", "content": "Cache breakpoints test " * 20}]

        # 1. radix_prefix=1 -> extra_marks forwarded on GEN 0 prefill=1 commit_end=1
        eng_on, tok_on, log_on, _ = self._spawn_engine(
            info="all_cached=1 prefill_commit_end=1 radix_prefix=1 engine=0.1.66"
        )
        svc_on = server.Service(eng_on, tok_on, ChatTemplate(QWEN_TEMPLATE))
        self.addCleanup(svc_on._turn_precommit.shutdown)
        svc_on._turn_precommit.set_config(tp.TurnPrecommitConfig(enabled=True, debounce_s=0.01))
        ids_on, thinking_on, max_on = svc_on.prepare(msgs, None, {}, max_new=64)
        with contextlib.redirect_stdout(io.StringIO()):
            list(svc_on.run(ids_on, thinking_on, None, max_on, {}, threading.Event(), cache_marks=[50, 120]))
        self.assertTrue(_wait_until(lambda: svc_on.turn_precommit_stats()["committed"] == 1))
        gen_on = [ln for ln in log_on.read_text(encoding="utf-8").splitlines() if ln.startswith("GEN ")]
        self.assertEqual(len(gen_on), 2)
        self.assertIn(" commit_end=1 ", gen_on[1])
        self.assertIn(" extra_marks=50,120 ", gen_on[1])

        # 2. radix_prefix=0 -> extra_marks omitted
        eng_off, tok_off, log_off, _ = self._spawn_engine(
            info="all_cached=1 prefill_commit_end=1 radix_prefix=0 engine=0.1.66"
        )
        svc_off = server.Service(eng_off, tok_off, ChatTemplate(QWEN_TEMPLATE))
        self.addCleanup(svc_off._turn_precommit.shutdown)
        svc_off._turn_precommit.set_config(tp.TurnPrecommitConfig(enabled=True, debounce_s=0.01))
        ids_off, thinking_off, max_off = svc_off.prepare(msgs, None, {}, max_new=64)
        with contextlib.redirect_stdout(io.StringIO()):
            list(svc_off.run(ids_off, thinking_off, None, max_off, {}, threading.Event(), cache_marks=[50, 120]))
        self.assertTrue(_wait_until(lambda: svc_off.turn_precommit_stats()["committed"] == 1))
        gen_off = [ln for ln in log_off.read_text(encoding="utf-8").splitlines() if ln.startswith("GEN ")]
        self.assertEqual(len(gen_off), 2)
        self.assertNotIn("extra_marks=", gen_off[1])

    def test_solo_live_untouched_during_commit_end_prefill(self):
        eng, tok, _, started_file = self._spawn_engine(
            info="all_cached=1 prefill_commit_end=1 engine=0.1.66",
            extra_args=["--slow-prefill"],
        )
        svc = server.Service(eng, tok, ChatTemplate(QWEN_TEMPLATE))
        self.addCleanup(svc._turn_precommit.shutdown)
        svc._turn_precommit.set_config(tp.TurnPrecommitConfig(enabled=True, debounce_s=0.01))

        ids, thinking, max_new = svc.prepare([{"role": "user", "content": "Hide solo_live"}], None, {}, max_new=64)
        with contextlib.redirect_stdout(io.StringIO()):
            list(svc.run(ids, thinking, None, max_new, {}, threading.Event()))

        self.assertTrue(_wait_until(lambda: started_file.exists(), timeout=3.0))
        # While slow commit_end prefill is actively running on the engine, _solo_live must remain None!
        self.assertIsNone(eng._solo_live)
        self.assertEqual(eng._slot_status_entries(), [{"slot": 0, "state": "idle", "held_tokens": 0}])
        svc._turn_precommit.cancel_and_wait()
        self.assertIsNone(eng._solo_live)


class ConcurrencyPreemptionAndLifecycleTests(unittest.TestCase):
    def _make_service(self, *, debounce_s: float = 0.05, script: str = "thought</think>\n\nReply."):
        tok = ByteTokenizer()
        eng = _RecordingMockEngine(tok, script, max_context=CTX)
        svc = server.Service(eng, tok, ChatTemplate(QWEN_TEMPLATE))
        self.addCleanup(svc._turn_precommit.shutdown)
        svc._turn_precommit.set_config(tp.TurnPrecommitConfig(enabled=True, debounce_s=debounce_s))
        return svc, eng, tok

    def test_debounce_preemption_cancels_before_any_prefill(self):
        svc, eng, _ = self._make_service(debounce_s=0.40)
        ids, thinking, max_new = svc.prepare([{"role": "user", "content": "Hi"}], None, {}, max_new=64)
        with contextlib.redirect_stdout(io.StringIO()):
            list(svc.run(ids, thinking, None, max_new, {}, threading.Event()))

        self.assertEqual(svc.turn_precommit_stats()["scheduled"], 1)
        # New request arrives well before the 400 ms debounce expires
        svc._turn_precommit.on_request_start()
        self.assertTrue(_wait_until(lambda: not _precommit_threads(), timeout=2.0))
        self.assertEqual(eng.prefill_calls, [])
        self.assertEqual(svc.turn_precommit_stats()["preempted"], 1)

    def test_multi_room_expected_gen_prevents_cross_room_bleed(self):
        svc, eng, _ = self._make_service(debounce_s=0.01)
        msgs_a = [{"role": "user", "content": "Room A question"}]
        ids_a, thinking_a, max_a = svc.prepare(msgs_a, None, {}, max_new=64)
        cancel_a = threading.Event()

        # Run Room A partially; before Room A finishes, Room B enters _interactive_preempt() / _run()
        gen_a = svc.run(ids_a, thinking_a, None, max_a, {}, cancel_a)
        first_item = next(gen_a)
        self.assertIsNotNone(first_item)
        # Room B arrives and bumps generation while Room A is still finishing
        svc._turn_precommit.on_request_start()
        with contextlib.redirect_stdout(io.StringIO()):
            for _ in gen_a:
                pass
        time.sleep(0.05)
        self.assertEqual(eng.prefill_calls, [])
        self.assertGreaterEqual(svc.turn_precommit_stats()["skipped_busy"], 1)

    def test_immutable_cancel_still_tracks_generation_and_commits(self):
        svc, eng, _ = self._make_service(debounce_s=0.01)
        ids, thinking, max_new = svc.prepare([{"role": "user", "content": "Immutable cancel"}], None, {}, max_new=64)
        cancel = _ImmutableCancel()
        with contextlib.redirect_stdout(io.StringIO()):
            list(svc.run(ids, thinking, None, max_new, {}, cancel))
        self.assertTrue(_wait_until(lambda: svc.turn_precommit_stats()["committed"] == 1))
        self.assertEqual(len(eng.prefill_calls), 1)

    def test_busy_engine_guards_skip_cleanly(self):
        # 1. fifo held
        svc, eng, _ = self._make_service(debounce_s=0.01)
        ids, _, _ = svc.prepare([{"role": "user", "content": "busy fifo"}], None, {}, max_new=64)
        ctx = svc.embeddings.precommit_ctx
        with svc.fifo:
            svc._turn_precommit.schedule(ctx, ids, "Answer", "Thought")
            self.assertTrue(_wait_until(lambda: svc.turn_precommit_stats()["skipped_busy"] == 1))
        self.assertEqual(eng.prefill_calls, [])

        # 2. real_requests_pending > 0
        with svc.status_lock:
            svc.real_requests_pending = 1
        try:
            svc._turn_precommit.schedule(ctx, ids, "Answer", "Thought")
            self.assertTrue(_wait_until(lambda: svc.turn_precommit_stats()["skipped_busy"] == 2))
        finally:
            with svc.status_lock:
                svc.real_requests_pending = 0

        # 3. pin_preempt set
        svc.pin_preempt.set()
        try:
            svc._turn_precommit.schedule(ctx, ids, "Answer", "Thought")
            self.assertTrue(_wait_until(lambda: svc.turn_precommit_stats()["skipped_busy"] == 3))
        finally:
            svc.pin_preempt.clear()

        # 4. --batch ctl held
        eng.batch = 2
        eng.ctl = threading.Lock()
        eng._ctl_held = False
        eng.slot_cv = threading.Condition()
        eng.slot_busy = [False, False]
        with eng.ctl:
            svc._turn_precommit.schedule(ctx, ids, "Answer", "Thought")
            self.assertTrue(_wait_until(lambda: svc.turn_precommit_stats()["skipped_busy"] == 4))
        self.assertFalse(eng._ctl_held)

        # 5. --batch slot_busy active
        eng.slot_busy = [True, False]
        try:
            svc._turn_precommit.schedule(ctx, ids, "Answer", "Thought")
            self.assertTrue(_wait_until(lambda: svc.turn_precommit_stats()["skipped_busy"] == 5))
        finally:
            eng.slot_busy = [False, False]
        self.assertFalse(eng._ctl_held)
        self.assertEqual(eng.prefill_calls, [])

        # 6. Once batch is completely idle, precommit succeeds and restores _ctl_held=False!
        svc._turn_precommit.schedule(ctx, ids, "Answer", "Thought")
        self.assertTrue(_wait_until(lambda: svc.turn_precommit_stats()["committed"] == 1))
        self.assertFalse(eng._ctl_held)
        self.assertEqual(len(eng.prefill_calls), 1)

    def test_vision_quiescing_blocks_is_idle_and_skips_busy(self):
        svc, eng, _ = self._make_service(debounce_s=0.01)
        backend = tp.ServiceTurnPrecommitBackend(svc)
        ids, _, _ = svc.prepare([{"role": "user", "content": "Vision quiesce"}], None, {}, max_new=64)
        ctx = svc.embeddings.precommit_ctx

        with svc.status_lock:
            svc._vision_quiescing = True
        try:
            self.assertIs(backend.is_idle(), False)
            svc._turn_precommit.schedule(ctx, ids, "Answer", "Thought")
            self.assertTrue(_wait_until(lambda: svc.turn_precommit_stats()["skipped_busy"] == 1))
            self.assertEqual(eng.prefill_calls, [])
        finally:
            with svc.status_lock:
                svc._vision_quiescing = False

        self.assertIs(backend.is_idle(), True)
        svc._turn_precommit.schedule(ctx, ids, "Answer", "Thought")
        self.assertTrue(_wait_until(lambda: svc.turn_precommit_stats()["committed"] == 1))
        self.assertEqual(len(eng.prefill_calls), 1)

    def test_single_flight_coalescing_and_exception_recovery(self):
        svc, eng, _ = self._make_service(debounce_s=0.06)
        ids, _, _ = svc.prepare([{"role": "user", "content": "Coalesce"}], None, {}, max_new=64)
        ctx = svc.embeddings.precommit_ctx

        # Schedule two jobs inside debounce window -> second coalesces first
        self.assertTrue(svc._turn_precommit.schedule(ctx, ids, "First answer", "Thought 1"))
        self.assertTrue(svc._turn_precommit.schedule(ctx, ids, "Second answer", "Thought 2"))
        self.assertTrue(_wait_until(lambda: svc.turn_precommit_stats()["committed"] == 1))
        st = svc.turn_precommit_stats()
        self.assertEqual(st["scheduled"], 2)
        self.assertEqual(st["coalesced"], 1)
        self.assertEqual(len(eng.prefill_calls), 1)
        self.assertIn("Second answer", svc.tok.decode(eng.prefill_calls[0]["ids"]))

        # Exception during prefill increments errors without killing scheduler; next turn still works!
        svc._turn_precommit.set_config(tp.TurnPrecommitConfig(enabled=True, debounce_s=0.01))
        eng.prefill_error = RuntimeError("transient gpu error")
        with contextlib.redirect_stdout(io.StringIO()):
            svc._turn_precommit.schedule(ctx, ids, "Third answer", "Thought 3")
            self.assertTrue(_wait_until(lambda: svc.turn_precommit_stats()["errors"] == 1))

        svc._turn_precommit.schedule(ctx, ids, "Fourth answer", "Thought 4")
        self.assertTrue(_wait_until(lambda: svc.turn_precommit_stats()["committed"] == 2))
        self.assertIn("Fourth answer", svc.tok.decode(eng.prefill_calls[-1]["ids"]))

    def test_idle_unload_and_status_metrics_unmodified_by_precommit(self):
        svc, eng, _ = self._make_service(debounce_s=0.01)
        ids, thinking, max_new = svc.prepare([{"role": "user", "content": "Metrics"}], None, {}, max_new=64)
        with contextlib.redirect_stdout(io.StringIO()):
            list(svc.run(ids, thinking, None, max_new, {}, threading.Event()))

        last_req_before = svc.last_request_at
        totals_before = dict(svc.totals)
        # Wait for precommit to finish
        self.assertTrue(_wait_until(lambda: svc.turn_precommit_stats()["committed"] == 1))
        self.assertEqual(svc.last_request_at, last_req_before)
        self.assertEqual(svc.totals, totals_before)
        self.assertFalse(svc.status.get("busy"))
        self.assertEqual(svc.terminal_requests, {})

    def test_unload_switch_and_shutdown_cancel_and_join_zero_lingering_threads(self):
        # 1. unload() cancels active precommit cleanly and joins worker thread before unloading engine
        svc, eng, _ = self._make_service(debounce_s=0.01)
        eng.prefill_gate = threading.Event()
        unloaded = [False]

        def fake_unload():
            unloaded[0] = True

        eng.unload = fake_unload
        ids, _, _ = svc.prepare([{"role": "user", "content": "Unload test"}], None, {}, max_new=64)
        ctx = svc.embeddings.precommit_ctx
        svc._turn_precommit.schedule(ctx, ids, "Answer", "Thought")
        self.assertTrue(eng.prefill_started.wait(timeout=2.0))

        with contextlib.redirect_stdout(io.StringIO()):
            res = svc.unload()
        self.assertEqual(res, "unloaded")
        self.assertTrue(unloaded[0])
        self.assertEqual(_precommit_threads(), [])
        self.assertGreaterEqual(svc.turn_precommit_stats()["preempted"], 1)

        # 2. _switch_to() cancels active precommit before acquiring fifo (even if target config is validated first)
        svc2, eng2, _ = self._make_service(debounce_s=0.01)
        eng2.prefill_gate = threading.Event()
        ids2, _, _ = svc2.prepare([{"role": "user", "content": "Switch test"}], None, {}, max_new=64)
        ctx2 = svc2.embeddings.precommit_ctx
        svc2._turn_precommit.schedule(ctx2, ids2, "Answer", "Thought")
        self.assertTrue(eng2.prefill_started.wait(timeout=2.0))

        cancel_called = []
        orig_cancel = svc2._turn_precommit.cancel_and_wait

        def spy_cancel(*a, **kw):
            cancel_called.append(True)
            return orig_cancel(*a, **kw)

        svc2._turn_precommit.cancel_and_wait = spy_cancel
        with mock.patch.object(svc2, "model_config", return_value=({}, {}, svc2.tok, svc2.template)):
            # Force ModelBusy right after fifo acquisition so we don't try to spawn a real model
            with svc2.status_lock:
                svc2.status["busy"] = True
            try:
                with self.assertRaises(server.ModelBusy):
                    svc2._switch_to({"id": "other"})
            finally:
                with svc2.status_lock:
                    svc2.status["busy"] = False
        self.assertTrue(cancel_called)
        self.assertEqual(_precommit_threads(), [])

        # 3. server.shutdown() shuts down turn_precommit BEFORE engine.close()
        svc3, eng3, _ = self._make_service(debounce_s=0.01)
        eng3.prefill_gate = threading.Event()
        order: list[str] = []
        orig_shut = svc3._turn_precommit.shutdown

        def spy_shut(*a, **kw):
            order.append("precommit_shutdown")
            return orig_shut(*a, **kw)

        svc3._turn_precommit.shutdown = spy_shut
        eng3.close = lambda: order.append("engine_close")
        dummy_httpd = mock.Mock()
        dummy_httpd.shutdown.side_effect = lambda: order.append("httpd_shutdown")

        ids3, _, _ = svc3.prepare([{"role": "user", "content": "Shutdown test"}], None, {}, max_new=64)
        ctx3 = svc3.embeddings.precommit_ctx
        svc3._turn_precommit.schedule(ctx3, ids3, "Answer", "Thought")
        self.assertTrue(eng3.prefill_started.wait(timeout=2.0))

        server.shutdown(svc3, dummy_httpd)
        self.assertEqual(order, ["httpd_shutdown", "precommit_shutdown", "engine_close"])
        self.assertEqual(_precommit_threads(), [])
        # Idempotent shutdown & post-shutdown schedule is ignored
        orig_shut()
        self.assertIs(svc3._turn_precommit.schedule(ctx3, ids3, "Late", ""), False)

    def test_prepare_slot_action_vram_and_begin_drain_preempt_and_bump_gen(self):
        # 1. prepare() preempts pending precommit immediately before tokenization completes
        svc, eng, _ = self._make_service(debounce_s=0.40)
        ids, _, _ = svc.prepare([{"role": "user", "content": "Turn 1"}], None, {}, max_new=64)
        ctx = svc.embeddings.precommit_ctx
        self.assertTrue(svc._turn_precommit.schedule(ctx, ids, "Reply 1", "Thought 1"))
        svc.prepare([{"role": "user", "content": "Turn 2"}], None, {}, max_new=64)
        self.assertTrue(_wait_until(lambda: not _precommit_threads(), timeout=2.0))
        self.assertEqual(eng.prefill_calls, [])
        self.assertEqual(svc.turn_precommit_stats()["preempted"], 1)

        # 2. slot_action(restore) cancels active precommit and rejects stale Room A expected_gen
        svc2, eng2, _ = self._make_service(debounce_s=0.01)
        eng2.prefill_gate = threading.Event()
        with tempfile.TemporaryDirectory() as td:
            sess_file = Path(td) / "roomB.bin"
            sess_file.write_bytes(b"fake-session")
            svc2.slot_save_path = td
            restored = []
            eng2.session_file = lambda action, path: (restored.append((action, path)) or {"tokens": 100, "bytes": 1024, "ms": 1.0})

            ids_a, _, _ = svc2.prepare([{"role": "user", "content": "Room A"}], None, {}, max_new=64)
            ctx_a = svc2.embeddings.precommit_ctx
            old_gen_a = svc2._turn_precommit.on_request_start()
            svc2._turn_precommit.schedule(ctx_a, ids_a, "Room A reply", "Thought", expected_gen=old_gen_a)
            self.assertTrue(eng2.prefill_started.wait(timeout=2.0))

            code, body = svc2.slot_action("0", "restore", "roomB.bin")
            self.assertEqual(code, 200, body)
            self.assertEqual(len(restored), 1)
            self.assertEqual(_precommit_threads(), [])
            # Stale Room A schedule with pre-restore expected_gen MUST be rejected (no overwrite of Room B!)
            self.assertIs(
                svc2._turn_precommit.schedule(ctx_a, ids_a, "Stale Room A", "", expected_gen=old_gen_a),
                False,
            )
            self.assertGreaterEqual(svc2.turn_precommit_stats()["skipped_busy"], 1)

        # 3. vram() cancels and joins active precommit before acquiring fifo
        svc3, eng3, _ = self._make_service(debounce_s=0.01)
        eng3.prefill_gate = threading.Event()
        eng3.info = {"prefill_commit_end": 1, "vram_elastic": 1}
        vram_calls = []
        eng3.vram = lambda reserve, device=None: (
            vram_calls.append(reserve) or {"vram_free_mib": 1000, "expert_cache_mib": 500,
                                           "expert_cache_full_mib": 1000, "expert_slots": 10}
        )
        ids3, _, _ = svc3.prepare([{"role": "user", "content": "VRAM test"}], None, {}, max_new=64)
        ctx3 = svc3.embeddings.precommit_ctx
        svc3._turn_precommit.schedule(ctx3, ids3, "Answer", "Thought")
        self.assertTrue(eng3.prefill_started.wait(timeout=2.0))
        with contextlib.redirect_stdout(io.StringIO()):
            out = svc3.vram(512)
        self.assertEqual(out["status"], "ok")
        self.assertEqual(vram_calls, [512])
        self.assertEqual(_precommit_threads(), [])

        # 4. begin_drain() aborts active precommit and blocks further scheduling via is_idle/draining
        svc4, eng4, _ = self._make_service(debounce_s=0.01)
        eng4.prefill_gate = threading.Event()
        ids4, _, _ = svc4.prepare([{"role": "user", "content": "Drain test"}], None, {}, max_new=64)
        ctx4 = svc4.embeddings.precommit_ctx
        svc4._turn_precommit.schedule(ctx4, ids4, "Answer", "Thought")
        self.assertTrue(eng4.prefill_started.wait(timeout=2.0))
        svc4.begin_drain()
        self.assertTrue(_wait_until(lambda: not _precommit_threads(), timeout=2.0))
        self.assertGreaterEqual(svc4.turn_precommit_stats()["preempted"], 1)

    def test_unload_vs_racing_schedule_expected_gen_no_toctou(self):
        svc, eng, _ = self._make_service(debounce_s=0.01)
        unloaded = [False]
        eng.unload = lambda: unloaded.__setitem__(0, True)

        ids, _, _ = svc.prepare([{"role": "user", "content": "Unload race"}], None, {}, max_new=64)
        ctx = svc.embeddings.precommit_ctx
        old_gen = svc._turn_precommit.on_request_start()

        # Simulate unload() calling cancel_and_wait() right before a finishing Service.run() calls schedule(old_gen)
        orig_cancel = svc._turn_precommit.cancel_and_wait
        race_result = []

        def cancel_then_race(*a, **kw):
            orig_cancel(*a, **kw)
            # Racing run() finally arrives between cancel_and_wait() and fifo.acquire()
            race_result.append(
                svc._turn_precommit.schedule(ctx, ids, "Racing reply", "Thought", expected_gen=old_gen)
            )

        svc._turn_precommit.cancel_and_wait = cancel_then_race
        with contextlib.redirect_stdout(io.StringIO()):
            res = svc.unload()
        self.assertEqual(res, "unloaded")
        self.assertTrue(unloaded[0])
        self.assertEqual(race_result, [False])
        self.assertEqual(_precommit_threads(), [])
        self.assertEqual(eng.prefill_calls, [])
        self.assertGreaterEqual(svc.turn_precommit_stats()["skipped_busy"], 1)


if __name__ == "__main__":
    unittest.main()
