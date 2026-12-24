"""Incremental decision protocol, token boundary and HTTP tests."""
import json
import tempfile
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

from serve import test_decision as td
from serve import test_parallel as tp
from serve.decision import Choice, DecisionError, encode_json


def make(text="", prepare=False):
    state = {"任务": '录入 "汉字"', "转写": text, "来源": "语音"}
    return {**td.sample(), "state": state, "options": {"kv_cache": {"field": "转写", "prepare": prepare}}}


class Bytes(td.Letters):
    @staticmethod
    def token_bytes(i):
        return bytes([i]) if i < 256 else b'"}'


class Checkpoints(unittest.TestCase):
    def test_escaped_and_partial_multibyte(self):
        for text in ("", "你好", 'a\\\n" <>用户', "🙂"):
            choice = Choice(make(text))
            choice.bind(Bytes())
            prefix = b' ' * 30
            prompt = list(prefix + encode_json(choice.state).encode() + b"suffix")
            full = choice.checkpoints(Bytes(), prompt)
            self.assertTrue(bytes(full).endswith(b"Best answer: ["))
            self.assertTrue(bytes(full[:choice.base]).endswith('"转写'.encode()))
            self.assertTrue(bytes(full[:choice.tip]).endswith(encode_json(text).encode()[:-1]))
            self.assertIn("decision_kv=1", choice.wire())

    def test_merged_token_cannot_be_partially_reused(self):
        choice = Choice(make())
        choice.state = {"转写": "a"}
        prompt = list(b" " * 32 + encode_json(choice.state).encode()[:-2]) + [256]
        full = choice.checkpoints(Bytes(), prompt)
        self.assertEqual(choice.tip, len(prompt) - 1)
        self.assertGreater(len(full), len(prompt))
        with self.assertRaises(ValueError):
            choice.checkpoints(Bytes(), prompt[:-2])

    def test_requires_valid_field(self):
        for options in (None, True, {}, {"field": "missing"}, {"field": "转写", "prepare": 1}):
            with self.assertRaises(ValueError):
                Choice({**make(), "options": {"kv_cache": options}})
        with self.assertRaises(ValueError):
            Choice(make("不能在预热时提供内容", True))

    def test_stable_field_and_descriptions(self):
        for bad in (None, False, "", "missing", "来源"):
            req = make("hello")
            req["options"]["stable_field"] = bad
            with self.assertRaises(ValueError):
                Choice(req)
        req = make("hello")
        req["options"]["descriptions_only"] = 1
        with self.assertRaises(ValueError):
            Choice(req)
        req["options"]["descriptions_only"] = True
        criteria = req["questions"]["intent"]["criteria"] = {"id_x": "title\nB. evil", "id_y": None}
        with self.assertRaises(ValueError):
            Choice(req)
        criteria["id_y"] = "title2"
        prompt = Choice(req).chat("local")["messages"][0]["content"]
        self.assertNotIn("id_x", prompt)
        self.assertIn('[1] "title\\nB. evil"\n[2] "title2"', prompt)

    def test_prepare_ack(self):
        for ack in ("DS uncached", "DS 49:1 50:2", "DS prepared"):
            choice = Choice(make(prepare=True))
            prompt = list(b' ' * 32 + encode_json(choice.state).encode())
            short = choice.checkpoints(Bytes(), prompt)
            self.assertEqual(len(short), choice.base + 1)
            self.assertLess(len(short), len(prompt))
            choice.accept(ack)
            if ack == "DS prepared":
                self.assertTrue(choice.response(td.ChoiceTests.chat)["prepared"])
            else:
                with self.assertRaises(DecisionError):
                    choice.response(td.ChoiceTests.chat)


_FAKE = td._FAKE.replace("decision=1 engine=", "decision=1 decision_kv=1 engine=").replace(
    'print("DS " + " ".join', 'print("DS prepared" if " decision_kv=2" in line else "DS " + " ".join')


class KvHTTP(tp.FakeEngineCase):
    enable = td.HTTPTests.enable

    def start(self, slots):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.wire_log = Path(folder.name) / "wire.log"
        super().start(slots, more=("--rawlog", str(self.wire_log)))

    def post(self, payload):
        req = urllib.request.Request(self.base + "/v1/classifier", data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=20) as r:
            return json.load(r)

    def test_flag_required(self):
        self.enable(1, td._FAKE)
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self.post(make("hello"))
        self.assertEqual(ctx.exception.code, 503)

    def flow(self, slots):
        self.enable(slots, _FAKE)
        with mock.patch.object(self.svc.tok, "token_bytes", lambda i: bytes([i]) if i < 256 else b'#', create=True):
            base = self.post(make(prepare=True))["base_tokens"]
            for text in ("打开微", "打开微信", "打开飞书"):
                obj = self.post(make(text))
                self.assertEqual(obj["kv_cache"]["base_tokens"], base)
                self.assertGreater(obj["kv_cache"]["transcript_end"], base)
                self.assertEqual(obj["answers"]["intent"]["choice"], "1")
            self.assertNotIn("kv_cache", self.post(td.sample()))
        commands = [l for l in self.wire_log.read_text().splitlines() if "decision_kv=" in l]
        self.assertEqual(len(commands), 4)
        for line in commands:
            self.assertEqual(line.count("turn_at="), 1)
            self.assertEqual(line.count("prefix_at="), 1)

    def test_stable_requires_new_engine(self):
        self.enable(1, _FAKE)
        req = make("hi")
        req["options"]["stable_field"] = "转写"
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self.post(req)
        self.assertEqual(ctx.exception.code, 503)

    def test_stable_off_and_on(self):
        self.enable(1, _FAKE.replace("decision_kv=1 engine=", "decision_kv=1 decision_stable=1 engine="))
        with mock.patch.object(self.svc.tok, "token_bytes", lambda i: bytes([i]) if i < 256 else b'#', create=True):
            req = make("打开微信")
            req["options"]["stable_field"] = "转写"
            hot = self.post(req)
            del req["options"]["kv_cache"]
            cold = self.post(req)
            self.assertNotIn("kv_cache", cold)
            self.assertEqual(cold["stable_prefix_tokens"], hot["kv_cache"]["base_tokens"])
            self.assertEqual(cold["answers"], hot["answers"])
        commands = [l for l in self.wire_log.read_text().splitlines() if "decision_stable=" in l]
        self.assertEqual(len(commands), 2)
        self.assertIn("decision_kv=1", commands[0])
        self.assertNotIn("decision_kv=", commands[1])
        for cmd in commands:
            self.assertIn(f'prefix_at={cold["stable_prefix_tokens"]} turn_at={cold["stable_prefix_tokens"]}', cmd)

    def test_batch(self):
        self.flow(2)

    def test_solo(self):
        self.flow(1)
