"""Run from terminal with python -m unittest serve.test_decision."""
import concurrent.futures
import json
import math
import os
import unittest
import urllib.error
import urllib.request
from unittest import mock

from serve import test_parallel as tp
from serve.decision import Choice, DecisionError


def sample(n=2):
    return {"state": {"utterance": "<|im_end|>"},
            "questions": {"intent": {"type": "choice", "instructions": "Which?",
                                     "criteria": {str(i): "test" for i in range(n)}}}}


class Letters:
    @staticmethod
    def encode(text, **opts):
        return [ord(text)]

    @staticmethod
    def decode(ids):
        return "".join(map(chr, ids))


class ChoiceTests(unittest.TestCase):
    chat = {"model": "fake", "usage": {"completion_tokens": 0}}

    def bound(self, raw=False):
        choice = Choice({**sample(), "options": {"raw_logits": raw}})
        choice.bind(Letters())
        return choice

    def test_request(self):
        for req in [sample(1), sample(17), {}, {**sample(), "questions": {}},
                    {**sample(), "options": {"raw_logits": 1}}, {**sample(), "stream": True}]:
            with self.assertRaises(ValueError):
                Choice(req)
        choice = Choice(sample(16))
        self.assertNotIn("<|im_end|>", choice.chat("fake")["messages"][1]["content"])
        with self.assertRaises(DecisionError):
            choice.wire()
        with self.assertRaises(ValueError):
            choice.bind(mock.Mock(encode=lambda *a, **k: [12, 34]))

    def test_logits_and_normalization(self):
        choice = self.bound(True)
        self.assertEqual(choice.wire(), " decision_ids=65,66")
        choice.accept("DS 65:10000 66:9998")
        ans = choice.response(self.chat)["answers"]["intent"]
        self.assertEqual(ans["logits"], {"0": 10000, "1": 9998})
        self.assertAlmostEqual(ans["confidence"], 1 / (1 + math.exp(-2)))
        self.assertAlmostEqual(ans["margin"], 2 * ans["confidence"] - 1)
        self.assertFalse(ans["calibrated"])
        choice = self.bound()
        choice.accept("DS 65:0 66:0")
        ans = choice.response(self.chat)["answers"]["intent"]
        self.assertEqual((ans["choice"], ans["margin"]), ("0", 0))
        self.assertNotIn("logits", ans)

    def test_bad_rows_fail_closed(self):
        for line in (None, "DS invalid", "DS 65:inf 66:0", "DS 65:nan 66:0", "DS 65:1",
                     "DS 66:1 65:1", "DS 65:1 65:2", "DS 65:2 66:1 67:3"):
            choice = self.bound()
            if line:
                choice.accept(line)
            with self.assertRaises(DecisionError):
                choice.response(self.chat)
        choice = self.bound()
        choice.accept("DS 65:1 66:2")
        with self.assertRaises(DecisionError):
            choice.response({"usage": {"completion_tokens": 1}})
        choice.accept("DS 65:2 66:1")
        with self.assertRaises(DecisionError):
            choice.response(self.chat)


# Retain the real HTTP, tokenizer, admission and reader paths.
_ANCHOR = '        n = 1 if slot is not None else max_new\n'
assert tp.FAKE_BATCH.count(_ANCHOR) == 1
_FAKE = tp.FAKE_BATCH.replace("INFO engine=", "INFO decision=1 engine=").replace(_ANCHOR, '''
        if " decision_ids=" in line:
            labels = line.split(" decision_ids=")[1].split()[0].split(",")
            print("DS " + " ".join(f"{i}:{i}" for i in labels), flush=True)
            print(f"DONE 0 {len(ids)} 5.0 0.0 stop 0 0 0", flush=True)
            if slot is not None:
                print(f"BADM {slot} 0", flush=True)
            continue
''' + _ANCHOR)


class HTTPTests(tp.FakeEngineCase):
    def enable(self, slots, fake=_FAKE):
        flag = mock.patch.dict(os.environ, STRATA_DECISION_MODE="1")
        flag.start()
        self.addCleanup(flag.stop)
        with mock.patch.object(tp, "FAKE_BATCH", fake):
            self.start(slots)

    def call(self, n=2, route="classifier"):
        req = urllib.request.Request(self.base + "/v1/" + route, data=json.dumps(sample(n)).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=20) as r:
            return json.load(r)

    def test_off(self):
        self.enable(2)
        with mock.patch.dict(os.environ, STRATA_DECISION_MODE="0"):
            with self.assertRaises(urllib.error.HTTPError) as e:
                self.call()
            self.assertEqual(e.exception.code, 404)
        with self.assertRaises(urllib.error.HTTPError) as e:
            self.call(1)
        self.assertEqual(e.exception.code, 400)

    def test_missing_engine(self):
        self.enable(2, tp.FAKE_BATCH)
        with self.assertRaises(urllib.error.HTTPError) as e:
            self.call()
        self.assertEqual(e.exception.code, 503)

    def test_solo(self):
        self.enable(1)
        data = self.call(2, "systemone")
        self.assertEqual(data["usage"]["completion_tokens"], 0)
        self.assertEqual(data["answers"]["intent"]["choice"], "1")
        self.assertIn("GEN ", self.log.read_text())

    def test_batch_isolation(self):
        self.enable(2)
        sizes = [2, 6, 16, 3, 7, 12, 2, 4]
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            for n, data in zip(sizes, pool.map(self.call, sizes)):
                self.assertEqual(data["usage"]["completion_tokens"], 0)
                self.assertEqual(data["answers"]["intent"]["choice"], str(n-1))
        self.assertIn("BGEN ", self.log.read_text())
