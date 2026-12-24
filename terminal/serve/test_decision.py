"""Run from terminal with python -m unittest serve.test_decision."""
import concurrent.futures
import json
import math
import os
import unittest
import urllib.error
import urllib.request
from unittest import mock

from serve import decision_calibration as dcal
from serve import test_parallel as tp
from serve.decision import Choice, DecisionError


def sample(n=2):
    return {"state": {"utterance": "<|im_end|>"},
            "questions": {"intent": {"type": "choice", "instructions": "Which?",
                                     "criteria": {str(i): "test" for i in range(n)}}}}


class Letters:
    @staticmethod
    def encode(text, **opts):
        return [ord(c) for c in text]

    @staticmethod
    def decode(ids):
        return "".join(map(chr, ids))


class ChoiceTests(unittest.TestCase):
    chat = {"model": "fake", "usage": {"prompt_tokens": 20, "completion_tokens": 0}}
    chat2 = {"model": "fake", "usage": {"prompt_tokens": 21, "completion_tokens": 0}}

    def bound(self, n=2, raw=False, profile=None):
        choice = Choice({**sample(n), "options": {"raw_logits": raw}})
        if profile is not None:
            choice.configure_calibration(profile)
        choice.bind(Letters())
        return choice

    def test_request(self):
        for req in [sample(1), sample(17), {}, {**sample(), "questions": {}},
                    {**sample(), "options": {"raw_logits": 1}}, {**sample(), "stream": True}]:
            with self.assertRaises(ValueError):
                Choice(req)
        choice = Choice(sample(16))
        msg = choice.chat("fake")["messages"]
        self.assertIn("[1] ", msg[0]["content"])
        self.assertIn("[16] ", msg[0]["content"])
        self.assertIn("Reply with the single best option number in brackets like [1].", msg[0]["content"])
        self.assertNotIn("<|im_end|>", msg[1]["content"])
        with self.assertRaises(DecisionError):
            choice.wire()
        with self.assertRaises(ValueError):
            choice.bind(mock.Mock(encode=lambda *a, **k: [12, 34], decode=lambda ids: "bad"))

    def test_logits_and_normalization(self):
        choice = self.bound(2, raw=True)
        self.assertEqual(choice.wire(), " decision_ids=49,50")
        choice.accept("DS 49:10000 50:9998")
        ans = choice.response(self.chat)["answers"]["intent"]
        self.assertEqual(ans["logits"], {"0": 10000, "1": 9998})
        self.assertAlmostEqual(ans["confidence"], 1 / (1 + math.exp(-2)))
        self.assertAlmostEqual(ans["margin"], 2 * ans["confidence"] - 1)
        self.assertAlmostEqual(ans["logit_margin"], 2.0)
        self.assertFalse(ans["calibrated"])
        self.assertEqual(ans["temperature"], 1.0)

        profile = dcal.CalibrationProfile(
            key="test-iq3_s", variant="default", prompt_format="num_bracket_en", temperature=2.0,
            fast=dcal.PresetConfig(False, 0.0, 0.85), standard=dcal.PresetConfig(True, 3.5, 0.85),
            calibrated=True,
        )
        cal_choice = self.bound(2, raw=True, profile=profile)
        cal_choice.accept("DS 49:10000 50:9998")
        res = cal_choice.response(self.chat)
        ans_cal = res["answers"]["intent"]
        self.assertTrue(ans_cal["calibrated"])
        self.assertEqual(ans_cal["temperature"], 2.0)
        self.assertAlmostEqual(ans_cal["confidence"], 1 / (1 + math.exp(-1.0)))
        self.assertAlmostEqual(ans_cal["logit_margin"], 2.0)
        self.assertEqual(res["calibration"]["key"], "test-iq3_s")

        choice = self.bound(2)
        choice.accept("DS 49:0 50:0")
        ans = choice.response(self.chat)["answers"]["intent"]
        self.assertEqual((ans["choice"], ans["margin"], ans["logit_margin"]), ("0", 0.0, 0.0))
        self.assertNotIn("logits", ans)

    def test_two_step_trie_scoring_for_10_to_16_choices(self):
        choice = self.bound(12, raw=True)
        self.assertTrue(choice.needs_second_step())
        # Step 1 scores '1'..'9' (ASCII 49..57)
        self.assertEqual(choice.wire(), " decision_ids=49,50,51,52,53,54,55,56,57")
        choice.accept("DS 49:10 50:0 51:0 52:0 53:0 54:0 55:0 56:0 57:0")
        ids2 = choice.begin_second_step([100, 101])
        self.assertEqual(ids2, [100, 101, 49])
        # Step 2 scores ']', '0', '1', '2' (ASCII 93, 48, 49, 50) for options [1], [10], [11], [12]
        self.assertEqual(choice.wire(), " decision_ids=93,48,49,50")
        choice.accept("DS 93:0 48:1 49:2 50:8")
        resp = choice.response(self.chat, self.chat2)
        ans = resp["answers"]["intent"]
        self.assertEqual(ans["choice"], "11")  # 0-based name for option [12]
        self.assertEqual(resp["usage"]["completion_tokens"], 0)
        self.assertEqual(resp["usage"]["prompt_tokens"], 41)
        self.assertEqual(resp["trie"]["steps"], 2)
        self.assertAlmostEqual(math.fsum(ans["probabilities"].values()), 1.0, places=9)
        # Branch probability of {1, 10, 11, 12} must match exact Step 1 softmax mass of '1'.
        branch_mass = sum(ans["probabilities"][k] for k in ("0", "9", "10", "11"))
        expected_branch = math.exp(10) / (math.exp(10) + 8.0)
        self.assertAlmostEqual(branch_mass, expected_branch, places=9)

    def test_bad_rows_fail_closed(self):
        for line in (None, "DS invalid", "DS 49:inf 50:0", "DS 49:nan 50:0", "DS 49:1",
                     "DS 50:1 49:1", "DS 49:1 49:2", "DS 49:2 50:1 51:3"):
            choice = self.bound()
            if line:
                choice.accept(line)
            with self.assertRaises(DecisionError):
                choice.response(self.chat)
        choice = self.bound()
        choice.accept("DS 49:1 50:2")
        with self.assertRaises(DecisionError):
            choice.response({"usage": {"completion_tokens": 1}})
        choice.accept("DS 50:2 49:1")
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
    def enable(self, slots, fake=_FAKE, *, allow_uncalibrated=True, more=()):
        env = {"STRATA_DECISION_MODE": "1"}
        if allow_uncalibrated:
            env["STRATA_DECISION_ALLOW_UNCALIBRATED"] = "1"
        else:
            env["STRATA_DECISION_ALLOW_UNCALIBRATED"] = "0"
        flag = mock.patch.dict(os.environ, env)
        flag.start()
        self.addCleanup(flag.stop)
        with mock.patch.object(tp, "FAKE_BATCH", fake):
            self.start(slots, more=more)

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

    def test_uncalibrated_model_fails_closed(self):
        self.enable(1, allow_uncalibrated=False)
        with self.assertRaises(urllib.error.HTTPError) as e:
            self.call()
        self.assertEqual(e.exception.code, 503)
        body = json.loads(e.exception.read().decode())
        self.assertEqual(body["error"]["type"], "decision_error")
        self.assertIn("not calibrated", body["error"]["message"])

    def test_calibrated_model_succeeds_without_override(self):
        self.enable(
            1,
            allow_uncalibrated=False,
            more=("--model", "/models/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf", "--cold-q2-lut"),
        )
        self.svc.model = "qwen4-35b-a3b-gsq-rco-iq3_s"
        data = self.call(2)
        ans = data["answers"]["intent"]
        self.assertTrue(ans["calibrated"])
        self.assertAlmostEqual(ans["temperature"], 1.1129)
        self.assertEqual(data["calibration"]["key"], "qwen4-35b-a3b-gsq-rco-iq3_s")
        self.assertEqual(data["calibration"]["variant"], "cold_q2")
        self.assertEqual(data["calibration"]["standard"]["adaptive_margin"], 4.5)

    def test_aliased_uncalibrated_gguf_fails_closed(self):
        self.enable(
            1,
            allow_uncalibrated=False,
            more=("--model", "/models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"),
        )
        # Even if the server alias matches a calibrated model_id, the actual GGUF quant is uncalibrated.
        self.svc.model = "qwen4-35b-a3b-gsq-rco-iq3_s"
        with self.assertRaises(urllib.error.HTTPError) as e:
            self.call(2)
        self.assertEqual(e.exception.code, 503)
        body = json.loads(e.exception.read().decode())
        self.assertIn("IQ3_XXS", body["error"]["message"])
        self.assertIn("not calibrated", body["error"]["message"])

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
        self.assertFalse(data["answers"]["intent"]["calibrated"])
        self.assertIn("GEN ", self.log.read_text())

    def test_batch_isolation(self):
        self.enable(2)
        sizes = [2, 6, 16, 3, 7, 12, 2, 4]
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            for n, data in zip(sizes, pool.map(self.call, sizes)):
                self.assertEqual(data["usage"]["completion_tokens"], 0)
                if n <= 9:
                    self.assertEqual(data["answers"]["intent"]["choice"], str(n - 1))
                else:
                    # Fake scores equal ASCII id: Step 1 '9' (57) beats '1' (49), so index 8 wins.
                    self.assertEqual(data["answers"]["intent"]["choice"], "8")
                    self.assertEqual(data["trie"]["steps"], 2)
        self.assertIn("BGEN ", self.log.read_text())
