"""Single-question Decision Mode. Simple Jev-style choice, using the active
model's original next-token head. No classifier weights or generation needed.
"""
from __future__ import annotations

import bisect
import json
import math
import string


class DecisionError(RuntimeError):
    """Fail closed on missing, invalid or incomplete engine output."""


def encode_json(value):
    # Keep user-provided markup out of model-specific control tokens.
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace(
        "<", "\\u003c").replace(">", "\\u003e")


def _text(value):
    return isinstance(value, str) and bool(value.strip())


class Choice:
    """One request only. Never share a row across concurrent slots."""

    def __init__(self, req):
        if set(req) - {"model", "state", "questions", "options"} or "state" not in req:
            raise ValueError("send model, state, questions and optional options")
        questions = req.get("questions")
        if not isinstance(questions, dict) or len(questions) != 1:
            raise ValueError("exactly one question required")
        self.name, question = next(iter(questions.items()))
        if not _text(self.name) or not isinstance(question, dict) or question.get("type") != "choice":
            raise ValueError("expected a named choice question")
        if set(question) != {"type", "instructions", "criteria"} or not _text(question.get("instructions")):
            raise ValueError("choice requires instructions and criteria")
        options = req.get("options", {})
        if not isinstance(options, dict) or set(options) - {"raw_logits", "kv_cache", "stable_field", "descriptions_only"}:
            raise ValueError("expected raw_logits, kv_cache, stable_field, or descriptions_only")
        self.descriptions_only = options.get("descriptions_only", False)
        if not isinstance(self.descriptions_only, bool):
            raise ValueError("descriptions_only must be boolean")  # noqa: TRY004 - request validation
        self.base = self.tip = 0
        self.field = None
        self.prepare = self.prepared = False
        if "kv_cache" in options:
            kv = options["kv_cache"]
            if not isinstance(kv, dict) or set(kv) - {"field", "prepare"}:
                raise ValueError("kv_cache requires a field and optional prepare flag")
            self.field = kv.get("field")
            self.prepare = kv.get("prepare", False)
            state = req["state"]
            if (not _text(self.field) or not isinstance(self.prepare, bool) or not isinstance(state, dict)
                    or not isinstance(state.get(self.field), str)):
                raise ValueError("kv_cache.field must name a string in state and prepare must be boolean")
            if self.prepare and state[self.field]:
                raise ValueError("prepare requires an empty incremental field")
        self.stable = "stable_field" in options
        self.cache = self.field is not None
        if self.stable:
            key = options["stable_field"]
            if (not _text(key) or not isinstance(req["state"], dict)
                    or not isinstance(req["state"].get(key), str)
                    or (self.cache and self.field != key)):
                raise ValueError("stable_field must identify the same string field as kv_cache")
            self.field = key
        self.raw = options.get("raw_logits", False)
        if not isinstance(self.raw, bool):
            raise ValueError("raw_logits must be boolean")  # noqa: TRY004 - request validation
        criteria = question["criteria"]
        if not isinstance(criteria, dict) or not 2 <= len(criteria) <= 16:
            raise ValueError("provide 2 to 16 named choices")
        if not all(_text(k) and (v is None or isinstance(v, str)) for k, v in criteria.items()):
            raise ValueError("each choice needs a nonempty name and a description or null")
        if self.descriptions_only and not all(_text(v) for v in criteria.values()):
            raise ValueError("descriptions_only requires text for every choice")
        self.names = tuple(criteria)
        self.labels = string.ascii_uppercase[:len(criteria)]
        self.instructions = question["instructions"]
        self.criteria = dict(zip(self.labels, criteria.items()))
        self.state = req["state"]
        self.ids = ()
        self.row = None
        self.invalid = False

    def chat(self, model):
        if self.descriptions_only:
            # Keep opaque client IDs out of the prompt. Quote untrusted titles on one line.
            prompt = self.instructions + "\n" + "\n".join(
                f"{letter}. {encode_json(desc)}" for letter, (_, desc) in self.criteria.items())
        else:
            prompt = self.instructions + "\nOptions: " + encode_json(self.criteria)
        prompt += "\nReply with exactly one capital letter from the options. No explanation."
        return {"model": model, "messages": [{"role": "system", "content": prompt},
                                             {"role": "user", "content": encode_json(self.state)}],
                "max_tokens": 1, "stream": False, "temperature": 0, "reasoning_effort": "none",
                "chat_template_kwargs": {"enable_thinking": False}}

    def bind(self, tokenizer):
        ids = []
        opts = {"at_start": False} if getattr(tokenizer, "spm", False) else {}
        for label in self.labels:
            pieces = tokenizer.encode(label, parse_special=False, **opts)
            if len(pieces) != 1 or pieces[0] < 0 or tokenizer.decode(pieces) != label:
                raise ValueError("this tokenizer cannot encode the choice labels as single tokens")
            ids.append(int(pieces[0]))
        if len(set(ids)) != len(ids):
            raise ValueError("choice labels must have distinct token ids")
        self.ids = tuple(ids)

    def checkpoints(self, tokenizer, prompt):
        """Find whole-token breakpoints in the exact templated prompt, including JSON escaping."""
        if self.field is None:
            return prompt
        if not hasattr(tokenizer, "token_bytes"):
            raise ValueError("incremental decisions require reversible token bytes")
        ends = []
        rendered = bytearray()
        for token in prompt:
            rendered.extend(tokenizer.token_bytes(token))
            ends.append(len(rendered))
        state = encode_json(self.state).encode()
        offset = rendered.rfind(state)
        if offset < 0:
            raise ValueError("cannot locate the serialized state in the model prompt")
        # Keep the static mark before the closing quote of the field name: the next
        # punctuation can merge into a different BPE token for an empty string.
        prior = {}
        for key, value in self.state.items():
            if key == self.field:
                break
            prior[key] = value
        key_end = len((encode_json(prior)[:-1] + ("," if prior else "") + encode_json(self.field)[:-1]).encode())
        text_end = key_end + 2 + len(encode_json(self.state[self.field]).encode()) - 1
        self.base = bisect.bisect_right(ends, offset + key_end)
        self.tip = self.base if self.prepare else bisect.bisect_right(ends, offset + text_end)
        if not 16 <= self.base <= self.tip < len(prompt):
            raise ValueError("no usable decision cache boundary")
        # One lookahead token lets GEN checkpoint its final input position. It is
        # neither part of the saved prefix nor ever returned as a prediction.
        return prompt[:self.base + 1] if self.prepare else prompt

    def wire(self):
        if not self.ids:
            raise DecisionError("choice labels not bound")
        keys = " decision_ids=" + ",".join(map(str, self.ids))
        if self.field is not None:
            if not self.base:
                raise DecisionError("missing decision cache boundaries")
            if self.cache:
                keys += f" decision_kv={2 if self.prepare else 1}"
            if self.stable:
                keys += " decision_stable=1"
            keys += f" prefix_at={self.base} turn_at={self.base if self.stable else self.tip}"
        return keys

    def accept(self, line):
        # Keep draining DONE/BADM even when an engine row is malformed.
        if self.prepare:
            if line.strip() != "DS prepared" or self.prepared:
                self.invalid = True
            self.prepared = True
            return
        try:
            fields = [item.split(":") for item in line.split()[1:]]
            ids = tuple(int(i) for i, _ in fields)
            row = [float(x) for _, x in fields]
            if self.row is not None or ids != self.ids or not row or not all(map(math.isfinite, row)):
                self.invalid = True
            else:
                self.row = row
        except (ValueError, OverflowError):
            self.invalid = True

    def response(self, chat):
        if self.prepare:
            if self.invalid or not self.prepared or chat["usage"]["completion_tokens"] != 0:
                raise DecisionError("could not snapshot the base within the shared prefix budget")
            return {"model": chat["model"], "prepared": True, "base_tokens": self.base,
                    "usage": chat["usage"], "timings": chat.get("timings", {})}
        if self.invalid or self.row is None or chat["usage"]["completion_tokens"] != 0:
            raise DecisionError("engine returned no complete decision row")
        peak = max(self.row)
        weights = [math.exp(x - peak) for x in self.row]
        total = math.fsum(weights)
        probs = [x / total for x in weights]
        order = sorted(range(len(probs)), key=self.row.__getitem__, reverse=True)
        best, second = order[:2]
        result = {"type": "choice", "choice": self.names[best], "confidence": probs[best],
                  "probabilities": dict(zip(self.names, probs)), "calibrated": False,
                  "margin": probs[best] - probs[second]}
        if self.raw:
            result["logits"] = dict(zip(self.names, self.row))
        response = {"model": chat["model"], "answers": {self.name: result}, "usage": chat["usage"],
                    "timings": chat.get("timings", {})}
        if self.stable:
            response["stable_prefix_tokens"] = self.base
        if self.cache:
            response["kv_cache"] = {"base_tokens": self.base, "transcript_end": self.tip,
                                    "reused_tokens": response["timings"].get("cache_n")}
        return response
