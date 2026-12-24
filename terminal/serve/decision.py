"""Single-question Decision Mode. Bracketed numeric LLM-as-Jev choice (`[1]..[K]` +
`"Best answer: ["` assistant prefill, with exact two-step Prefix-Tree scoring for 10..16
choices and model-quant temperature calibration), using the active model's original
next-token head. No classifier weights or generation needed.
"""
from __future__ import annotations

import bisect
import json
import math

PROMPT_FORMAT = "num_bracket_en"
ASSISTANT_PREFIX = "Best answer: ["


class DecisionError(RuntimeError):
    """Fail closed on missing, uncalibrated, invalid or incomplete engine output."""


def encode_json(value):
    # Keep user-provided markup out of model-specific control tokens.
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace(
        "<", "\\u003c").replace(">", "\\u003e")


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _single_token(tokenizer, label: str, opts: dict) -> int:
    pieces = tokenizer.encode(label, parse_special=False, **opts)
    if len(pieces) != 1 or pieces[0] < 0 or tokenizer.decode(pieces) != label:
        raise ValueError(f"this tokenizer cannot encode the choice label {label!r} as a single reversible token")
    return int(pieces[0])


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
        self.labels = tuple(str(i + 1) for i in range(len(criteria)))
        self.asst_prefix = ASSISTANT_PREFIX
        self.trie = len(criteria) >= 10
        self.instructions = question["instructions"]
        self.criteria = dict(zip(self.labels, criteria.items()))
        self.state = req["state"]
        self.prefix_ids: tuple[int, ...] = ()
        self.ids: tuple[int, ...] = ()
        self.step1_ids: tuple[int, ...] = ()
        self.step2_ids: tuple[int, ...] = ()
        self.branch_id: int | None = None
        self.step1_row: list[float] | None = None
        self.row: list[float] | None = None
        self.invalid = False
        self.calibration = None
        self.temperature = 1.0

    def configure_calibration(self, profile) -> None:
        if profile is None:
            self.calibration = None
            self.temperature = 1.0
            return
        temp = float(profile.temperature)
        if not math.isfinite(temp) or temp <= 0:
            raise DecisionError("invalid decision calibration temperature")
        self.calibration = profile
        self.temperature = temp

    def chat(self, model):
        if self.descriptions_only:
            # Keep opaque client IDs out of the prompt. Quote untrusted titles on one line.
            opts_block = "\n".join(
                f"[{lbl}] {encode_json(desc)}" for lbl, (_, desc) in self.criteria.items())
        else:
            opts_block = "\n".join(
                f"[{lbl}] {encode_json(name)}: {encode_json(desc)}" if desc is not None
                else f"[{lbl}] {encode_json(name)}"
                for lbl, (name, desc) in self.criteria.items())
        prompt = (
            self.instructions
            + "\n"
            + opts_block
            + "\nReply with the single best option number in brackets like [1]. No explanation."
        )
        return {"model": model, "messages": [{"role": "system", "content": prompt},
                                             {"role": "user", "content": encode_json(self.state)}],
                "max_tokens": 1, "stream": False, "temperature": 0, "reasoning_effort": "none",
                "chat_template_kwargs": {"enable_thinking": False}}

    def bind(self, tokenizer):
        opts = {"at_start": False} if getattr(tokenizer, "spm", False) else {}
        prefix_pieces = tokenizer.encode(self.asst_prefix, parse_special=False, **opts)
        if not prefix_pieces or any(p < 0 for p in prefix_pieces) or tokenizer.decode(prefix_pieces) != self.asst_prefix:
            raise ValueError("this tokenizer cannot encode the decision assistant prefix reversibly")
        self.prefix_ids = tuple(int(p) for p in prefix_pieces)
        if not self.trie:
            ids = [_single_token(tokenizer, lbl, opts) for lbl in self.labels]
            if len(set(ids)) != len(ids):
                raise ValueError("choice labels must have distinct token ids")
            self.step1_ids = self.ids = tuple(ids)
            self.step2_ids = ()
            self.branch_id = None
            return
        # Exact two-step Prefix-Tree for 10..16 choices:
        #   Step 1 scores first digits '1'..'9'.
        #   Step 2 appends '1' and scores ']' (option 1) plus '0'..str(K-10) (options 10..K).
        step1 = [_single_token(tokenizer, str(d), opts) for d in range(1, 10)]
        if len(set(step1)) != len(step1):
            raise ValueError("choice labels must have distinct token ids")
        step2_labels = ["]"] + [str(d) for d in range(len(self.names) - 9)]
        step2 = [_single_token(tokenizer, lbl, opts) for lbl in step2_labels]
        if len(set(step2)) != len(step2):
            raise ValueError("second-step choice labels must have distinct token ids")
        self.step1_ids = self.ids = tuple(step1)
        self.step2_ids = tuple(step2)
        self.branch_id = self.step1_ids[0]

    def _prefix_tokens(self, tokenizer) -> tuple[int, ...]:
        if self.prefix_ids:
            return self.prefix_ids
        opts = {"at_start": False} if getattr(tokenizer, "spm", False) else {}
        pieces = tokenizer.encode(self.asst_prefix, parse_special=False, **opts)
        if not pieces or any(p < 0 for p in pieces):
            raise ValueError("this tokenizer cannot encode the decision assistant prefix")
        return tuple(int(p) for p in pieces)

    def append_prefix(self, tokenizer, prompt):
        """Append the English numeric assistant prefill (`Best answer: [`) to the templated prompt."""
        return list(prompt) + list(self._prefix_tokens(tokenizer))

    def checkpoints(self, tokenizer, prompt):
        """Find whole-token breakpoints in the exact templated prompt, including JSON escaping."""
        full_prompt = self.append_prefix(tokenizer, prompt)
        if self.field is None:
            return full_prompt
        if not hasattr(tokenizer, "token_bytes"):
            raise ValueError("incremental decisions require reversible token bytes")
        ends = []
        rendered = bytearray()
        for token in full_prompt:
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
        if not 16 <= self.base <= self.tip < len(full_prompt):
            raise ValueError("no usable decision cache boundary")
        # One lookahead token lets GEN checkpoint its final input position. It is
        # neither part of the saved prefix nor ever returned as a prediction.
        return full_prompt[:self.base + 1] if self.prepare else full_prompt

    def needs_second_step(self) -> bool:
        return self.trie and not self.prepare

    def begin_second_step(self, ids):
        if not self.needs_second_step() or self.branch_id is None or not self.step2_ids:
            raise DecisionError("second trie step requested when not applicable")
        if self.invalid or self.row is None or len(self.row) != len(self.step1_ids):
            raise DecisionError("engine returned no complete first-step decision row")
        self.step1_row = self.row
        self.row = None
        self.ids = self.step2_ids
        return list(ids) + [self.branch_id]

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

    def _combine_trie_scores(self) -> list[float]:
        assert self.step1_row is not None and self.row is not None
        m2 = max(self.row)
        lse2 = m2 + math.log(math.fsum(math.exp(x - m2) for x in self.row))
        log_p2 = [x - lse2 for x in self.row]
        branch = self.step1_row[0]
        # Option 1 is "[1]" (branch '1' followed by ']'); options 2..9 are single-digit;
        # options 10..K are "[10]".."[K]" (branch '1' followed by '0'..str(K-10)).
        return [branch + log_p2[0], *self.step1_row[1:], *(branch + lp for lp in log_p2[1:])]

    def response(self, chat, step2_chat=None):
        if self.prepare:
            if self.invalid or not self.prepared or chat["usage"]["completion_tokens"] != 0:
                raise DecisionError("could not snapshot the base within the shared prefix budget")
            resp = {"model": chat["model"], "prepared": True, "base_tokens": self.base,
                    "usage": chat["usage"], "timings": chat.get("timings", {})}
            if self.calibration is not None:
                resp["calibration"] = self.calibration.to_dict()
            return resp
        if self.trie:
            if (self.invalid or self.step1_row is None or self.row is None or step2_chat is None
                    or chat["usage"]["completion_tokens"] != 0
                    or step2_chat["usage"]["completion_tokens"] != 0):
                raise DecisionError("engine returned no complete trie decision rows")
            scores = self._combine_trie_scores()
            p1 = int(chat["usage"].get("prompt_tokens", 0))
            p2 = int(step2_chat["usage"].get("prompt_tokens", 0))
            usage = {"prompt_tokens": p1 + p2, "completion_tokens": 0, "total_tokens": p1 + p2}
        else:
            if self.invalid or self.row is None or chat["usage"]["completion_tokens"] != 0:
                raise DecisionError("engine returned no complete decision row")
            scores = list(self.row)
            usage = chat["usage"]

        temp = self.temperature
        scaled = [x / temp for x in scores]
        peak = max(scaled)
        weights = [math.exp(x - peak) for x in scaled]
        total = math.fsum(weights)
        probs = [x / total for x in weights]
        order = sorted(range(len(probs)), key=scores.__getitem__, reverse=True)
        best, second = order[:2]
        calibrated = bool(self.calibration is not None and self.calibration.calibrated)
        result = {
            "type": "choice",
            "choice": self.names[best],
            "confidence": probs[best],
            "probabilities": dict(zip(self.names, probs)),
            "calibrated": calibrated,
            "temperature": temp,
            "margin": probs[best] - probs[second],
            "logit_margin": scores[best] - scores[second],
        }
        if self.raw:
            result["logits"] = dict(zip(self.names, scores))
        response = {
            "model": chat["model"],
            "answers": {self.name: result},
            "usage": usage,
            "timings": chat.get("timings", {}),
        }
        if self.calibration is not None:
            response["calibration"] = self.calibration.to_dict()
        if self.trie and step2_chat is not None:
            response["trie"] = {
                "steps": 2,
                "step1_prompt_tokens": int(chat["usage"].get("prompt_tokens", 0)),
                "step2_prompt_tokens": int(step2_chat["usage"].get("prompt_tokens", 0)),
                "step2_reused_tokens": step2_chat.get("timings", {}).get("cache_n"),
            }
        if self.stable:
            response["stable_prefix_tokens"] = self.base
        if self.cache:
            response["kv_cache"] = {
                "base_tokens": self.base,
                "transcript_end": self.tip,
                "reused_tokens": response["timings"].get("cache_n"),
            }
        return response
