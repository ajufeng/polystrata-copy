"""Reproducible, single-client Qwen decision benchmark. Run with PYTHONPATH=terminal."""
import argparse
import hashlib
import itertools
import json
import math
import random
import re
import time
from pathlib import Path

import requests

from decision_cases_zh import TASKS, cases
from serve.decision import Choice


def payload(row, model, arm):
    name = row["task"]
    instructions, criteria = TASKS[name]
    req = {"state": row["state"], "model": model, "options": {"raw_logits": True},
           "questions": {name: {"type": "choice", "instructions": instructions, "criteria": criteria}}}
    choice = Choice(req)
    chat = choice.chat(model)
    if arm == "A":
        msg = chat["messages"][0]
        msg["content"] = msg["content"].rsplit("\n", 1)[0] + (
            '\nReply with a JSON object only, {"choice":"<number>"}. Replace <number> with the '
            'single best option number from the options. No explanation.')
        chat["max_tokens"] = 24
    digest = hashlib.sha256(json.dumps(chat["messages"], ensure_ascii=False).encode()).hexdigest()
    if arm == "C":
        return "classifier", req, choice, digest
    return "chat/completions", chat, choice, digest


def request(session, args, row, arm):
    path, body, choice, digest = payload(row, args.model, arm)
    out = dict(id=row["id"], task=row["task"], gold=row["gold"], arm=arm,
               prompt_hash=digest, pred=None, timestamp=time.time())
    start = time.perf_counter_ns()
    try:
        r = session.post(args.base_url.rstrip("/") + "/v1/" + path, json=body, timeout=30)
        out["status"] = r.status_code
        if r.status_code != 200:
            raise ValueError("HTTP %d" % r.status_code)
        data = r.json()
        out["usage"], out["timings"] = data["usage"], data.get("timings", {})
        if arm == "C":
            answer = data["answers"][row["task"]]
            out["answer"] = answer
            pred = answer["choice"]
            if pred not in choice.names:
                raise ValueError("unknown choice")
        else:
            text = data["choices"][0]["message"].get("content") or ""
            out["text"] = text
            code = text.strip()
            if arm == "A":
                parsed = json.loads(code)
                if not isinstance(parsed, dict) or set(parsed) != {"choice"}:
                    raise ValueError("wrong object")
                code = str(parsed["choice"]).strip().strip("[]")
            else:
                m = re.search(r"\b(\d+)\b", code)
                code = m.group(1) if m else code
            if not isinstance(code, str) or code not in choice.labels:
                raise ValueError("invalid choice label")
            pred = choice.names[choice.labels.index(code)]
        out["pred"] = pred
    except (ValueError, KeyError, TypeError, IndexError, requests.RequestException) as err:
        out["error"] = type(err).__name__ + ": " + str(err)[:140]
    out["ms"] = round((time.perf_counter_ns() - start) / 1e6, 4)
    out["correct"] = out["pred"] == row["gold"]
    # Integrity checks are outside the timed path. Abort rather than score a broken C run.
    if arm == "C" and out["pred"] is not None:
        scores, probs = answer["logits"], answer["probabilities"]
        temp = float(answer.get("temperature", 1.0))
        assert out["usage"]["completion_tokens"] == 0
        assert set(scores) == set(probs) == set(choice.names)
        assert pred == max(choice.names, key=scores.get)
        weights = {k: math.exp((v - scores[pred]) / temp) for k, v in scores.items()}
        assert all(abs(probs[k] - v / sum(weights.values())) < 1e-8 for k, v in weights.items())
    return out


def schedule(rows, seed):
    rng = random.Random(seed)
    # Three spaced passes prevent the second of B/C reusing an immediately preceding identical prompt.
    # Each item occupies each ordinal in each arm once. Balance directions within each task.
    patterns = list(itertools.permutations("ABC"))
    order = {}
    for task in TASKS:
        group = [x["id"] for x in rows if x["task"] == task]
        rng.shuffle(group)
        for i, key in enumerate(group):
            order[key] = patterns[i % 6]
    for rep in range(3):
        shuffled = rng.sample(rows, len(rows))
        for pos in range(3):
            for row in shuffled:
                yield rep, pos, row, order[row["id"]][(pos+rep) % 3]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="qwen4-35b-a3b-ud-q4_k_xl")
    p.add_argument("--base-url", default="http://127.0.0.1:18426")
    p.add_argument("--key-file", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=122318)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--rounds", type=int, choices=(1, 2, 3), default=3)
    p.add_argument("--recheck", type=Path, help="only rows with inter-arm disagreement in this JSONL")
    p.add_argument("--warm", action="store_true", help="repeat each B/C prompt immediately after priming")
    args = p.parse_args()
    session = requests.Session()
    session.trust_env = False
    session.headers["Authorization"] = "Bearer " + args.key_file.read_text().strip()
    rows = cases()
    args.out.mkdir(exist_ok=False, parents=True)
    conf = dict(tasks=TASKS, samples=rows, model=args.model, seed=args.seed)
    (args.out / "samples.json").write_text(json.dumps(conf, ensure_ascii=False, indent=2))
    warm = [dict(id="warm", task=task, state=state, gold=None) for task, state in zip(
        TASKS, [{"转写": "启动相机"}, {"转写": "帮我找一下"}, {"原任务": "打开相册", "新增转写": "等会儿"}])]
    if args.recheck:
        preds = {r["id"]: set() for r in rows}
        for line in args.recheck.read_text().splitlines():
            record = json.loads(line)
            preds[record["id"]].add(record["pred"])
        rows = [r for r in rows if len(preds[r["id"]]) > 1]
    with (args.out / "warmup.jsonl").open("w") as f:
        for row in warm:
            for arm in "ABC":
                result = request(session, args, row, arm)
                print("warm", row["task"], arm, result.get("text", result["pred"]), result["ms"], result.get("error",""))
                print(json.dumps(result, ensure_ascii=False), file=f)
                if result.get("status") != 200 or arm == "C" and result["pred"] is None:
                    raise RuntimeError(result.get("error"))
    if args.pilot:
        return
    n = 0
    start = time.monotonic()
    with (args.out / "trials.jsonl").open("w", buffering=1) as f:
        for rep, pos, row, arm in schedule(rows, args.seed):
            if rep >= args.rounds:
                break
            if args.warm:
                if rep != 0 or arm == "A":
                    continue
                request(session, args, row, arm)
            item = request(session, args, row, arm)
            item.update(rep=rep, pos=pos, index=n)
            print(json.dumps(item, ensure_ascii=False), file=f)
            n += 1
            if n % 60 == 0:
                print(n, round(time.monotonic()-start, 2), flush=True)
    print("finished", n, flush=True)


if __name__ == "__main__":
    main()
