"""Run with the MiniSkydive action parser and this checkout's terminal on PYTHONPATH."""

import argparse
import json
import math
import os
import random
import re
import time
from pathlib import Path
from string import ascii_uppercase

from ax_cases_zh import PAGES
from ax_planner import (
    RULES,
    AXPlanner,
    Screen,
    Target,
    _logit_margin,
    combine_orders,
    incomplete_target,
    resolve,
)
from serve.decision import Choice, encode_json


def ms(start):
    return round((time.perf_counter() - start) * 1000, 3)


def stream(client, body, screen, arm, clock):
    from skydive_agent.actions.parser import LineActionParser

    choice = Choice(body)
    chat = choice.chat(client.model)
    if arm == "line":
        chat["messages"][0]["content"] = (
            RULES
            + "只输出一条英文命令，禁止输出中文。选控件时写 click X Y（用控件的坐标），等待只写 wait 300，"
            '交给规划器用 escalate "plan"。不要输出其他内容。'
        )
        chat["messages"][1]["content"] = encode_json(
            {
                "app": screen.app,
                "controls": [
                    {"id": ascii_uppercase[i], "role": t.role, "name": t.name, "xy": [t.x, t.y]}
                    for i, t in enumerate(screen.targets)
                ],
                "goal": body["state"]["goal"],
            }
        )
        chat["max_tokens"] = 32
    chat.update(stream=True, stream_options={"include_usage": True})
    parser = LineActionParser()
    text, first, ready, cmd = "", None, None, None
    usage, timings = {}, {}
    with client.http.post(
        client.base + "/chat/completions",
        json=chat,
        stream=True,
        timeout=15,
        headers=client.headers,
        allow_redirects=False,
    ) as r:
        if r.status_code != 200:
            raise RuntimeError(("chat", r.status_code))
        for line in r.iter_lines(chunk_size=1):
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                break
            event = json.loads(payload)
            usage = event.get("usage") or usage
            timings = event.get("timings") or timings
            for item in event.get("choices", []):
                part = item.get("delta", {}).get("content") or ""
                if part and first is None:
                    first = ms(clock)
                text += part
                if ready is not None:
                    continue
                if arm == "label" and text.strip():
                    ready = ms(clock)
                elif arm == "line":
                    commands = parser.feed(part)
                    if commands:
                        cmd, ready = commands[0], ms(clock)
    if arm == "line" and ready is None:
        commands = parser.flush()
        if commands:
            cmd, ready = commands[0], ms(clock)
    pred = "invalid"
    if arm == "label":
        m = re.search(r"\b(\d+)\b", text.strip())
        code = m.group(1) if m else text.strip()
        if code in choice.labels:
            pred = choice.names[choice.labels.index(code)]
    if cmd:
        if cmd.verb == "wait":
            pred = "wait"
        if cmd.verb == "escalate":
            pred = "plan"
        if cmd.verb == "click":
            for i, t in enumerate(screen.targets):
                if (cmd.args["x"], cmd.args["y"]) == (t.x, t.y):
                    pred = f"t{i}"
    return {
        "pred": pred,
        "text": text,
        "first": first,
        "ready": ready,
        "elapsed": ms(clock),
        "tokens": usage.get("completion_tokens"),
        "total": usage.get("prompt_tokens"),
        "cached": timings.get("cache_n"),
    }


def classify(client, body, screen, clock):
    d = client.post(body, 15)
    goal = body["state"]["goal"]
    mirror = None
    margin_limit = client.effective_adaptive_margin()
    if client.balanced and len(screen.targets) > 1 and not incomplete_target(screen, goal) and _logit_margin(d) < margin_limit:
        other = screen.request(client.model, goal, raw=True, reverse=True)
        if "kv_cache" not in body["options"]:
            del other["options"]["kv_cache"]
        mirror = client.post(other, 15)
    pick = resolve(screen, screen.version, client.model, d, client.effective_threshold(None), goal=goal, mirror=mirror)
    ready = ms(clock)
    answer = d["answers"]["next"]
    raw, probs = answer["logits"], answer["probabilities"]
    temp = float(answer.get("temperature", 1.0))
    assert set(raw) == set(probs) == set(screen.options())
    weights = {k: math.exp((v - max(raw.values())) / temp) for k, v in raw.items()}
    assert all(abs(probs[k] - w / sum(weights.values())) < 1e-6 for k, w in weights.items())
    assert d["usage"]["completion_tokens"] == 0 and d["model"] == client.model
    assert max(raw, key=raw.get) == answer["choice"]
    if mirror is not None:
        second = mirror["answers"]["next"]
        probs = combine_orders(probs, second["probabilities"])
        raw = {t: (v + second["logits"][t]) / 2 for t, v in raw.items()}
        assert max(raw, key=raw.get) == max(probs, key=probs.get)
    gated = pick.kind
    if gated == "target":
        gated = next(f"t{i}" for i, t in enumerate(screen.targets) if t.uid == pick.uid)
    return {
        "pred": max(probs, key=probs.get),
        "gated": gated,
        "score": max(probs.values()),
        "calls": 1 + int(mirror is not None),
        "mode": client.mode,
        "calibrated": answer.get("calibrated", False),
        "temperature": temp,
        "logit_margin": _logit_margin(d),
        "first_logits": answer["logits"],
        "reverse_logits": mirror["answers"]["next"]["logits"] if mirror else None,
        "logits": raw,
        "probs": probs,
        "ready": ready,
        "elapsed": ready,
        "tokens": 0,
        "total": d["usage"]["prompt_tokens"] + (mirror["usage"]["prompt_tokens"] if mirror else 0),
        "cached": d["timings"]["cache_n"] + (mirror["timings"]["cache_n"] if mirror else 0),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--mode", choices=("fast", "standard"), default=None, help="AX preset: fast (1.0x) or standard (AB+T)")
    p.add_argument("--balanced", action="store_true", help="alias for --mode standard")
    p.add_argument(
        "--arms",
        nargs="+",
        choices=("line", "label", "plain", "decision"),
        default=["line", "label", "plain", "decision"],
    )
    p.add_argument("--base-url", default="http://127.0.0.1:18427/v1")
    p.add_argument("--model", default="qwen4-35b-a3b-gsq-rco-iq3_s")
    args = p.parse_args()
    mode = args.mode or ("standard" if args.balanced else "fast")
    args.out.mkdir(parents=True, exist_ok=True)
    client = AXPlanner(args.base_url, args.model, os.getenv("STRATA_API_KEY"), mode=mode)
    with (args.out / "trials.jsonl").open("x", encoding="utf-8") as f:

        def record(r):
            print(json.dumps(r, ensure_ascii=False, allow_nan=False), file=f, flush=True)

        for rep in range(1 if args.pilot else 3):
            for block in range(1 if args.pilot else len(PAGES)):
                for j in range(4):
                    arm = ("line", "label", "plain", "decision")[(j + rep) % 4]
                    if arm not in args.arms:
                        continue
                    page = 0 if args.pilot else (block + j + 2 * rep) % len(PAGES)
                    app, items, tasks = PAGES[page]
                    targets = [
                        Target(str(i), *s.split(":", 1), 120 + 241 * (i % 3), 202 + 327 * (i // 3))
                        for i, s in enumerate(items)
                    ]
                    rng = random.Random(1171 + 37 * page + rep)
                    rng.shuffle(targets)
                    screen = Screen(f"{rep}/{page}", app, tuple(targets))
                    if arm == "decision":
                        start = time.perf_counter()
                        ok = client.prepare(screen, timeout=15)
                        record({"arm": "prepare", "rep": rep, "page": page, "ready": ms(start), "ok": ok})
                        if not ok:
                            raise RuntimeError("prefill failed")
                    indices = list(range(len(tasks)))
                    rng.shuffle(indices)
                    for n, k in enumerate(indices):
                        goal, uid = tasks[k]
                        gold = (
                            uid
                            if isinstance(uid, str)
                            else next(f"t{i}" for i, t in enumerate(targets) if t.uid == str(uid))
                        )
                        clock = time.perf_counter()
                        body = screen.request(client.model, goal, raw=True)
                        if arm == "plain":
                            del body["options"]["kv_cache"]
                        data = (
                            classify(client, body, screen, clock)
                            if arm in ("plain", "decision")
                            else stream(client, body, screen, arm, clock)
                        )
                        data.update(
                            arm=arm,
                            rep=rep,
                            page=page,
                            app=app,
                            index=k,
                            order=n,
                            balanced=client.balanced and arm in ("plain", "decision"),
                            group=("direct", "direct", "correct", "wait", "plan")[k],
                            goal=goal,
                            state=body["state"],
                            gold=gold,
                            options=screen.options(),
                            targets=[vars(t) for t in targets],
                        )
                        record(data)
                        print(
                            rep,
                            app,
                            arm,
                            k,
                            gold,
                            data["pred"],
                            data["ready"],
                            data["tokens"],
                            data.get("score", ""),
                            flush=True,
                        )


if __name__ == "__main__":
    main()
