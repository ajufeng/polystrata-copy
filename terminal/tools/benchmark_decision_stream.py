"""Replay whole partial-ASR hypotheses at fixed offsets. Keep every event, one FIFO per stream."""
import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path

import requests

from decision_streams_zh import TASKS, streams
from serve.decision import Choice


def body(stream, text, model, optimized, prepare=False):
    task, prior = stream["task"], stream["prior"]
    inst, options = TASKS[task]
    field = "转写" if prior is None else "新增转写"
    state = {} if prior is None else {"原任务": prior}
    state[field] = text
    q = dict(model=model, state=state, options={"raw_logits": True},
             questions={task: dict(type="choice", instructions=inst, criteria=options)})
    if optimized:
        q["options"]["kv_cache"] = dict(field=field, prepare=prepare)
    return q


def run(args):
    client = requests.Session()
    client.trust_env = False
    client.headers.update(Authorization="Bearer " + os.environ["STRATA_API_KEY"])
    optimized = args.arm == "B"
    order = list(streams())
    random.Random(args.seed).shuffle(order)
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = dict(seed=args.seed, streams=order, tasks=TASKS, arm=args.arm, model=args.model)
    (args.out/"manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))

    def send(s, e, prepare=False, start=None):
        req = body(s, e["text"], args.model, optimized, prepare)
        prompt = json.dumps(Choice(req).chat(args.model)["messages"], ensure_ascii=False)
        h = hashlib.sha256(prompt.encode()).hexdigest()
        due = None if start is None else start + e["at_ms"] / 1000
        if due is not None:
            delay = due - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
        now = time.perf_counter()
        r = client.post(args.base_url + "/v1/classifier", json=req, timeout=30)
        if r.status_code != 200:
            raise RuntimeError((s["id"], r.status_code, r.text[:200]))
        data = r.json()
        answer = {} if prepare else data["answers"][s["task"]]
        pred = answer.get("choice")
        end = time.perf_counter()
        if prepare:
            assert data["prepared"] is True
        else:
            assert pred in TASKS[s["task"]][1]
            assert pred == max(answer["logits"], key=answer["logits"].get)
            assert abs(sum(answer["probabilities"].values()) - 1) < 1e-7
        assert data["usage"]["completion_tokens"] == 0
        cached = data["timings"]["cache_n"]
        total = data["usage"]["prompt_tokens"]
        assert 0 <= cached < total
        return dict(**e, stream=s["id"], task=s["task"], arm=args.arm, seed=args.seed, hash=h,
                    pred=pred, correct=None if prepare else pred==e.get("gold"), answer=answer,
                    rtt=round(1000*(end-now), 4), queue=round(1000*(now-due), 4) if due else 0,
                    lag=round(1000*(end-due), 4) if due else None, total=total,
                    cached=cached, read=total-cached, timings=data["timings"],
                    base=data.get("base_tokens") if prepare else data.get("kv_cache", {}).get("base_tokens"),
                    tip=data.get("kv_cache", {}).get("transcript_end"), unix=time.time())

    # All timed streams start with a fresh clock. Prepare has a separate ledger.
    warm = dict(id="warm", task="intent", prior=None)
    for t in ["请查看壁纸", "请查看壁纸的路径"]:
        send(warm, dict(text=t))
    with (args.out/"events.jsonl").open("x", buffering=1) as log, \
            (args.out/"prepare.jsonl").open("x", buffering=1) as pre:
        for i, stream in enumerate(order):
            if optimized and not args.no_prepare:
                item = send(stream, dict(text=""), True)
                print(json.dumps(item, ensure_ascii=False), file=pre)
            start = time.perf_counter()
            for event in stream["updates"]:
                item = send(stream, event, start=start)
                print(json.dumps(item, ensure_ascii=False), file=log)
            print(i+1, stream["id"], round(time.perf_counter()-start, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=["A", "B"])
    p.add_argument("out", type=Path)
    p.add_argument("--model", default="qwen4-35b-a3b-ud-q4_k_xl")
    p.add_argument("--seed", type=int, default=4141)
    p.add_argument("--base-url", default="http://127.0.0.1:18427")
    p.add_argument("--no-prepare", action="store_true")
    run(p.parse_args())
