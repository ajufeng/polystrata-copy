"""Decision Mode model-quant calibration & strict holdout verification tool.

Workflow for onboarding a new model-quant profile (see docs/DECISION_CALIBRATION.md):

1. Start strata-poly with Decision Mode and temporary uncalibrated collection enabled::

       STRATA_DECISION_MODE=1 STRATA_DECISION_ALLOW_UNCALIBRATED=1 ...

2. Collect raw Dev (50 AX tasks, ``ax_cases_zh.py``) + Blind Holdout (48 AX tasks,
   ``ax_cases_holdout_zh.py``) + optional Cross-Domain (120 ASR tasks, ``decision_cases_zh.py``)::

       python3 terminal/tools/calibrate_decision.py collect \\
           --base-url http://127.0.0.1:18488/v1 \\
           --model qwen4-35b-a3b-gsq-rco-iq3_s \\
           --out calib-run

3. Fit temperature ``T`` and ``standard`` adaptive margin ``tau`` strictly via Dev Leave-One-Page-Out
   (LOPO) CV, freeze them, evaluate untouched on the 48-task Blind Holdout using real
   ``ax_planner.resolve()`` under both unconstrained and ``@450ms`` interactive budgets, and
   optionally write the calibrated entry into ``terminal/data/decision_calibration.json``::

       python3 terminal/tools/calibrate_decision.py fit \\
           --in calib-run \\
           --model-id qwen4-35b-a3b-gsq-rco-iq3_s \\
           --model-family qwen4-35b-a3b \\
           --quantization GSQ-RCO-IQ3_S \\
           --gguf-glob "Qwen4-35B-A3B-GSQ-RCO-IQ3_S*.gguf" \\
           --variant cold_q2 \\
           --write-registry terminal/data/decision_calibration.json

4. Restart the server WITHOUT ``STRATA_DECISION_ALLOW_UNCALIBRATED`` and verify live calibrated
   ``fast`` and ``standard`` presets end to end::

       python3 terminal/tools/calibrate_decision.py verify \\
           --base-url http://127.0.0.1:18488/v1 \\
           --model qwen4-35b-a3b-gsq-rco-iq3_s

Standard library only (no ``requests`` dependency).
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
TERMINAL_DIR = TOOLS_DIR.parent
for _p in (str(TERMINAL_DIR), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ax_cases_holdout_zh import PAGES as HOLDOUT_PAGES  # noqa: E402
from ax_cases_zh import PAGES as DEV_PAGES  # noqa: E402
from ax_planner import (  # noqa: E402
    Screen,
    Target,
    combine_orders,
    incomplete_target,
    resolve,
)
from decision_cases_zh import TASKS as DEC_TASKS, cases as dec_cases  # noqa: E402

CHAT_PROMPTS = (
    "请用两句话解释快速傅里叶变换在信号处理中的作用。",
    "Write two concise sentences explaining TCP congestion control.",
    "请简述操作系统虚拟内存与页表的作用，两句话。",
    "Explain in two sentences why B-tree indexes speed up range queries.",
    "简述二叉树前序遍历与层序遍历的区别，两句话。",
    "用两句话说明数据库事务 ACID 中的隔离性含义。",
)
TAU_GRID = (1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0)


def _post_json(url: str, payload: dict, api_key: str | None, timeout: float = 60.0) -> tuple[dict, float]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    t0 = time.perf_counter()
    try:
        with opener.open(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {e.code} on {url}: {err_body}") from e
    return body, round((time.perf_counter() - t0) * 1000.0, 2)


def build_screens() -> list[tuple[int, str, Screen, list[tuple[str, int | str]]]]:
    """Return all 16 screens: pages 0-9 Dev (50 tasks), pages 10-15 Blind Holdout (48 tasks)."""
    out = []
    for idx, (split, page_def) in enumerate(
        [("dev", p) for p in DEV_PAGES] + [("holdout", p) for p in HOLDOUT_PAGES]
    ):
        app, items, tasks = page_def
        targets = tuple(
            Target(str(i), *s.split(":", 1), 120 + 241 * (i % 3), 202 + 327 * (i // 3))
            for i, s in enumerate(items)
        )
        out.append((idx, split, Screen(f"p{idx}", app, targets), list(tasks)))
    return out


def softmax(logits: dict[str, float], temp: float = 1.0) -> dict[str, float]:
    scaled = {k: v / temp for k, v in logits.items()}
    peak = max(scaled.values())
    exps = {k: math.exp(v - peak) for k, v in scaled.items()}
    total = math.fsum(exps.values())
    return {k: v / total for k, v in exps.items()}


def lmargin(logits: dict[str, float]) -> float:
    vals = sorted(logits.values(), reverse=True)
    return vals[0] - vals[1] if len(vals) >= 2 else 0.0


def _api_envelope(model: str, probs: dict[str, float]) -> dict:
    best = max(probs, key=probs.get)
    return {
        "model": model,
        "usage": {"completion_tokens": 0},
        "answers": {"next": {"choice": best, "confidence": probs[best], "probabilities": probs}},
    }


def resolve_offline(
    screen: Screen,
    model: str,
    goal: str,
    probs: dict[str, float],
    *,
    threshold: float = 0.85,
    mirror_probs: dict[str, float] | None = None,
    elapsed_ms: float | None = None,
    deadline_ms: float | None = None,
) -> str:
    if deadline_ms is not None and elapsed_ms is not None and elapsed_ms > deadline_ms:
        return "plan"
    mirror = _api_envelope(model, mirror_probs) if mirror_probs is not None else None
    pick = resolve(screen, screen.version, model, _api_envelope(model, probs), threshold, goal=goal, mirror=mirror)
    if pick.kind == "target":
        return next(f"t{i}" for i, t in enumerate(screen.targets) if t.uid == pick.uid)
    return pick.kind


def prob_metrics(pairs: list[tuple[dict[str, float], str]]) -> dict:
    n = len(pairs)
    if not n:
        return {"nll": 0.0, "brier": 0.0, "ece": 0.0}
    nll = sum(-math.log(max(p.get(gold, 0.0), 1e-12)) for p, gold in pairs) / n
    brier = sum(sum((p[k] - (1.0 if k == gold else 0.0)) ** 2 for k in p) for p, gold in pairs) / n
    bins: list[list[tuple[float, float]]] = [[] for _ in range(10)]
    for p, gold in pairs:
        top = max(p, key=p.get)
        bins[min(9, int(p[top] * 10))].append((p[top], 1.0 if top == gold else 0.0))
    ece = sum(
        (len(b) / n) * abs(sum(x[1] for x in b) / len(b) - sum(x[0] for x in b) / len(b))
        for b in bins
        if b
    )
    return {"nll": round(nll, 4), "brier": round(brier, 4), "ece": round(ece, 4)}


def fit_temperature(logit_gold_pairs: list[tuple[dict[str, float], str]]) -> float:
    """Exact golden-section NLL minimization for scalar temperature T in [0.25, 6.0]."""
    def loss(t: float) -> float:
        return sum(-math.log(max(softmax(lg, t).get(g, 0.0), 1e-12)) for lg, g in logit_gold_pairs) / max(
            len(logit_gold_pairs), 1
        )

    best_t, best_l = 1.0, loss(1.0)
    for step in range(5, 121):
        t = step * 0.05
        lv = loss(t)
        if lv < best_l:
            best_t, best_l = t, lv
    a, b = max(0.2, best_t - 0.1), min(6.0, best_t + 0.1)
    phi = (math.sqrt(5) - 1) / 2
    c, d = b - phi * (b - a), a + phi * (b - a)
    fc, fd = loss(c), loss(d)
    for _ in range(40):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - phi * (b - a)
            fc = loss(c)
        else:
            a, c, fc = c, d, fd
            d = a + phi * (b - a)
            fd = loss(d)
    return round((a + b) / 2, 4)


def predict_rows(
    rows: list[dict],
    screens: dict[int, Screen],
    model: str,
    *,
    temp: float,
    tau: float,
    threshold: float = 0.85,
    fwd_field: str = "warm_fwd",
    deadline_ms: float = 450.0,
) -> list[dict]:
    preds = []
    for r in rows:
        sc = screens[r["page"]]
        wf = r[fwd_field]
        pf = softmax(wf["logits"], temp)
        trigger = (tau > 0.0) and (wf["margin_logit"] < tau) and (not incomplete_target(sc, r["goal"])) and (
            len(sc.targets) > 1
        )
        if trigger:
            wr = r["warm_rev"]
            pr = softmax(wr["logits"], temp)
            comb = combine_orders(pf, pr)
            ms = round(wf["ms"] + wr["ms"], 2)
            preds.append(
                {
                    "probs": comb,
                    "gated": resolve_offline(sc, model, r["goal"], pf, threshold=threshold, mirror_probs=pr),
                    "gated_450": resolve_offline(
                        sc, model, r["goal"], pf, threshold=threshold, mirror_probs=pr,
                        elapsed_ms=ms, deadline_ms=deadline_ms,
                    ),
                    "ms": ms,
                    "calls": 2,
                }
            )
        else:
            ms = wf["ms"]
            preds.append(
                {
                    "probs": pf,
                    "gated": resolve_offline(sc, model, r["goal"], pf, threshold=threshold),
                    "gated_450": resolve_offline(
                        sc, model, r["goal"], pf, threshold=threshold, elapsed_ms=ms, deadline_ms=deadline_ms
                    ),
                    "ms": ms,
                    "calls": 1,
                }
            )
    return preds


def summarize_preds(rows: list[dict], preds: list[dict]) -> dict:
    n = len(rows)
    raw_ok = gated_ok = at450_ok = prop = wrong = prop450 = wrong450 = over450 = 0
    lat, calls, pairs = [], [], []
    for r, pr in zip(rows, preds):
        gold = r["gold"]
        p = pr["probs"]
        if max(p, key=p.get) == gold:
            raw_ok += 1
        if pr["gated"] == gold:
            gated_ok += 1
        if pr["gated_450"] == gold:
            at450_ok += 1
        if pr["gated"].startswith("t"):
            prop += 1
            if pr["gated"] != gold:
                wrong += 1
        if pr["gated_450"].startswith("t"):
            prop450 += 1
            if pr["gated_450"] != gold:
                wrong450 += 1
        if pr["ms"] > 450.0:
            over450 += 1
        lat.append(pr["ms"])
        calls.append(pr["calls"])
        pairs.append((p, gold))
    ls = sorted(lat)
    p50 = round(ls[n // 2], 1) if n else 0.0
    p95 = round(ls[min(n - 1, int(math.ceil(n * 0.95)) - 1)], 1) if n else 0.0
    return {
        "n": n,
        "avg_calls": round(sum(calls) / max(n, 1), 2),
        "raw_ok": raw_ok,
        "gated_ok": gated_ok,
        "at450_ok": at450_ok,
        "wrong_id": f"{wrong}/{prop}",
        "wrong_n": wrong,
        "at450_wrong": f"{wrong450}/{prop450}",
        "at450_wrong_n": wrong450,
        "over_450": over450,
        "p50_ms": p50,
        "p95_ms": p95,
        **prob_metrics(pairs),
    }


def _select_tau(train_rows: list[dict], screens: dict[int, Screen], model: str, temp: float, threshold: float) -> float:
    scored = []
    for tau in TAU_GRID:
        ev = summarize_preds(train_rows, predict_rows(train_rows, screens, model, temp=temp, tau=tau, threshold=threshold))
        scored.append((ev["at450_ok"] - 4 * ev["at450_wrong_n"], -ev["at450_wrong_n"], -ev["nll"], -ev["avg_calls"], tau))
    scored.sort(reverse=True)
    return float(scored[0][4])


def fit_from_rows(rows: list[dict], model: str, threshold: float = 0.85) -> dict:
    screens = {idx: sc for idx, _, sc, _ in build_screens()}
    dev = [r for r in rows if r["split"] == "dev"]
    hold = [r for r in rows if r["split"] == "holdout"]
    dev_pages = sorted({r["page"] for r in dev})
    dev_ordered = [r for p in dev_pages for r in dev if r["page"] == p]

    # Strict Dev Leave-One-Page-Out CV for unbiased Dev metrics
    lopo_fast, lopo_std, lopo_ts, lopo_taus = [], [], [], []
    for p_val in dev_pages:
        tr = [r for r in dev if r["page"] != p_val]
        va = [r for r in dev if r["page"] == p_val]
        t_f = fit_temperature([(r["warm_fwd"]["logits"], r["gold"]) for r in tr])
        tau_f = _select_tau(tr, screens, model, t_f, threshold)
        lopo_ts.append(t_f)
        lopo_taus.append(tau_f)
        lopo_fast.extend(predict_rows(va, screens, model, temp=t_f, tau=0.0, threshold=threshold))
        lopo_std.extend(predict_rows(va, screens, model, temp=t_f, tau=tau_f, threshold=threshold))

    # Freeze parameters on all 10 Dev pages and evaluate untouched on 48-task Blind Holdout
    frozen_t = fit_temperature([(r["warm_fwd"]["logits"], r["gold"]) for r in dev])
    frozen_tau = _select_tau(dev, screens, model, frozen_t, threshold)

    hold_fast = predict_rows(hold, screens, model, temp=frozen_t, tau=0.0, threshold=threshold)
    hold_std = predict_rows(hold, screens, model, temp=frozen_t, tau=frozen_tau, threshold=threshold)

    # Stability flips across all 98 tasks for standard preset
    std_warm = predict_rows(rows, screens, model, temp=frozen_t, tau=frozen_tau, threshold=threshold, fwd_field="warm_fwd")
    wc_flips = (
        sum(
            1
            for a, b in zip(
                std_warm,
                predict_rows(rows, screens, model, temp=frozen_t, tau=frozen_tau, threshold=threshold, fwd_field="cold_fwd"),
            )
            if a["gated"] != b["gated"]
        )
        if all("cold_fwd" in r for r in rows)
        else None
    )
    chat_flips = (
        sum(
            1
            for a, b in zip(
                std_warm,
                predict_rows(
                    rows, screens, model, temp=frozen_t, tau=frozen_tau, threshold=threshold, fwd_field="warm_postchat"
                ),
            )
            if a["gated"] != b["gated"]
        )
        if all("warm_postchat" in r for r in rows)
        else None
    )

    return {
        "temperature": frozen_t,
        "lopo_temperature_range": [min(lopo_ts), max(lopo_ts)],
        "standard_adaptive_margin": frozen_tau,
        "lopo_adaptive_margins": lopo_taus,
        "threshold": threshold,
        "fast": {
            "dev_lopo": summarize_preds(dev_ordered, lopo_fast),
            "holdout": summarize_preds(hold, hold_fast),
        },
        "standard": {
            "dev_lopo": summarize_preds(dev_ordered, lopo_std),
            "holdout": summarize_preds(hold, hold_std),
            "all_wc_gated_flips": wc_flips,
            "all_chat_gated_flips": chat_flips,
        },
    }


def _call_ax(cls_url: str, api_key: str | None, screen: Screen, model: str, goal: str, payload: dict) -> dict:
    body, ms = _post_json(cls_url, payload, api_key)
    ans = body["answers"]["next"]
    pick = resolve(screen, screen.version, model, body, goal=goal)
    gated = pick.kind
    if gated == "target":
        gated = next(f"t{i}" for i, t in enumerate(screen.targets) if t.uid == pick.uid)
    return {
        "choice": ans["choice"],
        "conf": ans["confidence"],
        "margin_logit": ans.get("logit_margin", lmargin(ans["logits"])),
        "logits": ans["logits"],
        "probs": ans["probabilities"],
        "calibrated": ans.get("calibrated", False),
        "temperature": ans.get("temperature", 1.0),
        "gated": gated,
        "ms": ms,
        "cache_n": body.get("timings", {}).get("cache_n", 0),
        "stable_prefix_tokens": body.get("stable_prefix_tokens"),
    }


def cmd_collect(args: argparse.Namespace) -> None:
    base = args.base_url.rstrip("/")
    if not base.endswith("/v1"):
        base += "/v1"
    cls_url = base + "/classifier"
    chat_url = base + "/chat/completions"
    api_key = args.api_key or (args.key_file.read_text(encoding="utf-8").strip() if args.key_file else os.getenv("STRATA_API_KEY"))

    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for page_idx, split, screen, tasks in build_screens():
        pf, pf_ms = _post_json(cls_url, screen.request(args.model, "", prepare=True, raw=True, reverse=False), api_key)
        pr, pr_ms = _post_json(cls_url, screen.request(args.model, "", prepare=True, raw=True, reverse=True), api_key)
        if not (pf.get("prepared") is True and pr.get("prepared") is True):
            raise RuntimeError(f"prepare failed on page {page_idx}: fwd={pf} rev={pr}")

        page_rows = []
        for q_idx, (goal, exp) in enumerate(tasks):
            gold = exp if isinstance(exp, str) else f"t{exp}"
            req_wf = screen.request(args.model, goal, raw=True, reverse=False)
            wf = _call_ax(cls_url, api_key, screen, args.model, goal, req_wf)
            req_cf = screen.request(args.model, goal, raw=True, reverse=False)
            del req_cf["options"]["kv_cache"]
            cf = _call_ax(cls_url, api_key, screen, args.model, goal, req_cf)
            req_wr = screen.request(args.model, goal, raw=True, reverse=True)
            wr = _call_ax(cls_url, api_key, screen, args.model, goal, req_wr)
            if cf["cache_n"] != 0:
                raise RuntimeError(f"cold call reused {cf['cache_n']} tokens on page {page_idx}")
            if wf["cache_n"] != wf["stable_prefix_tokens"]:
                raise RuntimeError(f"warm miss on page {page_idx}: {wf['cache_n']} != {wf['stable_prefix_tokens']}")
            page_rows.append(
                {
                    "id": f"P{page_idx:02d}-Q{q_idx:02d}",
                    "split": split,
                    "page": page_idx,
                    "app": screen.app,
                    "goal": goal,
                    "gold": gold,
                    "prep_fwd_ms": pf_ms,
                    "prep_rev_ms": pr_ms,
                    "warm_fwd": wf,
                    "cold_fwd": cf,
                    "warm_rev": wr,
                }
            )

        if not args.skip_chat:
            _post_json(
                chat_url,
                {
                    "model": args.model,
                    "messages": [{"role": "user", "content": CHAT_PROMPTS[page_idx % len(CHAT_PROMPTS)]}],
                    "max_tokens": 48,
                    "temperature": 0.0,
                    "stream": False,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
                api_key,
            )
            for row in page_rows:
                row["warm_postchat"] = _call_ax(
                    cls_url, api_key, screen, args.model, row["goal"],
                    screen.request(args.model, row["goal"], raw=True, reverse=False),
                )

        rows.extend(page_rows)
        print(f"[collect] page {page_idx:2d}/15 ({split:7s}, {screen.app}, {len(tasks)} tasks) done", flush=True)

    with (args.out / "ax_trials.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    cross_summary = None
    if args.cross_domain:
        cross_rows = []
        for task_name in ("intent", "cut"):
            instr, criteria = DEC_TASKS[task_name]
            prep = {
                "model": args.model,
                "state": {"转写": ""},
                "questions": {"q": {"type": "choice", "instructions": instr, "criteria": criteria}},
                "options": {
                    "descriptions_only": True,
                    "raw_logits": True,
                    "stable_field": "转写",
                    "kv_cache": {"field": "转写", "prepare": True},
                },
            }
            pr, _ = _post_json(cls_url, prep, api_key)
            if pr.get("prepared") is not True:
                raise RuntimeError(f"cross-domain prepare failed for {task_name}: {pr}")
        for c in dec_cases():
            tname = c["task"]
            instr, criteria = DEC_TASKS[tname]
            field = "转写" if tname in ("intent", "cut") else "新增转写"
            req = {
                "model": args.model,
                "state": c["state"],
                "questions": {"q": {"type": "choice", "instructions": instr, "criteria": criteria}},
                "options": {
                    "descriptions_only": True,
                    "raw_logits": True,
                    "stable_field": field,
                    "kv_cache": {"field": field, "prepare": False},
                },
            }
            body, ms = _post_json(cls_url, req, api_key)
            ans = body["answers"]["q"]
            cross_rows.append(
                {
                    "id": c["id"],
                    "task": tname,
                    "gold": c["gold"],
                    "choice": ans["choice"],
                    "logits": ans["logits"],
                    "probs": ans["probabilities"],
                    "ms": ms,
                }
            )
        with (args.out / "cross_trials.jsonl").open("w", encoding="utf-8") as f:
            for r in cross_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        ok = sum(1 for r in cross_rows if r["choice"] == r["gold"])
        cross_summary = {"acc": f"{ok}/{len(cross_rows)}", **prob_metrics([(r["probs"], r["gold"]) for r in cross_rows])}
        print(f"[collect] cross-domain 120: {cross_summary}", flush=True)

    meta = {
        "model": args.model,
        "base_url": base,
        "collected_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "ax_tasks": len(rows),
        "cross_domain": cross_summary,
    }
    (args.out / "collect_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[collect] saved {len(rows)} AX trials to {args.out / 'ax_trials.jsonl'}", flush=True)


def cmd_fit(args: argparse.Namespace) -> None:
    trials_path = args.input / "ax_trials.jsonl"
    rows = [json.loads(line) for line in trials_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    model = args.model_id
    if not model and (args.input / "collect_meta.json").is_file():
        model = json.loads((args.input / "collect_meta.json").read_text(encoding="utf-8")).get("model", "")
    if not model:
        raise SystemExit("pass --model-id (or ensure collect_meta.json has model)")

    summary = fit_from_rows(rows, model, threshold=args.threshold)
    (args.input / "fit_report.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    f_d, f_h = summary["fast"]["dev_lopo"], summary["fast"]["holdout"]
    s_d, s_h = summary["standard"]["dev_lopo"], summary["standard"]["holdout"]
    print(f"=== Calibration Fit for {model} [{args.variant}] ===")
    print(
        f"  Frozen Dev parameters: T={summary['temperature']} (LOPO {summary['lopo_temperature_range']}), "
        f"standard adaptive_margin={summary['standard_adaptive_margin']} (LOPO {summary['lopo_adaptive_margins']}), "
        f"threshold={args.threshold}"
    )
    print(
        f"  fast     (1.00x) | Dev LOPO @450={f_d['at450_ok']}/{f_d['n']} wrong={f_d['at450_wrong']} | "
        f"Holdout @450={f_h['at450_ok']}/{f_h['n']} wrong={f_h['at450_wrong']} NLL={f_h['nll']} ECE={f_h['ece']} p95={f_h['p95_ms']}ms"
    )
    print(
        f"  standard (AB+T)  | Dev LOPO @450={s_d['at450_ok']}/{s_d['n']} wrong={s_d['at450_wrong']} calls={s_d['avg_calls']} | "
        f"Holdout @450={s_h['at450_ok']}/{s_h['n']} wrong={s_h['at450_wrong']} NLL={s_h['nll']} ECE={s_h['ece']} calls={s_h['avg_calls']} p95={s_h['p95_ms']}ms"
    )
    print(
        f"  Stability (all 98): warm_vs_cold gated flips={summary['standard']['all_wc_gated_flips']}, "
        f"pre_vs_postchat gated flips={summary['standard']['all_chat_gated_flips']}"
    )

    if args.write_registry:
        reg_path: Path = args.write_registry
        if reg_path.is_file():
            reg = json.loads(reg_path.read_text(encoding="utf-8-sig"))
        else:
            reg = {"schema_version": 1, "prompt_format": "num_bracket_en", "default_threshold": 0.85, "entries": {}}
        entries = reg.setdefault("entries", {})
        entry = entries.setdefault(
            model,
            {
                "model_family": args.model_family or model,
                "quantization": args.quantization or "unknown",
                "match": {"model_ids": [model], "gguf_globs": [], "gguf_sha256": []},
                "variants": {},
            },
        )
        if args.model_family:
            entry["model_family"] = args.model_family
        if args.quantization:
            entry["quantization"] = args.quantization
        match = entry.setdefault("match", {"model_ids": [model], "gguf_globs": [], "gguf_sha256": []})
        if model not in match.setdefault("model_ids", []):
            match["model_ids"].append(model)
        for glob in args.gguf_glob:
            if glob not in match.setdefault("gguf_globs", []):
                match["gguf_globs"].append(glob)
        for sha in args.gguf_sha256:
            if sha not in match.setdefault("gguf_sha256", []):
                match["gguf_sha256"].append(sha)
        entry.setdefault("variants", {})[args.variant] = {
            "runtime_flags": {"cold_q2_lut": args.variant == "cold_q2"},
            "temperature": summary["temperature"],
            "fast": {"balanced": False, "adaptive_margin": 0.0, "threshold": args.threshold},
            "standard": {
                "balanced": True,
                "adaptive_margin": summary["standard_adaptive_margin"],
                "threshold": args.threshold,
            },
            "provenance": {
                "date": datetime.date.today().isoformat(),
                "hardware": args.hardware or "unspecified",
                "engine_commit": args.engine_commit or "unspecified",
                "dev_tasks": f_d["n"],
                "holdout_tasks": f_h["n"],
                "fast_holdout_at450": f"{f_h['at450_ok']}/{f_h['n']}",
                "fast_holdout_wrong": f_h["at450_wrong"],
                "fast_holdout_p95_ms": f_h["p95_ms"],
                "standard_holdout_at450": f"{s_h['at450_ok']}/{s_h['n']}",
                "standard_holdout_wrong": s_h["at450_wrong"],
                "standard_holdout_nll": s_h["nll"],
                "standard_holdout_ece": s_h["ece"],
                "standard_holdout_p95_ms": s_h["p95_ms"],
            },
        }
        reg_path.write_text(json.dumps(reg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[fit] updated calibration registry: {reg_path}", flush=True)


def cmd_verify(args: argparse.Namespace) -> None:
    """Verify a calibrated server live (WITHOUT STRATA_DECISION_ALLOW_UNCALIBRATED) on Blind Holdout."""
    base = args.base_url.rstrip("/")
    if not base.endswith("/v1"):
        base += "/v1"
    cls_url = base + "/classifier"
    api_key = args.api_key or (args.key_file.read_text(encoding="utf-8").strip() if args.key_file else os.getenv("STRATA_API_KEY"))

    holdout_screens = [s for s in build_screens() if s[1] == "holdout"]
    for mode in ("fast", "standard"):
        ok_un = ok_450 = wrong = prop = calls_tot = 0
        lat = []
        cal_info = None
        for page_idx, _, screen, tasks in holdout_screens:
            revs = (False, True) if mode == "standard" else (False,)
            for rev in revs:
                pr, _ = _post_json(cls_url, screen.request(args.model, "", prepare=True, reverse=rev), api_key)
                if pr.get("prepared") is not True:
                    raise RuntimeError(f"prepare failed in verify ({mode}) page {page_idx}: {pr}")
                cal_info = pr.get("calibration") or cal_info
            if not cal_info or cal_info.get("calibrated") is not True:
                raise RuntimeError(f"server did not return calibrated=true: {cal_info}")
            preset = cal_info.get(mode, {})
            tau = float(preset.get("adaptive_margin", 0.0 if mode == "fast" else 4.0))
            th = float(preset.get("threshold", 0.85))
            for goal, exp in tasks:
                gold = exp if isinstance(exp, str) else f"t{exp}"
                b1, ms1 = _post_json(cls_url, screen.request(args.model, goal, reverse=False), api_key)
                ans1 = b1["answers"]["next"]
                if ans1.get("calibrated") is not True:
                    raise RuntimeError(f"uncalibrated response in verify: {ans1}")
                calls = 1
                ms = ms1
                mirror = None
                if mode == "standard" and not incomplete_target(screen, goal) and ans1["logit_margin"] < tau:
                    mirror, ms2 = _post_json(cls_url, screen.request(args.model, goal, reverse=True), api_key)
                    calls = 2
                    ms = round(ms1 + ms2, 2)
                pick = resolve(screen, screen.version, args.model, b1, th, goal=goal, mirror=mirror)
                g = pick.kind if pick.kind != "target" else next(f"t{i}" for i, t in enumerate(screen.targets) if t.uid == pick.uid)
                g450 = "plan" if ms > 450.0 else g
                if g == gold:
                    ok_un += 1
                if g450 == gold:
                    ok_450 += 1
                if g450.startswith("t"):
                    prop += 1
                    if g450 != gold:
                        wrong += 1
                calls_tot += calls
                lat.append(ms)
        n = len(lat)
        ls = sorted(lat)
        p50 = round(ls[n // 2], 1)
        p95 = round(ls[min(n - 1, int(math.ceil(n * 0.95)) - 1)], 1)
        print(
            f"[verify] {mode:8s} ({cal_info['key']}[{cal_info['variant']}], T={cal_info['temperature']}) | "
            f"Holdout48: gated={ok_un}/{n} @450={ok_450}/{n} wrong={wrong}/{prop} calls={calls_tot/n:.2f}x p50={p50}ms p95={p95}ms",
            flush=True,
        )


def main() -> None:
    p = argparse.ArgumentParser(description="Calibrate and verify PolyStrata Decision Mode model-quant profiles.")
    sub = p.add_subparsers(dest="cmd", required=True)

    pc = sub.add_parser("collect", help="Collect raw Dev (50) + Blind Holdout (48) + optional Cross-Domain (120) trials.")
    pc.add_argument("--base-url", default="http://127.0.0.1:18488/v1")
    pc.add_argument("--model", required=True)
    pc.add_argument("--api-key", default=None)
    pc.add_argument("--key-file", type=Path, default=None)
    pc.add_argument("--out", type=Path, required=True)
    pc.add_argument("--skip-chat", action="store_true", help="Skip interleaved 48-token Chat stability check.")
    pc.add_argument("--cross-domain", action="store_true", help="Also collect 120 decision_cases_zh.py tasks.")
    pc.set_defaults(func=cmd_collect)

    pf = sub.add_parser("fit", help="Fit T and adaptive margin via strict Dev LOPO CV and evaluate Blind Holdout.")
    pf.add_argument("--in", dest="input", type=Path, required=True)
    pf.add_argument("--model-id", default=None)
    pf.add_argument("--model-family", default=None)
    pf.add_argument("--quantization", default=None)
    pf.add_argument("--variant", choices=("default", "cold_q2"), default="default")
    pf.add_argument("--threshold", type=float, default=0.85)
    pf.add_argument("--gguf-glob", action="append", default=[])
    pf.add_argument("--gguf-sha256", action="append", default=[])
    pf.add_argument("--hardware", default=None)
    pf.add_argument("--engine-commit", default=None)
    pf.add_argument("--write-registry", type=Path, default=None)
    pf.set_defaults(func=cmd_fit)

    pv = sub.add_parser("verify", help="Verify a live calibrated server on Blind Holdout (fast & standard).")
    pv.add_argument("--base-url", default="http://127.0.0.1:18488/v1")
    pv.add_argument("--model", required=True)
    pv.add_argument("--api-key", default=None)
    pv.add_argument("--key-file", type=Path, default=None)
    pv.set_defaults(func=cmd_verify)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
