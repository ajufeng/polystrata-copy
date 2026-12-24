"""Exercise the public client in dry-run mode. No input events or OS access."""

import json
import os
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

from ax_planner import AXPlanner, Screen, Target

model = os.getenv("AX_MODEL", "qwen4-35b-a3b-gsq-rco-iq3_s")
mode = os.getenv("AX_MODE", "standard")
client = AXPlanner(os.getenv("AX_URL", "http://127.0.0.1:18427/v1"), model, os.getenv("STRATA_API_KEY"), mode=mode)
screen = Screen(
    "music-0",
    "音乐",
    (
        Target("track-back", "按钮", "上一首", 130, 300),
        Target("play", "按钮", "播放", 250, 300),
        Target("track-next", "按钮", "下一首", 370, 300),
    ),
)
out = {"model": model, "mode": mode, "prepared": client.prepare(screen), "calibration": client.calibration, "results": []}
for i, goal in enumerate(["点下一首", "等一下", "分享这首歌给同事", "上一首，不对，点播放"]):
    screen = replace(screen, version=f"music-{i + 1}")
    started = time.perf_counter()
    pick = client.select(screen, goal, lambda version=screen.version: version)
    out["results"].append(
        dict(goal=goal, ms=round(1000 * (time.perf_counter() - started), 2), **asdict(pick))
    )
# Simulate a user revision arriving between request and response.
versions = iter([screen.version, "music-newer"])
stale = client.select(screen, "点下一首", lambda: next(versions))
assert stale.kind == "stale" and stale.uid is None
out["superseded"] = asdict(stale)
out["request"] = screen.request(model, "点下一首", raw=True)
out["response"] = client.post(out["request"], timeout=5)
print(json.dumps(out, ensure_ascii=False, indent=2))
if len(sys.argv) == 2:
    with (Path(sys.argv[1]) / "example.json").open("x", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
