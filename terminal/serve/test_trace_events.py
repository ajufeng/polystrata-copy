"""Unit tests for opt-in TTRACE control lines, /v1/trace snapshot, and NVML extended counters."""

from __future__ import annotations

import collections
import ctypes
import json
import queue
import sys
import threading
import types
from pathlib import Path

TERMINAL_DIR = Path(__file__).resolve().parents[1]
if str(TERMINAL_DIR) not in sys.path:
    sys.path.insert(0, str(TERMINAL_DIR))

from serve import server, telemetry  # noqa: E402


def test_trace_events_args_opt_in(monkeypatch, tmp_path: Path) -> None:
    exe = tmp_path / "strata-poly"
    exe.write_bytes(b"binary with --trace-events flag")
    old_exe = tmp_path / "strata-poly-old"
    old_exe.write_bytes(b"binary without flag")

    monkeypatch.delenv("STRATA_TRACE_EVENTS", raising=False)
    assert server.trace_events_args(["--max-context", "8192"], str(exe)) == ["--max-context", "8192"]

    monkeypatch.setenv("STRATA_TRACE_EVENTS", "1")
    assert server.trace_events_args(["--max-context", "8192"], str(exe)) == [
        "--max-context",
        "8192",
        "--trace-events",
    ]
    assert server.trace_events_args(["--max-context", "8192"], str(old_exe)) == [
        "--max-context",
        "8192",
    ]


def test_trace_snapshot_filters_live_events_and_fallback() -> None:
    svc = object.__new__(server.Service)
    svc.model = "inkling-2-mini"
    svc.backend = "cuda"
    svc.status_lock = threading.Lock()
    svc.history = collections.deque()
    svc.reported_ctx = lambda: 65536
    eng = types.SimpleNamespace(
        binary_trace_events=True,
        _trace_lock=threading.Lock(),
        trace_events=collections.deque(
            [
                {"kind": "pin_restore", "ts_ms": 1000, "dur_ms": 30.0, "reused": 6900},
                {"kind": "prefill_chunk", "ts_ms": 2000, "dur_ms": 500.0, "htod_bytes": 67108864},
                {"kind": "decode_window", "ts_ms": 3000, "dur_ms": 250.0, "tokens": 6},
            ]
        ),
    )
    svc.engine = eng

    snap = svc.trace_snapshot(since_ms=1500, until_ms=2600)
    assert snap["schema"] == "polystrata.trace/v1"
    assert snap["engine"]["binary_trace"] is True
    assert [e["kind"] for e in snap["events"]] == ["prefill_chunk"]

    # Fallback to history when binary emitted no TTRACE events.
    eng.trace_events.clear()
    eng.binary_trace_events = False
    svc.history.append(
        {
            "time": 10.0,
            "duration_s": 2.0,
            "prompt_tokens": 1200,
            "reused": 800,
            "prompt_read": 400,
            "prompt_ms": 500.0,
            "decode_ms": 1500.0,
            "engine_generated": 40,
            "finish": "stop",
            "hit_rate": 0.72,
            "pcie_share": 0.15,
        }
    )
    fallback = svc.trace_snapshot(since_ms=9000, until_ms=13000)
    assert len(fallback["events"]) == 1
    assert fallback["events"][0]["source"] == "history_fallback"
    assert fallback["events"][0]["reused"] == 800


def test_batch_decode_windows_reach_trace_endpoint_without_entering_slot_queues() -> None:
    event = {
        "kind": "decode_window",
        "ts_ms": 2000,
        "dur_ms": 250.0,
        "tokens": 3,
        "batch": True,
        "active_slots": 2,
        "steps": 1,
        "drafts_offered": 2,
        "drafts_accepted": 1,
        "htod_bytes": 16_777_216,
    }
    tail = {
        **event,
        "ts_ms": 2040,
        "dur_ms": 40.0,
        "tokens": 2,
        "drafts_accepted": 0,
    }
    eng = server.StrataEngine("strata-poly", ["--batch", "2", "--trace-events"], lazy=True)
    eng.lines = queue.Queue()
    eng.slot_q = [queue.Queue(), queue.Queue()]
    eng.slot_busy = [True, True]
    eng.proc = types.SimpleNamespace(stdout=[
        "BT 0 11\n",
        "BT 0 12\n",
        "BT 1 21\n",
        f"TTRACE {json.dumps(event)}\n",
        "BT 0 13\n",
        "BDONE 0 4 length 290.0\n",
        "BT 1 22\n",
        "BDONE 1 3 length 290.0\n",
        f"TTRACE {json.dumps(tail)}\n",
    ])
    eng._pump()

    assert list(eng.lines.queue) == [None]
    assert list(eng.slot_q[0].queue) == ["BT 0 11\n", "BT 0 12\n", "BT 0 13\n", "BDONE 0 4 length 290.0\n", None]
    assert list(eng.slot_q[1].queue) == ["BT 1 21\n", "BT 1 22\n", "BDONE 1 3 length 290.0\n", None]

    svc = object.__new__(server.Service)
    svc.engine = eng
    svc.model = "inkling-2-mini"
    svc.backend = "cuda"
    svc.api_key = svc.telemetry_key = None
    svc.reported_ctx = lambda: 4096
    handler_type = server.make_handler(svc)
    handler = handler_type.__new__(handler_type)
    handler.path = "/v1/trace?since_ms=1900&until_ms=2040"
    handler._foreign_page = lambda **_: False
    sent = []
    handler._json = lambda code, body: sent.append((code, body))
    handler.do_GET()

    [(code, body)] = sent
    assert code == 200
    assert body["schema"] == "polystrata.trace/v1"
    assert body["engine"]["binary_trace"] is True
    assert body["events"] == [event, tail]
    assert body["events"][0]["batch"] is True


def test_nvml_read_includes_mem_util_clocks_and_throttle() -> None:
    nvml = object.__new__(telemetry._Nvml)
    nvml.dev = ctypes.c_void_p(1)

    class _FakeLib:
        def nvmlDeviceGetUtilizationRates(self, dev, ptr):
            obj = ctypes.cast(ptr, ctypes.POINTER(telemetry._Nvml.Util)).contents
            obj.gpu = 64
            obj.memory = 41
            return 0

        def nvmlDeviceGetMemoryInfo(self, dev, ptr):
            obj = ctypes.cast(ptr, ctypes.POINTER(telemetry._Nvml.Mem)).contents
            obj.used = 6000 << 20
            obj.total = 8192 << 20
            obj.free = 2192 << 20
            return 0

        def nvmlDeviceGetTemperature(self, dev, sensor, ptr):
            ctypes.cast(ptr, ctypes.POINTER(ctypes.c_uint)).contents.value = 67
            return 0

        def nvmlDeviceGetPowerUsage(self, dev, ptr):
            ctypes.cast(ptr, ctypes.POINTER(ctypes.c_uint)).contents.value = 78500
            return 0

        def nvmlDeviceGetEnforcedPowerLimit(self, dev, ptr):
            ctypes.cast(ptr, ctypes.POINTER(ctypes.c_uint)).contents.value = 105000
            return 0

        def nvmlDeviceGetCurrPcieLinkGeneration(self, dev, ptr):
            ctypes.cast(ptr, ctypes.POINTER(ctypes.c_uint)).contents.value = 4
            return 0

        def nvmlDeviceGetMaxPcieLinkGeneration(self, dev, ptr):
            ctypes.cast(ptr, ctypes.POINTER(ctypes.c_uint)).contents.value = 4
            return 0

        def nvmlDeviceGetCurrPcieLinkWidth(self, dev, ptr):
            ctypes.cast(ptr, ctypes.POINTER(ctypes.c_uint)).contents.value = 8
            return 0

        def nvmlDeviceGetMaxPcieLinkWidth(self, dev, ptr):
            ctypes.cast(ptr, ctypes.POINTER(ctypes.c_uint)).contents.value = 8
            return 0

        def nvmlDeviceGetPcieThroughput(self, dev, counter, ptr):
            val = 6 * 1024 * 1024 if counter.value == 0 else 512 * 1024
            ctypes.cast(ptr, ctypes.POINTER(ctypes.c_uint)).contents.value = val
            return 0

        def nvmlDeviceGetClockInfo(self, dev, kind, ptr):
            ctypes.cast(ptr, ctypes.POINTER(ctypes.c_uint)).contents.value = (
                2400 if kind.value == 1 else 12000
            )
            return 0

        def nvmlDeviceGetCurrentClocksThrottleReasons(self, dev, ptr):
            ctypes.cast(ptr, ctypes.POINTER(ctypes.c_ulonglong)).contents.value = 0x4
            return 0

    nvml.lib = _FakeLib()
    reading = nvml.read()
    assert reading["util"] == 64
    assert reading["mem_util"] == 41
    assert reading["sm_clock_mhz"] == 2400
    assert reading["mem_clock_mhz"] == 12000
    assert reading["throttle_reasons"] == 0x4
    assert reading["pcie_tx_mb"] == 6144.0
    assert reading["pcie_rx_mb"] == 512.0
