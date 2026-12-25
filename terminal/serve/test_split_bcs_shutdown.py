"""Regression tests for WHI-1952 (B19-02, B19-03 server-side, B19-05 / B19-13):

1. B19-02: Split-serve handover client disconnect (`GeneratorExit` in `_wait()`) must drain or
   quarantine the engine before releasing FIFO, and non-batch `StrataEngine` must serialize
   `generate()` and `_session_file()` via `ctl` so they never consume `engine.lines` concurrently.
2. B19-03 (server-side): Multi-replica (`replica_cfg`) and split-serve (`role_cfg`) must isolate
   `.bcs` disk cache directories per engine (`<dir>/r<k>`, `<dir>/prefill`, `<dir>/decode`) so
   multiple `strata-poly` processes never write concurrently to one `.bcs` directory.
3. B19-05 / B19-13: `_main()` shutdown must close the live `svc.engine` and `svc.vision` (via
   `shutdown(svc, httpd, hub)`) instead of stale startup locals after a model switch, and
   `Service._switch_to()` must call `shutdown()` on the replaced `Vision` so its temp dir is removed.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serve import replicas as rp  # noqa: E402
from serve import server as S  # noqa: E402
from serve import split as sp  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402


# Minimal fake engine process that speaks PolyStrata's line protocol and supports SAVE/RESTORE
# with optional stall-on-command behavior for deterministic handover disconnect testing.
_FAKE_SPLIT_ENGINE_SCRIPT = r"""
import os, sys, time

stall_cmd = os.environ.get("FAKE_STALL_CMD", "")
print("INFO sessions=1", flush=True)
print("READY 4096 stop", flush=True)

for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    parts = line.split()
    cmd = parts[0]
    if cmd == "QUIT":
        break
    if cmd == "STOP":
        continue
    if cmd == "GEN":
        if "prefill=1" in line:
            print("DONE 0 200 10.0 0.0 length 0 0 0", flush=True)
        else:
            print("T 65", flush=True)
            print("DONE 1 200 5.0 2.0 stop 0 0 0", flush=True)
    elif cmd == "SAVE":
        path = parts[1]
        if stall_cmd == "SAVE":
            time.sleep(30.0)
        with open(path, "wb") as f:
            f.write(b"session-bytes")
        print("SAVED 199 13 1.0", flush=True)
    elif cmd == "RESTORE":
        if stall_cmd == "RESTORE":
            time.sleep(30.0)
        print("RESTORED 199 13 1.0", flush=True)
"""


def _make_stub_solo_engine():
    """Minimal non-batch StrataEngine instance (no subprocess) with real ctl/lines/wlock."""
    eng = S.StrataEngine.__new__(S.StrataEngine)
    eng.batch = 0
    eng.ended = False
    eng.unloaded = False
    eng.can_stop = True
    eng.can_hold = False
    eng.can_hold_batch = False
    eng.hy4_engine = False
    eng.split_engine = False
    eng.poly_engine = True
    eng.exact_top_k = False
    eng.max_context = 4096
    eng.silence_s = 5.0
    eng.gpu_busy = None
    eng.info = {"sessions": 1}
    eng.last = {}
    eng.reader_metrics = {}
    eng.progress = None
    eng.progress_ms = 0
    eng.reused = 0
    eng.prefill_tok_s_mean = None
    eng._solo_live = None
    eng.lines = queue.Queue()
    eng.ctl = threading.Lock()
    eng.slot_cv = threading.Condition()
    eng.wlock = threading.Lock()
    eng._recent_seqs = S.collections.deque(maxlen=16)
    eng.sent = []
    eng.sent_events = {}

    class _FakeStdin:
        def write(self, data):
            for ln in data.splitlines():
                eng.sent.append(ln)
                head = ln.split()[0] if ln.split() else ""
                ev = eng.sent_events.get(head)
                if ev is not None:
                    ev.set()

        def flush(self):
            pass

    class _FakeProc:
        def __init__(self):
            self.stdin = _FakeStdin()
            self.killed = False

        def poll(self):
            return -9 if self.killed else None

        def kill(self):
            self.killed = True
            eng.lines.put(None)

        def wait(self, timeout=None):
            return -9

    eng.proc = _FakeProc()
    return eng


class TestSplitOrphanHandoverAndCtl(unittest.TestCase):
    """B19-02: Split-Serve handover abort must not leave an orphan thread racing on engine.lines."""

    def test_non_batch_session_file_and_generate_are_serialized_by_ctl(self):
        eng = _make_stub_solo_engine()
        save_sent = threading.Event()
        gen_sent = threading.Event()
        eng.sent_events["SAVE"] = save_sent
        eng.sent_events["GEN"] = gen_sent

        save_res: dict = {}
        gen_res: dict = {}

        def run_save():
            try:
                save_res["r"] = eng.session_file("save", "/tmp/handover-test.session")
            except BaseException as exc:  # noqa: BLE001
                save_res["e"] = exc

        def run_gen():
            try:
                gen_res["r"] = [t for t in eng.generate([1, 2, 3], 4, {}, threading.Event()) if t is not None]
            except BaseException as exc:  # noqa: BLE001
                gen_res["e"] = exc

        t_save = threading.Thread(target=run_save, daemon=True)
        t_save.start()
        self.assertTrue(save_sent.wait(timeout=2.0))

        t_gen = threading.Thread(target=run_gen, daemon=True)
        t_gen.start()
        # While SAVE owns engine.lines, generate() MUST block on ctl and NOT send GEN or read lines.
        self.assertFalse(gen_sent.wait(timeout=0.15), "generate() raced ahead of in-flight session_file()")

        # Complete SAVE first; only then should generate() send GEN and consume T/DONE.
        eng.lines.put("SAVED 3 128 2.0")
        t_save.join(timeout=2.0)
        self.assertFalse(t_save.is_alive())
        self.assertNotIn("e", save_res)
        self.assertEqual(save_res["r"]["tokens"], 3)

        self.assertTrue(gen_sent.wait(timeout=2.0))
        eng.lines.put("T 42")
        eng.lines.put("DONE 1 3 1.0 1.0 stop 0 0 0")
        t_gen.join(timeout=2.0)
        self.assertFalse(t_gen.is_alive())
        self.assertNotIn("e", gen_res)
        self.assertEqual(gen_res["r"], [42])
        self.assertFalse(eng.ctl.locked())

    def test_closing_handover_generator_mid_save_drains_worker_before_returning(self):
        with tempfile.TemporaryDirectory() as work_dir:
            save_entered = threading.Event()
            allow_save_finish = threading.Event()
            save_finished = threading.Event()
            file_existed_at_finish = []

            class _SlowSaveEngine:
                def __init__(self, name):
                    self.name = name
                    self.ended = False
                    self.unloaded = False
                    self.max_context = 4096
                    self.info = {}
                    self.last = {}
                    self.progress = None
                    self.prefill_tok_s_mean = None
                    self.reused = 0
                    self.proc = None

                def alive(self):
                    return not self.ended

                def generate(self, ids, max_new, sampling, cancel, embeddings=None, prefill_only=False):
                    self.last = {"generated": 0, "prompt_tokens": len(ids), "prompt_ms": 1.0,
                                 "decode_ms": 0.0, "finish": "length", "reused": 0, "prompt_read": len(ids)}
                    yield None

                def session_file(self, action, path):
                    if action == "save":
                        with open(path, "wb") as f:
                            f.write(b"partial")
                        save_entered.set()
                        allow_save_finish.wait(timeout=5.0)
                        file_existed_at_finish.append(os.path.exists(path))
                        save_finished.set()
                        return {"tokens": 199, "bytes": 7, "ms": 5.0}
                    return {"tokens": 199, "bytes": 7, "ms": 1.0}

            p, d = _SlowSaveEngine("p"), _SlowSaveEngine("d")
            eng = sp.SplitEngine(p, d, min_tokens=10, work_dir=work_dir, say=lambda *_: None)

            def release_soon():
                save_entered.wait(timeout=2.0)
                time.sleep(0.12)
                allow_save_finish.set()

            releaser = threading.Thread(target=release_soon, daemon=True)
            releaser.start()

            with mock.patch.object(sp, "HEARTBEAT_S", 0.02):
                gen = eng.generate(list(range(200)), 5, {}, threading.Event())
                # First yield None is from P.generate(prefill_only=True); second advances into _wait(SAVE) heartbeat.
                self.assertIsNone(next(gen))
                self.assertIsNone(next(gen))
                self.assertTrue(save_entered.wait(timeout=2.0))
                gen.close()

            # gen.close() must not return until the SAVE worker drained cleanly.
            self.assertTrue(save_finished.is_set(), "GeneratorExit returned while SAVE worker was still running")
            self.assertEqual(file_existed_at_finish, [True], "handover session file was unlinked before SAVE finished")
            self.assertFalse(p.ended, "a worker that drained within the bound should not quarantine the engine")
            self.assertEqual(os.listdir(work_dir), [])
            releaser.join(timeout=2.0)

    def test_closing_handover_generator_mid_stuck_save_quarantines_and_next_request_succeeds(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "fake_split.py"
            script.write_text(_FAKE_SPLIT_ENGINE_SCRIPT, encoding="utf-8")
            work_dir = os.path.join(tmp, "work")
            os.makedirs(work_dir, exist_ok=True)
            real_popen = S.subprocess.Popen

            def _spawn(cmd, **kw):
                return real_popen([sys.executable, str(script), *cmd[1:]], **kw)

            with mock.patch.object(S.subprocess, "Popen", _spawn):
                p_env = {**os.environ, "FAKE_STALL_CMD": "SAVE"}
                d_env = dict(os.environ)
                p = S.StrataEngine("strata", [], env=p_env)
                d = S.StrataEngine("strata", [], env=d_env)
            try:
                healed = threading.Event()
                split_eng = sp.SplitEngine(p, d, min_tokens=10, work_dir=work_dir, say=lambda *_: None)
                split_eng.wait_abort_drain_s = 0.08
                split_eng.heal = lambda: healed.set()

                with mock.patch.object(sp, "HEARTBEAT_S", 0.02):
                    gen = split_eng.generate(list(range(200)), 5, {}, threading.Event())
                    # Consume heartbeat while SAVE is stalled in the prefill engine.
                    deadline = time.monotonic() + 3.0
                    while time.monotonic() < deadline:
                        item = next(gen)
                        self.assertIsNone(item)
                        if p.ctl.locked():
                            break
                    self.assertTrue(p.ctl.locked(), "prefill engine SAVE did not acquire ctl")
                    gen.close()

                # Stuck prefill engine must be quarantined (ended + killed), ctl released, heal triggered.
                self.assertFalse(p.alive(), "stuck prefill engine must be quarantined on handover abort")
                self.assertIsNotNone(p.proc.poll(), "quarantined prefill process must be terminated")
                self.assertFalse(p.ctl.locked(), "orphan SAVE thread must release ctl after quarantine")
                self.assertTrue(healed.is_set(), "quarantining prefill engine must trigger heal()")

                # Subsequent request cleanly falls back to decode engine with zero lines cross-talk.
                out = [t for t in split_eng.generate(list(range(200)), 5, {}, threading.Event()) if t is not None]
                self.assertEqual(out, [65])
            finally:
                split_eng.close()

    def test_closing_handover_generator_mid_stuck_restore_quarantines_decode_engine(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "fake_split.py"
            script.write_text(_FAKE_SPLIT_ENGINE_SCRIPT, encoding="utf-8")
            work_dir = os.path.join(tmp, "work")
            os.makedirs(work_dir, exist_ok=True)
            real_popen = S.subprocess.Popen

            def _spawn(cmd, **kw):
                return real_popen([sys.executable, str(script), *cmd[1:]], **kw)

            with mock.patch.object(S.subprocess, "Popen", _spawn):
                p_env = dict(os.environ)
                d_env = {**os.environ, "FAKE_STALL_CMD": "RESTORE"}
                p = S.StrataEngine("strata", [], env=p_env)
                d = S.StrataEngine("strata", [], env=d_env)
            try:
                split_eng = sp.SplitEngine(p, d, min_tokens=10, work_dir=work_dir, say=lambda *_: None)
                split_eng.wait_abort_drain_s = 0.08

                with mock.patch.object(sp, "HEARTBEAT_S", 0.02):
                    gen = split_eng.generate(list(range(200)), 5, {}, threading.Event())
                    deadline = time.monotonic() + 3.0
                    while time.monotonic() < deadline:
                        item = next(gen)
                        self.assertIsNone(item)
                        if d.ctl.locked():
                            break
                    self.assertTrue(d.ctl.locked(), "decode engine RESTORE did not acquire ctl")
                    gen.close()

                # Stuck decode engine must be quarantined (ended + killed) and ctl released so no orphan thread races.
                self.assertFalse(d.alive(), "stuck decode engine must be quarantined on handover abort")
                self.assertIsNotNone(d.proc.poll(), "quarantined decode process must be terminated")
                self.assertFalse(d.ctl.locked(), "orphan RESTORE thread must release ctl after quarantine")
                self.assertEqual(os.listdir(work_dir), [])
            finally:
                split_eng.close()


class TestConvDiskDirIsolation(unittest.TestCase):
    """B19-03 (server-side): Replicas and Split-Serve derive distinct per-engine .bcs subdirectories."""

    def test_replica_cfg_isolates_conv_disk_dir_from_all_sources(self):
        # 1) Top-level config key conversation_cache_disk_dir
        cfg = {"gpu": [0, 1], "args": ["--model", "m"], "replicas": 2,
               "conversation_cache_disk_dir": "/nvme/bcs"}
        r0 = rp.replica_cfg(cfg, 0, [0])
        r1 = rp.replica_cfg(cfg, 1, [1])
        self.assertEqual(r0["conversation_cache_disk_dir"], os.path.join("/nvme/bcs", "r0"))
        self.assertEqual(r1["conversation_cache_disk_dir"], os.path.join("/nvme/bcs", "r1"))
        self.assertEqual(S.child_env(r0)["STRATA_POLY_CONV_DISK_DIR"], os.path.join("/nvme/bcs", "r0"))
        self.assertEqual(S.child_env(r1)["STRATA_POLY_CONV_DISK_DIR"], os.path.join("/nvme/bcs", "r1"))
        self.assertEqual(cfg["conversation_cache_disk_dir"], "/nvme/bcs")  # original untouched

        # 2) CLI flag --conversation-cache-disk-dir (both space and = forms)
        cfg_args = {"gpu": [0, 1], "replicas": 2,
                    "args": ["--model", "m", "--conversation-cache-disk-dir", "/nvme/cli"]}
        a0 = rp.replica_cfg(cfg_args, 0, [0])
        a1 = rp.replica_cfg(cfg_args, 1, [1])
        self.assertEqual(a0["args"], ["--model", "m", "--conversation-cache-disk-dir", os.path.join("/nvme/cli", "r0")])
        self.assertEqual(a1["args"], ["--model", "m", "--conversation-cache-disk-dir", os.path.join("/nvme/cli", "r1")])

        cfg_eq = {"gpu": [0, 1], "replicas": 2, "args": ["--conversation-cache-disk-dir=/nvme/eq"]}
        e0 = rp.replica_cfg(cfg_eq, 0, [0])
        e1 = rp.replica_cfg(cfg_eq, 1, [1])
        self.assertEqual(e0["args"], ["--conversation-cache-disk-dir=" + os.path.join("/nvme/eq", "r0")])
        self.assertEqual(e1["args"], ["--conversation-cache-disk-dir=" + os.path.join("/nvme/eq", "r1")])

        # 3) cfg["env"]["STRATA_POLY_CONV_DISK_DIR"]
        cfg_env = {"gpu": [0, 1], "args": [], "replicas": 2,
                   "env": {"STRATA_POLY_CONV_DISK_DIR": "/nvme/env"}}
        v0 = rp.replica_cfg(cfg_env, 0, [0])
        v1 = rp.replica_cfg(cfg_env, 1, [1])
        self.assertEqual(v0["env"]["STRATA_POLY_CONV_DISK_DIR"], os.path.join("/nvme/env", "r0"))
        self.assertEqual(v1["env"]["STRATA_POLY_CONV_DISK_DIR"], os.path.join("/nvme/env", "r1"))

        # 4) Inherited process environment STRATA_POLY_CONV_DISK_DIR
        with mock.patch.dict(os.environ, {"STRATA_POLY_CONV_DISK_DIR": "/nvme/proc"}):
            p0 = rp.replica_cfg({"gpu": [0, 1], "args": [], "replicas": 2}, 0, [0])
            p1 = rp.replica_cfg({"gpu": [0, 1], "args": [], "replicas": 2}, 1, [1])
            self.assertEqual(p0["env"]["STRATA_POLY_CONV_DISK_DIR"], os.path.join("/nvme/proc", "r0"))
            self.assertEqual(p1["env"]["STRATA_POLY_CONV_DISK_DIR"], os.path.join("/nvme/proc", "r1"))

        # 5) Explicit per-replica override is preserved while sibling gets isolated subdir
        cfg_ov = {
            "gpu": [0, 1], "args": ["--conversation-cache-disk-dir", "/nvme/shared"],
            "replicas": [
                {"gpus": [0]},
                {"gpus": [1], "args": ["--conversation-cache-disk-dir", "/nvme/custom-1"]},
            ],
        }
        ov0 = rp.replica_cfg(cfg_ov, 0, [0])
        ov1 = rp.replica_cfg(cfg_ov, 1, [1])
        _, dir0 = S.engine_spill_budget(ov0["args"], {})
        _, dir1 = S.engine_spill_budget(ov1["args"], {})
        self.assertEqual(dir0, os.path.join("/nvme/shared", "r0"))
        self.assertEqual(dir1, "/nvme/custom-1")

        # 6) Default-off leaves config untouched
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STRATA_POLY_CONV_DISK_DIR", None)
            plain = rp.replica_cfg({"gpu": [0, 1], "args": ["--x"], "replicas": 2}, 0, [0])
            self.assertNotIn("conversation_cache_disk_dir", plain)
            self.assertNotIn("env", plain)

    def test_split_role_cfg_isolates_conv_disk_dir_from_all_sources(self):
        # 1) Top-level conversation_cache_disk_dir
        cfg = {
            "args": ["--model", "m"],
            "conversation_cache_disk_dir": "/nvme/bcs",
            "split_serve": {"prefill_gpu": 0, "decode_gpu": 1},
        }
        spec = sp.split_spec(cfg)
        p = sp.role_cfg(cfg, spec, "prefill")
        d = sp.role_cfg(cfg, spec, "decode")
        self.assertEqual(p["conversation_cache_disk_dir"], os.path.join("/nvme/bcs", "prefill"))
        self.assertEqual(d["conversation_cache_disk_dir"], os.path.join("/nvme/bcs", "decode"))
        self.assertEqual(S.child_env(p)["STRATA_POLY_CONV_DISK_DIR"], os.path.join("/nvme/bcs", "prefill"))
        self.assertEqual(S.child_env(d)["STRATA_POLY_CONV_DISK_DIR"], os.path.join("/nvme/bcs", "decode"))

        # 2) CLI flag --conversation-cache-disk-dir (both space and = forms)
        cfg_args = {
            "args": ["--model", "m", "--conversation-cache-disk-dir", "/nvme/cli"],
            "split_serve": {"prefill_gpu": 0, "decode_gpu": 1},
        }
        spec_args = sp.split_spec(cfg_args)
        pa = sp.role_cfg(cfg_args, spec_args, "prefill")
        da = sp.role_cfg(cfg_args, spec_args, "decode")
        self.assertEqual(pa["args"][-1], os.path.join("/nvme/cli", "prefill"))
        self.assertEqual(da["args"][-1], os.path.join("/nvme/cli", "decode"))

        cfg_eq = {
            "args": ["--conversation-cache-disk-dir=/nvme/eq"],
            "split_serve": {"prefill_gpu": 0, "decode_gpu": 1},
        }
        spec_eq = sp.split_spec(cfg_eq)
        self.assertEqual(sp.role_cfg(cfg_eq, spec_eq, "prefill")["args"],
                         ["--conversation-cache-disk-dir=" + os.path.join("/nvme/eq", "prefill")])
        self.assertEqual(sp.role_cfg(cfg_eq, spec_eq, "decode")["args"],
                         ["--conversation-cache-disk-dir=" + os.path.join("/nvme/eq", "decode")])

        # 3) cfg["env"] and inherited process env
        cfg_env = {
            "args": [], "env": {"STRATA_POLY_CONV_DISK_DIR": "/nvme/env"},
            "split_serve": {"prefill_gpu": 0, "decode_gpu": 1},
        }
        spec_env = sp.split_spec(cfg_env)
        self.assertEqual(sp.role_cfg(cfg_env, spec_env, "prefill")["env"]["STRATA_POLY_CONV_DISK_DIR"],
                         os.path.join("/nvme/env", "prefill"))
        self.assertEqual(sp.role_cfg(cfg_env, spec_env, "decode")["env"]["STRATA_POLY_CONV_DISK_DIR"],
                         os.path.join("/nvme/env", "decode"))

        with mock.patch.dict(os.environ, {"STRATA_POLY_CONV_DISK_DIR": "/nvme/proc"}):
            cfg_p = {"args": [], "split_serve": {"prefill_gpu": 0, "decode_gpu": 1}}
            spec_p = sp.split_spec(cfg_p)
            self.assertEqual(sp.role_cfg(cfg_p, spec_p, "prefill")["env"]["STRATA_POLY_CONV_DISK_DIR"],
                             os.path.join("/nvme/proc", "prefill"))
            self.assertEqual(sp.role_cfg(cfg_p, spec_p, "decode")["env"]["STRATA_POLY_CONV_DISK_DIR"],
                             os.path.join("/nvme/proc", "decode"))

        # 4) Explicit per-role override (e.g. disabling disk tier on prefill with "") works
        cfg_off = {
            "args": ["--conversation-cache-disk-dir", "/nvme/shared"],
            "split_serve": {"prefill_gpu": 0, "decode_gpu": 1,
                            "prefill_args": ["--conversation-cache-disk-dir", ""]},
        }
        spec_off = sp.split_spec(cfg_off)
        po = sp.role_cfg(cfg_off, spec_off, "prefill")
        do = sp.role_cfg(cfg_off, spec_off, "decode")
        self.assertIsNone(S.engine_spill_budget(po["args"], {})[1])
        self.assertEqual(S.engine_spill_budget(do["args"], {})[1], os.path.join("/nvme/shared", "decode"))

    def test_start_replicas_and_start_split_spawn_distinct_disk_dirs(self):
        seen_dirs: list[str | None] = []

        class _CaptureEngine:
            def __init__(self, exe, args, cwd=None, log=None, env=None, lazy=False, **kw):
                _, d = S.engine_spill_budget(args, env, cwd)
                seen_dirs.append(d)
                self.info = {}
                self.max_context = 4096
                self.batch = 0

            def alive(self):
                return True

            def close(self):
                pass

        with tempfile.TemporaryDirectory() as td:
            base = os.path.join(td, "bcs")
            rcfg = {"exe": "/opt/strata-poly", "args": ["--model", "m.gguf"], "gpu": [0, 1],
                    "replicas": 2, "conversation_cache_disk_dir": base}
            with mock.patch.object(S, "StrataEngine", _CaptureEngine), \
                    mock.patch.dict(os.environ, {"STRATA_REPLICA_START": "serial"}):
                seen_dirs.clear()
                eng_r = S.start_replicas(rcfg, [[0], [1]], "/opt/strata-poly", [], lazy=True)
                eng_r.close()
                self.assertEqual(seen_dirs, [os.path.join(base, "r0"), os.path.join(base, "r1")])

            scfg = {"exe": "/opt/strata-poly", "args": ["--model", "m.gguf"],
                    "conversation_cache_disk_dir": base,
                    "split_serve": {"prefill_gpu": 0, "decode_gpu": 1, "shared_arena": False}}
            spec = sp.split_spec(scfg)
            with mock.patch.object(S, "StrataEngine", _CaptureEngine):
                seen_dirs.clear()
                eng_s = S.start_split(scfg, spec, "/opt/strata-poly", [], lazy=True)
                eng_s.close()
                self.assertEqual(seen_dirs, [os.path.join(base, "prefill"), os.path.join(base, "decode")])

            # Explicit colliding overrides are refused fail-closed before spawning any engine
            bad_rep = {
                "exe": "/opt/strata-poly", "args": ["--model", "m.gguf"], "gpu": [0, 1],
                "replicas": [
                    {"gpus": [0], "args": ["--conversation-cache-disk-dir", base]},
                    {"gpus": [1], "args": ["--conversation-cache-disk-dir", base]},
                ],
            }
            with mock.patch.object(S, "StrataEngine", _CaptureEngine):
                with self.assertRaises(SystemExit) as ctx_r:
                    S.start_replicas(bad_rep, [[0], [1]], "/opt/strata-poly", [], lazy=True)
                self.assertIn("same conversation disk cache directory", str(ctx_r.exception))

            bad_split = {
                "exe": "/opt/strata-poly", "args": ["--model", "m.gguf"],
                "split_serve": {
                    "prefill_gpu": 0, "decode_gpu": 1, "shared_arena": False,
                    "prefill_args": ["--conversation-cache-disk-dir", base],
                    "decode_args": ["--conversation-cache-disk-dir", base],
                },
            }
            with mock.patch.object(S, "StrataEngine", _CaptureEngine):
                with self.assertRaises(SystemExit) as ctx_s:
                    S.start_split(bad_split, sp.split_spec(bad_split), "/opt/strata-poly", [], lazy=True)
                self.assertIn("same conversation disk cache directory", str(ctx_s.exception))


class TestMainShutdownAndSwitchVisionCleanup(unittest.TestCase):
    """B19-05 & B19-13: _main closes live svc.engine/svc.vision; _switch_to shuts down old Vision."""

    def test_main_shutdown_closes_switched_engine_and_vision(self):
        events: list[tuple[str, str]] = []

        class _TrackEngine:
            def __init__(self, tag):
                self.tag = tag
                self.max_context = 4096
                self.info = {}
                self.last = {}
                self.batch = 0
                self.spawn = ("strata", [])
                self.model_path = None
                self.proc = None

            def alive(self):
                return True

            def close(self):
                events.append(("engine.close", self.tag))

        class _TrackVision:
            def __init__(self, tag):
                self.tag = tag
                self.elastic = False
                self.elastic_mib = 0

            def close(self):
                events.append(("vision.close", self.tag))

            def shutdown(self):
                events.append(("vision.shutdown", self.tag))

        eng1, eng2 = _TrackEngine("initial"), _TrackEngine("switched")
        vis1, vis2 = _TrackVision("initial"), _TrackVision("switched")
        captured: dict = {}

        class _DummyHttpd:
            server_address = ("127.0.0.1", 18095)

            def shutdown(self):
                events.append(("httpd.shutdown", ""))

        def fake_serve(svc, host=None, port=None):
            captured["svc"] = svc
            return _DummyHttpd()

        def fake_sleep(_s):
            # Simulate a completed model switch while serving, followed by Ctrl+C / SIGTERM.
            captured["svc"].engine = eng2
            captured["svc"].vision = vis2
            raise KeyboardInterrupt

        dropped_for: list[str] = []

        with tempfile.TemporaryDirectory() as td:
            tok_dir = Path(td) / "tok"
            tok_dir.mkdir()
            (tok_dir / "vocab.json").write_text("{}", encoding="utf-8")
            cfg_path = Path(td) / "cfg.json"
            cfg_path.write_text(json.dumps({
                "exe": "/opt/strata-poly",
                "args": [],
                "tokenizer": str(tok_dir),
                "model_name": "alpha",
            }), encoding="utf-8")

            with mock.patch.object(S, "start_model", return_value=(eng1, vis1, {}, None, [])), \
                    mock.patch.object(S, "load_tokenizer", return_value=S.ByteTokenizer()), \
                    mock.patch.object(S, "serve", fake_serve), \
                    mock.patch.object(S.time, "sleep", fake_sleep), \
                    mock.patch.object(S.lifeline, "install_stop_handlers", lambda *a, **kw: None), \
                    mock.patch("serve.cache_drop.drop_after_exit",
                               side_effect=lambda e: dropped_for.append(getattr(e, "tag", ""))), \
                    contextlib.redirect_stdout(io.StringIO()):
                rc = S._main(["--engine", "strata", "--config", str(cfg_path), "--port", "0"])

        self.assertEqual(rc, 0)
        self.assertIn(("engine.close", "switched"), events)
        self.assertIn(("vision.shutdown", "switched"), events)
        self.assertNotIn(("engine.close", "initial"), events)
        self.assertNotIn(("vision.shutdown", "initial"), events)
        self.assertTrue(captured["svc"].idle_stop.is_set())
        self.assertEqual(dropped_for, ["switched"])

    def test_switch_to_calls_shutdown_on_replaced_vision_and_removes_temp_dir(self):
        events: list[str] = []

        with tempfile.TemporaryDirectory() as td:
            old_vis_dir = Path(td) / "strata-vision-old"
            old_vis_dir.mkdir()
            (old_vis_dir / "frame.sve").write_bytes(b"img")

            class _FakeEng:
                def __init__(self, tag):
                    self.tag = tag
                    self.max_context = 4096
                    self.info = {}
                    self.last = {}
                    self.batch = 0

                def alive(self):
                    return True

                def unload(self):
                    events.append(f"eng.unload:{self.tag}")

                def close(self):
                    events.append(f"eng.close:{self.tag}")

            class _FakeVis:
                def __init__(self, tag, vdir=None):
                    self.tag = tag
                    self.dir = str(vdir) if vdir else None
                    self.elastic = False
                    self.elastic_mib = 0

                def unload(self):
                    events.append(f"vis.unload:{self.tag}")

                def close(self):
                    events.append(f"vis.close:{self.tag}")

                def shutdown(self):
                    events.append(f"vis.shutdown:{self.tag}")
                    if self.dir:
                        shutil.rmtree(self.dir, ignore_errors=True)

            old_eng, new_eng = _FakeEng("old"), _FakeEng("new")
            old_vis, new_vis = _FakeVis("old", old_vis_dir), _FakeVis("new")
            tok = S.ByteTokenizer()
            tpl = ChatTemplate(ROOT / "serve/chat_template.jinja")
            svc = S.Service(old_eng, tok, tpl, model_name="alpha", vision=old_vis)

            new_cfg = {"exe": "/opt/strata-poly", "args": [], "model_name": "beta"}
            target = {"id": "beta", "config": str(Path(td) / "beta.json")}
            with mock.patch.object(svc, "model_config", return_value=(new_cfg, S.model_settings(new_cfg), tok, tpl)), \
                    mock.patch.object(S, "start_model", return_value=(new_eng, new_vis, {}, None, [])), \
                    mock.patch.object(S, "apply_vision_defaults", lambda c: c), \
                    mock.patch.object(S, "with_component_engine", lambda c: c), \
                    mock.patch.object(svc, "start_warm", lambda: None), \
                    mock.patch.object(svc, "start_idle_unload", lambda: None), \
                    contextlib.redirect_stdout(io.StringIO()):
                svc._switch_to(target)

            self.assertIs(svc.engine, new_eng)
            self.assertIs(svc.vision, new_vis)
            self.assertIn("eng.close:old", events)
            self.assertIn("vis.shutdown:old", events)
            self.assertFalse(old_vis_dir.exists(), "replaced Vision temp dir must be cleaned up on model switch")


if __name__ == "__main__":
    unittest.main()
