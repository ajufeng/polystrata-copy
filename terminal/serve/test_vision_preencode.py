"""Skydive's optional preencoder and session-scoped reference protocol."""
import base64
import collections
import contextlib
import json
import os
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import Mock, patch
from types import SimpleNamespace

from serve import images as images_api
from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, Service, Vision, serve
from serve.server_parts.vision_preencode import FrameStore, MAX_EXPANDED, PREFIX, frame_key, scope, preencode, checked_data, checked_data_bytes
from serve.test_server import CTX, MockEngine, UnloadableEngine

ROOT = Path(__file__).resolve().parents[1]
URL = "data:image/jpeg;base64,AA=="
KEY = frame_key(URL)
URL2 = "data:image/png;base64,AQ=="
KEY2 = frame_key(URL2)
# Minimal valid 1x1 RGB PNG for unmocked Vision.normalize() + resident subprocess E2E test.
PNG_1X1_URL = (
    "data:image/png;base64,"
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADUlEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"
)
PNG_1X1_KEY = frame_key(PNG_1X1_URL)

FAKE_RESIDENT_READER = (
    "import os, struct, sys\n"
    "print('READY 16 own', flush=True)\n"
    "for line in sys.stdin:\n"
    "    p = line.split()\n"
    "    if p[:1] == ['QUIT']:\n"
    "        break\n"
    "    if p[:1] == ['ENC'] and len(p) == 3 and os.path.exists(p[1]):\n"
    "        hdr = struct.pack('<5i', 0x31455653, 4, 2, 2, 16)\n"
    "        open(p[2], 'wb').write(hdr + b'\\x00' * (4 * 16 * 4))\n"
    "        print('OK 4 2 2 1', flush=True)\n"
    "    else:\n"
    "        print('ERR unexpected', flush=True)\n"
)


def wire(*urls):
    return [{"role": "user", "content": [{"type": "image_url", "image_url": u} for u in urls]}]


def owner(session="test", auth="Bearer A"):
    return scope({"x-linger-skydive-session-id": session, "Authorization": auth})


def service():
    reader = SimpleNamespace(frame_store=FrameStore(), alive=lambda: True,
                             prepare_keys=Mock(return_value=[(b"0", "k", "m")]),
                             lookup_emb_cached=Mock(return_value=None))
    return SimpleNamespace(vision=reader, fifo=threading.Lock(), draining=False, admission_reserved=0,
                           _batch_slots_busy=lambda: False,
                           try_use_loaded_model=lambda _: contextlib.nullcontext((True, None)),
                           _concurrent_vision_encode_enabled=lambda: False,
                           _encode_vision_items=Mock(return_value={0: (object(), 748)}))


class VisionPreencodeTest(unittest.TestCase):
    def test_preencode_reuses_embeddings_without_generation(self):
        svc = service()
        for hit in (None, (object(), 748)):
            svc.vision.lookup_emb_cached.return_value = hit
            code, result = preencode(svc, owner(), {"image_url": URL}, threading.Event())
            self.assertEqual(code, 200)
            self.assertEqual(result, dict(status="ready", image_id=KEY, tokens=748, cached=bool(hit)))
        svc._encode_vision_items.assert_called_once()
        self.assertFalse(svc.fifo.locked())
        messages = wire(dict(url=PREFIX + KEY))
        self.assertEqual(svc.vision.frame_store.hydrate(owner(), messages), [])
        self.assertEqual(messages, wire(dict(url=URL)))

    def test_foreground_and_backpressure(self):
        svc = service()
        svc.admission_reserved = 1
        self.assertEqual(preencode(svc, owner(), {}, None)[0], 429)
        svc._concurrent_vision_encode_enabled = lambda: True
        with svc.vision.frame_store.worker:
            self.assertEqual(preencode(svc, owner(), {}, None)[0], 429)
        svc._encode_vision_items.assert_not_called()
        with svc.fifo:
            self.assertEqual(preencode(svc, owner(), dict(image_url=URL), None)[0], 200)

    def test_no_switch_no_load_and_cleanup_after_error(self):
        svc = service()
        svc.vision.alive = lambda: False
        self.assertEqual(preencode(svc, owner(), {}, None)[0], 503)
        svc.vision.alive = lambda: True
        svc._encode_vision_items.side_effect = ValueError("cancelled")
        with self.assertRaises(ValueError):
            preencode(svc, owner(), {"image_url": URL}, None)
        self.assertFalse(svc.fifo.locked())
        self.assertFalse(svc.vision.frame_store.worker.locked())
        self.assertFalse(svc.vision.frame_store.entries)

    def test_reference_expiry_session_and_credentials(self):
        clock = Mock(return_value=0)
        store = FrameStore(clock=clock, ttl=1)
        store.hydrate(owner(), wire(dict(url=URL, blob_key=KEY)))
        for who in (owner("another"), owner(auth="Bearer B")):
            self.assertEqual(store.hydrate(who, wire(dict(url=PREFIX + KEY))), [KEY])
        clock.return_value = 2
        self.assertEqual(store.hydrate(owner(), wire(dict(url=PREFIX + KEY))), [KEY])
        self.assertEqual(store.size, 0)

    def test_scope_matches_authorized_credential_normalization(self):
        canonical = scope({"x-linger-skydive-session-id": "s1", "Authorization": "Bearer secret"})
        self.assertEqual(canonical, scope({"X-Linger-Skydive-Session-Id": "s1", "authorization": "bearer  secret "}))
        self.assertEqual(canonical, scope({"x-linger-skydive-session-id": "s1", "x-api-key": "secret"}))
        self.assertEqual(canonical, scope({"x-linger-skydive-session-id": "s1", "X-API-Key": " secret "}))
        self.assertNotEqual(canonical, scope({"x-linger-skydive-session-id": "s1", "Authorization": "Bearer other"}))

    def test_hydrate_refreshes_ttl_and_lru_order(self):
        clock = Mock(return_value=0)
        store = FrameStore(clock=clock, ttl=10)
        store.remember(owner(), KEY, URL)
        clock.return_value = 5
        store.remember(owner(), KEY2, URL2)
        clock.return_value = 8
        self.assertEqual(store.hydrate(owner(), wire(dict(url=PREFIX + KEY))), [])
        clock.return_value = 16
        self.assertEqual(store.hydrate(owner(), wire(dict(url=PREFIX + KEY2))), [KEY2])
        self.assertEqual(store.hydrate(owner(), wire(dict(url=PREFIX + KEY))), [])
        clock.return_value = 27
        self.assertEqual(store.hydrate(owner(), wire(dict(url=PREFIX + KEY))), [KEY])
        self.assertEqual(store.size, 0)

    def test_unload_refuses_active_preencode_lease_or_worker(self):
        tok = ByteTokenizer()
        eng = UnloadableEngine(tok, "</think>\n\nok", max_context=CTX)
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        svc.vision = SimpleNamespace(frame_store=FrameStore(), unload=Mock())
        with svc.try_use_loaded_model(None) as (leased, _):
            self.assertTrue(leased)
            self.assertEqual(svc.unload(), "busy")
        with svc.vision.frame_store.worker:
            self.assertEqual(svc.unload(), "busy")
        self.assertTrue(eng.alive())
        self.assertEqual(svc.unload(), "unloaded")
        svc.vision.unload.assert_called_once()

    def test_http_routes_check_model_and_hydrate_across_auth_headers(self):
        tok = ByteTokenizer()
        eng = UnloadableEngine(tok, "</think>\n\nok", max_context=CTX)
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"),
                      model_name="qwen4-35b")
        svc.api_key = "secret"
        svc.strict_model = True
        svc.vision = SimpleNamespace(frame_store=FrameStore(), alive=lambda: True,
                                     prepare_keys=Mock(return_value=[(b"0", "k", "m")]),
                                     lookup_emb_cached=Mock(return_value=None),
                                     unload=Mock())
        svc._encode_vision_items = Mock(return_value={0: (object(), 748)})
        httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"

        def post(path, body, headers):
            req = urllib.request.Request(
                base + path,
                data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json", **headers},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=15) as resp:
                    return resp.status, json.loads(resp.read())
            except urllib.error.HTTPError as e:
                with e:
                    return e.code, json.loads(e.read())

        with patch.dict(os.environ, {"STRATA_VISION_PREENCODE": "0"}):
            code, _ = post("/v1/vision/preencode", {"model": "qwen4-35b", "image_url": URL},
                           {"Authorization": "Bearer secret", "X-Linger-Skydive-Session-Id": "sess1"})
            self.assertEqual(code, 404)
            code, body = post("/v1/chat/completions", {"model": "qwen4-35b", "messages": wire(dict(url=PREFIX + KEY))},
                              {"x-api-key": "secret", "X-Linger-Skydive-Session-Id": "sess1", "X-Skydive-Frames": "1"})
            self.assertEqual(code, 409)
            self.assertEqual(body["missingKeys"], [])

        with patch.dict(os.environ, {"STRATA_VISION_PREENCODE": "1"}):
            code, body = post("/v1/vision/preencode", {"model": "wrong-model", "image_url": URL},
                              {"Authorization": "Bearer secret", "X-Linger-Skydive-Session-Id": "sess1"})
            self.assertEqual(code, 404)
            self.assertEqual(body["error"]["code"], "model_not_found")
            svc._encode_vision_items.assert_not_called()

            code, body = post("/v1/vision/preencode", {"model": "qwen4-35b", "image_url": URL},
                              {"Authorization": "bearer  secret ", "X-Linger-Skydive-Session-Id": "sess1"})
            self.assertEqual(code, 200)
            self.assertEqual(body, {"status": "ready", "image_id": KEY, "tokens": 748, "cached": False})

            # Missing key reports 409 with exact key, while the preencoded key resolves via x-api-key.
            code, body = post("/v1/chat/completions",
                              {"model": "qwen4-35b", "messages": wire(dict(url=PREFIX + KEY), dict(url=PREFIX + KEY2))},
                              {"x-api-key": "secret", "X-Linger-Skydive-Session-Id": "sess1", "X-Skydive-Frames": "1"})
            self.assertEqual(code, 409)
            self.assertEqual(body["missingKeys"], [KEY2])

    def test_http_routes_fail_closed_without_api_key(self):
        tok = ByteTokenizer()
        eng = UnloadableEngine(tok, "</think>\n\nok", max_context=CTX)
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"), model_name="qwen4-35b")
        svc.api_key = ""
        svc.strict_model = True
        store = FrameStore()
        store.remember(scope({"X-Linger-Skydive-Session-Id": "sess1"}), KEY, URL)
        svc.vision = SimpleNamespace(
            frame_store=store,
            alive=lambda: True,
            prepare_keys=Mock(return_value=[(b"0", "k", "m")]),
            lookup_emb_cached=Mock(return_value=None),
            unload=Mock(),
        )
        svc._encode_vision_items = Mock(return_value={0: (object(), 748)})
        httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"

        def post(path, body, headers):
            req = urllib.request.Request(
                base + path,
                data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json", **headers},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=15) as resp:
                    return resp.status, json.loads(resp.read())
            except urllib.error.HTTPError as e:
                with e:
                    return e.code, json.loads(e.read())

        with patch.dict(os.environ, {"STRATA_VISION_PREENCODE": "1"}):
            code, body = post("/v1/vision/preencode", {"model": "qwen4-35b", "image_url": URL},
                              {"X-Linger-Skydive-Session-Id": "sess1"})
            self.assertEqual(code, 403)
            self.assertEqual(body, {"error": {"message": "vision preencode requires --api-key"}})
            svc._encode_vision_items.assert_not_called()

            # Even when an entry exists in frame_store, unauthenticated X-Skydive-Frames returns 409 with empty
            # missingKeys so clients fall back to inline images without probing key existence.
            code, body = post("/v1/chat/completions",
                              {"model": "qwen4-35b", "messages": wire(dict(url=PREFIX + KEY))},
                              {"X-Linger-Skydive-Session-Id": "sess1", "X-Skydive-Frames": "1"})
            self.assertEqual(code, 409)
            self.assertEqual(body, {"missingKeys": [], "error": "frame cache requires --api-key"})

            # Configuring svc.api_key restores both routes cleanly.
            svc.api_key = "secret"
            code, body = post("/v1/vision/preencode", {"model": "qwen4-35b", "image_url": URL},
                              {"Authorization": "Bearer secret", "X-Linger-Skydive-Session-Id": "sess1"})
            self.assertEqual(code, 200)
            self.assertEqual(body, {"status": "ready", "image_id": KEY, "tokens": 748, "cached": False})

            code, body = post("/v1/chat/completions",
                              {"model": "qwen4-35b", "messages": wire(dict(url=PREFIX + KEY), dict(url=PREFIX + KEY2))},
                              {"x-api-key": "secret", "X-Linger-Skydive-Session-Id": "sess1", "X-Skydive-Frames": "1"})
            self.assertEqual(code, 409)
            self.assertEqual(body["missingKeys"], [KEY2])

    def test_elastic_reader_is_rejected_with_503(self):
        svc = service()
        svc.vision.elastic = True
        code, reply = preencode(svc, owner(), {"image_url": URL}, threading.Event())
        self.assertEqual(code, 503)
        self.assertEqual(reply["status"], "unavailable")
        svc._encode_vision_items.assert_not_called()
        self.assertFalse(svc.vision.frame_store.entries)

    def test_non_concurrent_batch_live_reqs_and_replicas_return_429_without_quiesce(self):
        tok = ByteTokenizer()
        eng = UnloadableEngine(tok, "</think>\n\nok", max_context=CTX)
        eng.batch = 2
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        svc.vision = SimpleNamespace(frame_store=FrameStore(), alive=lambda: True, elastic=False,
                                     prepare_keys=Mock(return_value=[(b"0", "k", "m")]),
                                     lookup_emb_cached=Mock(return_value=None), unload=Mock())
        seen_quiescing = []

        def fake_encode(*_a, **_kw):
            seen_quiescing.append((svc._vision_quiescing, svc._vision_quiesce_depth))
            return {0: (object(), 748)}

        svc._encode_vision_items = Mock(side_effect=fake_encode)

        # Active --batch live_reqs must yield 429 immediately without tripping _vision_quiescing.
        with svc.status_lock:
            svc.live_reqs[1] = ({}, None)
        try:
            self.assertEqual(preencode(svc, owner(), {"image_url": URL}, threading.Event())[0], 429)
            self.assertFalse(svc._vision_quiescing)
            self.assertEqual(svc._vision_quiesce_depth, 0)
        finally:
            with svc.status_lock:
                svc.live_reqs.clear()

        # Replicas engine busy slot is detected by _batch_slots_busy() -> 429.
        eng.engines = [SimpleNamespace(slot_busy=[False]), SimpleNamespace(slot_busy=[True])]
        try:
            self.assertTrue(svc._batch_slots_busy())
            self.assertEqual(preencode(svc, owner(), {"image_url": URL}, threading.Event())[0], 429)
        finally:
            del eng.engines

        # Idle --batch service reserves quiesce non-blockingly around encode, then clears it.
        code, reply = preencode(svc, owner(), {"image_url": URL}, threading.Event())
        self.assertEqual(code, 200)
        self.assertEqual(reply["image_id"], KEY)
        self.assertEqual(seen_quiescing, [(True, 1)])
        self.assertFalse(svc._vision_quiescing)
        self.assertEqual(svc._vision_quiesce_depth, 0)

    def test_ephemeral_pin_skip_bypasses_hydrate_without_409(self):
        tok = ByteTokenizer()
        eng = UnloadableEngine(tok, "</think>\n\nok", max_context=CTX)
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"), model_name="qwen4-35b")
        svc.vision = SimpleNamespace(frame_store=FrameStore(), alive=lambda: True, unload=Mock())
        svc.unload()
        httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"

        body = {
            "model": "qwen4-35b",
            "stream": False,
            "strata_pin": {"name": "warm", "resident": "cache"},
            "messages": wire(dict(url=PREFIX + KEY)),
        }
        req = urllib.request.Request(
            base + "/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "X-Skydive-Frames": "1"},
            method="POST",
        )
        with patch.dict(os.environ, {"STRATA_VISION_PREENCODE": "0"}):
            with urllib.request.urlopen(req, timeout=15) as resp:
                self.assertEqual(resp.status, 200)
                payload = json.loads(resp.read())
        self.assertTrue(payload["strata_pin"]["skipped"])
        self.assertEqual(payload["strata_pin"]["reason"], "unloaded")

    def test_unload_orphan_encoder_and_images_make_room_sync_with_preencode(self):
        tok = ByteTokenizer()
        eng = UnloadableEngine(tok, "</think>\n\nok", max_context=CTX)
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        vision_alive = [True]
        svc.vision = SimpleNamespace(
            frame_store=FrameStore(),
            alive=lambda: vision_alive[0],
            unload=Mock(side_effect=lambda: vision_alive.__setitem__(0, False)),
        )
        # Engine already died, but preencode still holds frame_store.worker -> unload returns busy.
        eng.unload()
        with svc.vision.frame_store.worker:
            self.assertEqual(svc.unload(), "busy")
        svc.vision.unload.assert_not_called()
        self.assertEqual(svc.unload(), "not loaded")
        svc.vision.unload.assert_called_once()

        # images._make_room(policy="unload") waits for frame_store.worker before unloading vision.
        svc.vision.unload.reset_mock()
        vision_alive[0] = True
        gen = SimpleNamespace(dir=Path(tempfile.gettempdir()), _say=lambda _m: None)
        order = []
        svc.vision.unload.side_effect = lambda: order.append("vision_unload")
        svc.vision.frame_store.worker.acquire()
        done = threading.Event()

        def run_make_room():
            images_api._make_room(svc, gen, "unload", 0)
            done.set()

        t = threading.Thread(target=run_make_room)
        t.start()
        time.sleep(0.08)
        self.assertFalse(done.is_set())
        self.assertEqual(order, [])
        order.append("worker_release")
        svc.vision.frame_store.worker.release()
        t.join(timeout=5)
        self.assertTrue(done.is_set())
        self.assertEqual(order, ["worker_release", "vision_unload"])

    def test_gpu_turn_cancel_while_waiting_preencode_resets_busy_without_saving_session(self):
        tok = ByteTokenizer()
        eng = UnloadableEngine(tok, "</think>\n\nok", max_context=CTX)
        eng.session_file = Mock(return_value={"tokens": 10})
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        svc.vision = SimpleNamespace(frame_store=FrameStore(), alive=lambda: True, unload=Mock())
        gen = SimpleNamespace(
            cfg={"gpu_policy": "unload"},
            reload="lazy",
            dir=Path(tempfile.gettempdir()),
            _say=lambda _m: None,
        )
        cancel = threading.Event()
        svc.vision.frame_store.worker.acquire()
        try:
            def trigger_cancel():
                time.sleep(0.05)
                cancel.set()

            t = threading.Thread(target=trigger_cancel)
            t.start()
            with self.assertRaises(Exception):
                with images_api.gpu_turn(svc, gen, {"width": 512, "height": 512}, cancel):
                    self.fail("gpu_turn should have cancelled while waiting for preencode")
            t.join(timeout=5)
        finally:
            svc.vision.frame_store.worker.release()
        self.assertFalse(svc.status["busy"])
        self.assertFalse(svc.fifo.locked())
        eng.session_file.assert_not_called()
        svc.vision.unload.assert_not_called()
        self.assertTrue(eng.alive())

    def test_gpu_turn_and_make_room_timeout_waiting_preencode_worker_cleans_up_state(self):
        tok = ByteTokenizer()
        eng = UnloadableEngine(tok, "</think>\n\nok", max_context=CTX)
        eng.batch = 2
        eng.ctl = threading.Lock()
        eng.session_file = Mock(return_value={"tokens": 10})
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        svc.vision = SimpleNamespace(frame_store=FrameStore(), alive=lambda: True, unload=Mock())
        notes: list[str] = []
        gen = SimpleNamespace(
            cfg={"gpu_policy": "unload", "max_n": 1, "max_side": 1024},
            policy="unload",
            reload="lazy",
            dir=Path(tempfile.gettempdir()),
            _say=notes.append,
        )
        svc.vision.frame_store.worker.acquire()
        try:
            with patch.object(images_api, "VISION_UNLOAD_WAIT_S", 0.1):
                t0 = time.monotonic()
                with self.assertRaisesRegex(images_api.ImageJobFailed, "timed out waiting for vision preencode worker"):
                    with images_api.gpu_turn(svc, gen, {"width": 512, "height": 512}):
                        self.fail("gpu_turn should have timed out while worker lock was held")
                elapsed = time.monotonic() - t0
            self.assertLess(elapsed, 2.0)
            self.assertTrue(any("timed out waiting for vision preencode worker" in m for m in notes))
            self.assertFalse(svc.status["busy"])
            self.assertEqual(svc.status["queued"], 0)
            self.assertFalse(svc.fifo.locked())
            self.assertFalse(eng.ctl.locked())
            self.assertTrue(svc.vision.frame_store.worker.locked())
            eng.session_file.assert_not_called()
            svc.vision.unload.assert_not_called()
            self.assertTrue(eng.alive())

            # Over HTTP, /v1/images/generations maps ImageJobFailed cleanly to 500 JSON and leaves busy=False.
            svc.images = gen
            httpd = serve(svc, port=0)
            self.addCleanup(httpd.server_close)
            self.addCleanup(httpd.shutdown)
            req = urllib.request.Request(
                f"http://127.0.0.1:{httpd.server_address[1]}/v1/images/generations",
                data=json.dumps({"prompt": "a red fox", "size": "512x512"}).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with patch.object(images_api, "VISION_UNLOAD_WAIT_S", 0.1):
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(req, timeout=10)
            with ctx.exception as err:
                self.assertEqual(err.code, 500)
                payload = json.loads(err.read())
            self.assertEqual(payload["error"]["code"], "image_generation_failed")
            self.assertIn("timed out waiting for vision preencode worker", payload["error"]["message"])
            self.assertFalse(svc.status["busy"])
            self.assertFalse(svc.fifo.locked())
            self.assertFalse(eng.ctl.locked())
        finally:
            svc.vision.frame_store.worker.release()

    def test_concurrent_preencode_never_acquires_fifo_if_reader_dies_mid_call(self):
        tok = ByteTokenizer()
        eng = UnloadableEngine(tok, "</think>\n\nok", max_context=CTX)
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        alive_checks = iter([True, False])
        svc.vision = SimpleNamespace(
            frame_store=FrameStore(),
            elastic=False,
            cpu_only=False,
            alive=lambda: next(alive_checks, False),
            prepare_keys=Mock(return_value=[(b"0", "k", "m")]),
            lookup_emb_cached=Mock(return_value=None),
            encode_all=Mock(side_effect=ValueError("the picture reader is not running")),
        )
        with patch.dict(os.environ, {"STRATA_VISION_CONCURRENT_ENCODE": "1"}):
            with patch.object(svc, "_concurrent_vision_encode_enabled", return_value=True):
                with svc.fifo:
                    # Must fail fast without trying to acquire svc.fifo (which would invert locks with gpu_turn).
                    with self.assertRaisesRegex(ValueError, "not running"):
                        preencode(svc, owner(), {"image_url": URL}, threading.Event())
        self.assertFalse(svc.vision.frame_store.worker.locked())

    def test_blob_key_null_and_atomic_validation_without_store_pollution(self):
        store = FrameStore(limit=len(URL) + len(URL2))
        msgs = wire(dict(url=URL, blob_key=None))
        self.assertEqual(store.hydrate(owner(), msgs), [])
        self.assertEqual(msgs, wire(dict(url=URL)))
        self.assertEqual(store.size, 0)

        # Invalid later part (bad blob_key) must not commit earlier valid blob_key or mutate messages.
        bad_msgs = wire(dict(url=URL, blob_key=KEY), dict(url=URL2, blob_key="f" * 24))
        with self.assertRaises(ValueError):
            store.hydrate(owner(), bad_msgs)
        self.assertEqual(store.size, 0)
        self.assertEqual(bad_msgs[0]["content"][0]["image_url"].get("blob_key"), KEY)

        # Exceeding MAX_EXPANDED must also leave FrameStore clean.
        big_url = "data:image/jpeg;base64," + base64.b64encode(b"\x00" * 64).decode("ascii")
        big_key = frame_key(big_url)
        with patch("serve.server_parts.vision_preencode.MAX_EXPANDED", len(big_url) - 1):
            with self.assertRaises(ValueError):
                store.hydrate(owner(), wire(dict(url=big_url, blob_key=big_key)))
        self.assertEqual(store.size, 0)

    def test_end_to_end_resident_vision_preencode_hits_cache_in_prepare(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        v = Vision.__new__(Vision)
        v.spawn = ([sys.executable, "-c", FAKE_RESIDENT_READER], None, None)
        v.fallback = None
        v.dir = Path(tmp.name) / "vision"
        v.dir.mkdir()
        v.cache = {}
        v.meta_cache = collections.OrderedDict()
        v.lock = threading.Lock()
        v.frame_store = FrameStore()
        v.max_tokens = 0
        v.elastic = False
        v.cpu_only = True
        v.on_cpu = True
        v.proc = None
        v.stopped = True
        v.supports_shm = False
        v._in_shm = None
        v._start()
        self.addCleanup(v.shutdown)

        tok = ByteTokenizer()
        eng = MockEngine(tok, "</think>\n\nok", max_context=CTX)
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"), vision=v)
        self.addCleanup(svc.drop_embeddings)

        # 1. Preencode once through the real resident subprocess.
        code, reply = preencode(svc, owner(), {"image_url": PNG_1X1_URL}, threading.Event())
        self.assertEqual(code, 200)
        self.assertEqual(reply, {"status": "ready", "image_id": PNG_1X1_KEY, "tokens": 4, "cached": False})

        # 2. Rehydrate reference and run Service.prepare() -> must hit Vision.cache with 0 misses.
        raw_msgs = wire(dict(url=PREFIX + PNG_1X1_KEY))
        self.assertEqual(v.frame_store.hydrate(owner(), raw_msgs), [])
        hydrated_url = raw_msgs[0]["content"][0]["image_url"]["url"]
        self.assertEqual(hydrated_url, PNG_1X1_URL)
        with patch.object(v, "encode", side_effect=AssertionError("should not re-encode")), \
                patch.object(v, "encode_prepared", side_effect=AssertionError("should not re-encode")):
            svc.prepare([{"role": "user", "content": [{"type": "image", "source": hydrated_url}]}], None, {}, 16)
        tel = svc.embeddings.telemetry
        self.assertGreater(tel["vision_hit"], 0)
        self.assertEqual(tel["vision_miss"], 0)

    def test_bounds_duplicates_and_malformed_inputs(self):
        store = FrameStore(limit=len(URL))
        messages = wire(dict(url=URL, blob_key=KEY), dict(url=PREFIX + KEY))
        self.assertFalse(store.hydrate(owner(), messages))
        self.assertEqual(messages, wire(dict(url=URL), dict(url=URL)))
        store.remember(owner("other"), KEY, URL)
        self.assertEqual(store.size, len(URL))
        self.assertEqual(store.hydrate(owner(), wire(dict(url=PREFIX + KEY))), [KEY])
        with self.assertRaises(ValueError):
            store.hydrate(owner(), wire(dict(url=URL, blob_key="f"*24)))
        with self.assertRaises(ValueError):
            scope({})
        for url in ["file:///etc/hosts", "https://example.com/foo", "data:image/jpeg;base64,!", None]:
            with self.assertRaises(ValueError):
                checked_data(url)
            with self.assertRaises(ValueError):
                checked_data_bytes(url)

    def test_preencode_decodes_base64_once(self):
        svc = service()
        code, reply = preencode(svc, owner(), {"image_url": URL}, threading.Event())
        self.assertEqual(code, 200)
        self.assertEqual(reply["image_id"], KEY)
        # prepare_keys must receive raw decoded bytes (b"\x00"), not the base64 data URL.
        called_sources = svc.vision.prepare_keys.call_args[0][0]
        self.assertEqual(called_sources, [b"\x00"])
        self.assertEqual(checked_data_bytes(URL), (URL, b"\x00"))


if __name__ == "__main__":
    unittest.main()
