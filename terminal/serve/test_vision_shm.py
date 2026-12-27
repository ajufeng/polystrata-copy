"""Unit and protocol tests for cross-platform zero-copy Vision SHM IPC, capability fallback,
EXIF orientation parsing, and header-only image dimension inspection."""
import base64
import contextlib
import ctypes
import hashlib
import io
import json
import mmap
import os
import struct
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, Service, StrataEngine, Vision, serve
from serve.server_parts import vision_preencode
from serve.server_parts import vision_shm as vshm
from serve.test_server import CTX, MockEngine, UnloadableEngine

try:
    from PIL import Image
except ImportError:
    Image = None


def _build_exif_jpeg(endian: bytes, orientation: int) -> bytes:
    """Construct a minimal valid JPEG with APP1 Exif IFD0 Orientation tag (0x0112)."""
    end = "<" if endian == b"II" else ">"
    tiff = bytearray()
    tiff += endian
    tiff += struct.pack(end + "HI", 42, 8)
    tiff += struct.pack(end + "H", 1)
    val_field = struct.pack(end + "HH", orientation, 0)
    tiff += struct.pack(end + "HHI", 0x0112, 3, 1) + val_field
    tiff += struct.pack(end + "I", 0)
    app1_payload = b"Exif\x00\x00" + bytes(tiff)
    app1 = b"\xff\xe1" + struct.pack(">H", 2 + len(app1_payload)) + app1_payload
    sof0 = b"\xff\xc0" + struct.pack(">HBHHB", 11, 8, 200, 100, 1) + b"\x01\x11\x00"
    return b"\xff\xd8" + app1 + sof0 + b"\xff\xd9"


class TestFastImageParsing(unittest.TestCase):
    def test_jpeg_exif_rotated_little_and_big_endian(self):
        for endian in (b"II", b"MM"):
            for orient in (0, 1):
                data = _build_exif_jpeg(endian, orient)
                self.assertIs(Vision._jpeg_exif_rotated(data), False, (endian, orient))
            for orient in range(2, 9):
                data = _build_exif_jpeg(endian, orient)
                self.assertIs(Vision._jpeg_exif_rotated(data), True, (endian, orient))

    def test_jpeg_exif_rotated_no_exif_and_malformed(self):
        plain = b"\xff\xd8\xff\xc0\x00\x0b\x08\x00\x64\x00\x50\x01\x01\x11\x00\xff\xd9"
        self.assertIs(Vision._jpeg_exif_rotated(plain), False)
        self.assertIsNone(Vision._jpeg_exif_rotated(b"\x89PNG\r\n\x1a\n"))
        self.assertIsNone(Vision._jpeg_exif_rotated(b"\xff\xd8\xff\xe1\x00\x10Exif"))

    def test_image_size_fast_headers(self):
        png = b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + struct.pack(">II", 1234, 567) + b"\x08\x02\x00\x00\x00"
        self.assertEqual(Vision._image_size_fast(png), (1234, 567))
        self.assertEqual(Vision._image_size_fast(b"GIF89a" + struct.pack("<HH", 320, 240)), (320, 240))
        self.assertEqual(Vision._image_size_fast(b"GIF87a" + struct.pack("<HH", 64, 32)), (64, 32))
        bmp40 = b"BM" + b"\x00" * 12 + struct.pack("<Iii", 40, 800, -600)
        self.assertEqual(Vision._image_size_fast(bmp40), (800, 600))
        bmp12 = b"BM" + b"\x00" * 12 + struct.pack("<IHH", 12, 400, 300) + b"\x00" * 4
        self.assertEqual(Vision._image_size_fast(bmp12), (400, 300))
        jpg = _build_exif_jpeg(b"II", 1)
        self.assertEqual(Vision._image_size_fast(jpg), (100, 200))
        self.assertIsNone(Vision._image_size_fast(b"RIFF\x00\x00\x00\x00WEBP"))

    def test_normalize_works_without_pillow_for_standard_headers(self):
        png = b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + struct.pack(">II", 800, 600) + b"\x08\x02\x00\x00\x00"
        jpg = _build_exif_jpeg(b"MM", 1)
        with mock.patch.dict(sys.modules, {"PIL": None, "PIL.Image": None}):
            self.assertIs(Vision.normalize(png, (1024, 1024)), png)
            self.assertIs(Vision.normalize(jpg, (1024, 1024)), jpg)

    @unittest.skipIf(Image is None, "Pillow is not installed")
    def test_pillow_exif_parity(self):
        im = Image.new("RGB", (64, 48), (10, 20, 30))
        for orient in range(1, 9):
            out = io.BytesIO()
            exif = Image.Exif()
            exif[0x0112] = orient
            im.save(out, format="JPEG", exif=exif)
            raw = out.getvalue()
            self.assertEqual(Vision._jpeg_exif_rotated(raw), orient != 1, f"orientation={orient}")


class _FakeShmEntry:
    """In-memory stand-in for VisionShmEntry verifying refcount/evict/read_bytes semantics."""

    def __init__(self, name: str, data: bytes, key16: str, tokens: int):
        self.name = name
        self._data = data
        self.nbytes = len(data)
        self.key16 = key16
        self.tokens = tokens
        self.meta = None
        self.refcount = 0
        self.evicted = False
        self.closed = False
        self.alive = True
        self.meta = None

    def read_header(self) -> bytes:
        assert not self.closed
        return self._data[:20]

    def is_alive(self) -> bool:
        return self.alive and not self.closed and not self.evicted

    def retain(self) -> None:
        assert not self.closed
        self.refcount += 1

    def release(self) -> None:
        if self.refcount > 0:
            self.refcount -= 1
        if self.evicted and self.refcount == 0:
            self.close()

    def mark_evicted(self) -> None:
        self.evicted = True
        if self.refcount == 0:
            self.close()

    def close(self) -> None:
        self.closed = True

    def read_bytes(self) -> bytes:
        assert not self.closed
        return self._data


class TestVisionShmHelpers(unittest.TestCase):
    def test_next_shm_name_length_and_uniqueness(self):
        n1 = vshm.next_shm_name("sv")
        n2 = vshm.next_shm_name("sv_in")
        self.assertNotEqual(n1, n2)
        if os.name == "nt":
            self.assertTrue(n1.startswith("Local\\sv_"))
            self.assertTrue(n2.startswith("Local\\sv_in_"))
        else:
            self.assertTrue(n1.startswith("/sv_"))
            self.assertLessEqual(len(n1), 30)
            self.assertLessEqual(len(n2), 30)

    def test_next_shm_name_preserves_full_linux_and_macos_pids_within_posix_limit(self):
        # 64-bit Linux 6-hex PID (pid_max = 4194304 -> 0x400000), macOS 5-hex PID,
        # and extreme 8-hex PID + large seq must all preserve full pid_x within <= 30 chars.
        cases = [
            ("linux", 2161520, "sv_in", 1),          # 0x20fb70: previously truncated to fb70 on call #1
            ("linux", 2161520, "sv", 0x100),         # 0x20fb70: previously truncated to fb70 at seq=256
            ("linux", 4194304, "sv_in", 0xFFFF),     # 0x400000
            ("darwin", 99999, "sv_in", 1),           # 0x1869f
            ("linux", 0x7FFFFFFF, "sv_in", 1 << 36), # extreme 32-bit PID + huge seq folds seq, never pid
        ]
        for plat, pid, prefix, seq in cases:
            pid_hex = f"{pid:x}"
            with mock.patch.object(vshm.os, "name", "posix"), \
                 mock.patch.object(vshm.sys, "platform", plat), \
                 mock.patch.object(vshm.os, "getpid", return_value=pid), \
                 mock.patch.object(vshm, "_SEQ", iter([seq])):
                name = vshm.next_shm_name(prefix)
            self.assertTrue(name.startswith(f"/{prefix}_{pid_hex}_"), (plat, pid_hex, prefix, name))
            self.assertLessEqual(len(name), 30, name)
            rand_part = name.rsplit("_", 1)[-1]
            self.assertGreaterEqual(len(rand_part), 4, name)

    def test_sweep_orphan_linux_shm_guards_legacy_4hex_and_cleans_dead(self):
        with tempfile.TemporaryDirectory() as td:
            shm_dir = Path(td) / "shm"
            proc_dir = Path(td) / "proc"
            shm_dir.mkdir()
            proc_dir.mkdir()

            live_6hex_pid = 2161520  # 0x20fb70 -> low 16 bits 0xfb70 (64368)
            perm_pid = 0x301234
            (proc_dir / str(live_6hex_pid)).mkdir()
            (proc_dir / str(os.getpid())).mkdir()

            files = {
                "legacy_live_in": shm_dir / "sv_in_fb70_1_0123456789abcd",
                "legacy_live_out": shm_dir / "sv_fb70_100_0123456789abcdef",
                "full_live_out": shm_dir / "sv_20fb70_100_0123456789abcde",
                "perm_other_user": shm_dir / "sv_301234_1_0123456789abcdef",
                "dead_full_orphan": shm_dir / "sv_dead01_1_fedcba9876543210",
                "dead_legacy_4hex": shm_dir / "sv_beef_1_fedcba9876543210",
                "bad_zero_pid": shm_dir / "sv_0_1_abcd",
                "bad_neg_pid": shm_dir / "sv_-1_1_abcd",
                "unrelated": shm_dir / "sem.other_app",
            }
            for p in files.values():
                p.write_bytes(b"x")

            def fake_kill(pid, sig):
                if pid in (live_6hex_pid, os.getpid()):
                    return None
                if pid == perm_pid:
                    raise PermissionError(pid)
                raise ProcessLookupError(pid)

            with mock.patch.object(vshm.sys, "platform", "linux"), \
                 mock.patch.object(vshm.os, "kill", side_effect=fake_kill):
                removed = vshm.sweep_orphan_linux_shm(shm_dir=shm_dir, proc_dir=proc_dir)

            self.assertEqual(set(removed), {"sv_dead01_1_fedcba9876543210", "sv_beef_1_fedcba9876543210"})
            self.assertTrue(files["legacy_live_in"].exists())
            self.assertTrue(files["legacy_live_out"].exists())
            self.assertTrue(files["full_live_out"].exists())
            self.assertTrue(files["perm_other_user"].exists())
            self.assertTrue(files["bad_zero_pid"].exists())
            self.assertTrue(files["bad_neg_pid"].exists())
            self.assertTrue(files["unrelated"].exists())
            self.assertFalse(files["dead_full_orphan"].exists())
            self.assertFalse(files["dead_legacy_4hex"].exists())

            # If /proc is unreadable/missing, legacy 4-hex segments must be skipped (fail-safe).
            files["dead_legacy_4hex"].write_bytes(b"x")
            with mock.patch.object(vshm.sys, "platform", "linux"), \
                 mock.patch.object(vshm.os, "kill", side_effect=fake_kill):
                removed2 = vshm.sweep_orphan_linux_shm(shm_dir=shm_dir, proc_dir=Path(td) / "no_proc")
            self.assertEqual(removed2, [])
            self.assertTrue(files["dead_legacy_4hex"].exists())

    def test_shm_exists_and_entry_is_alive_posix(self):
        live = {"/sv_20fb70_1_abcdef012345678"}

        class _FakePosix:
            def shm_open(self, raw_name, flags):
                return 88 if raw_name.decode("utf-8") in live else -1

            def shm_unlink(self, raw_name):
                live.discard(raw_name.decode("utf-8"))
                return 0

        with mock.patch.object(vshm.os, "name", "posix"), \
             mock.patch.object(vshm, "_posix_lib", _FakePosix(), create=True), \
             mock.patch.object(vshm.os, "close") as mock_close:
            self.assertTrue(vshm.shm_exists("/sv_20fb70_1_abcdef012345678"))
            mock_close.assert_called_with(88)
            mock_close.reset_mock()

            entry = vshm.VisionShmEntry("/sv_20fb70_1_abcdef012345678", 32, "0123456789abcdef", 4)
            self.assertTrue(entry.is_alive())
            live.clear()
            self.assertFalse(vshm.shm_exists("/sv_20fb70_1_abcdef012345678"))
            self.assertFalse(entry.is_alive())
            entry.close()
            self.assertFalse(entry.is_alive())

    @unittest.skipIf(os.name == "nt", "POSIX-only real _posix_lib.shm_open probe")
    def test_real_posix_shm_exists_nonexistent_probe_and_argtypes(self):
        # Pure read-only probe against the real platform _posix_lib (never creates or unlinks /dev/shm).
        self.assertIsNotNone(vshm._posix_lib)
        self.assertEqual(list(vshm._posix_lib.shm_open.argtypes), [ctypes.c_char_p, ctypes.c_int])
        self.assertEqual(vshm._posix_lib.shm_open.restype, ctypes.c_int)
        self.assertFalse(vshm.shm_exists("/sv_nonexistent_probe_xyz"))

    def test_shm_ref_retain_release_and_eviction(self):
        e1 = _FakeShmEntry("sv_a", b"AAA", "0123456789abcdef", 10)
        e2 = _FakeShmEntry("sv_b", b"BBBB", "fedcba9876543210", 20)
        ref = vshm.VisionShmRef([e1, e2])
        self.assertEqual(str(ref), "shm:sv_a:3,sv_b:4")
        self.assertEqual(e1.refcount, 1)
        self.assertEqual(e2.refcount, 1)

        e1.mark_evicted()
        self.assertFalse(e1.closed)
        ref.release()
        ref.release()
        self.assertTrue(e1.closed)
        self.assertFalse(e2.closed)
        self.assertEqual(e2.refcount, 0)

    def test_write_mixed_temporary(self):
        e = _FakeShmEntry("sv_mix", b"SVE1_PART1_", "aaaaaaaaaaaaaaaa", 4)
        with tempfile.TemporaryDirectory() as td:
            p2 = Path(td) / "part2.sve"
            p2.write_bytes(b"SVE1_PART2")
            out = Path(td) / "combined.sve"
            with mock.patch.object(vshm, "VisionShmEntry", _FakeShmEntry):
                vshm.write_mixed_temporary(out, [e, p2])
            self.assertEqual(out.read_bytes(), b"SVE1_PART1_SVE1_PART2")


class TestVisionLifecycleAndPrepare(unittest.TestCase):
    def test_format_gen_line_with_and_without_embeddings(self):
        self.assertEqual(
            StrataEngine._format_gen_line("GEN", 64, " seed=1", [10, 20]),
            "GEN 64 seed=1 10,20",
        )
        self.assertEqual(
            StrataEngine._format_gen_line(
                "GEN", 32, " image_pad=100 img_keys=abcd", [1, 2], embeddings="shm:/sv_1:64", slot=3,
            ),
            "GENI 3 32 image_pad=100 img_keys=abcd shm:/sv_1:64 1,2",
        )
        self.assertEqual(
            StrataEngine._format_gen_line(
                "BGEN", 16, " img_keys=aa,bb", [5, 6], embeddings="shm:/a:10,/b:20", slot=2,
            ),
            "BGENI 2 16 img_keys=aa,bb shm:/a:10,/b:20 5,6",
        )

    def test_vision_close_preserves_cache_while_shutdown_evicts(self):
        with tempfile.TemporaryDirectory() as td:
            v = Vision.__new__(Vision)
            v.lock = threading.Lock()
            v.proc = None
            v.error = None
            v.supports_shm = True
            v._in_shm = mock.MagicMock()
            e1 = _FakeShmEntry("sv_keep", b"1234", "1111222233334444", 8)
            v.cache = OrderedDict([("k1", (e1, 8))])
            v.dir = Path(td)

            # close() (called on unload) must keep cache entries intact
            v.close()
            self.assertFalse(e1.evicted)
            self.assertFalse(e1.closed)
            self.assertIn("k1", v.cache)

            # shutdown() must close _in_shm and evict cache entries
            with mock.patch("serve.server.VisionShmEntry", _FakeShmEntry):
                v.shutdown()
            self.assertTrue(e1.evicted)
            self.assertTrue(e1.closed)
            self.assertEqual(len(v.cache), 0)

    def test_encode_full_dev_shm_falls_back_to_a_file(self):
        """A reader that finds /dev/shm full says ERR (vision_shm.hpp: posix_fallocate) instead of dying of SIGBUS: the
        picture is encoded through a file, shared memory stays off, and the next picture goes straight to the file."""
        png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32

        class _Proc:
            def __init__(self, replies):
                self.stdin, self.replies, self.sent = self, list(replies), []

            def write(self, s):
                self.sent.append(s.split()[0])

            def flush(self):
                pass

        for full_at in ("INSHM", "ENCS"):
            with self.subTest(full_at=full_at), tempfile.TemporaryDirectory() as td:
                v = Vision.__new__(Vision)
                v.lock = threading.Lock()
                v.cache = OrderedDict()
                v.dir = Path(td)
                v.max_size = None
                v.max_tokens = 0
                v.supports_shm = True
                in_shm = None if full_at == "INSHM" else mock.MagicMock(capacity=1 << 20, name="/sv_in_x")
                v._in_shm = in_shm
                full = "ERR /dev/shm has no room for 9 MiB (No space left on device)"
                v.proc = _Proc([full, "OK 4 2 2 1", "OK 6 3 2 1"])
                v._ensure_dir = lambda: False
                v.alive = lambda: True
                v._readline = lambda timeout, what: v.proc.replies.pop(0)
                with mock.patch("serve.server.shm_enabled", return_value=True), \
                     mock.patch("serve.server.shm_available", return_value=True), \
                     contextlib.redirect_stdout(io.StringIO()) as log:
                    out, tokens = v.encode(png)
                    out2, tokens2 = v.encode(png + b"x")
                self.assertIsInstance(out, Path)
                self.assertEqual(out.suffix, ".sve")
                self.assertEqual((tokens, tokens2), (4, 6))
                self.assertFalse(v.supports_shm)
                self.assertIsNone(v._in_shm)
                if in_shm is not None:
                    in_shm.close.assert_called_once()
                self.assertEqual(v.proc.sent, [full_at, "ENC", "ENC"])
                self.assertIn("--shm-size", log.getvalue())
                self.assertEqual(log.getvalue().count("/dev/shm has no room"), 1)

    def test_service_prepare_mistral_img_rows_end_with_img_end(self):
        v = Vision.__new__(Vision)
        v.supports_shm = False
        v.max_size = None
        with tempfile.TemporaryDirectory() as td:
            v.dir = Path(td)
            p = Path(td) / "a.sve"
            p.write_bytes(b"1234")
            v.all_cached = lambda imgs: True
            v.encode_all = lambda imgs, cancel=None: [(p, 5)]
            svc = Service.__new__(Service)
            svc.vision = v
            svc.mcp = None
            svc.preserve_thinking = False
            svc.drop_oldest = False
            svc.truncate_middle = False
            svc.fit_max_tokens = True
            svc.hy4 = False
            svc.offline = True
            svc.image_marks = ("[IMG]", None, (None, "[IMG_END]"))
            svc.embeddings = threading.local()
            svc.warm_stop = threading.Event()
            svc._turn = lambda cancel=None: contextlib.nullcontext()
            svc._vision_up = lambda cancel=None: None
            svc._note_unreadable_tool_images = lambda msgs, cancel=None: {}
            svc.restore_reasoning = lambda msgs: msgs
            svc.encode_prompt = lambda msgs, tools, kw: [10, 20]
            svc.tok = SimpleNamespace(
                encode=lambda s, parse_special=False: [13] if s == "[IMG_END]" else ([10] if parse_special else [99])
            )
            svc.engine = SimpleNamespace(info={}, max_context=4096)
            msgs = [{"role": "user",
                     "content": [{"type": "image", "source": "data:image/png;base64,AAAA"}]}]
            with mock.patch("serve.server.write_temporary"):
                ids, _, _ = svc.prepare(msgs, [], {}, 128)
            self.assertEqual(ids, [10, 10, 10, 10, 10, 13, 20])
            self.assertEqual(svc.embeddings.pad, 10)
            svc.drop_embeddings()

    def test_service_prepare_zero_copy_vs_fallback(self):
        v = Vision.__new__(Vision)
        v.supports_shm = True
        v.max_size = None
        e1 = _FakeShmEntry("Local\\sv_1", b"SVE_DATA_1", "1111222233334444", 16)
        e2 = _FakeShmEntry("Local\\sv_2", b"SVE_DATA_2", "5555666677778888", 16)

        with tempfile.TemporaryDirectory() as td:
            v.dir = Path(td)
            v.all_cached = lambda imgs: True
            v.encode_all = lambda imgs, cancel=None: [(e1, 4), (e2, 4)]

            svc = Service.__new__(Service)
            svc.vision = v
            svc.mcp = None
            svc.preserve_thinking = False
            svc.drop_oldest = False
            svc.truncate_middle = False
            svc.fit_max_tokens = True
            svc.hy4 = False
            svc.offline = True
            svc.image_marks = ("<|image_pad|>", "<|vision_start|>", None)
            svc.embeddings = threading.local()
            svc.warm_stop = threading.Event()
            svc._turn = lambda cancel=None: contextlib.nullcontext()
            svc._vision_up = lambda cancel=None: None
            svc._note_unreadable_tool_images = lambda msgs, cancel=None: {}
            svc.restore_reasoning = lambda msgs: msgs
            # Prompt with two images marked by <|vision_start|><|image_pad|>
            # Token ids: vision_start=101, image_pad=100, text=10, 20
            svc.encode_prompt = lambda msgs, tools, kw: [10, 101, 100, 101, 100, 20]
            svc.tok = SimpleNamespace(
                encode=lambda s, parse_special=False: (
                    [100] if s == "<|image_pad|>" else [101] if s == "<|vision_start|>" else [99]
                )
            )
            svc.engine = SimpleNamespace(info={"vision_shm": True}, max_context=4096)

            msgs = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "source": "data:image/png;base64,AAAA"},
                        {"type": "image", "source": "data:image/png;base64,BBBB"},
                    ],
                }
            ]

            # 1) Zero-copy path when engine.info["vision_shm"] is True
            with mock.patch("serve.server.VisionShmEntry", _FakeShmEntry), \
                 mock.patch.object(vshm, "VisionShmEntry", _FakeShmEntry), \
                 mock.patch("serve.server.write_temporary") as wt:
                ids, _, _ = svc.prepare(msgs, [], {}, 128)
                self.assertEqual(ids.count(100), 8)
                self.assertIsInstance(svc.embeddings.path, vshm.VisionShmRef)
                self.assertEqual(str(svc.embeddings.path), "shm:Local\\sv_1:10,Local\\sv_2:10")
                self.assertEqual(svc.embeddings.keys, ["1111222233334444", "5555666677778888"])
                wt.assert_not_called()
                svc.drop_embeddings()
                self.assertIsNone(svc.embeddings.path)
                self.assertEqual(e1.refcount, 0)
                self.assertEqual(e2.refcount, 0)

            # 2) Fallback path when engine does not advertise vision_shm (e.g. MockEngine / old binary)
            svc.engine.info = {}
            with mock.patch("serve.server.VisionShmEntry", _FakeShmEntry), \
                 mock.patch.object(vshm, "VisionShmEntry", _FakeShmEntry):
                ids2, _, _ = svc.prepare(msgs, [], {}, 128)
                self.assertEqual(ids2.count(100), 8)
                self.assertIsInstance(svc.embeddings.path, Path)
                self.assertEqual(svc.embeddings.path.read_bytes(), b"SVE_DATA_1SVE_DATA_2")
                self.assertEqual(svc.embeddings.keys, ["1111222233334444", "5555666677778888"])
                tmp_path = svc.embeddings.path
                svc.drop_embeddings()
                self.assertFalse(tmp_path.exists())

    def test_vision_restart_closes_and_clears_in_shm_while_preserving_cache(self):
        with tempfile.TemporaryDirectory() as td:
            v = Vision.__new__(Vision)
            v.dir = Path(td)
            v.lock = threading.Lock()
            v.proc = mock.MagicMock()
            v.stopped = False
            v.supports_shm = True
            in_shm = mock.MagicMock()
            in_shm.close.side_effect = OSError("already unlinked")
            v._in_shm = in_shm
            e1 = _FakeShmEntry("sv_keep", b"1234", "1111222233334444", 8)
            v.cache = OrderedDict([("k1", (e1, 8))])
            v._start = mock.MagicMock()

            v.restart()

            in_shm.close.assert_called_once()
            self.assertIsNone(v._in_shm)
            v._start.assert_called_once()
            self.assertIn("k1", v.cache)
            self.assertFalse(e1.evicted)

    def test_vision_cache_evicts_dead_shm_and_recreates_dead_in_shm(self):
        png = b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + struct.pack(">II", 16, 16) + b"\x08\x02\x00\x00\x00"
        key = hashlib.sha256(Vision.normalize(png)).hexdigest()[:32]
        with tempfile.TemporaryDirectory() as td:
            v = Vision.__new__(Vision)
            v.dir = Path(td)
            v.lock = threading.Lock()
            v.proc = None
            v.stopped = True
            v.max_size = None
            v.supports_shm = True
            v._in_shm = None
            v.cache = OrderedDict()

            dead = _FakeShmEntry("/sv_dead_1_abcdef0123456789", b"DATA", key[:16], 8)
            dead.alive = False
            v.cache[key] = (dead, 8)

            with mock.patch("serve.server.VisionShmEntry", _FakeShmEntry):
                self.assertFalse(v.all_cached([png]))
                self.assertNotIn(key, v.cache)
                self.assertTrue(dead.evicted)

                dead2 = _FakeShmEntry("/sv_dead_2_abcdef0123456789", b"DATA", key[:16], 8)
                dead2.alive = False
                v.cache[key] = (dead2, 8)
                self.assertIsNone(v.encode_cached_all([png]))
                self.assertNotIn(key, v.cache)
                self.assertTrue(dead2.evicted)

                # encode() must also evict dead cache entry AND detect dead _in_shm,
                # recreating INSHM cleanly before running ENCS.
                dead3 = _FakeShmEntry("/sv_dead_3_abcdef0123456789", b"DATA", key[:16], 8)
                dead3.alive = False
                v.cache[key] = (dead3, 8)
                stale_in = mock.MagicMock()
                stale_in.capacity = 1 << 20
                stale_in.is_alive.return_value = False
                v._in_shm = stale_in

                written_cmds: list[str] = []
                fake_proc = mock.MagicMock()
                fake_proc.poll.return_value = None
                fake_proc.stdin.write.side_effect = written_cmds.append
                v.proc = fake_proc
                v.stopped = False

                responses = iter(["OK 1048576\n", "OK 8 2 4 5 64\n"])
                v._readline = lambda timeout, what: next(responses)
                fresh_in = mock.MagicMock()
                fresh_in.name = "/sv_in_fresh"
                fresh_in.capacity = 1 << 20
                fresh_in.is_alive.return_value = True

                class _FakeShmEntryCtor(_FakeShmEntry):
                    def __init__(self, name: str, nbytes: int, key16: str, tokens: int):
                        super().__init__(name, b"X" * nbytes, key16, tokens)

                with mock.patch("serve.server.shm_enabled", return_value=True), \
                     mock.patch("serve.server.shm_available", return_value=True), \
                     mock.patch("serve.server.VisionShmIn", return_value=fresh_in) as mock_in_cls, \
                     mock.patch("serve.server.VisionShmEntry", _FakeShmEntryCtor), \
                     mock.patch.object(vshm, "VisionShmEntry", _FakeShmEntryCtor):
                    dead3.__class__ = _FakeShmEntryCtor
                    obj, toks = v.encode(png)

                self.assertEqual(toks, 8)
                self.assertIsNot(obj, dead3)
                self.assertTrue(dead3.evicted)
                stale_in.close.assert_called_once()
                mock_in_cls.assert_called_once()
                self.assertTrue(any(c.startswith("INSHM ") for c in written_cmds))
                self.assertTrue(any(c.startswith("ENCS shm:/sv_in_fresh:") for c in written_cmds))

    def test_service_run_invalidates_shm_cache_only_on_missing_or_shm_error(self):
        tpl = ChatTemplate(Path(__file__).resolve().parent / "chat_template.jinja")
        with tempfile.TemporaryDirectory() as td:
            v = Vision.__new__(Vision)
            v.dir = Path(td)
            v.lock = threading.Lock()
            v.proc = None
            v.stopped = True
            v.elastic = True
            v.supports_shm = True
            v._in_shm = None
            e_bad = _FakeShmEntry("/sv_missing_1_abcdef0123456", b"1234", "1111222233334444", 4)
            e_good = _FakeShmEntry("/sv_alive_2_abcdef012345678", b"5678", "5555666677778888", 4)
            v.cache = OrderedDict([("k_bad", (e_bad, 4)), ("k_good", (e_good, 4))])

            class _ErrEngine:
                max_context = 4096
                batch = 0
                info = {"vision_shm": True}
                last = None
                err_msg = "invalid sampling option"

                def alive(self):
                    return True

                def generate(self, prompt, max_new, sampling, cancel, embeddings=None):
                    raise ValueError(self.err_msg)
                    yield  # pragma: no cover

            eng = _ErrEngine()
            svc = Service(eng, ByteTokenizer(), tpl, vision=v)

            with mock.patch("serve.server.VisionShmEntry", _FakeShmEntry):
                # 1) Unrelated engine ValueError must NOT evict alive SHM entries.
                svc.embeddings.path = vshm.VisionShmRef([e_bad, e_good])
                svc.embeddings.pad = 100
                svc.embeddings.keys = [e_bad.key16, e_good.key16]
                with self.assertRaises(ValueError):
                    list(svc.run([1, 2, 3], False, None, 8, {}, threading.Event()))
                self.assertIn("k_bad", v.cache)
                self.assertIn("k_good", v.cache)
                self.assertFalse(e_bad.evicted)

                # 2) Engine shm_open ENOENT error must evict affected entry while keeping alive others.
                e_bad.alive = False
                eng.err_msg = "shm_open(/sv_missing_1_abcdef0123456) failed (No such file or directory)"
                svc.embeddings.path = vshm.VisionShmRef([e_bad, e_good])
                svc.embeddings.pad = 100
                svc.embeddings.keys = [e_bad.key16, e_good.key16]
                with self.assertRaises(ValueError):
                    list(svc.run([1, 2, 3], False, None, 8, {}, threading.Event()))
                self.assertNotIn("k_bad", v.cache)
                self.assertTrue(e_bad.evicted)
                self.assertTrue(e_bad.closed)
                self.assertIn("k_good", v.cache)
                self.assertFalse(e_good.evicted)

                # 3) Batched engine mode (batch=2) routes through the same Service._run() ValueError handler.
                e_batch_bad = _FakeShmEntry("/sv_batch_missing_1_abcdef012", b"9999", "9999888877776666", 4)
                v.cache["k_batch"] = (e_batch_bad, 4)
                eng.batch = 2
                e_batch_bad.alive = False
                eng.err_msg = "shm_open(/sv_batch_missing_1_abcdef012) failed (No such file or directory)"
                svc.embeddings.path = vshm.VisionShmRef([e_batch_bad, e_good])
                svc.embeddings.pad = 100
                svc.embeddings.keys = [e_batch_bad.key16, e_good.key16]
                with self.assertRaises(ValueError):
                    list(svc.run([1, 2, 3], False, None, 8, {}, threading.Event()))
                self.assertNotIn("k_batch", v.cache)
                self.assertTrue(e_batch_bad.evicted)
                self.assertTrue(e_batch_bad.closed)
                self.assertIn("k_good", v.cache)

                # 4) VisionMixedRef (meta + SHM) also invalidates dead SHM on engine ValueError.
                e_mix_bad = _FakeShmEntry("/sv_mix_missing_1_abcdef0123", b"7777", "7777666655554444", 4)
                v.cache["k_mix"] = (e_mix_bad, 4)
                eng.batch = 0
                e_mix_bad.alive = False
                eng.err_msg = "shm_open(/sv_mix_missing_1_abcdef0123) failed (No such file or directory)"
                with mock.patch.object(vshm, "VisionShmEntry", _FakeShmEntry):
                    svc.embeddings.path = vshm.VisionMixedRef([vshm.VisionMetaRef("aaaa1111bbbb2222", 4, 2), e_mix_bad])
                svc.embeddings.pad = 100
                svc.embeddings.keys = ["aaaa1111bbbb2222", e_mix_bad.key16]
                with self.assertRaises(ValueError):
                    list(svc.run([1, 2, 3], False, None, 8, {}, threading.Event()))
                self.assertNotIn("k_mix", v.cache)
                self.assertTrue(e_mix_bad.evicted)
                self.assertTrue(e_mix_bad.closed)
                self.assertIn("k_good", v.cache)

    def test_lookup_emb_cached_and_build_embeddings_ref_invalidate_dead_shm(self):
        with tempfile.TemporaryDirectory() as td:
            v = Vision.__new__(Vision)
            v.dir = Path(td)
            v.lock = threading.Lock()
            v.cache = OrderedDict()

            dead = _FakeShmEntry("/sv_lookup_dead_1_abcdef0123", b"DATA", "1111222233334444", 4)
            dead.alive = False
            v.cache["k_dead"] = (dead, 4)

            with mock.patch("serve.server.VisionShmEntry", _FakeShmEntry):
                self.assertIsNone(v.lookup_emb_cached("k_dead"))
            self.assertNotIn("k_dead", v.cache)
            self.assertTrue(dead.evicted)

            # Fallback write_mixed_temporary OSError in _build_embeddings_ref (combined + mixed paths).
            svc = Service.__new__(Service)
            svc.vision = v
            svc.engine = SimpleNamespace(info={})

            e_comb = _FakeShmEntry("/sv_comb_err_1_abcdef012345", b"1234", "2222333344445555", 4)
            e_comb.alive = False
            v.cache["k_comb"] = (e_comb, 4)
            with mock.patch("serve.server.VisionShmEntry", _FakeShmEntry), \
                 mock.patch("serve.server.write_mixed_temporary", side_effect=OSError("shm_open failed")):
                with self.assertRaises(OSError):
                    svc._build_embeddings_ref([(e_comb, 4)], 100)
            self.assertNotIn("k_comb", v.cache)
            self.assertTrue(e_comb.evicted)

            e_meta_mix = _FakeShmEntry("/sv_meta_err_1_abcdef012345", b"1234", "3333444455556666", 4)
            e_meta_mix.alive = False
            v.cache["k_meta_mix"] = (e_meta_mix, 4)
            with mock.patch("serve.server.VisionShmEntry", _FakeShmEntry), \
                 mock.patch("serve.server.write_mixed_temporary", side_effect=OSError("shm_open failed")):
                with self.assertRaises(OSError):
                    svc._build_embeddings_ref([(vshm.VisionMetaRef("aaaa1111bbbb2222", 4, 2), 4), (e_meta_mix, 4)], 100)
            self.assertNotIn("k_meta_mix", v.cache)
            self.assertTrue(e_meta_mix.evicted)
    def test_vision_encode_encs_error_clears_dead_or_shm_failed_in_shm(self):
        png = b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + struct.pack(">II", 16, 16) + b"\x08\x02\x00\x00\x00"
        with tempfile.TemporaryDirectory() as td:
            cases = [
                # (response_line, in_shm_alive_after_encs, expect_cleared)
                ("ERR shm_open failed (No such file or directory)\n", True, True),
                ("ERR cannot decode the image\n", False, True),
                ("\n", True, True),  # encoder stopped unexpectedly
                ("ERR cannot decode the image\n", True, False),  # healthy _in_shm preserved
            ]
            for resp_line, alive_after, expect_cleared in cases:
                with self.subTest(resp=resp_line.strip(), alive_after=alive_after):
                    v = Vision.__new__(Vision)
                    v.dir = Path(td)
                    v.lock = threading.Lock()
                    v.proc = mock.MagicMock()
                    v.proc.poll.return_value = None
                    v.stopped = False
                    v.max_size = None
                    v.supports_shm = True
                    v.cache = OrderedDict()

                    in_shm = mock.MagicMock()
                    in_shm.name = "/sv_in_20fb70_1_0123456789abcd"
                    in_shm.capacity = 1 << 20
                    # Alive before ENCS (passes pre-check), then `alive_after` during error handling.
                    in_shm.is_alive.side_effect = [True, alive_after]
                    v._in_shm = in_shm
                    v._readline = lambda timeout, what, _r=resp_line: _r

                    with mock.patch("serve.server.shm_enabled", return_value=True), \
                         mock.patch("serve.server.shm_available", return_value=True):
                        with self.assertRaises(ValueError):
                            v.encode(png)

                    if expect_cleared:
                        self.assertIsNone(v._in_shm)
                        in_shm.close.assert_called_once()
                    else:
                        self.assertIs(v._in_shm, in_shm)
                        in_shm.close.assert_not_called()


def _create_posix_test_shm(name: str, payload: bytes):
    """Create a real POSIX SHM segment for testing (handles macOS arm64 variadic shm_open via __shm_open)."""
    if sys.platform == "darwin":
        lib = ctypes.CDLL("libSystem.B.dylib", use_errno=True)
        fn = lib.__getattr__("__shm_open")
        fn.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_uint16]
        fn.restype = ctypes.c_int
    else:
        lib = ctypes.CDLL(None, use_errno=True)
        if not hasattr(lib, "shm_open"):
            lib = ctypes.CDLL("librt.so.1", use_errno=True)
        fn = lib.shm_open
        fn.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_uint]
        fn.restype = ctypes.c_int
    unlink_fn = vshm._posix_lib.shm_unlink
    raw_name = name.encode("utf-8")
    unlink_fn(raw_name)
    fd = fn(raw_name, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
    if fd < 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err), name)
    try:
        os.ftruncate(fd, len(payload))
        mm = mmap.mmap(fd, len(payload), mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        try:
            mm[:len(payload)] = payload
        finally:
            mm.close()
    finally:
        os.close(fd)
    return lambda: unlink_fn(raw_name)


class TestVisionShmIngestionProtocol(unittest.TestCase):
    def test_is_valid_shm_name_cross_platform(self):
        self.assertTrue(vshm.is_valid_shm_name("/sv_in_1a2b_1_abcd", nt=False))
        self.assertTrue(vshm.is_valid_shm_name("/" + "a" * 29, nt=False))
        self.assertFalse(vshm.is_valid_shm_name("/" + "a" * 30, nt=False))
        self.assertFalse(vshm.is_valid_shm_name("/.", nt=False))
        self.assertFalse(vshm.is_valid_shm_name("/..", nt=False))
        self.assertFalse(vshm.is_valid_shm_name("/sv_.._bad", nt=False))
        self.assertFalse(vshm.is_valid_shm_name("sv_no_slash", nt=False))
        self.assertFalse(vshm.is_valid_shm_name("/bad:colon", nt=False))
        self.assertFalse(vshm.is_valid_shm_name("/bad,comma", nt=False))
        self.assertFalse(vshm.is_valid_shm_name("/bad space", nt=False))
        self.assertFalse(vshm.is_valid_shm_name("/bad/slash", nt=False))

        # Input SHM names strictly require /sv_in_ (POSIX) or Local\sv_in_ (Windows)
        self.assertTrue(vshm.is_valid_input_shm_name("/sv_in_1a2b_1_abcd", nt=False))
        self.assertFalse(vshm.is_valid_input_shm_name("/sv_1a2b_1_abcd", nt=False))
        self.assertFalse(vshm.is_valid_input_shm_name("/other_proc_shm", nt=False))
        self.assertFalse(vshm.is_valid_input_shm_name("/sv_in_", nt=False))
        self.assertFalse(vshm.is_valid_input_shm_name("/sv_in_a.b", nt=False))

        self.assertTrue(vshm.is_valid_shm_name("Local\\sv_in_1a2b_1_abcd", nt=True))
        self.assertTrue(vshm.is_valid_input_shm_name("Local\\sv_in_1a2b_1_abcd", nt=True))
        self.assertFalse(vshm.is_valid_input_shm_name("Local\\sv_1a2b_1_abcd", nt=True))
        self.assertFalse(vshm.is_valid_input_shm_name("Local\\other_obj", nt=True))
        self.assertFalse(vshm.is_valid_shm_name("Local\\", nt=True))
        self.assertFalse(vshm.is_valid_shm_name("Local\\..", nt=True))
        self.assertFalse(vshm.is_valid_shm_name("Global\\sv_in_1", nt=True))
        self.assertFalse(vshm.is_valid_shm_name("Local\\bad:colon", nt=True))

    def test_parse_vision_shm_url_validation(self):
        name, byte_len, fmt, w, h = vshm.parse_vision_shm_url(
            "vision_shm:///sv_in_abc_1?w=1280&h=720&fmt=jpeg&len=4096", nt=False
        )
        self.assertEqual((name, byte_len, fmt, w, h), ("/sv_in_abc_1", 4096, "jpeg", 1280, 720))

        wname, wlen, wfmt, ww, wh = vshm.parse_vision_shm_url(
            "vision_shm://Local\\sv_in_win_1?len=1024&fmt=jpg", nt=True
        )
        self.assertEqual((wname, wlen, wfmt, ww, wh), ("Local\\sv_in_win_1", 1024, "jpeg", None, None))

        bad_urls = [
            "http://127.0.0.1/foo.jpg",
            "vision_shm:///sv_in_abc",
            "vision_shm:///sv_in_abc?",
            "vision_shm:///sv_in_abc?len=0&fmt=jpeg",
            f"vision_shm:///sv_in_abc?len={vshm.MAX_INPUT_SHM_BYTES + 1}&fmt=jpeg",
            "vision_shm:///sv_in_abc?len=100&fmt=webp",
            "vision_shm:///sv_in_abc?len=100&w=0",
            "vision_shm:///sv_in_abc?len=100&extra=1",
            "vision_shm:///" + "x" * 30 + "?len=100&fmt=jpeg",
            "vision_shm:///sv_in_abc?len=100#frag",
        ]
        for bad in bad_urls:
            with self.subTest(url=bad):
                with self.assertRaises(ValueError):
                    vshm.parse_vision_shm_url(bad, nt=False)

    def test_health_and_v1_status_advertise_vision_shm(self):
        tok = ByteTokenizer()
        eng = UnloadableEngine(tok, "</think>\n\nok", max_context=CTX)
        svc = Service(eng, tok, ChatTemplate(Path(__file__).resolve().parent / "chat_template.jinja"),
                      model_name="qwen4-35b")
        svc.api_key = "secret"
        httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"

        def get(path, extra_headers=None):
            hdrs = {"Authorization": "Bearer secret", **(extra_headers or {})}
            req = urllib.request.Request(base + path, headers=hdrs)
            with urllib.request.urlopen(req, timeout=10) as resp:
                return resp.status, dict(resp.headers.items()), json.loads(resp.read())

        # Text-only server (vision=None, has_vision=False) must NOT advertise vision_shm or linger_frame_dedup.
        with mock.patch.dict(os.environ, {"STRATA_VISION_SHM": "1", "STRATA_VISION_PREENCODE": "1"}):
            code, hdrs0, body0 = get("/health")
            self.assertEqual(code, 200)
            self.assertFalse(body0["vision_shm"])
            self.assertFalse(body0["linger_frame_dedup"])
            self.assertNotIn("X-Skydive-Vision-Shm", hdrs0)
            _, hdrs0s, st0 = get("/v1/status")
            self.assertFalse(st0["vision_shm"])
            self.assertFalse(st0["linger_frame_dedup"])
            self.assertNotIn("X-Skydive-Vision-Shm", hdrs0s)

        # Enable vision capability and verify loopback vs proxied vs env/api_key gating.
        svc.has_vision = lambda: True
        with mock.patch.dict(os.environ, {"STRATA_VISION_SHM": "1", "STRATA_VISION_PREENCODE": "1"}):
            code, hdrs, body = get("/health")
            self.assertEqual(code, 200)
            self.assertTrue(body["vision_shm"])
            self.assertEqual(hdrs.get("X-Skydive-Vision-Shm"), "1")
            _, hdrs2, status_body = get("/v1/status")
            self.assertTrue(status_body["vision_shm"])
            self.assertEqual(hdrs2.get("X-Skydive-Vision-Shm"), "1")
            # Proxied clients (Via / True-Client-IP) must NOT be advertised vision_shm on /health.
            for proxy_hdr in ({"Via": "1.1 proxy"}, {"True-Client-IP": "198.51.100.7"}):
                _, phdrs, pbody = get("/health", extra_headers=proxy_hdr)
                self.assertFalse(pbody["vision_shm"], proxy_hdr)
                self.assertNotIn("X-Skydive-Vision-Shm", phdrs)

        with mock.patch.dict(os.environ, {"STRATA_VISION_SHM": "0"}):
            _, hdrs3, body3 = get("/health")
            self.assertFalse(body3["vision_shm"])
            self.assertNotIn("X-Skydive-Vision-Shm", hdrs3)

        svc.api_key = ""
        with mock.patch.dict(os.environ, {"STRATA_VISION_SHM": "1"}):
            _, hdrs4, body4 = get("/health")
            self.assertFalse(body4["vision_shm"])
            self.assertNotIn("X-Skydive-Vision-Shm", hdrs4)

    def test_is_loopback_client_handles_ipv4_and_ipv6_addresses(self):
        from serve import server as S

        tok = ByteTokenizer()
        eng = UnloadableEngine(tok, "</think>\n\nok", max_context=CTX)
        svc = Service(eng, tok, ChatTemplate(Path(__file__).resolve().parent / "chat_template.jinja"),
                      model_name="qwen4-35b")
        svc.api_key = "secret"
        svc.has_vision = lambda: True

        import socketserver
        seen_client_addrs: list[str] = []

        def _make_handler_cls(addr: str):
            class _H(S.make_handler(svc)):
                def __init__(self, request, client_address, server):
                    seen_client_addrs.append(addr)
                    super().__init__(request, (addr, 54321), server)
            return _H

        # Direct unit check across IPv4, IPv6, IPv4-mapped IPv6, zone IDs, and proxy headers.
        handler_cls = S.make_handler(svc)
        for addr, expected in (
            ("127.0.0.1", True),
            ("127.0.0.2", True),
            ("192.168.10.111", False),
            ("10.0.0.5", False),
            ("::1", True),
            ("::1%lo0", True),
            ("::ffff:127.0.0.1", True),
            ("::ffff:192.168.10.111", False),
            ("fe80::1%eth0", False),
            ("not-an-ip", False),
            ("", False),
        ):
            with self.subTest(addr=addr):
                h = object.__new__(handler_cls)
                h.headers = {}
                h.client_address = (addr, 54321)
                self.assertIs(h._is_loopback_client(), expected)

        for hdr_name, hdr_val in (
            ("X-Forwarded-For", "192.168.10.111"),
            ("Forwarded", "for=192.168.10.111"),
            ("CF-Connecting-IP", "192.168.10.111"),
            ("X-Real-IP", "192.168.10.111"),
            ("Via", "1.1 proxy"),
            ("True-Client-IP", "192.168.10.111"),
            ("Origin", "https://evil.example"),
        ):
            with self.subTest(header=hdr_name):
                h = object.__new__(handler_cls)
                h.headers = {hdr_name: hdr_val}
                h.client_address = ("127.0.0.1", 54321)
                self.assertIs(h._is_loopback_client(), False)

        # End-to-end HTTP GET /health & GET /v1/status from a non-loopback IPv4 address (regression for IPv4Address.ipv4_mapped).
        class _RemoteIPv4Server(socketserver.TCPServer):
            allow_reuse_address = True

            def __init__(self):
                super().__init__(("127.0.0.1", 0), _make_handler_cls("192.168.10.111"))

        srv = _RemoteIPv4Server()
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        with mock.patch.dict(os.environ, {"STRATA_VISION_SHM": "1", "STRATA_VISION_PREENCODE": "1"}):
            for path in ("/health", "/v1/status"):
                req = urllib.request.Request(base + path, headers={"Authorization": "Bearer secret"})
                with urllib.request.urlopen(req, timeout=10) as resp:
                    self.assertEqual(resp.status, 200)
                    body = json.loads(resp.read())
                    self.assertFalse(body["vision_shm"], path)
                    self.assertNotIn("X-Skydive-Vision-Shm", dict(resp.headers.items()))
        self.assertTrue(seen_client_addrs)

    def test_linux_pread_avoids_mmap_sigbus_and_sanitizes_errors(self):
        jpg = _build_exif_jpeg(b"II", 1)

        class _FakePosix:
            def shm_open(self, raw_name, flags):
                return 77

        # Simulate Linux os.pread() succeeding without ever calling mmap.mmap
        with mock.patch.object(vshm.os, "name", "posix"), \
             mock.patch.object(vshm.sys, "platform", "linux"), \
             mock.patch.object(vshm, "_posix_lib", _FakePosix(), create=True), \
             mock.patch.object(vshm.os, "fstat", return_value=SimpleNamespace(st_size=len(jpg))), \
             mock.patch.object(vshm.os, "pread", side_effect=[jpg[:8], jpg[8:]], create=True), \
             mock.patch.object(vshm.os, "close") as mock_close, \
             mock.patch.object(vshm.mmap, "mmap", side_effect=AssertionError("Linux must use os.pread, not mmap")):
            got = vshm.read_input_shm_bytes("/sv_in_linux_test", len(jpg), expected_fmt="jpeg", nt=False)
            self.assertEqual(got, jpg)
            mock_close.assert_called_with(77)

        # Simulate producer concurrent truncation mid-read (pread returns EOF early -> clean ValueError, no SIGBUS)
        with mock.patch.object(vshm.os, "name", "posix"), \
             mock.patch.object(vshm.sys, "platform", "linux"), \
             mock.patch.object(vshm, "_posix_lib", _FakePosix(), create=True), \
             mock.patch.object(vshm.os, "fstat", return_value=SimpleNamespace(st_size=len(jpg))), \
             mock.patch.object(vshm.os, "pread", side_effect=[jpg[:4], b""], create=True), \
             mock.patch.object(vshm.os, "close"):
            with self.assertRaises(ValueError) as ctx:
                vshm.read_input_shm_bytes("/sv_in_linux_trunc", len(jpg), expected_fmt="jpeg", nt=False)
            self.assertNotIn(str(len(jpg)), str(ctx.exception))

        # Size mismatch error does not leak exact st_size
        with mock.patch.object(vshm.os, "name", "posix"), \
             mock.patch.object(vshm.sys, "platform", "linux"), \
             mock.patch.object(vshm, "_posix_lib", _FakePosix(), create=True), \
             mock.patch.object(vshm.os, "fstat", return_value=SimpleNamespace(st_size=12345)), \
             mock.patch.object(vshm.os, "close"):
            with self.assertRaises(ValueError) as ctx2:
                vshm.read_input_shm_bytes("/sv_in_linux_small", 20000, nt=False)
            self.assertNotIn("12345", str(ctx2.exception))

    @unittest.skipIf(os.name == "nt", "POSIX-only real shm_open HTTP E2E test")
    def test_http_preencode_and_chat_accept_loopback_shm_and_reject_remote_unauth_bad(self):
        jpg = _build_exif_jpeg(b"II", 1)
        shm_name = f"/sv_in_{os.getpid():x}_t1"
        self.assertLessEqual(len(shm_name), 30)
        unlink = _create_posix_test_shm(shm_name, jpg)
        self.addCleanup(unlink)
        shm_url = f"vision_shm://{shm_name}?w=100&h=200&fmt=jpeg&len={len(jpg)}"

        tok = ByteTokenizer()
        eng = UnloadableEngine(tok, "</think>\n\nok", max_context=CTX)
        svc = Service(eng, tok, ChatTemplate(Path(__file__).resolve().parent / "chat_template.jinja"),
                      model_name="qwen4-35b")
        svc.api_key = "secret"
        svc.strict_model = True
        svc.image_marks = ("<|image_pad|>", "<|vision_start|>", None)

        seen_prepare_inputs = []
        v = Vision.__new__(Vision)
        v.lock = threading.Lock()
        v.dir = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: os.rmdir(v.dir) if v.dir.is_dir() else None)
        v.cache = OrderedDict()
        v.meta_cache = OrderedDict()
        v.frame_store = vision_preencode.FrameStore()
        v.supports_shm = False
        v.max_size = None
        v.max_tokens = 0
        v.elastic = False
        v.cpu_only = True
        v.alive = lambda: True
        v.unload = lambda: None
        v.prepare_keys = lambda srcs, cancel=None: (
            seen_prepare_inputs.extend(srcs),
            [(s if isinstance(s, bytes) else Vision.load(s),
              hashlib.sha256(s if isinstance(s, bytes) else Vision.load(s)).hexdigest()[:32],
              "0123456789abcdef") for s in srcs],
        )[1]
        v.lookup_meta_entry = lambda k32, k16: None
        v.lookup_emb_cached = lambda k32, held_shm=None, held_temps=None: None
        fake_sve = v.dir / "fake.sve"
        fake_sve.write_bytes(b"SVE1")
        self.addCleanup(lambda: fake_sve.unlink(missing_ok=True))
        v.all_cached = lambda srcs: True
        v.encode_all = lambda srcs, cancel=None: (
            seen_prepare_inputs.extend(srcs),
            [(fake_sve, 4) for _ in srcs],
        )[1]
        svc.vision = v
        svc._encode_vision_items = mock.Mock(return_value={0: (fake_sve, 4)})
        svc.encode_prompt = lambda msgs, tools, kw, cancel=None: (
            [10] + ([101, 100] * sum(
                1 for m in msgs if isinstance(m.get("content"), list)
                for p in m["content"] if p.get("type") == "image"
            )) + [20]
        )
        svc.tok = SimpleNamespace(
            encode=lambda s, parse_special=False: (
                [100] if s == "<|image_pad|>" else [101] if s == "<|vision_start|>" else tok.encode(s, parse_special=parse_special)
            ),
            decode=tok.decode,
            tokens=getattr(tok, "tokens", tuple(range(256))),
        )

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

        auth_hdrs = {
            "Authorization": "Bearer secret",
            "X-Linger-Skydive-Session-Id": "sess1",
            "X-Skydive-Vision-Shm": "1",
        }

        with mock.patch.dict(os.environ, {"STRATA_VISION_SHM": "1", "STRATA_VISION_PREENCODE": "1"}):
            # 1) Proxy-forwarded / non-loopback rejected with 403
            code, _ = post("/v1/vision/preencode", {"model": "qwen4-35b", "image_url": shm_url},
                           {**auth_hdrs, "X-Forwarded-For": "203.0.113.5"})
            self.assertEqual(code, 403)
            code, _ = post("/v1/chat/completions", {
                "model": "qwen4-35b",
                "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": shm_url}}]}],
            }, {**auth_hdrs, "X-Forwarded-For": "203.0.113.5"})
            self.assertEqual(code, 403)

            # 2) Malformed descriptors rejected with 400 (including non-/sv_in_ segments)
            for bad in (
                "vision_shm:///sv_in_missing_seg?w=10&h=10&fmt=jpeg&len=10",
                "vision_shm:///sv_not_input_seg?w=10&h=10&fmt=jpeg&len=10",
                f"vision_shm://{shm_name}?w=100&h=200&fmt=jpeg&len={len(jpg) + 99999}",
                f"vision_shm://{shm_name}?w=100&h=200&fmt=png&len={len(jpg)}",
            ):
                code, _ = post("/v1/vision/preencode", {"model": "qwen4-35b", "image_url": bad}, auth_hdrs)
                self.assertEqual(code, 400, bad)

            # 3) Loopback authenticated preencode reads raw JPEG bytes zero-copy without unlinking segment
            seen_prepare_inputs.clear()
            code, body = post("/v1/vision/preencode", {"model": "qwen4-35b", "image_url": shm_url}, auth_hdrs)
            self.assertEqual(code, 200)
            expected_id = vision_preencode.frame_key("data:image/jpeg;base64," + base64.b64encode(jpg).decode("ascii"))
            self.assertEqual(body, {"status": "ready", "image_id": expected_id, "tokens": 4, "cached": False})
            self.assertEqual(seen_prepare_inputs, [jpg])
            self.assertTrue(vshm.shm_exists(shm_name))  # producer segment untouched!

            # 4) Direct /v1/chat/completions with vision_shm:// reads raw bytes without unlinking
            seen_prepare_inputs.clear()
            code, chat_body = post("/v1/chat/completions", {
                "model": "qwen4-35b",
                "stream": False,
                "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": shm_url}}]}],
            }, auth_hdrs)
            self.assertEqual(code, 200)
            self.assertEqual(seen_prepare_inputs, [jpg])
            self.assertTrue(vshm.shm_exists(shm_name))

            # 4b) Prefetch deduplicates same canonical segment across varying ?w=... and enforces total byte cap
            seen_prepare_inputs.clear()
            shm_url_alias = f"vision_shm://{shm_name}?w=101&h=200&fmt=jpeg&len={len(jpg)}"
            code_dedup, _ = post("/v1/chat/completions", {
                "model": "qwen4-35b",
                "stream": False,
                "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": shm_url}},
                    {"type": "image_url", "image_url": {"url": shm_url_alias}},
                ]}],
            }, auth_hdrs)
            self.assertEqual(code_dedup, 200)
            with mock.patch("serve.server.MAX_PREFETCH_SHM_BYTES", len(jpg) - 1):
                code_cap, _ = post("/v1/chat/completions", {
                    "model": "qwen4-35b",
                    "stream": False,
                    "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": shm_url}}]}],
                }, auth_hdrs)
                self.assertEqual(code_cap, 400)

            # 5) Unlink producer segment -> linger-blob://<expected_id> still hydrates from FrameStore!
            unlink()
            self.assertFalse(vshm.shm_exists(shm_name))
            code, blob_body = post("/v1/chat/completions", {
                "model": "qwen4-35b",
                "stream": False,
                "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": vision_preencode.PREFIX + expected_id}}
                ]}],
            }, {
                "Authorization": "Bearer secret",
                "X-Linger-Skydive-Session-Id": "sess1",
                "X-Skydive-Frames": "1",
            })
            self.assertEqual(code, 200)
            self.assertIn("choices", blob_body)

            # 6) Unauthenticated server rejects vision_shm:// with 403
            svc.api_key = ""
            unlink2 = _create_posix_test_shm(shm_name, jpg)
            self.addCleanup(unlink2)
            code, _ = post("/v1/chat/completions", {
                "model": "qwen4-35b",
                "stream": False,
                "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": shm_url}}]}],
            }, {"X-Linger-Skydive-Session-Id": "sess1", "X-Skydive-Vision-Shm": "1"})
            self.assertEqual(code, 403)


if __name__ == "__main__":
    unittest.main()
