"""Cross-platform zero-copy shared-memory helpers for vision embeddings (SVE1) and input staging.

Python NEVER creates POSIX shared memory (avoiding macOS arm64 variadic shm_open(O_CREAT, mode) ABI traps
and multiprocessing.shared_memory resource_tracker issues). Instead, C++ (strata-vision) creates segments,
and Python opens them read-only / read-write, manages refcounted cache lifetimes, and unlinks POSIX segments
on eviction or process exit.
"""
from __future__ import annotations

import atexit
import ctypes
import itertools
import mmap
import os
import re
import secrets
import struct
import sys
import threading
import urllib.parse
from pathlib import Path

_SEQ_LOCK = threading.Lock()
_SEQ = itertools.count(1)
_LIVE_LOCK = threading.Lock()
_LIVE_POSIX_SHM: set[str] = set()
_POSIX_SHM_NAME_MAX = 30
_MIN_POSIX_RAND_HEX = 4
_HEX_CHARS = frozenset("0123456789abcdefABCDEF")
MAX_INPUT_SHM_BYTES = 4 << 20
MAX_PREFETCH_SHM_BYTES = 16 << 20
MAX_PREFETCH_SHM_IMAGES = 16
_SHM_NAME_TAIL_RE = re.compile(r"^[a-zA-Z0-9_.-]+$")
_INPUT_SHM_POSIX_PREFIX = "/sv_in_"
_INPUT_SHM_WIN_PREFIX = "Local\\sv_in_"
_INPUT_SHM_SUFFIX_RE = re.compile(r"^[a-zA-Z0-9_-]+$")
_POS_INT_RE = re.compile(r"^[1-9][0-9]*$")
VISION_SHM_URI_PREFIX = "vision_shm://"


def is_valid_shm_name(name: str, *, nt: bool | None = None) -> bool:
    """Validate a cross-platform shared-memory segment name matching `strata::vision_shm::is_valid_shm_name`."""
    if not isinstance(name, str) or not name or len(name) > 64:
        return False
    for ch in name:
        if ord(ch) <= 0x20 or ch in (":", ","):
            return False
    is_nt = (os.name == "nt") if nt is None else bool(nt)
    if is_nt:
        if not name.startswith("Local\\") or len(name) <= 6:
            return False
        tail = name[6:]
    else:
        if len(name) > _POSIX_SHM_NAME_MAX or not name.startswith("/") or len(name) < 2:
            return False
        tail = name[1:]
    if tail in (".", "..") or ".." in tail:
        return False
    return bool(_SHM_NAME_TAIL_RE.fullmatch(tail))


def is_valid_input_shm_name(name: str, *, nt: bool | None = None) -> bool:
    """Validate a producer-owned input staging segment name (strict `/sv_in_` or `Local\\sv_in_` namespace)."""
    if not is_valid_shm_name(name, nt=nt):
        return False
    is_nt = (os.name == "nt") if nt is None else bool(nt)
    prefix = _INPUT_SHM_WIN_PREFIX if is_nt else _INPUT_SHM_POSIX_PREFIX
    if not name.startswith(prefix):
        return False
    suffix = name[len(prefix):]
    return bool(suffix) and bool(_INPUT_SHM_SUFFIX_RE.fullmatch(suffix))


def parse_vision_shm_url(
    url: str,
    *,
    max_bytes: int = MAX_INPUT_SHM_BYTES,
    nt: bool | None = None,
) -> tuple[str, int, str, int | None, int | None]:
    """Parse and validate `vision_shm://<name>?w=..&h=..&fmt=jpeg&len=..` -> `(name, len, fmt, w, h)`."""
    if not isinstance(url, str) or not url.startswith(VISION_SHM_URI_PREFIX) or "#" in url:
        raise ValueError("invalid vision_shm descriptor")
    rest = url[len(VISION_SHM_URI_PREFIX):]
    raw_name, has_q, raw_query = rest.partition("?")
    name = urllib.parse.unquote(raw_name)
    if not is_valid_input_shm_name(name, nt=nt):
        raise ValueError("invalid vision_shm segment name")
    if not has_q or not raw_query:
        raise ValueError("vision_shm descriptor missing query parameters")
    try:
        pairs = urllib.parse.parse_qsl(raw_query, keep_blank_values=True, strict_parsing=True)
    except ValueError as e:
        raise ValueError(f"malformed vision_shm query: {e}") from None
    params: dict[str, str] = {}
    for key, val in pairs:
        if key not in ("len", "fmt", "w", "h"):
            raise ValueError(f"unexpected vision_shm query parameter: {key!r}")
        if key in params:
            raise ValueError(f"duplicate vision_shm query parameter: {key!r}")
        params[key] = val
    raw_len = params.get("len")
    if not raw_len or not _POS_INT_RE.fullmatch(raw_len):
        raise ValueError("vision_shm descriptor requires positive integer 'len'")
    byte_len = int(raw_len)
    if byte_len <= 0 or byte_len > max_bytes:
        raise ValueError(f"vision_shm 'len' ({byte_len}) exceeds limit ({max_bytes})")
    raw_fmt = params.get("fmt")
    if raw_fmt is None:
        fmt = "jpeg"
    else:
        fmt_low = raw_fmt.strip().lower()
        if fmt_low == "jpg":
            fmt = "jpeg"
        elif fmt_low in ("jpeg", "png"):
            fmt = fmt_low
        else:
            raise ValueError(f"unsupported vision_shm 'fmt': {raw_fmt!r}")
    width: int | None = None
    height: int | None = None
    for dim_key in ("w", "h"):
        raw_dim = params.get(dim_key)
        if raw_dim is not None:
            if not _POS_INT_RE.fullmatch(raw_dim):
                raise ValueError(f"vision_shm '{dim_key}' must be a positive integer")
            dim_val = int(raw_dim)
            if dim_val <= 0 or dim_val > 16384:
                raise ValueError(f"vision_shm '{dim_key}' ({dim_val}) out of bounds")
            if dim_key == "w":
                width = dim_val
            else:
                height = dim_val
    return name, byte_len, fmt, width, height


def validate_image_magic(data: bytes, fmt: str) -> None:
    if fmt == "jpeg":
        if len(data) < 4 or data[:2] != b"\xff\xd8":
            raise ValueError("vision_shm payload is not a valid JPEG")
        return
    if fmt == "png":
        if len(data) < 8 or data[:8] != b"\x89PNG\r\n\x1a\n":
            raise ValueError("vision_shm payload is not a valid PNG")
        return
    raise ValueError(f"unsupported vision_shm format: {fmt!r}")


def read_input_shm_bytes(
    name: str,
    byte_len: int,
    *,
    expected_fmt: str | None = None,
    max_bytes: int = MAX_INPUT_SHM_BYTES,
    nt: bool | None = None,
) -> bytes:
    """Open producer-owned shared memory read-only, read `byte_len` bytes safely, and close without unlinking."""
    if not is_valid_input_shm_name(name, nt=nt):
        raise ValueError("invalid vision_shm segment name")
    if not isinstance(byte_len, int) or isinstance(byte_len, bool) or byte_len <= 0 or byte_len > max_bytes:
        raise ValueError("invalid vision_shm byte length")
    is_nt = (os.name == "nt") if nt is None else bool(nt)
    if is_nt:
        if os.name != "nt":
            raise ValueError("Windows shared memory unavailable on non-Windows host")
        h = _OpenFileMappingW(_FILE_MAP_READ, False, name)
        if not h:
            raise ValueError("vision_shm segment unavailable")
        try:
            ptr = _MapViewOfFile(h, _FILE_MAP_READ, 0, 0, byte_len)
            if not ptr:
                raise ValueError("vision_shm segment unreadable")
            try:
                data = ctypes.string_at(ptr, byte_len)
            finally:
                _UnmapViewOfFile(ptr)
        finally:
            _CloseHandle(h)
    else:
        if os.name == "nt" or _posix_lib is None:
            raise ValueError("POSIX shm_open unavailable")
        fd = _posix_lib.shm_open(name.encode("utf-8"), os.O_RDONLY)
        if fd < 0:
            raise ValueError("vision_shm segment unavailable")
        try:
            st = os.fstat(fd)
            if st.st_size < byte_len:
                raise ValueError("vision_shm segment size mismatch")
            if sys.platform.startswith("linux"):
                # On Linux, os.pread avoids mmap SIGBUS TOCTOU if the producer truncates/reuses a ring slot.
                chunks = []
                remaining = byte_len
                offset = 0
                while remaining > 0:
                    try:
                        chunk = os.pread(fd, remaining, offset)
                    except OSError:
                        raise ValueError("vision_shm segment unreadable") from None
                    if not chunk:
                        raise ValueError("vision_shm segment size mismatch")
                    chunks.append(chunk)
                    offset += len(chunk)
                    remaining -= len(chunk)
                data = chunks[0] if len(chunks) == 1 else b"".join(chunks)
            else:
                # macOS Darwin shm_open Mach fds do not support pread(), and Darwin ftruncate cannot shrink.
                try:
                    mm = mmap.mmap(fd, byte_len, mmap.MAP_SHARED, mmap.PROT_READ)
                except (OSError, ValueError):
                    raise ValueError("vision_shm segment unreadable") from None
                try:
                    data = mm[:byte_len]
                finally:
                    mm.close()
        finally:
            os.close(fd)
    if expected_fmt is not None:
        validate_image_magic(data, expected_fmt)
    return data


def read_input_shm_url(
    url: str,
    *,
    max_bytes: int = MAX_INPUT_SHM_BYTES,
    nt: bool | None = None,
) -> tuple[bytes, str, int | None, int | None]:
    """Parse `vision_shm://...` descriptor and read raw image bytes zero-copy read-only."""
    name, byte_len, fmt, width, height = parse_vision_shm_url(url, max_bytes=max_bytes, nt=nt)
    data = read_input_shm_bytes(name, byte_len, expected_fmt=fmt, max_bytes=max_bytes, nt=nt)
    return data, fmt, width, height


def shm_enabled() -> bool:
    return os.environ.get("STRATA_VISION_SHM", "1") != "0"


def next_shm_name(prefix: str = "sv") -> str:
    with _SEQ_LOCK:
        seq = next(_SEQ)
    pid_x = f"{os.getpid():x}"
    seq_x = f"{seq:x}"
    rand_x = secrets.token_hex(8)
    if os.name == "nt":
        return f"Local\\{prefix}_{pid_x}_{seq_x}_{rand_x}"
    # Keep strictly <= 30 chars on POSIX to satisfy both macOS PSHMNAMLEN
    # (31 bytes incl. NUL) and C++ strata::vision_shm::is_valid_shm_name() on
    # Linux/macOS without ever truncating pid_x (which broke Linux orphan sweep
    # PID matching for 6-hex-digit Linux PIDs).
    base = f"/{prefix}_{pid_x}_{seq_x}"
    avail = _POSIX_SHM_NAME_MAX - len(base) - 1
    if avail < _MIN_POSIX_RAND_HEX:
        # Only reachable after > 2^32 encodes or unusually long custom prefixes:
        # fold seq_x before trimming rand_x; never truncate pid_x.
        seq_x = f"{seq & 0xFFFFFFFF:x}"
        base = f"/{prefix}_{pid_x}_{seq_x}"
        avail = _POSIX_SHM_NAME_MAX - len(base) - 1
    if avail > 0:
        return f"{base}_{rand_x[:avail]}"
    return base[:_POSIX_SHM_NAME_MAX]


if os.name == "nt":
    from ctypes import wintypes

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _OpenFileMappingW = _k32.OpenFileMappingW
    _OpenFileMappingW.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
    _OpenFileMappingW.restype = wintypes.HANDLE

    _MapViewOfFile = _k32.MapViewOfFile
    _MapViewOfFile.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, ctypes.c_size_t]
    _MapViewOfFile.restype = ctypes.c_void_p

    _UnmapViewOfFile = _k32.UnmapViewOfFile
    _UnmapViewOfFile.argtypes = [ctypes.c_void_p]
    _UnmapViewOfFile.restype = wintypes.BOOL

    _CloseHandle = _k32.CloseHandle
    _CloseHandle.argtypes = [wintypes.HANDLE]
    _CloseHandle.restype = wintypes.BOOL

    _FILE_MAP_WRITE = 0x0002
    _FILE_MAP_READ = 0x0004
else:
    def _load_posix_shm_lib():
        candidates = [None]
        if sys.platform == "darwin":
            candidates.insert(0, "libSystem.B.dylib")
        elif sys.platform.startswith("linux"):
            candidates.append("librt.so.1")
        for lib_name in candidates:
            try:
                lib = ctypes.CDLL(lib_name, use_errno=True)
                if hasattr(lib, "shm_open") and hasattr(lib, "shm_unlink"):
                    lib.shm_open.argtypes = [ctypes.c_char_p, ctypes.c_int]
                    lib.shm_open.restype = ctypes.c_int
                    lib.shm_unlink.argtypes = [ctypes.c_char_p]
                    lib.shm_unlink.restype = ctypes.c_int
                    return lib
            except OSError:
                continue
        return None

    _posix_lib = _load_posix_shm_lib()


def _posix_unlink(name: str) -> None:
    if os.name == "nt" or _posix_lib is None:
        return
    try:
        _posix_lib.shm_unlink(name.encode("utf-8"))
    except Exception:  # noqa: BLE001
        pass


def _cleanup_all_posix_shm() -> None:
    with _LIVE_LOCK:
        names = list(_LIVE_POSIX_SHM)
        _LIVE_POSIX_SHM.clear()
    for name in names:
        _posix_unlink(name)


atexit.register(_cleanup_all_posix_shm)


def _read_proc_pids(proc_dir: Path) -> set[int] | None:
    try:
        if not proc_dir.is_dir():
            return None
        pids: set[int] = set()
        for entry in proc_dir.iterdir():
            name = entry.name
            if name.isdecimal():
                pids.add(int(name))
        return pids
    except OSError:
        return None


def sweep_orphan_linux_shm(shm_dir: Path | str = "/dev/shm", proc_dir: Path | str = "/proc") -> list[str]:
    """Remove orphaned Linux /dev/shm/sv_* segments whose owning process is dead.

    Must be called explicitly at server/vision startup rather than on module import.
    Guards against legacy 4-hex-digit truncated PIDs from older versions by checking
    /proc for any live PID sharing the same low 16 bits.
    """
    removed: list[str] = []
    if not sys.platform.startswith("linux"):
        return removed
    shm_path = Path(shm_dir)
    if not shm_path.is_dir():
        return removed
    try:
        entries = list(shm_path.iterdir())
    except OSError:
        return removed
    with _LIVE_LOCK:
        live_names = set(_LIVE_POSIX_SHM)
    my_pid = os.getpid()
    proc_pids: set[int] | None = None
    proc_scanned = False
    for p in entries:
        fn = p.name
        if not fn.startswith("sv_"):
            continue
        if f"/{fn}" in live_names:
            continue
        parts = fn.split("_")
        # sv_<pid_hex>_<seq_hex>[_<rand>] or sv_in_<pid_hex>_<seq_hex>[_<rand>]
        if fn.startswith("sv_in_"):
            pid_part = parts[2] if len(parts) >= 4 else ""
        else:
            pid_part = parts[1] if len(parts) >= 3 else ""
        if not pid_part or any(c not in _HEX_CHARS for c in pid_part):
            continue
        try:
            pid = int(pid_part, 16)
        except ValueError:
            continue
        if pid <= 0 or pid == my_pid:
            continue
        if len(pid_part) == 4:
            # Older versions truncated >4-hex Linux PIDs via pid_x[-4:].
            # Skip unlinking if any live PID shares these low 16 bits or /proc is unreadable.
            if not proc_scanned:
                proc_pids = _read_proc_pids(Path(proc_dir))
                proc_scanned = True
            if proc_pids is None or any((lp & 0xFFFF) == pid for lp in proc_pids):
                continue
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            try:
                p.unlink(missing_ok=True)
                removed.append(fn)
            except OSError:
                pass
        except PermissionError:
            pass
        except OSError:
            pass
    return removed


_sweep_orphan_linux_shm = sweep_orphan_linux_shm


def shm_available() -> bool:
    return os.name == "nt" or _posix_lib is not None


def shm_exists(name: str) -> bool:
    """Return True if the named shared-memory segment can currently be opened read-only."""
    if not name:
        return False
    if os.name == "nt":
        h = _OpenFileMappingW(_FILE_MAP_READ, False, name)
        if not h:
            return False
        _CloseHandle(h)
        return True
    if _posix_lib is None:
        return False
    fd = _posix_lib.shm_open(name.encode("utf-8"), os.O_RDONLY)
    if fd < 0:
        return False
    os.close(fd)
    return True


class VisionShmIn:
    """Reusable input staging shared-memory buffer written by Python and read by strata-vision."""

    def __init__(self, name: str, capacity: int):
        self.name = name
        self.capacity = capacity
        self._closed = False
        self._handle = None
        self._ptr = None
        self._mm = None

        if os.name == "nt":
            h = _OpenFileMappingW(_FILE_MAP_WRITE, False, name)
            if not h:
                err = ctypes.get_last_error()
                raise OSError(f"OpenFileMappingW({name}) failed ({err})")
            try:
                p = _MapViewOfFile(h, _FILE_MAP_WRITE, 0, 0, capacity)
                if not p:
                    err = ctypes.get_last_error()
                    raise OSError(f"MapViewOfFile({name}) failed ({err})")
            except BaseException:
                _CloseHandle(h)
                raise
            self._handle = h
            self._ptr = p
        else:
            if _posix_lib is None:
                raise OSError("POSIX shm_open unavailable")
            fd = _posix_lib.shm_open(name.encode("utf-8"), os.O_RDWR)
            if fd < 0:
                err = ctypes.get_errno()
                raise OSError(err, os.strerror(err), name)
            with _LIVE_LOCK:
                _LIVE_POSIX_SHM.add(name)
            try:
                self._mm = mmap.mmap(fd, capacity, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
            except BaseException:
                with _LIVE_LOCK:
                    _LIVE_POSIX_SHM.discard(name)
                _posix_unlink(name)
                raise
            finally:
                os.close(fd)

    def is_alive(self) -> bool:
        if self._closed:
            return False
        if os.name == "nt":
            return self._handle is not None and self._ptr is not None
        return shm_exists(self.name)

    def write(self, data: bytes) -> None:
        if self._closed:
            raise RuntimeError("VisionShmIn is closed")
        n = len(data)
        if n > self.capacity:
            raise ValueError(f"input image ({n} B) exceeds SHM capacity ({self.capacity} B)")
        if os.name == "nt":
            if n > 0:
                ctypes.memmove(self._ptr, data, n)
        else:
            if n > 0:
                self._mm[:n] = data

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if os.name == "nt":
            if self._ptr is not None:
                _UnmapViewOfFile(self._ptr)
                self._ptr = None
            if self._handle is not None:
                _CloseHandle(self._handle)
                self._handle = None
        else:
            if self._mm is not None:
                self._mm.close()
                self._mm = None
            with _LIVE_LOCK:
                _LIVE_POSIX_SHM.discard(self.name)
            _posix_unlink(self.name)

    def __del__(self):
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass


class VisionShmEntry:
    """Refcounted cached SVE1 shared-memory segment owned by Vision.cache."""

    def __init__(self, name: str, nbytes: int, key16: str, tokens: int):
        self.name = name
        self.nbytes = nbytes
        self.key16 = key16
        self.tokens = tokens
        self.meta: tuple[int, int, int] | None = None
        self.refcount = 0
        self.evicted = False
        self._closed = False
        self._lock = threading.Lock()
        self._handle = None

        if os.name == "nt":
            h = _OpenFileMappingW(_FILE_MAP_READ, False, name)
            if not h:
                err = ctypes.get_last_error()
                raise OSError(f"OpenFileMappingW({name}) failed ({err})")
            self._handle = h
        else:
            if _posix_lib is None:
                raise OSError("POSIX shm_open unavailable")
            fd = _posix_lib.shm_open(name.encode("utf-8"), os.O_RDONLY)
            if fd < 0:
                err = ctypes.get_errno()
                raise OSError(err, os.strerror(err), name)
            os.close(fd)
            with _LIVE_LOCK:
                _LIVE_POSIX_SHM.add(name)

    def is_alive(self) -> bool:
        with self._lock:
            if self._closed or self.evicted:
                return False
            if os.name == "nt":
                return self._handle is not None
        return shm_exists(self.name)

    def retain(self) -> None:
        with self._lock:
            if self._closed:
                raise RuntimeError(f"VisionShmEntry {self.name} already closed")
            self.refcount += 1

    def release(self) -> None:
        should_close = False
        with self._lock:
            if self.refcount > 0:
                self.refcount -= 1
            if self.evicted and self.refcount == 0 and not self._closed:
                should_close = True
        if should_close:
            self.close()

    def mark_evicted(self) -> None:
        should_close = False
        with self._lock:
            self.evicted = True
            if self.refcount == 0 and not self._closed:
                should_close = True
        if should_close:
            self.close()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            handle = self._handle
            self._handle = None
        if os.name == "nt":
            if handle is not None:
                _CloseHandle(handle)
        else:
            with _LIVE_LOCK:
                _LIVE_POSIX_SHM.discard(self.name)
            _posix_unlink(self.name)

    def read_header(self) -> bytes:
        want = min(20, int(self.nbytes))
        if want <= 0:
            return b""
        with self._lock:
            if self._closed:
                raise RuntimeError(f"VisionShmEntry {self.name} already closed")
            handle = self._handle
        if os.name == "nt":
            ptr = _MapViewOfFile(handle, _FILE_MAP_READ, 0, 0, want)
            if not ptr:
                err = ctypes.get_last_error()
                raise OSError(f"MapViewOfFile({self.name}) failed ({err})")
            try:
                return ctypes.string_at(ptr, want)
            finally:
                _UnmapViewOfFile(ptr)
        else:
            fd = _posix_lib.shm_open(self.name.encode("utf-8"), os.O_RDONLY)
            if fd < 0:
                err = ctypes.get_errno()
                raise OSError(err, os.strerror(err), self.name)
            try:
                mm = mmap.mmap(fd, want, mmap.MAP_SHARED, mmap.PROT_READ)
            finally:
                os.close(fd)
            try:
                return mm[:want]
            finally:
                mm.close()

    def read_bytes(self) -> bytes:
        with self._lock:
            if self._closed:
                raise RuntimeError(f"VisionShmEntry {self.name} already closed")
            handle = self._handle
        if os.name == "nt":
            ptr = _MapViewOfFile(handle, _FILE_MAP_READ, 0, 0, self.nbytes)
            if not ptr:
                err = ctypes.get_last_error()
                raise OSError(f"MapViewOfFile({self.name}) failed ({err})")
            try:
                return ctypes.string_at(ptr, self.nbytes)
            finally:
                _UnmapViewOfFile(ptr)
        else:
            fd = _posix_lib.shm_open(self.name.encode("utf-8"), os.O_RDONLY)
            if fd < 0:
                err = ctypes.get_errno()
                raise OSError(err, os.strerror(err), self.name)
            try:
                mm = mmap.mmap(fd, self.nbytes, mmap.MAP_SHARED, mmap.PROT_READ)
            finally:
                os.close(fd)
            try:
                return mm[:self.nbytes]
            finally:
                mm.close()

    def __del__(self):
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass


_SVE1_MAGIC = 0x31455653


def read_sve1_single_header(obj) -> tuple[int, int, int] | None:
    """Read `(n, nx, ny)` from a single-record SVE1 VisionShmEntry or `.sve` file (20-byte header only).

    Returns None for unreadable, malformed, or multi-record sliced embeddings.
    """
    try:
        if isinstance(obj, VisionShmEntry):
            if obj.meta is not None:
                return obj.meta
            total_bytes = int(obj.nbytes)
            if total_bytes < 20:
                return None
            hdr = obj.read_header()
        else:
            p = Path(obj)
            total_bytes = p.stat().st_size
            if total_bytes < 20:
                return None
            with open(p, "rb") as f:
                hdr = f.read(20)
    except (OSError, RuntimeError, ValueError):
        return None
    if len(hdr) != 20:
        return None
    magic, n, nx, ny, n_embd = struct.unpack("<5i", hdr)
    if (magic != _SVE1_MAGIC or n < 1 or nx < 1 or ny < 1 or nx * ny != n or n_embd < 1
            or 20 + n * n_embd * 4 != total_bytes):
        return None
    return (int(n), int(nx), int(ny))


class VisionMetaRef:
    """Metadata-only reference to a KV-cached image (zero embeddings transfer or GPU encoding)."""

    def __init__(self, key16: str, tokens: int, nx: int, ny: int = 0):
        self.key16 = str(key16)
        self.tokens = int(tokens)
        self.nx = int(nx)
        self.ny = int(ny) if ny > 0 else (self.tokens // self.nx if self.nx > 0 else 0)

    def segment_spec(self) -> str:
        return f"meta:{self.tokens}:{self.nx}"


class VisionShmRef:
    """Per-request retained view of one or more VisionShmEntry objects passed to GENI/BGENI."""

    def __init__(self, entries: list[VisionShmEntry]):
        self.entries: list[VisionShmEntry] = []
        self._lock = threading.Lock()
        self._released = False
        try:
            for e in entries:
                e.retain()
                self.entries.append(e)
        except BaseException:
            for e in self.entries:
                e.release()
            self.entries.clear()
            self._released = True
            raise
        self.spec = "shm:" + ",".join(f"{e.name}:{e.nbytes}" for e in self.entries)

    def __str__(self) -> str:
        return self.spec

    def __repr__(self) -> str:
        return f"VisionShmRef({self.spec!r})"

    def release(self) -> None:
        with self._lock:
            if self._released:
                return
            self._released = True
            entries = list(self.entries)
            self.entries.clear()
        for e in entries:
            e.release()

    def __del__(self):
        try:
            self.release()
        except Exception:  # noqa: BLE001
            pass


class VisionMixedRef:
    """Per-request embeddings spec combining meta:<n>:<nx>, SHM segments, and/or file:<encoded_path> segments."""

    def __init__(self, items: list, temp_files: list[Path] | None = None):
        self.items = list(items)
        self.shm_entries: list[VisionShmEntry] = []
        self.temp_files: list[Path] = list(temp_files or [])
        self._lock = threading.Lock()
        self._released = False
        segs: list[str] = []
        try:
            for it in self.items:
                if isinstance(it, VisionMetaRef):
                    segs.append(it.segment_spec())
                elif isinstance(it, VisionShmEntry):
                    it.retain()
                    self.shm_entries.append(it)
                    segs.append(f"{it.name}:{it.nbytes}")
                else:
                    p = Path(it)
                    segs.append("file:" + urllib.parse.quote(str(p), safe="/\\.-_~"))
        except BaseException:
            for e in self.shm_entries:
                e.release()
            self.shm_entries.clear()
            for p in self.temp_files:
                try:
                    Path(p).unlink(missing_ok=True)
                except OSError:
                    pass
            self.temp_files.clear()
            self._released = True
            raise
        self.spec = "mix:" + ",".join(segs)

    def __str__(self) -> str:
        return self.spec

    def __repr__(self) -> str:
        return f"VisionMixedRef({self.spec!r})"

    def release(self) -> None:
        with self._lock:
            if self._released:
                return
            self._released = True
            entries = list(self.shm_entries)
            temps = list(self.temp_files)
            self.shm_entries.clear()
            self.temp_files.clear()
        for e in entries:
            e.release()
        for p in temps:
            try:
                Path(p).unlink(missing_ok=True)
            except OSError:
                pass

    def __del__(self):
        try:
            self.release()
        except Exception:  # noqa: BLE001
            pass


def write_mixed_temporary(path: Path, parts: list) -> None:
    """Fallback writer combining VisionShmEntry and/or Path embeddings into a temporary .sve file."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0) | getattr(os, "O_SHORT_LIVED", 0)
    with os.fdopen(os.open(path, flags, 0o600), "wb") as f:
        for part in parts:
            if isinstance(part, VisionShmEntry):
                f.write(part.read_bytes())
            else:
                f.write(Path(part).read_bytes())
