"""Persistent cached virtualenv helper for tools/check and tools/cpp-unit (stdlib only).

Avoids re-resolving ephemeral `uv run --with-requirements ...` environments on every check invocation.
When the active interpreter already has the required tools, callers keep using it directly; when tools
are missing locally (not CI) or --venv is requested, this module hashes terminal/requirements*.txt and
reuses a cached virtualenv in <user-cache>/polystrata/check-venv-<hash> (falling back to
<repo>/.terminal-test-venv). Warm hits read a single JSON stamp file in <5 ms with zero subprocesses.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time

WIN = os.name == "nt"
MIN_CMAKE_VERSION = (3, 24)
STAMP_NAME = ".check-venv-stamp.json"
LOCK_STALE_SECONDS = 600


def parse_cmake_version(text: str) -> tuple[int, int, int] | None:
    m = re.search(r"cmake\s+version\s+(\d+)\.(\d+)(?:\.(\d+))?", text or "", re.I)
    if not m:
        return None
    return (int(m.group(1)), int(m.group(2)), int(m.group(3) or 0))


def cmake_version(cmake_exe: str | None) -> tuple[int, int, int] | None:
    if not cmake_exe:
        return None
    try:
        out = subprocess.run([cmake_exe, "--version"], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return parse_cmake_version(out)


def needs_build_tools(env: dict[str, str] | None = None) -> bool:
    path = (os.environ if env is None else env).get("PATH")
    ninja = shutil.which("ninja", path=path)
    cmake = shutil.which("cmake", path=path)
    if not ninja or not cmake:
        return True
    ver = cmake_version(cmake)
    return ver is None or ver[:2] < MIN_CMAKE_VERSION


def requirements_files(root: str, include_build: bool = False) -> list[str]:
    rels = ["terminal/requirements.txt", "terminal/requirements-dev.txt"]
    if include_build:
        rels.append("terminal/requirements-build.txt")
    return [r for r in rels if os.path.isfile(os.path.join(root, r))]


def preferred_uv_python(version_info: tuple[int, ...] | None = None) -> str:
    vi = tuple(sys.version_info[:2]) if version_info is None else tuple(version_info[:2])
    if (3, 11) <= vi <= (3, 13):
        return f"{vi[0]}.{vi[1]}"
    return "3.12"


def requirements_fingerprint(root: str, *, include_build: bool = False, python_tag: str | None = None) -> str:
    h = hashlib.sha256()
    py_tag = python_tag or preferred_uv_python()
    h.update(f"v1|{sys.platform}|{platform.machine()}|{py_tag}|build={int(include_build)}\n".encode("utf-8"))
    for rel in requirements_files(root, include_build=include_build):
        h.update(rel.encode("utf-8") + b"\0")
        with open(os.path.join(root, rel), "rb") as f:
            h.update(f.read())
        h.update(b"\n")
    return h.hexdigest()[:16]


def venv_bin_dir(venv_dir: str) -> str:
    return os.path.join(venv_dir, "Scripts" if WIN else "bin")


def venv_python_path(venv_dir: str) -> str:
    return os.path.join(venv_bin_dir(venv_dir), "python.exe" if WIN else "python")


def venv_tool_path(venv_dir: str, name: str) -> str:
    suffix = ".exe" if WIN and not name.lower().endswith(".exe") else ""
    return os.path.join(venv_bin_dir(venv_dir), name + suffix)


def default_venv_dir(root: str, fingerprint: str, env: dict[str, str] | None = None) -> str:
    e = os.environ if env is None else env
    override = (e.get("STRATA_CHECK_VENV") or "").strip()
    if override:
        return os.path.abspath(override)
    if WIN:
        base = e.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), "AppData", "Local")
        cand = os.path.join(base, "PolyStrata", f"check-venv-{fingerprint}")
    else:
        base = e.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
        cand = os.path.join(base, "polystrata", f"check-venv-{fingerprint}")
    parent = os.path.dirname(cand)
    try:
        os.makedirs(parent, exist_ok=True)
        if os.access(parent, os.W_OK):
            return cand
    except OSError:
        pass
    return os.path.join(root, ".terminal-test-venv")


def _stamp_matches(venv_dir: str, fingerprint: str, include_build: bool) -> bool:
    stamp_path = os.path.join(venv_dir, STAMP_NAME)
    py_exe = venv_python_path(venv_dir)
    if not os.path.isfile(stamp_path) or not os.path.isfile(py_exe):
        return False
    if include_build and not (os.path.isfile(venv_tool_path(venv_dir, "cmake"))
                              and os.path.isfile(venv_tool_path(venv_dir, "ninja"))):
        return False
    try:
        with open(stamp_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return False
    return data.get("fingerprint") == fingerprint


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if WIN:
        return True
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _acquire_lock(lock_path: str, timeout: float = 180.0) -> bool:
    os.makedirs(os.path.dirname(lock_path), exist_ok=True)
    deadline = time.time() + timeout
    while True:
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            try:
                os.write(fd, f"{os.getpid()} {int(time.time())}\n".encode("ascii"))
            finally:
                os.close(fd)
            return True
        except FileExistsError:
            stale = False
            try:
                st = os.stat(lock_path)
                if time.time() - st.st_mtime > LOCK_STALE_SECONDS:
                    stale = True
                else:
                    with open(lock_path, "r", encoding="ascii", errors="replace") as f:
                        parts = f.read().strip().split()
                    if parts and parts[0].isdigit() and not _pid_alive(int(parts[0])):
                        stale = True
            except OSError:
                stale = True
            if stale:
                try:
                    os.remove(lock_path)
                except OSError:
                    pass
                continue
            if time.time() >= deadline:
                return False
            time.sleep(0.2)


def _release_lock(lock_path: str) -> None:
    try:
        os.remove(lock_path)
    except OSError:
        pass


def _pick_uv_python_args(uv_exe: str, preferred: str) -> list[str]:
    vi = tuple(sys.version_info[:2])
    if (3, 11) <= vi <= (3, 13):
        return ["--python", sys.executable]
    for cand in (preferred, "3.12", "3.11", "3.13"):
        r = subprocess.run([uv_exe, "python", "find", cand], capture_output=True, text=True)
        if r.returncode == 0 and r.stdout.strip():
            return ["--python", r.stdout.strip().splitlines()[0]]
    return ["--python", preferred]


def ensure_check_venv(
    root: str,
    *,
    include_build: bool = False,
    venv_dir: str | None = None,
    log_stream=None,
) -> tuple[str | None, str | None, str]:
    """Return (python_exe, bin_dir, status).

    status is one of: 'cached', 'created', or an error/skip reason when python_exe is None.
    """
    py_tag = preferred_uv_python()
    fp = requirements_fingerprint(root, include_build=include_build, python_tag=py_tag)
    target = os.path.abspath(venv_dir) if venv_dir else default_venv_dir(root, fp)

    if _stamp_matches(target, fp, include_build):
        return venv_python_path(target), venv_bin_dir(target), "cached"

    uv_exe = shutil.which("uv")
    if not uv_exe:
        return None, None, "uv is not installed"

    reqs = [os.path.join(root, r) for r in requirements_files(root, include_build=include_build)]
    if not reqs:
        return None, None, "no terminal/requirements*.txt found"

    lock_path = target + ".lock"
    if not _acquire_lock(lock_path):
        return None, None, f"timed out waiting for venv lock {lock_path}"

    try:
        if _stamp_matches(target, fp, include_build):
            return venv_python_path(target), venv_bin_dir(target), "cached"

        t0 = time.time()
        if log_stream is not None:
            print(f"tools/check: syncing cached venv at {target} ...", file=log_stream, flush=True)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        py_args = _pick_uv_python_args(uv_exe, py_tag)
        p_venv = subprocess.run([uv_exe, "venv", "--clear", *py_args, target], capture_output=True, text=True)
        if p_venv.returncode != 0:
            msg = (p_venv.stderr or p_venv.stdout).strip().splitlines()[-1:] or ["uv venv failed"]
            return None, None, f"uv venv failed: {msg[0][:200]}"

        py_exe = venv_python_path(target)
        pip_cmd = [uv_exe, "pip", "install", "--python", py_exe]
        for req in reqs:
            pip_cmd.extend(["-r", req])
        p_pip = subprocess.run(pip_cmd, capture_output=True, text=True)
        if p_pip.returncode != 0:
            msg = (p_pip.stderr or p_pip.stdout).strip().splitlines()[-1:] or ["uv pip install failed"]
            return None, None, f"uv pip install failed: {msg[0][:200]}"

        stamp_tmp = os.path.join(target, f"{STAMP_NAME}.tmp.{os.getpid()}")
        stamp_path = os.path.join(target, STAMP_NAME)
        payload = {
            "fingerprint": fp,
            "python": py_exe,
            "include_build": include_build,
            "requirements": [os.path.relpath(r, root).replace("\\", "/") for r in reqs],
        }
        with open(stamp_tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        os.replace(stamp_tmp, stamp_path)
        if log_stream is not None:
            print(f"tools/check: cached venv ready in {time.time() - t0:.1f}s", file=log_stream, flush=True)
        return py_exe, venv_bin_dir(target), "created"
    finally:
        _release_lock(lock_path)
