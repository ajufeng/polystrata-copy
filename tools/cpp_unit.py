#!/usr/bin/env python3
"""Incremental C++ CPU unit-test runner using Ninja + Debug (-Og/-O0) + automatic ccache (stdlib only).

Avoids slow from-scratch `g++ -O2` compiles or deleting the CMake build tree between inner-loop edits:
reuses engine/build/cpp-unit-debug (already gitignored), skips redundant CMake reconfigures when build.ninja
and configure options are unchanged, auto-detects ccache/sccache, and supports targeting individual tests or
git-changed C++ files.

    python tools/cpp-unit poly_cold_lut_cache_test
    python tools/cpp-unit --changed
    python tools/cpp-unit -R poly_.*
    python tools/cpp-unit --list
    python tools/check --only cpp-unit
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(TOOLS_DIR)
ENGINE = os.path.join(ROOT, "engine")
WIN = os.name == "nt"

if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)
import check_venv  # noqa: E402

DEFAULT_BUILD_DIR = os.path.join(ENGINE, "build", "cpp-unit-debug")
CFG_STAMP = ".cpp-unit-cfg.json"
OPT_POSIX = {"O0": "-O0", "Og": "-Og", "O2": "-O2"}
OPT_MSVC = {"O0": "/Od", "Og": "/O1", "O2": "/O2"}


def available_cpus() -> int:
    if hasattr(os, "sched_getaffinity"):
        try:
            n = len(os.sched_getaffinity(0))
            if n > 0:
                return n
        except OSError:
            pass
    return os.cpu_count() or 4


def default_jobs(cpus: int | None = None) -> int:
    n = available_cpus() if cpus is None else cpus
    return max(2, min(32, n // 2)) if n >= 2 else 1


def detect_compiler_launcher(
    env: dict[str, str] | None = None,
    *,
    disabled: bool = False,
    cmake_defines: tuple[str, ...] = (),
) -> str | None:
    if disabled:
        return None
    for d in cmake_defines:
        key = d.partition("=")[0].strip()
        if key in ("CMAKE_CXX_COMPILER_LAUNCHER", "CMAKE_C_COMPILER_LAUNCHER"):
            return None
    path = (os.environ if env is None else env).get("PATH")
    for tool in ("ccache", "sccache"):
        found = shutil.which(tool, path=path)
        if found:
            return found
    return None


def _strip_cmake_comments(text: str) -> str:
    return "\n".join(line.split("#", 1)[0] for line in text.splitlines())


def _tokenize_cmake_args(blob: str) -> list[str]:
    tokens = []
    for m in re.finditer(r'"([^"]*)"|([^\s]+)', blob):
        tok = m.group(1) if m.group(1) is not None else m.group(2)
        if tok:
            tokens.append(tok)
    return tokens


def _normalize_engine_src(tok: str) -> str | None:
    t = tok.replace("${CMAKE_CURRENT_SOURCE_DIR}/", "").replace("${CMAKE_CURRENT_LIST_DIR}/", "")
    if "$" in t or t.startswith("-") or t in ("WIN32", "MACOSX_BUNDLE", "EXCLUDE_FROM_ALL"):
        return None
    if not re.search(r"\.(c|cc|cpp|cxx|cu|hpp|h|cuh)$", t, re.I):
        return None
    return "engine/" + t.lstrip("/")


def discover_cmake_test_targets(engine_dir: str = ENGINE) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Parse CMake files under engine/ to map executable test targets -> sources and target -> ctest names."""
    cmake_files = [os.path.join(engine_dir, "CMakeLists.txt")]
    cmake_files.extend(sorted(glob.glob(os.path.join(engine_dir, "cmake", "*.cmake"))))
    cmake_files.extend(sorted(glob.glob(os.path.join(engine_dir, "cmake", "backends", "*.cmake"))))

    exe_sources: dict[str, list[str]] = {}
    target_tests: dict[str, list[str]] = {}

    for path in cmake_files:
        if not os.path.isfile(path):
            continue
        try:
            text = _strip_cmake_comments(open(path, encoding="utf-8", errors="replace").read())
        except OSError:
            continue
        for m in re.finditer(r"\badd_executable\s*\(([^)]+)\)", text, re.S):
            toks = _tokenize_cmake_args(m.group(1))
            if not toks:
                continue
            target = toks[0]
            if "$" in target:
                continue
            srcs = []
            for tok in toks[1:]:
                norm = _normalize_engine_src(tok)
                if norm:
                    srcs.append(norm)
            if srcs:
                exe_sources[target] = srcs
        for m in re.finditer(r"\badd_test\s*\(([^)]+)\)", text, re.S):
            toks = _tokenize_cmake_args(m.group(1))
            if not toks:
                continue
            if toks[0] == "NAME" and "COMMAND" in toks:
                ci = toks.index("COMMAND")
                if len(toks) > ci + 1:
                    tname, cmd_target = toks[1], toks[ci + 1]
                    if "$" not in tname and "$" not in cmd_target:
                        target_tests.setdefault(cmd_target, [])
                        if tname not in target_tests[cmd_target]:
                            target_tests[cmd_target].append(tname)
            elif len(toks) >= 2 and "$" not in toks[0] and "$" not in toks[1]:
                target_tests.setdefault(toks[1], [])
                if toks[0] not in target_tests[toks[1]]:
                    target_tests[toks[1]].append(toks[0])

    # Keep only targets that are actually registered as CTest executables (CPU tests exclude .cu-only targets).
    cpu_targets = {}
    cpu_tests = {}
    for target, tests in target_tests.items():
        srcs = exe_sources.get(target)
        if not srcs:
            continue
        if any(s.endswith(".cu") for s in srcs):
            continue
        cpu_targets[target] = srcs
        cpu_tests[target] = tests
    return cpu_targets, cpu_tests


def git_changed_files(root: str = ROOT, base: str | None = None) -> tuple[list[str] | None, str]:
    """Return (repo-relative POSIX paths changed vs base + untracked, base_label). None on git error."""
    if not shutil.which("git"):
        return None, "git not found"
    chosen = base
    if not chosen:
        for cand in ("origin/main", "main", "HEAD"):
            r = subprocess.run(["git", "-C", root, "rev-parse", "--verify", "--quiet", cand],
                               capture_output=True, text=True)
            if r.returncode == 0:
                chosen = cand
                break
    if not chosen:
        return None, "no git base ref found"

    mb = subprocess.run(["git", "-C", root, "merge-base", chosen, "HEAD"], capture_output=True, text=True)
    diff_ref = mb.stdout.strip() if mb.returncode == 0 and mb.stdout.strip() else chosen

    p_diff = subprocess.run(["git", "-C", root, "diff", "--name-only", "--diff-filter=ACMRTUXB", diff_ref],
                            capture_output=True, text=True)
    if p_diff.returncode != 0:
        return None, f"git diff against {chosen} failed"
    p_untracked = subprocess.run(["git", "-C", root, "ls-files", "--others", "--exclude-standard"],
                                 capture_output=True, text=True)
    files = set()
    for out in (p_diff.stdout, p_untracked.stdout if p_untracked.returncode == 0 else ""):
        for line in out.splitlines():
            s = line.strip().replace("\\", "/")
            if s:
                files.add(s)
    return sorted(files), chosen


def targets_for_changed_cpp_files(
    changed_files: list[str],
    engine_dir: str = ENGINE,
) -> tuple[list[str] | None, str]:
    """Map changed repo-relative files to CPU C++ unit targets.

    Returns:
      ([], reason) when no engine/ C++ files changed;
      (targets, reason) when a focused subset of CPU test targets covers the change;
      (None, reason) to fail closed and build/run all CPU C++ tests.
    """
    relevant = [
        f for f in changed_files
        if f.startswith("engine/")
        and not f.startswith(("engine/build/", "engine/third_party/", "engine/sycl/"))
        and not (f.startswith("engine/metal/") and not f.startswith("engine/metal/src/poly/"))
    ]
    if not relevant:
        return [], "no engine C++ files changed"

    for f in relevant:
        base = os.path.basename(f)
        if base in ("CMakeLists.txt", "CMakePresets.json") or f.endswith(".cmake"):
            return None, f"CMake file changed ({f}); running full CPU C++ test suite"

    cpu_targets, _ = discover_cmake_test_targets(engine_dir)
    src_to_targets: dict[str, set[str]] = {}
    for target, srcs in cpu_targets.items():
        for s in srcs:
            src_to_targets.setdefault(s, set()).add(target)

    matched: set[str] = set()
    unmapped: list[str] = []
    root = os.path.dirname(engine_dir)

    for f in relevant:
        if f in src_to_targets:
            matched.update(src_to_targets[f])
            continue
        if re.search(r"\.(hpp|h|inl|inc)$", f, re.I):
            hdr_name = os.path.basename(f)
            hdr_hits = set()
            for target, srcs in cpu_targets.items():
                for s in srcs:
                    full = os.path.join(root, s)
                    try:
                        txt = open(full, encoding="utf-8", errors="replace").read()
                    except OSError:
                        continue
                    if hdr_name in txt:
                        hdr_hits.add(target)
            if 1 <= len(hdr_hits) <= 20:
                matched.update(hdr_hits)
            else:
                unmapped.append(f)
        elif re.search(r"\.(c|cc|cpp|cxx)$", f, re.I):
            unmapped.append(f)

    if unmapped:
        return None, f"shared engine file changed ({unmapped[0]}); running full CPU C++ test suite"
    if not matched:
        return [], "no CPU C++ unit targets matched changed files"
    return sorted(matched), f"matched {len(matched)} C++ unit target(s) from {len(relevant)} changed file(s)"


def build_configure_cmd(
    cmake_exe: str,
    engine_dir: str,
    build_dir: str,
    *,
    opt: str = "Og",
    debug_info: bool = False,
    native: bool = False,
    launcher: str | None = None,
    cmake_defines: tuple[str, ...] = (),
    win: bool = WIN,
) -> list[str]:
    if opt not in OPT_POSIX:
        raise ValueError(f"unsupported --opt {opt!r} (choose O0, Og, or O2)")
    cmd = [
        cmake_exe,
        "-G", "Ninja",
        "-S", engine_dir,
        "-B", build_dir,
        "-DCMAKE_BUILD_TYPE=Debug",
        "-DSTRATA_BUILD_TESTS=ON",
        "-DSTRATA_BUILD_CONVERSATION_TESTS=ON",
        f"-DSTRATA_NATIVE_EXPERTS={'ON' if native else 'OFF'}",
    ]
    if win:
        flag = OPT_MSVC[opt] + (" /Z7" if debug_info else "")
        cmd.append(f"-DCMAKE_CXX_FLAGS_DEBUG={flag}")
        cmd.append(f"-DCMAKE_C_FLAGS_DEBUG={flag}")
    else:
        flag = OPT_POSIX[opt] + (" -g" if debug_info else " -g0")
        cmd.append(f"-DCMAKE_CXX_FLAGS_DEBUG={flag}")
        cmd.append(f"-DCMAKE_C_FLAGS_DEBUG={flag}")
    if launcher:
        cmd.append(f"-DCMAKE_C_COMPILER_LAUNCHER={launcher}")
        cmd.append(f"-DCMAKE_CXX_COMPILER_LAUNCHER={launcher}")
    for d in cmake_defines:
        cmd.append("-D" + d)
    return cmd


def config_fingerprint(configure_cmd: list[str]) -> str:
    return hashlib.sha256("\0".join(configure_cmd).encode("utf-8")).hexdigest()[:16]


def needs_configure(build_dir: str, fp: str, *, force: bool = False) -> bool:
    if force:
        return True
    if not os.path.isfile(os.path.join(build_dir, "build.ninja")):
        return True
    stamp = os.path.join(build_dir, CFG_STAMP)
    try:
        data = json.load(open(stamp, encoding="utf-8"))
    except (OSError, ValueError):
        return True
    return data.get("fingerprint") != fp


def resolve_build_tools(
    root: str = ROOT,
    *,
    env: dict[str, str] | None = None,
    no_venv: bool = False,
    venv_dir: str | None = None,
    log_stream=None,
) -> tuple[str | None, str | None, str | None, dict[str, str], str]:
    """Return (cmake_exe, ctest_exe, ninja_exe, effective_env, error_reason)."""
    eff = dict(os.environ if env is None else env)
    if not check_venv.needs_build_tools(eff):
        cmake = shutil.which("cmake", path=eff.get("PATH"))
        ctest = shutil.which("ctest", path=eff.get("PATH"))
        ninja = shutil.which("ninja", path=eff.get("PATH"))
        if cmake and ctest and ninja:
            return cmake, ctest, ninja, eff, ""

    if not no_venv:
        py_exe, bin_dir, status = check_venv.ensure_check_venv(
            root, include_build=True, venv_dir=venv_dir, log_stream=log_stream,
        )
        if py_exe and bin_dir:
            eff["PATH"] = bin_dir + os.pathsep + eff.get("PATH", "")
            cmake = shutil.which("cmake", path=eff.get("PATH"))
            ctest = shutil.which("ctest", path=eff.get("PATH"))
            ninja = shutil.which("ninja", path=eff.get("PATH"))
            if cmake and ctest and ninja:
                return cmake, ctest, ninja, eff, ""

    cmake = shutil.which("cmake", path=eff.get("PATH"))
    ninja = shutil.which("ninja", path=eff.get("PATH"))
    if not cmake:
        return None, None, None, eff, "cmake (>= 3.24) is not installed"
    ver = check_venv.cmake_version(cmake)
    if ver is None or ver[:2] < check_venv.MIN_CMAKE_VERSION:
        got = ".".join(map(str, ver)) if ver else "unknown"
        return None, None, None, eff, f"cmake >= 3.24 required (found {got}); install cmake or uv"
    if not ninja:
        return None, None, None, eff, "ninja is not installed"
    ctest = shutil.which("ctest", path=eff.get("PATH"))
    if not ctest:
        return None, None, None, eff, "ctest is not installed"
    return cmake, ctest, ninja, eff, ""


def _write_cfg_stamp(build_dir: str, fp: str, configure_cmd: list[str]) -> None:
    os.makedirs(build_dir, exist_ok=True)
    tmp = os.path.join(build_dir, f"{CFG_STAMP}.tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"fingerprint": fp, "configure_cmd": configure_cmd}, f, indent=2)
    os.replace(tmp, os.path.join(build_dir, CFG_STAMP))


def run_cpp_unit(
    *,
    targets: list[str] | None = None,
    regex: str | None = None,
    changed: bool = False,
    changed_base: str | None = None,
    build_dir: str | None = None,
    opt: str = "Og",
    debug_info: bool = False,
    native: bool = False,
    no_ccache: bool = False,
    clean: bool = False,
    reconfigure: bool = False,
    build_only: bool = False,
    list_targets: bool = False,
    jobs: int | None = None,
    cmake_defines: tuple[str, ...] = (),
    no_venv: bool = False,
    venv_dir: str | None = None,
    junit_path: str | None = None,
    env: dict[str, str] | None = None,
    stream=None,
) -> int:
    out = sys.stdout if stream is None else stream
    cpu_targets, cpu_tests = discover_cmake_test_targets(ENGINE)

    if list_targets:
        for t in sorted(cpu_targets):
            tests = ", ".join(cpu_tests.get(t, [t]))
            print(f"{t:40s}  tests: {tests}", file=out)
        print(f"\n{len(cpu_targets)} CPU C++ unit targets", file=out)
        return 0

    sel_targets: list[str] | None = list(targets) if targets else None
    if changed and not sel_targets:
        cfiles, base_label = git_changed_files(ROOT, changed_base)
        if cfiles is None:
            print(f"cpp-unit: {base_label}; falling back to full CPU C++ suite", file=out, flush=True)
            sel_targets = None
        else:
            sel_targets, why = targets_for_changed_cpp_files(cfiles, ENGINE)
            print(f"cpp-unit --changed (base {base_label}): {why}", file=out, flush=True)
            if sel_targets == []:
                return 0

    if regex and not sel_targets:
        rx = re.compile(regex)
        matched = [t for t, tests in cpu_tests.items() if rx.search(t) or any(rx.search(tn) for tn in tests)]
        if matched:
            sel_targets = sorted(matched)

    bdir = os.path.abspath(build_dir or os.environ.get("STRATA_CPP_UNIT_BUILD_DIR") or DEFAULT_BUILD_DIR)
    if clean and os.path.isdir(bdir):
        shutil.rmtree(bdir, ignore_errors=True)

    cmake, ctest, _ninja, eff, err = resolve_build_tools(
        ROOT, env=env, no_venv=no_venv, venv_dir=venv_dir, log_stream=out,
    )
    if err:
        print(f"cpp-unit: {err}", file=sys.stderr)
        return 2

    if not WIN and not any(shutil.which(c, path=eff.get("PATH")) for c in ("c++", "g++", "clang++")):
        print("cpp-unit: no C++ compiler (c++, g++ or clang++) on PATH", file=sys.stderr)
        return 2

    launcher = detect_compiler_launcher(eff, disabled=no_ccache, cmake_defines=cmake_defines)
    cfg_cmd = build_configure_cmd(
        cmake, ENGINE, bdir,
        opt=opt, debug_info=debug_info, native=native,
        launcher=launcher, cmake_defines=cmake_defines, win=WIN,
    )
    fp = config_fingerprint(cfg_cmd)
    njobs = max(1, jobs) if jobs is not None else default_jobs()

    t_total = time.perf_counter()
    if needs_configure(bdir, fp, force=reconfigure or clean):
        t0 = time.perf_counter()
        print(f"cpp-unit: configuring {bdir} (opt={opt}, launcher={launcher or 'none'}) ...", file=out, flush=True)
        p = subprocess.run(cfg_cmd, cwd=ENGINE, env=eff)
        if p.returncode != 0:
            return p.returncode
        _write_cfg_stamp(bdir, fp, cfg_cmd)
        print(f"cpp-unit: configured in {time.perf_counter() - t0:.2f}s", file=out, flush=True)

    build_cmd = [cmake, "--build", bdir, "--parallel", str(njobs)]
    if sel_targets:
        build_cmd.extend(["--target", *sel_targets])
    t0 = time.perf_counter()
    target_desc = ", ".join(sel_targets) if sel_targets else "all CPU targets"
    print(f"cpp-unit: building {target_desc} (-j {njobs}) ...", file=out, flush=True)
    p = subprocess.run(build_cmd, cwd=ROOT, env=eff)
    if p.returncode != 0:
        return p.returncode
    t_build = time.perf_counter() - t0
    print(f"cpp-unit: built in {t_build:.2f}s", file=out, flush=True)

    if build_only:
        return 0

    ctest_cmd = [
        ctest, "--test-dir", bdir, "--output-on-failure",
        "--parallel", str(min(njobs, 16)), "--timeout", "120", "--no-tests=error",
    ]
    if regex:
        ctest_cmd.extend(["-R", regex])
    elif sel_targets:
        test_names = []
        for t in sel_targets:
            test_names.extend(cpu_tests.get(t, [t]))
        ctest_cmd.extend(["-R", "^(" + "|".join(re.escape(n) for n in sorted(set(test_names))) + ")$"])
    if junit_path:
        ctest_cmd.extend(["--output-junit", junit_path])

    t0 = time.perf_counter()
    p = subprocess.run(ctest_cmd, cwd=ROOT, env=eff)
    t_test = time.perf_counter() - t0
    print(f"cpp-unit: ctest finished in {t_test:.2f}s (total {time.perf_counter() - t_total:.2f}s)", file=out, flush=True)
    return p.returncode


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Incremental Ninja Debug C++ CPU unit-test runner")
    ap.add_argument("targets", nargs="*", help="specific CMake test target(s) to build and run (default: all CPU tests)")
    ap.add_argument("-R", "--regex", help="CTest regex filter (also narrows build targets when possible)")
    ap.add_argument("--changed", action="store_true", help="build and run only C++ unit targets affected by git changes")
    ap.add_argument("--changed-base", help="git base ref for --changed (default: origin/main -> main -> HEAD)")
    ap.add_argument("--build-dir", help=f"persistent Ninja build directory (default: {DEFAULT_BUILD_DIR})")
    ap.add_argument("--opt", choices=("O0", "Og", "O2"), default="Og",
                    help="optimization level for Debug unit builds (default: Og)")
    ap.add_argument("--debug-info", action="store_true", help="emit DWARF/PDB debug symbols (-g / /Z7)")
    ap.add_argument("--native", action="store_true", help="enable STRATA_NATIVE_EXPERTS=ON")
    ap.add_argument("--no-ccache", action="store_true", help="disable automatic ccache/sccache detection")
    ap.add_argument("--clean", action="store_true", help="wipe the persistent build directory before configuring")
    ap.add_argument("--reconfigure", action="store_true", help="force re-running cmake configure")
    ap.add_argument("--build-only", action="store_true", help="compile target(s) without running ctest")
    ap.add_argument("--list", action="store_true", help="list discoverable CPU C++ unit targets and exit")
    ap.add_argument("-j", "--jobs", type=int, default=None, help="parallel build/test jobs")
    ap.add_argument("-D", "--cmake-define", action="append", default=[], metavar="KEY=VALUE",
                    help="extra -DKEY=VALUE passed to cmake configure (repeatable)")
    ap.add_argument("--no-venv", action="store_true", help="do not bootstrap cmake/ninja from the cached check venv")
    ap.add_argument("--venv-dir", help="override the cached check venv directory")
    ap.add_argument("--junit", help="write CTest JUnit XML to this path")
    a = ap.parse_args(argv)
    for d in a.cmake_define:
        key, sep, _ = d.partition("=")
        if not sep or not key or key.startswith("-") or any(c.isspace() for c in key):
            ap.error(f"--cmake-define wants KEY=VALUE (got {d!r})")
    return run_cpp_unit(
        targets=a.targets or None,
        regex=a.regex,
        changed=a.changed,
        changed_base=a.changed_base,
        build_dir=a.build_dir,
        opt=a.opt,
        debug_info=a.debug_info,
        native=a.native,
        no_ccache=a.no_ccache,
        clean=a.clean,
        reconfigure=a.reconfigure,
        build_only=a.build_only,
        list_targets=a.list,
        jobs=a.jobs,
        cmake_defines=tuple(a.cmake_define),
        no_venv=a.no_venv,
        venv_dir=a.venv_dir,
        junit_path=a.junit,
    )


if __name__ == "__main__":
    sys.exit(main())
