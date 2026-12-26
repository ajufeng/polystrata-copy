#!/usr/bin/env python3
"""Fail-closed CI path classifier for GitHub Actions workflows.

Classifies changed files on pull_request events into coarse test-suite and
backend-compile gates while enforcing a strict fail-closed contract:

- Non-PR events (push, schedule, workflow_dispatch, tags, etc.) ALWAYS run
  the full matrix.
- Missing base/head SHAs, git diff errors, or empty file lists ALWAYS run
  the full matrix.
- Edits to workflows, this classifier, tools/check, requirements, or shared
  CMake/third_party files ALWAYS run the full matrix.
- Any file that does not match an explicit allowlist rule ALWAYS runs the
  full matrix.
"""
from __future__ import annotations

import argparse
import os
import posixpath
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

ALL_FLAGS: Tuple[str, ...] = (
    "cmake_cpu",
    "py_tests",
    "py_serve",
    "py_tools",
    "backend_cuda",
    "backend_hip",
    "backend_sycl",
    "backend_metal_strata",
    "backend_metal_poly",
)

# Files whose modification must ALWAYS run every Check and Backend job.
FULL_MATRIX_EXACT = {
    ".github/scripts/ci_changes.py",
    "tools/check",
    "engine/CMakeLists.txt",
    "engine/CMakePresets.json",
}

FULL_MATRIX_PREFIXES = (
    ".github/workflows/",
    "engine/cmake/",
    "engine/third_party/",
)

# Meta / documentation files that do not affect C++ builds or Python suites.
DOCS_ONLY_EXACT = {
    "LICENSE",
    "NOTICE",
    ".gitignore",
    ".gitattributes",
    ".editorconfig",
    ".github/CONTRIBUTING.md",
    ".github/SECURITY.md",
    ".github/pull_request_template.md",
    ".github/scripts/item-check.js",
    ".github/scripts/item-check.test.js",
    ".github/scripts/reset-bot.js",
    ".github/scripts/test_ci_changes.py",
}

DOCS_ONLY_PREFIXES = (
    "docs/",
    ".github/ISSUE_TEMPLATE/",
)

# Scripts invoked by CMake/CTest or backend build/guard checks.
CMAKE_TEST_SCRIPTS = {
    "terminal/tools/iq_fixture.py",
    "tools/check_isa_guard.py",
    "tools/check_no_mmq.py",
    "tools/check_cuda_spills.py",
}


def normalize_path(raw: str) -> str:
    p = raw.strip().replace("\\", "/")
    while p.startswith("./"):
        p = p[2:]
    return posixpath.normpath(p) if p else ""


def _all_true(reason: str) -> Dict[str, str]:
    out = {k: "true" for k in ALL_FLAGS}
    out["ci_build"] = "true"
    out["docs_only"] = "false"
    out["fallback_reason"] = reason
    out["summary"] = f"full matrix ({reason})"
    return out


def _is_full_matrix_file(p: str) -> bool:
    if p in FULL_MATRIX_EXACT:
        return True
    if any(p.startswith(pref) for pref in FULL_MATRIX_PREFIXES):
        return True
    if p.startswith("terminal/requirements") and p.endswith(".txt"):
        return True
    return False


def _is_docs_only_file(p: str) -> bool:
    if p in DOCS_ONLY_EXACT:
        return True
    if any(p.startswith(pref) for pref in DOCS_ONLY_PREFIXES):
        return True
    if p.endswith(".md"):
        return True
    return False


def _classify_single_file(p: str) -> Optional[set]:
    """Return the set of enabled flag names for one known file, or None if unknown."""
    if _is_docs_only_file(p):
        return set()

    if p == "terminal/data/settings-register.json":
        return {"py_tools"}

    # --- Engine: PolyStrata C++/CUDA/HIP ---
    if p.startswith("engine/src/poly/"):
        if p == "engine/src/poly/main.cpp":
            return {
                "cmake_cpu",
                "py_serve",
                "py_tools",
                "backend_cuda",
                "backend_hip",
                "backend_sycl",
                "backend_metal_poly",
            }
        if p.endswith((".cu", ".cuh")):
            return {
                "cmake_cpu",
                "py_tools",
                "backend_cuda",
                "backend_hip",
            }
        return {
            "cmake_cpu",
            "py_tools",
            "backend_cuda",
            "backend_hip",
            "backend_sycl",
            "backend_metal_poly",
        }

    # --- Engine: Metal ---
    if p.startswith("engine/metal/"):
        if p.startswith("engine/metal/poly_tests/") or (
            p.startswith("engine/metal/src/poly/") and p.endswith(".metal")
        ):
            return {"py_tools", "backend_metal_poly"}
        if p.startswith("engine/metal/src/poly/"):
            return {"cmake_cpu", "py_tools", "backend_metal_poly"}
        return {
            "cmake_cpu",
            "py_tests",
            "py_tools",
            "backend_metal_strata",
            "backend_metal_poly",
        }

    # --- Engine: SYCL ---
    if p.startswith("engine/sycl/"):
        if p.startswith("engine/sycl/src/poly/"):
            return {"cmake_cpu", "py_tools", "backend_sycl"}
        return {"cmake_cpu", "py_tests", "py_tools", "backend_sycl"}

    # --- Engine: micro-benchmarks / Spark build script ---
    if p.startswith("engine/bench/"):
        return {"cmake_cpu", "py_tools"}
    if p.startswith("engine/spark/"):
        return {"py_tests", "py_tools"}

    # --- Engine: shared/upstream core ---
    if p.startswith(("engine/include/", "engine/src/")):
        return set(ALL_FLAGS)

    # --- Cross-boundary scripts/tools used by CMake/backends ---
    if p in CMAKE_TEST_SCRIPTS or (
        p.startswith("terminal/tools/hip/") and p.endswith((".cpp", ".hpp", ".cu"))
    ):
        return {
            "cmake_cpu",
            "py_tools",
            "backend_cuda",
            "backend_hip",
            "backend_sycl",
        }

    if p.startswith("terminal/tools/vision/"):
        return {
            "py_tests",
            "py_serve",
            "py_tools",
            "backend_cuda",
            "backend_hip",
            "backend_metal_poly",
        }

    if p == "tools/packaging/build_cuda_linux.sh":
        return {"py_tools", "backend_cuda"}
    if p == "tools/packaging/build_hip_linux.sh":
        return {"py_tools", "backend_hip"}
    if p == "tools/packaging/build_sycl_linux.sh":
        return {"py_tools", "backend_sycl"}

    if p == "terminal/setup.py":
        return {
            "py_tests",
            "py_serve",
            "py_tools",
            "backend_cuda",
            "backend_hip",
            "backend_sycl",
            "backend_metal_strata",
            "backend_metal_poly",
        }

    # --- Pure Python / Terminal / Packaging / Docker ---
    if p.startswith(("terminal/tests/", "tests/")):
        return {"py_tests", "py_tools"}

    if p.startswith((
        "terminal/serve/",
        "terminal/strata_cli/",
        "terminal/strata_control/",
        "terminal/tools/",
        "terminal/data/",
        "tools/packaging/",
        "tools/docker/",
    )) or p in ("terminal/polystrata.py", "terminal/strata.py"):
        return {"py_tests", "py_serve", "py_tools"}

    # Top-level tools/*.py test and utility scripts (not tools/check).
    if p.startswith("tools/") and "/" not in p[len("tools/"):] and p.endswith(".py"):
        if os.path.basename(p).startswith("test_"):
            return {"py_tools"}
        return {"py_tests", "py_tools"}

    # Anything unrecognized fails closed to the full matrix.
    return None


def classify_paths(event_name: str, paths: Optional[Iterable[str]]) -> Dict[str, str]:
    """Classify a set of changed repo paths under strict fail-closed rules."""
    if event_name != "pull_request":
        return _all_true(f"event={event_name or 'unknown'}")

    if paths is None:
        return _all_true("diff-unavailable")

    normalized = [normalize_path(p) for p in paths]
    normalized = [p for p in normalized if p and p != "."]
    if not normalized:
        return _all_true("empty-diff")

    for p in normalized:
        if p.startswith("..") or _is_full_matrix_file(p):
            return _all_true(f"ci-or-shared-build:{p}")

    enabled: set = set()
    for p in normalized:
        matched = _classify_single_file(p)
        if matched is None:
            return _all_true(f"unclassified:{p}")
        enabled.update(matched)

    out = {k: ("true" if k in enabled else "false") for k in ALL_FLAGS}
    out["ci_build"] = "false"
    docs_only = len(enabled) == 0
    out["docs_only"] = "true" if docs_only else "false"
    out["fallback_reason"] = ""
    if docs_only:
        out["summary"] = f"docs-only ({len(normalized)} files)"
    else:
        active = [k for k in ALL_FLAGS if out[k] == "true"]
        out["summary"] = f"scoped ({len(normalized)} files -> {', '.join(active)})"
    return out


def _run_git(args: Sequence[str], cwd: Optional[str] = None) -> Tuple[int, str]:
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=False,
        )
        return proc.returncode, proc.stdout
    except OSError:
        return 127, ""


def get_changed_paths(base: str, head: str, cwd: Optional[str] = None) -> Optional[List[str]]:
    """Compute changed files cleanly; return None on any error (triggers fail-closed)."""
    # Fast path for GitHub Actions pull_request synthetic merge commit (refs/pull/N/merge):
    # HEAD has two parents (HEAD^1 = base tip, HEAD^2 = PR head), so diffing HEAD^1..HEAD
    # works for multi-commit PRs with only fetch-depth=2 and zero history traversal.
    rc_p, parents_out = _run_git(["rev-list", "--parents", "-n", "1", "HEAD"], cwd=cwd)
    if rc_p == 0:
        parts = parents_out.strip().split()
        if len(parts) == 3:
            head_matches = (
                not head
                or head == "HEAD"
                or parts[2].startswith(head)
                or head.startswith(parts[2])
            )
            if head_matches:
                rc_d, diff_out = _run_git(["diff", "--name-only", parts[1], parts[0]], cwd=cwd)
                if rc_d == 0:
                    return [line for line in diff_out.splitlines() if line.strip()]

    # Explicit base/head diff (merge-base three-dot first, then two-dot).
    target_head = head or "HEAD"
    if base:
        rc_mb, _ = _run_git(["merge-base", base, target_head], cwd=cwd)
        if rc_mb == 0:
            rc_d, diff_out = _run_git(["diff", "--name-only", f"{base}...{target_head}"], cwd=cwd)
            if rc_d == 0:
                return [line for line in diff_out.splitlines() if line.strip()]
        rc_d, diff_out = _run_git(["diff", "--name-only", base, target_head], cwd=cwd)
        if rc_d == 0:
            return [line for line in diff_out.splitlines() if line.strip()]

    return None


def write_github_output(path: str, data: Dict[str, str]) -> None:
    with open(path, "a", encoding="utf-8") as fh:
        for k, v in data.items():
            clean = str(v).replace("\r", " ").replace("\n", " ")
            fh.write(f"{k}={clean}\n")


def write_summary(path: str, event_name: str, data: Dict[str, str], files: Optional[Sequence[str]]) -> None:
    lines = [
        "### CI Path Classification",
        f"- **Event:** `{event_name}`",
        f"- **Result:** `{data['summary']}`",
    ]
    if data["fallback_reason"]:
        lines.append(f"- **Fail-closed fallback:** `{data['fallback_reason']}`")
    if files is not None:
        lines.append(f"- **Changed files:** {len(files)}")
    lines.append("")
    lines.append("| Gate | Run |")
    lines.append("| --- | --- |")
    for k in ALL_FLAGS:
        lines.append(f"| `{k}` | `{data[k]}` |")
    lines.append("")
    with open(path, "a", encoding="utf-8") as fh:
        fh.write("\n".join(lines))


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Fail-closed CI path classifier")
    parser.add_argument("--event", default=os.environ.get("GITHUB_EVENT_NAME", ""))
    parser.add_argument("--base", default="")
    parser.add_argument("--head", default="")
    parser.add_argument("--output", default=os.environ.get("GITHUB_OUTPUT", ""))
    parser.add_argument("--summary", default=os.environ.get("GITHUB_STEP_SUMMARY", ""))
    parser.add_argument("--cwd", default=None)
    parser.add_argument("--files", nargs="*", default=None, help="Override changed files list (for testing)")
    args = parser.parse_args(argv)

    files: Optional[List[str]]
    if args.event != "pull_request":
        files = None
        result = classify_paths(args.event, None)
    elif args.files is not None:
        files = list(args.files)
        result = classify_paths(args.event, files)
    else:
        files = get_changed_paths(args.base, args.head, cwd=args.cwd)
        result = classify_paths(args.event, files)

    for k, v in result.items():
        print(f"{k}={v}")

    if args.output:
        write_github_output(args.output, result)
    if args.summary:
        write_summary(args.summary, args.event, result, files)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
