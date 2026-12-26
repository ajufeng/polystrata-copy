#!/usr/bin/env python3
"""Unit tests for .github/scripts/ci_changes.py (including negative fail-closed tests)."""
from __future__ import annotations

import importlib.util
import subprocess
import tempfile
import unittest
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve().with_name("ci_changes.py")
_SPEC = importlib.util.spec_from_file_location("ci_changes", SCRIPT_PATH)
assert _SPEC and _SPEC.loader
MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(MOD)


class FailClosedInvariants(unittest.TestCase):
    def _assert_all_true(self, res, reason_substr=""):
        for flag in MOD.ALL_FLAGS:
            self.assertEqual(res[flag], "true", f"{flag} must be true: {res}")
        self.assertEqual(res["ci_build"], "true")
        self.assertEqual(res["docs_only"], "false")
        if reason_substr:
            self.assertIn(reason_substr, res["fallback_reason"])

    def test_non_pr_events_always_run_full_matrix(self):
        for event in ("push", "schedule", "workflow_dispatch", "release", ""):
            res = MOD.classify_paths(event, ["docs/README.md"])
            self._assert_all_true(res, "event=")

    def test_diff_unavailable_or_empty_always_fails_closed(self):
        self._assert_all_true(MOD.classify_paths("pull_request", None), "diff-unavailable")
        self._assert_all_true(MOD.classify_paths("pull_request", []), "empty-diff")
        self._assert_all_true(MOD.classify_paths("pull_request", ["", "  "]), "empty-diff")

    def test_unknown_file_extension_or_path_fails_closed(self):
        # Negative test: unknown file MUST force full matrix, never skip.
        for path in (
            "unknown_top_level.xyz",
            "terminal/ref/tqp/tqp_ref_c.c",
            "scripts/new_unclassified_tool.sh",
            "../escape.txt",
        ):
            res = MOD.classify_paths("pull_request", [path])
            self._assert_all_true(res)

    def test_workflow_and_shared_build_files_force_full_matrix(self):
        for path in (
            ".github/workflows/check.yml",
            ".github/workflows/backends.yml",
            ".github/scripts/ci_changes.py",
            "tools/check",
            "terminal/requirements.txt",
            "terminal/requirements-dev.txt",
            "terminal/requirements-build.txt",
            "engine/CMakeLists.txt",
            "engine/CMakePresets.json",
            "engine/cmake/strata_poly.cmake",
            "engine/third_party/strata-ggml/CMakeLists.txt",
        ):
            res = MOD.classify_paths("pull_request", [path])
            self._assert_all_true(res, "ci-or-shared-build")

    def test_git_error_in_non_repo_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = MOD.get_changed_paths("deadbeef", "cafebabe", cwd=tmp)
            self.assertIsNone(paths)
            res = MOD.classify_paths("pull_request", paths)
            self._assert_all_true(res, "diff-unavailable")


class ScopedPullRequestClassification(unittest.TestCase):
    def test_docs_only_skips_all_heavy_suites(self):
        res = MOD.classify_paths(
            "pull_request",
            ["README.md", "docs/RUN_CONFIG_KEYS.md", ".github/CONTRIBUTING.md"],
        )
        self.assertEqual(res["docs_only"], "true")
        self.assertEqual(res["ci_build"], "false")
        for flag in MOD.ALL_FLAGS:
            self.assertEqual(res[flag], "false", flag)

    def test_pure_python_serve_pr_skips_cmake_cpu_and_backends(self):
        res = MOD.classify_paths(
            "pull_request",
            ["terminal/serve/server.py", "terminal/serve/test_parallel.py"],
        )
        self.assertEqual(res["cmake_cpu"], "false")
        self.assertEqual(res["py_tests"], "true")
        self.assertEqual(res["py_serve"], "true")
        self.assertEqual(res["py_tools"], "true")
        for b in ("backend_cuda", "backend_hip", "backend_sycl", "backend_metal_strata", "backend_metal_poly"):
            self.assertEqual(res[b], "false", b)

    def test_pure_tui_pr_skips_cmake_cpu_and_backends(self):
        res = MOD.classify_paths(
            "pull_request",
            [
                "terminal/strata_cli/launch/catalog.py",
                "terminal/strata_cli/launch/runner.py",
                "terminal/tests/terminal/test_catalog_fastpath.py",
            ],
        )
        self.assertEqual(res["cmake_cpu"], "false")
        self.assertEqual(res["py_tests"], "true")
        self.assertEqual(res["py_serve"], "true")
        self.assertEqual(res["py_tools"], "true")
        self.assertEqual(res["backend_cuda"], "false")

    def test_pure_poly_cpp_engine_pr_skips_py_tests_py_serve_and_metal_strata(self):
        res = MOD.classify_paths(
            "pull_request",
            [
                "engine/src/poly/engine.cpp",
                "engine/src/poly/engine.hpp",
                "engine/src/poly/qwen4.cpp",
                "terminal/data/settings-register.json",
            ],
        )
        self.assertEqual(res["cmake_cpu"], "true")
        self.assertEqual(res["py_tools"], "true")
        self.assertEqual(res["py_tests"], "false")
        self.assertEqual(res["py_serve"], "false")
        self.assertEqual(res["backend_cuda"], "true")
        self.assertEqual(res["backend_hip"], "true")
        self.assertEqual(res["backend_sycl"], "true")
        self.assertEqual(res["backend_metal_poly"], "true")
        self.assertEqual(res["backend_metal_strata"], "false")

    def test_poly_main_cpp_enables_py_serve(self):
        res = MOD.classify_paths("pull_request", ["engine/src/poly/main.cpp"])
        self.assertEqual(res["cmake_cpu"], "true")
        self.assertEqual(res["py_serve"], "true")
        self.assertEqual(res["py_tools"], "true")
        self.assertEqual(res["py_tests"], "false")
        self.assertEqual(res["backend_metal_strata"], "false")

    def test_poly_cuda_only_pr_skips_sycl_and_metal_backends(self):
        res = MOD.classify_paths(
            "pull_request",
            ["engine/src/poly/kernels.cu", "engine/src/poly/moe_grouped_tc.cu"],
        )
        self.assertEqual(res["cmake_cpu"], "true")
        self.assertEqual(res["py_tools"], "true")
        self.assertEqual(res["py_tests"], "false")
        self.assertEqual(res["py_serve"], "false")
        self.assertEqual(res["backend_cuda"], "true")
        self.assertEqual(res["backend_hip"], "true")
        self.assertEqual(res["backend_sycl"], "false")
        self.assertEqual(res["backend_metal_strata"], "false")
        self.assertEqual(res["backend_metal_poly"], "false")

    def test_metal_poly_shader_and_parity_tests_skip_cmake_cpu_and_other_backends(self):
        res = MOD.classify_paths(
            "pull_request",
            [
                "engine/metal/src/poly/qwen4.metal",
                "engine/metal/poly_tests/qwen4_hostkv_parity.cpp",
                "terminal/data/settings-register.json",
            ],
        )
        self.assertEqual(res["cmake_cpu"], "false")
        self.assertEqual(res["py_tools"], "true")
        self.assertEqual(res["py_tests"], "false")
        self.assertEqual(res["py_serve"], "false")
        self.assertEqual(res["backend_metal_poly"], "true")
        self.assertEqual(res["backend_metal_strata"], "false")
        self.assertEqual(res["backend_cuda"], "false")
        self.assertEqual(res["backend_hip"], "false")
        self.assertEqual(res["backend_sycl"], "false")

    def test_metal_poly_cpp_enables_cmake_cpu_and_metal_poly(self):
        res = MOD.classify_paths(
            "pull_request",
            ["engine/metal/src/poly/gdn_a10.cpp", "engine/metal/src/poly/gdn_a10.hpp"],
        )
        self.assertEqual(res["cmake_cpu"], "true")
        self.assertEqual(res["py_tools"], "true")
        self.assertEqual(res["py_tests"], "false")
        self.assertEqual(res["py_serve"], "false")
        self.assertEqual(res["backend_metal_poly"], "true")
        self.assertEqual(res["backend_metal_strata"], "false")
        self.assertEqual(res["backend_cuda"], "false")

    def test_sycl_poly_only_enables_sycl_cmake_cpu_and_py_tools(self):
        res = MOD.classify_paths("pull_request", ["engine/sycl/src/poly/xe_caps.hpp"])
        self.assertEqual(res["cmake_cpu"], "true")
        self.assertEqual(res["py_tools"], "true")
        self.assertEqual(res["py_tests"], "false")
        self.assertEqual(res["py_serve"], "false")
        self.assertEqual(res["backend_sycl"], "true")
        self.assertEqual(res["backend_cuda"], "false")
        self.assertEqual(res["backend_hip"], "false")
        self.assertEqual(res["backend_metal_poly"], "false")

    def test_mixed_engine_and_serve_pr_unions_all_affected_gates(self):
        res = MOD.classify_paths(
            "pull_request",
            ["engine/src/poly/engine.cpp", "terminal/serve/server.py"],
        )
        self.assertEqual(res["cmake_cpu"], "true")
        self.assertEqual(res["py_tests"], "true")
        self.assertEqual(res["py_serve"], "true")
        self.assertEqual(res["py_tools"], "true")
        self.assertEqual(res["backend_cuda"], "true")
        self.assertEqual(res["backend_metal_poly"], "true")
        self.assertEqual(res["backend_metal_strata"], "false")

    def test_upstream_engine_include_runs_full_matrix(self):
        res = MOD.classify_paths("pull_request", ["engine/include/strata/core/vision_shm.hpp"])
        for flag in MOD.ALL_FLAGS:
            self.assertEqual(res[flag], "true", flag)

    def test_synthetic_pr_merge_commit_diff(self):
        with tempfile.TemporaryDirectory() as tmp:
            def git(*args):
                subprocess.run(["git", *args], cwd=tmp, check=True, capture_output=True)

            git("init", "-b", "main")
            git("config", "user.email", "test@example.com")
            git("config", "user.name", "Test")
            Path(tmp, "README.md").write_text("base\n", encoding="utf-8")
            git("add", "README.md")
            git("commit", "-m", "base")
            git("checkout", "-b", "pr")
            Path(tmp, "terminal", "serve").mkdir(parents=True)
            Path(tmp, "terminal", "serve", "server.py").write_text("# change\n", encoding="utf-8")
            git("add", "terminal/serve/server.py")
            git("commit", "-m", "pr change")
            git("checkout", "main")
            Path(tmp, "docs").mkdir(parents=True)
            Path(tmp, "docs", "note.md").write_text("main move\n", encoding="utf-8")
            git("add", "docs/note.md")
            git("commit", "-m", "main move")
            # Simulate GitHub Actions refs/pull/N/merge with explicit PR head SHA and shallow depth=2 clone
            git("checkout", "pr")
            Path(tmp, "terminal", "serve", "frontend.py").write_text("# second commit\n", encoding="utf-8")
            git("add", "terminal/serve/frontend.py")
            git("commit", "-m", "pr commit 2")
            pr_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=tmp, text=True).strip()
            git("checkout", "main")
            base_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=tmp, text=True).strip()
            git("merge", "--no-ff", "pr", "-m", "merge pr")

            with tempfile.TemporaryDirectory() as shallow:
                subprocess.run(
                    ["git", "clone", "--depth", "2", f"file://{tmp}", shallow],
                    check=True,
                    capture_output=True,
                )
                paths = MOD.get_changed_paths(base_sha, pr_head, cwd=shallow)
            self.assertEqual(sorted(paths), ["terminal/serve/frontend.py", "terminal/serve/server.py"])
            res = MOD.classify_paths("pull_request", paths)
            self.assertEqual(res["cmake_cpu"], "false")
            self.assertEqual(res["py_serve"], "true")

    def test_cli_writes_github_output_and_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_file = Path(tmp) / "out.txt"
            sum_file = Path(tmp) / "summary.md"
            rc = MOD.main([
                "--event", "pull_request",
                "--files", "terminal/serve/server.py",
                "--output", str(out_file),
                "--summary", str(sum_file),
            ])
            self.assertEqual(rc, 0)
            out_text = out_file.read_text(encoding="utf-8")
            self.assertIn("cmake_cpu=false\n", out_text)
            self.assertIn("py_serve=true\n", out_text)
            self.assertIn("CI Path Classification", sum_file.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
