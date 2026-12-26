"""Unit and red-light counterexample tests for tools/check_agent_rules.py.

    python3 -m unittest -v tools/test_check_agent_rules.py
    python3 tools/check --only py-tools
"""
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_agent_rules as car  # noqa: E402


def _make_clean_repo(root: Path) -> None:
    """Create a minimal synthetic repository that passes all 5 rules."""
    for rel_dir in car.POLY_ALLOWED_PREFIXES:
        (root / rel_dir.rstrip("/")).mkdir(parents=True, exist_ok=True)
    (root / "engine" / "include").mkdir(parents=True, exist_ok=True)
    for rel_file in car.POLY_ALLOWED_FILES:
        p = root / rel_file
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("# poly allowlisted file\n", encoding="utf-8")

    (root / "docs" / "data").mkdir(parents=True, exist_ok=True)
    (root / "docs" / "data" / "release.json").write_text(
        json.dumps({"product_version": "0.2.20", "engine_version": "0.1.66"}),
        encoding="utf-8",
    )
    (root / "docs" / "GUIDE.md").write_text(
        "# Guide\n\n## Valid Heading\n\nDetails here.\n",
        encoding="utf-8",
    )
    (root / "tools").mkdir(parents=True, exist_ok=True)
    (root / "tools" / "check").write_text(
        'TIMEOUTS = {"docs": 300, "py-tools": 1200}\n',
        encoding="utf-8",
    )
    (root / "tools" / "sample_test.py").write_text("assert True\n", encoding="utf-8")
    (root / "setup.sh").write_text("#!/bin/sh\n", encoding="utf-8")
    (root / ".github").mkdir(parents=True, exist_ok=True)
    (root / ".github" / "CONTRIBUTING.md").write_text(
        "# Contributing\n\nAreas: " + " ".join(car.REQUIRED_PR_AREAS) + "\n",
        encoding="utf-8",
    )
    (root / "AGENTS.md").write_text(
        "# AGENTS.md\n\n"
        "Version 0.2.20, engine 0.1.66.\n\n"
        "- Guide: [Guide](docs/GUIDE.md#valid-heading)\n"
        "- Setup: `./setup.sh`, `python3 tools/check --only docs`, `python3 -m unittest tools/sample_test.py`\n"
        "- Core boundary: keep 0-byte diff on `engine/include/`; put PolyStrata edits in `engine/src/poly/` and `engine/cmake/strata_poly.cmake`.\n"
        "- PR areas: " + " ".join(car.REQUIRED_PR_AREAS) + "\n",
        encoding="utf-8",
    )


class StrataBoundaryTests(unittest.TestCase):
    def test_upstream_core_paths_are_blocked_and_poly_paths_allowed(self):
        protected = [
            "engine/src/core/runner.cpp",
            "engine/src/program/generate.cpp",
            "engine/src/split/src/session.cpp",
            "engine/include/strata/engine.h",
            "engine/cmake/strata_gpu_engine.cmake",
            "engine/cmake/backends/cuda.cmake",
            "engine/metal/src/mtl_rt.mm",
            "engine/metal/CMakeLists.txt",
            "engine/sycl/src/core/queue.cpp",
            "./engine/src/kernels/fattn.cu",
        ]
        for path in protected:
            self.assertTrue(car.is_protected_upstream_path(path), f"expected protected: {path}")

        allowed = [
            "engine/src/poly/engine.cpp",
            "engine/cmake/strata_poly.cmake",
            "engine/cmake/poly_kernel_stack.cmake",
            "engine/metal/src/poly/qwen4.metal",
            "engine/metal/include/strata/poly/metal_repack.hpp",
            "engine/metal/poly_tests/qwen4_parity.cpp",
            "engine/sycl/src/poly/qwen4.cpp",
            "engine/sycl/include/poly_compat/cuda.h",
            "engine/sycl/poly_tests/mmvq_test.cpp",
            "engine/sycl/cmake/strata_poly_sycl.cmake",
            "engine/sycl/tools/gen_poly_unported.py",
            "terminal/setup.py",
            "docs/README.md",
            "AGENTS.md",
        ]
        for path in allowed:
            self.assertFalse(car.is_protected_upstream_path(path), f"expected allowed: {path}")

    def test_red_light_git_diff_catches_upstream_core_edit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_clean_repo(root)
            upstream_file = root / "engine" / "src" / "core" / "upstream.cpp"
            upstream_file.parent.mkdir(parents=True, exist_ok=True)
            upstream_file.write_text("int x = 1;\n", encoding="utf-8")

            subprocess.run(["git", "-C", tmp, "init", "-q"], check=True)
            subprocess.run(["git", "-C", tmp, "config", "user.email", "test@example.com"], check=True)
            subprocess.run(["git", "-C", tmp, "config", "user.name", "Test"], check=True)
            subprocess.run(["git", "-C", tmp, "add", "."], check=True)
            subprocess.run(["git", "-C", tmp, "commit", "-q", "-m", "base"], check=True)

            # Clean repo passes green
            self.assertEqual(car.check_strata_boundary(root), [])

            # Deliberately touch an upstream core file -> MUST fail red
            upstream_file.write_text("int x = 2;\n", encoding="utf-8")
            probs = car.check_strata_boundary(root)
            self.assertEqual(len(probs), 1, probs)
            self.assertIn("engine/src/core/upstream.cpp", probs[0])

            # Commit the violation on a branch and check with --diff HEAD~1 -> MUST fail red
            subprocess.run(["git", "-C", tmp, "add", "engine/src/core/upstream.cpp"], check=True)
            subprocess.run(["git", "-C", tmp, "commit", "-q", "-m", "bad edit"], check=True)
            diff_probs = car.check_strata_boundary(root, diff_base="HEAD~1")
            self.assertEqual(len(diff_probs), 1, diff_probs)
            self.assertIn("engine/src/core/upstream.cpp", diff_probs[0])

    def test_red_light_missing_allowlist_or_boundary_doc_mention(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_clean_repo(root)
            (root / "engine" / "cmake" / "strata_poly.cmake").unlink()
            (root / "AGENTS.md").write_text("# AGENTS.md\n\nVersion 0.2.20, engine 0.1.66.\n", encoding="utf-8")
            probs = car.check_strata_boundary(root, changed_paths=[])
            joined = "\n".join(probs)
            self.assertIn("allowlisted poly file is missing: engine/cmake/strata_poly.cmake", joined)
            self.assertIn("AGENTS.md does not name required boundary path `engine/src/poly/`", joined)


class EntryLinksTests(unittest.TestCase):
    def test_green_light_valid_links_anchors_and_commands(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_clean_repo(root)
            self.assertEqual(car.check_entry_links(root), [])

    def test_red_light_broken_link_anchor_path_and_check_step(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_clean_repo(root)
            (root / "AGENTS.md").write_text(
                "# AGENTS.md\n\n"
                "Version 0.2.20, engine 0.1.66.\n\n"
                "- Broken file: [Missing](docs/NO_SUCH.md)\n"
                "- Broken anchor: [Bad](docs/GUIDE.md#nonexistent-anchor)\n"
                "- Missing code path: `tools/no_such_tool.py`\n"
                "- Missing test target: `python3 -m unittest tools/test_missing.py`\n"
                "- Bad check step: `python3 tools/check --only bogus-step`\n"
                "- Template ignored: `python3 terminal/tools/test_setup_<name>.py`\n"
                "- External ignored: [Site](https://example.com/foo)\n",
                encoding="utf-8",
            )
            probs = car.check_entry_links(root)
            joined = "\n".join(probs)
            self.assertIn("broken link target `docs/NO_SUCH.md`", joined)
            self.assertIn("broken anchor `docs/GUIDE.md#nonexistent-anchor`", joined)
            self.assertIn("missing path `tools/no_such_tool.py`", joined)
            self.assertIn("missing test target `tools/test_missing.py`", joined)
            self.assertIn("unknown tools/check step `bogus-step`", joined)
            self.assertNotIn("<name>", joined)
            self.assertNotIn("example.com", joined)

    def test_red_light_claude_md_broken_link_is_also_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_clean_repo(root)
            (root / "CLAUDE.md").write_text(
                "# CLAUDE.md\n\n"
                "See [Ghost](docs/GHOST.md) and [Ref][r].\n\n"
                "[r]: docs/GHOST2.md\n\n"
                "```sh\npython3 tools/missing_runner.py\n```\n"
                "<!-- [Ignored](docs/IGNORED.md) -->\n",
                encoding="utf-8",
            )
            probs = car.check_entry_links(root)
            joined = "\n".join(probs)
            self.assertIn("docs/GHOST.md", joined)
            self.assertIn("docs/GHOST2.md", joined)
            self.assertIn("tools/missing_runner.py", joined)
            self.assertNotIn("IGNORED.md", joined)

    def test_red_light_no_entry_doc_present(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertTrue(car.check_entry_links(Path(tmp)))


class EntryBudgetTests(unittest.TestCase):
    def test_red_light_line_byte_caps_and_missing_version_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_clean_repo(root)
            self.assertEqual(car.check_entry_budget(root), [])

            # Exceed line limit and drop version line
            (root / "AGENTS.md").write_text("# AGENTS.md\n" + ("bullet line\n" * 30), encoding="utf-8")
            probs = car.check_entry_budget(root, max_lines=20, max_bytes=200)
            joined = "\n".join(probs)
            self.assertIn("lines (limit 20)", joined)
            self.assertIn("bytes (limit 200)", joined)
            self.assertIn("must keep a `Version X.Y.Z, engine A.B.C.` line", joined)

            # Missing AGENTS.md
            (root / "AGENTS.md").unlink()
            self.assertIn("AGENTS.md is missing", "\n".join(car.check_entry_budget(root)))


class WeightsAndSecretsTests(unittest.TestCase):
    def test_red_light_model_weights_and_oversized_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_clean_repo(root)
            # Allowed small gguf fixture under terminal/tests/
            ok_gguf = root / "terminal" / "tests" / "header.gguf"
            ok_gguf.parent.mkdir(parents=True, exist_ok=True)
            ok_gguf.write_bytes(b"GGUF" + b"\x00" * 16)
            self.assertEqual(car.check_weights_and_secrets(root), [])

            # Forbidden weight extensions + stray gguf + oversized fixture + oversized generic file
            (root / "model.safetensors").write_bytes(b"x")
            (root / "stray.gguf").write_bytes(b"GGUF")
            big_bin = root / "terminal" / "data" / "big.bin"
            big_bin.parent.mkdir(parents=True, exist_ok=True)
            big_bin.write_bytes(b"0" * 2048)
            big_blob = root / "docs" / "huge.dat"
            big_blob.write_bytes(b"0" * 4096)

            probs = car.check_weights_and_secrets(root, max_file_bytes=3000, max_fixture_bytes=1024)
            joined = "\n".join(probs)
            self.assertIn("forbidden model weight/checkpoint file `model.safetensors`", joined)
            self.assertIn(".gguf file outside fixture paths `stray.gguf`", joined)
            self.assertIn("binary weight/fixture `terminal/data/big.bin`", joined)
            self.assertIn("oversized file `docs/huge.dat`", joined)

    def test_red_light_secret_detection_never_prints_plaintext(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_clean_repo(root)

            # Assemble synthetic secrets dynamically so this test file itself stays secret-free.
            fake_gh = "ghp_" + "A1b2C3d4E5f6" * 3
            fake_aws = "AKIA" + "0123456789ABCDEF"
            fake_ant = "sk-ant-api03-" + "Z9y8X7w6V5u4T3s2R1q0P9"
            fake_hf = "hf_" + "mN1oP2qR3sT4uV5wX6yZ7aB8cD9eF0"
            fake_key = "-----BEGIN " + "OPENSSH PRIVATE KEY-----"

            leak = root / "docs" / "leak.md"
            leak.write_text(
                "\n".join([fake_gh, fake_aws, fake_ant, fake_hf, fake_key]) + "\n",
                encoding="utf-8",
            )

            probs = car.check_weights_and_secrets(root)
            joined = "\n".join(probs)
            for rule in ("github_pat", "aws_access_key", "anthropic_api_key", "huggingface_token", "private_key"):
                self.assertIn(rule, joined, f"missing detection for {rule}")
            for secret in (fake_gh, fake_aws, fake_ant, fake_hf, fake_key):
                self.assertNotIn(secret, joined, "secret plaintext must never be printed")


class DocSyncTests(unittest.TestCase):
    def test_red_light_version_drift_area_drift_and_dropped_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_clean_repo(root)
            self.assertEqual(car.check_doc_sync(root), [])

            # Drift manifest version, drop [Model] from AGENTS.md, and revive dropped path
            (root / "docs" / "data" / "release.json").write_text(
                json.dumps({"product_version": "0.2.99", "engine_version": "0.1.99"}),
                encoding="utf-8",
            )
            agents_text = (root / "AGENTS.md").read_text(encoding="utf-8").replace("[Model]", "")
            (root / "AGENTS.md").write_text(agents_text, encoding="utf-8")
            revived = root / "terminal" / "serve" / "web" / "chats-ui.js"
            revived.parent.mkdir(parents=True, exist_ok=True)
            revived.write_text("// revived\n", encoding="utf-8")

            probs = car.check_doc_sync(root)
            joined = "\n".join(probs)
            self.assertIn("product version 0.2.20 differs from docs/data/release.json (0.2.99)", joined)
            self.assertIn("engine version 0.1.66 differs from docs/data/release.json (0.1.99)", joined)
            self.assertIn("AGENTS.md missing PR title area `[Model]`", joined)
            self.assertIn("dropped upstream path returned: `terminal/serve/web/chats-ui.js`", joined)


class CliAndLiveRepoTests(unittest.TestCase):
    def test_cli_json_text_failure_and_only_flags(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_clean_repo(root)
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = car.main(["--root", tmp, "--only", "entry_links,entry_budget", "--json"])
            self.assertEqual(rc, 0, buf.getvalue())
            data = json.loads(buf.getvalue())
            self.assertTrue(data["passed"])
            self.assertEqual(sorted(data["rules"].keys()), ["entry_budget", "entry_links"])

            # Introduce a violation and confirm CLI text mode returns exit 1
            (root / "stray.safetensors").write_bytes(b"bad")
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = car.main(["--root", tmp])
            self.assertEqual(rc2, 1, buf2.getvalue())
            self.assertIn("[FAIL] weights_and_secrets", buf2.getvalue())

            # Unknown rule name exits with SystemExit(2)
            with self.assertRaises(SystemExit) as ctx:
                car.main(["--root", tmp, "--only", "does_not_exist"])
            self.assertEqual(ctx.exception.code, 2)

    def test_live_repository_passes_all_rules_fast(self):
        report = car.run_all(car.ROOT)
        failures = {k: v["problems"] for k, v in report["rules"].items() if not v["passed"]}
        self.assertTrue(report["passed"], f"live repo failed agent rules: {failures}")
        self.assertLess(report["total_ms"], 5000.0, f"expected fast offline check, took {report['total_ms']} ms")


if __name__ == "__main__":
    unittest.main()
