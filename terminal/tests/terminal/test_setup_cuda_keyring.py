"""Security regression tests for Linux CUDA keyring installation in setup.py.

Verifies that install_cuda_keyring() and install_build_tools():
  - never use the fixed world-writable path /tmp/cuda-keyring.deb or honor pre-planted .done marks;
  - download into a fresh owner-only 0700 TemporaryDirectory that is cleaned up on both success and failure;
  - verify the pinned SHA-256 hash before invoking sudo dpkg -i and fail closed on mismatch, symlink,
    missing file, bad tempdir mode, or unknown (repo, arch).
"""
from __future__ import annotations

import builtins
import contextlib
import hashlib
import http.server
import io
import os
import socketserver
import stat
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

TERMINAL_DIR = Path(__file__).resolve().parents[2]
if str(TERMINAL_DIR) not in sys.path:
    sys.path.insert(0, str(TERMINAL_DIR))
import setup  # noqa: E402

_REAL_OPEN = builtins.open


def _open_os_release(content: str):
    def _open(file, *args, **kwargs):
        if str(file) == "/etc/os-release":
            return io.StringIO(content)
        return _REAL_OPEN(file, *args, **kwargs)
    return _open


class _SinglePayloadServer:
    """Minimal local HTTP server serving one fixed payload for real setup.download() tests."""

    def __init__(self, payload: bytes):
        self.payload = payload
        self.requests: list[tuple[str, str]] = []
        server_ref = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_HEAD(self):
                server_ref.requests.append(("HEAD", self.path))
                self.send_response(200)
                self.send_header("Content-Length", str(len(server_ref.payload)))
                self.end_headers()

            def do_GET(self):
                server_ref.requests.append(("GET", self.path))
                self.send_response(200)
                self.send_header("Content-Length", str(len(server_ref.payload)))
                self.end_headers()
                self.wfile.write(server_ref.payload)

            def log_message(self, fmt, *args):
                pass

        self._httpd = socketserver.TCPServer(("127.0.0.1", 0), Handler)
        self.port = self._httpd.server_address[1]
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5)


class CudaKeyringHardeningTests(unittest.TestCase):
    def test_pinned_hashes_cover_all_supported_repos_and_arches(self):
        expected_keys = {
            (repo, arch)
            for repo in setup.CUDA_APT_REPOS
            for arch in ("x86_64", "sbsa")
        }
        self.assertEqual(set(setup.CUDA_KEYRING_SHA256.keys()), expected_keys)
        for key, digest in setup.CUDA_KEYRING_SHA256.items():
            with self.subTest(key=key):
                self.assertRegex(digest, r"^[0-9a-f]{64}$")
        # Each NVIDIA (repo, arch) deb embeds its own sources.list path, so all 8 digests are distinct.
        self.assertEqual(len(set(setup.CUDA_KEYRING_SHA256.values())), len(expected_keys))

    def test_uses_0700_tempdir_verifies_sha256_before_dpkg_and_cleans_up(self):
        payload = b"valid-cuda-keyring-deb-bytes"
        digest = hashlib.sha256(payload).hexdigest()
        observed: dict[str, object] = {}

        with tempfile.TemporaryDirectory() as base_tmp:
            base = Path(base_tmp)
            # Pre-plant attacker files at the legacy fixed path names in TMPDIR.
            (base / "cuda-keyring.deb").write_bytes(b"malicious-deb")
            (base / "cuda-keyring.deb.done").write_text("planted", encoding="utf-8")

            def fake_download(url, dst, what=None):
                dst_path = Path(dst)
                observed["url"] = url
                observed["dst"] = dst_path
                observed["tmpdir"] = dst_path.parent
                if os.name == "posix":
                    st = os.lstat(dst_path.parent)
                    observed["mode"] = stat.S_IMODE(st.st_mode)
                    observed["uid"] = st.st_uid
                dst_path.write_bytes(payload)

            def fake_run(cmd, **kw):
                observed["dpkg_cmd"] = list(cmd)
                observed["exists_during_dpkg"] = Path(cmd[-1]).is_file()
                return types.SimpleNamespace(returncode=0)

            with mock.patch.object(tempfile, "tempdir", str(base)), \
                    mock.patch.dict(setup.CUDA_KEYRING_SHA256, {("ubuntu2404", "x86_64"): digest}), \
                    mock.patch.object(setup, "download", side_effect=fake_download), \
                    mock.patch.object(setup, "run", side_effect=fake_run), \
                    contextlib.redirect_stdout(io.StringIO()):
                setup.install_cuda_keyring("ubuntu2404", "x86_64")

            self.assertEqual(
                observed["url"],
                "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb",
            )
            dst_path = observed["dst"]
            tmpdir = observed["tmpdir"]
            self.assertNotEqual(str(dst_path), "/tmp/cuda-keyring.deb")
            self.assertNotEqual(dst_path, base / "cuda-keyring.deb")
            self.assertEqual(tmpdir.parent, base)
            self.assertTrue(tmpdir.name.startswith("strata-cuda-"))
            if os.name == "posix":
                self.assertEqual(observed["mode"], 0o700)
                self.assertEqual(observed["uid"], os.getuid())
            self.assertEqual(observed["dpkg_cmd"], ["sudo", "dpkg", "-i", str(dst_path)])
            self.assertTrue(observed["exists_during_dpkg"])
            # Temporary directory and downloaded .deb are cleaned up after install.
            self.assertFalse(tmpdir.exists())
            self.assertFalse(dst_path.exists())

    def test_real_download_never_uses_preplanted_tmp_deb_or_done_skip(self):
        payload = b"real-http-cuda-keyring-bytes"
        digest = hashlib.sha256(payload).hexdigest()
        dpkg_calls: list[list[str]] = []

        with _SinglePayloadServer(payload) as srv, tempfile.TemporaryDirectory() as base_tmp:
            base = Path(base_tmp)
            # Pre-plant malicious deb + .done markers inside TMPDIR.
            for name in ("cuda-keyring.deb", "cuda-keyring_1.1-1_all.deb"):
                (base / name).write_bytes(b"attacker-payload")
                (base / f"{name}.done").write_text("2026-01-01 00:00", encoding="utf-8")

            real_download = setup.download

            def redirect_to_local_server(url, dst, what=None):
                self.assertEqual(
                    url,
                    "https://developer.download.nvidia.com/compute/cuda/repos/debian13/sbsa/cuda-keyring_1.1-1_all.deb",
                )
                return real_download(f"http://127.0.0.1:{srv.port}/cuda-keyring_1.1-1_all.deb", dst, what)

            def fake_run(cmd, **kw):
                dpkg_calls.append(list(cmd))
                self.assertEqual(Path(cmd[-1]).read_bytes(), payload)
                return types.SimpleNamespace(returncode=0)

            with mock.patch.object(tempfile, "tempdir", str(base)), \
                    mock.patch.dict(setup.CUDA_KEYRING_SHA256, {("debian13", "sbsa"): digest}), \
                    mock.patch.object(setup, "download", side_effect=redirect_to_local_server), \
                    mock.patch.object(setup, "run", side_effect=fake_run), \
                    contextlib.redirect_stdout(io.StringIO()):
                setup.install_cuda_keyring("debian13", "sbsa")

            # Real setup.download() actually performed HTTP GET (did not skip via .done).
            self.assertIn(("GET", "/cuda-keyring_1.1-1_all.deb"), srv.requests)
            self.assertEqual(len(dpkg_calls), 1)
            self.assertNotIn("cuda-keyring.deb", dpkg_calls[0][-1])
            self.assertFalse(Path(dpkg_calls[0][-1]).parent.exists())

    def test_sha256_mismatch_fails_closed_before_dpkg_and_cleans_tempdir(self):
        seen_dirs: list[Path] = []
        out = io.StringIO()

        def fake_download(url, dst, what=None):
            dst_path = Path(dst)
            seen_dirs.append(dst_path.parent)
            dst_path.write_bytes(b"tampered-keyring-payload")

        with mock.patch.object(setup, "download", side_effect=fake_download), \
                mock.patch.object(setup, "run", side_effect=AssertionError("sudo dpkg must not run")) as run_mock, \
                contextlib.redirect_stdout(out):
            with self.assertRaises(SystemExit) as cm:
                setup.install_cuda_keyring("ubuntu2404", "x86_64")

        self.assertEqual(cm.exception.code, 1)
        run_mock.assert_not_called()
        self.assertIn("SHA-256 mismatch", out.getvalue())
        self.assertEqual(len(seen_dirs), 1)
        self.assertFalse(seen_dirs[0].exists())

    def test_unknown_repo_or_arch_fails_closed_before_download_or_dpkg(self):
        for repo, arch in (("ubuntu2004", "x86_64"), ("fedora42", "x86_64"), ("ubuntu2404", "armhf"), ("debian13", "riscv64")):
            with self.subTest(repo=repo, arch=arch):
                out = io.StringIO()
                with mock.patch.object(setup, "download", side_effect=AssertionError("download must not run")) as dl_mock, \
                        mock.patch.object(setup, "run", side_effect=AssertionError("dpkg must not run")) as run_mock, \
                        contextlib.redirect_stdout(out):
                    with self.assertRaises(SystemExit) as cm:
                        setup.install_cuda_keyring(repo, arch)
                self.assertEqual(cm.exception.code, 1)
                dl_mock.assert_not_called()
                run_mock.assert_not_called()
                self.assertIn("no pinned SHA-256", out.getvalue())

    def test_missing_downloaded_file_fails_closed_without_dpkg(self):
        seen_dirs: list[Path] = []
        out = io.StringIO()

        def noop_download(url, dst, what=None):
            seen_dirs.append(Path(dst).parent)

        with mock.patch.object(setup, "download", side_effect=noop_download), \
                mock.patch.object(setup, "run", side_effect=AssertionError("dpkg must not run")) as run_mock, \
                contextlib.redirect_stdout(out):
            with self.assertRaises(SystemExit) as cm:
                setup.install_cuda_keyring("ubuntu2204", "x86_64")

        self.assertEqual(cm.exception.code, 1)
        run_mock.assert_not_called()
        self.assertEqual(len(seen_dirs), 1)
        self.assertFalse(seen_dirs[0].exists())

    def test_tempdir_cleaned_up_when_download_or_dpkg_fails(self):
        payload = b"valid-deb-for-dpkg-error-test"
        digest = hashlib.sha256(payload).hexdigest()
        seen_dirs: list[Path] = []

        def fake_download(url, dst, what=None):
            dst_path = Path(dst)
            seen_dirs.append(dst_path.parent)
            dst_path.write_bytes(payload)

        with mock.patch.dict(setup.CUDA_KEYRING_SHA256, {("debian12", "x86_64"): digest}), \
                mock.patch.object(setup, "download", side_effect=fake_download), \
                mock.patch.object(setup, "run", side_effect=SystemExit(1)), \
                contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit):
                setup.install_cuda_keyring("debian12", "x86_64")

        self.assertEqual(len(seen_dirs), 1)
        self.assertFalse(seen_dirs[0].exists())

    @unittest.skipUnless(os.name == "posix", "POSIX permission mode check")
    def test_non_0700_tempdir_fails_closed_before_download_or_dpkg(self):
        created_dirs: list[Path] = []
        real_td = tempfile.TemporaryDirectory

        class PermissiveTempDir:
            def __init__(self, *args, **kwargs):
                self._td = real_td(*args, **kwargs)

            def __enter__(self):
                path = self._td.__enter__()
                os.chmod(path, 0o755)
                created_dirs.append(Path(path))
                return path

            def __exit__(self, exc_type, exc, tb):
                return self._td.__exit__(exc_type, exc, tb)

        out = io.StringIO()
        with mock.patch.object(setup.tempfile, "TemporaryDirectory", PermissiveTempDir), \
                mock.patch.object(setup, "download", side_effect=AssertionError("download must not run")) as dl_mock, \
                mock.patch.object(setup, "run", side_effect=AssertionError("dpkg must not run")) as run_mock, \
                contextlib.redirect_stdout(out):
            with self.assertRaises(SystemExit) as cm:
                setup.install_cuda_keyring("ubuntu2404", "x86_64")

        self.assertEqual(cm.exception.code, 1)
        dl_mock.assert_not_called()
        run_mock.assert_not_called()
        self.assertIn("0700", out.getvalue())
        self.assertEqual(len(created_dirs), 1)
        self.assertFalse(created_dirs[0].exists())

    @unittest.skipUnless(os.name == "posix", "POSIX symlink check")
    def test_symlink_deb_fails_closed_without_dpkg(self):
        payload = b"target-with-valid-hash"
        digest = hashlib.sha256(payload).hexdigest()
        seen_dirs: list[Path] = []
        out = io.StringIO()

        with tempfile.TemporaryDirectory() as other_dir:
            target = Path(other_dir) / "real.deb"
            target.write_bytes(payload)

            def symlink_download(url, dst, what=None):
                dst_path = Path(dst)
                seen_dirs.append(dst_path.parent)
                os.symlink(target, dst_path)

            with mock.patch.dict(setup.CUDA_KEYRING_SHA256, {("ubuntu2404", "x86_64"): digest}), \
                    mock.patch.object(setup, "download", side_effect=symlink_download), \
                    mock.patch.object(setup, "run", side_effect=AssertionError("dpkg must not run")) as run_mock, \
                    contextlib.redirect_stdout(out):
                with self.assertRaises(SystemExit) as cm:
                    setup.install_cuda_keyring("ubuntu2404", "x86_64")

        self.assertEqual(cm.exception.code, 1)
        run_mock.assert_not_called()
        self.assertIn("not a regular file", out.getvalue())
        self.assertEqual(len(seen_dirs), 1)
        self.assertFalse(seen_dirs[0].exists())

    def test_install_build_tools_selects_sbsa_and_verifies_before_dpkg_and_apt(self):
        payload = b"valid-sbsa-keyring-deb"
        digest = hashlib.sha256(payload).hexdigest()
        commands: list[list[str]] = []

        def fake_download(url, dst, what=None):
            Path(dst).write_bytes(payload)

        def fake_run(cmd, **kw):
            commands.append(list(cmd))
            return types.SimpleNamespace(returncode=0)

        with mock.patch.object(setup, "WIN", False), \
                mock.patch.object(setup, "is_arm64", return_value=True), \
                mock.patch.object(setup, "find_nvcc", side_effect=[(None, (0, 0)), ("/usr/local/cuda-13.0/bin/nvcc", (13, 0))]), \
                mock.patch.object(setup.shutil, "which", lambda n: "/usr/bin/" + n), \
                mock.patch("builtins.open", side_effect=_open_os_release('ID=ubuntu\nVERSION_ID="24.04"\n')), \
                mock.patch.dict(setup.CUDA_KEYRING_SHA256, {("ubuntu2404", "sbsa"): digest}), \
                mock.patch.object(setup, "download", side_effect=fake_download) as dl_mock, \
                mock.patch.object(setup, "run", side_effect=fake_run), \
                contextlib.redirect_stdout(io.StringIO()):
            nvcc, _ = setup.install_build_tools({"arch": "86", "archs": [86]}, True)

        self.assertEqual(nvcc, "/usr/local/cuda-13.0/bin/nvcc")
        self.assertIn("repos/ubuntu2404/sbsa/cuda-keyring_1.1-1_all.deb", dl_mock.call_args[0][0])
        self.assertEqual(commands[0][:3], ["sudo", "dpkg", "-i"])
        self.assertNotEqual(commands[0][3], "/tmp/cuda-keyring.deb")
        self.assertFalse(Path(commands[0][3]).parent.exists())
        self.assertEqual(commands[1], ["sudo", "apt-get", "update"])
        self.assertEqual(commands[2], ["sudo", "apt-get", "install", "-y", "cuda-toolkit-13-0"])

    def test_install_build_tools_aborts_before_dpkg_and_apt_on_sha256_mismatch(self):
        commands: list[list[str]] = []

        def fake_download(url, dst, what=None):
            Path(dst).write_bytes(b"corrupted-deb")

        def fake_run(cmd, **kw):
            commands.append(list(cmd))
            return types.SimpleNamespace(returncode=0)

        with mock.patch.object(setup, "WIN", False), \
                mock.patch.object(setup, "is_arm64", return_value=False), \
                mock.patch.object(setup, "find_nvcc", return_value=(None, (0, 0))), \
                mock.patch.object(setup.shutil, "which", lambda n: "/usr/bin/" + n), \
                mock.patch("builtins.open", side_effect=_open_os_release('ID=ubuntu\nVERSION_ID="24.04"\n')), \
                mock.patch.object(setup, "download", side_effect=fake_download), \
                mock.patch.object(setup, "run", side_effect=fake_run), \
                contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit) as cm:
                setup.install_build_tools({"arch": "86", "archs": [86]}, True)

        self.assertEqual(cm.exception.code, 1)
        self.assertEqual(commands, [])


if __name__ == "__main__":
    unittest.main()
