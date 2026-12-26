"""Security regression tests for tools/packaging/install.sh, tools/packaging/install.ps1, and START-HERE.bat (WHI-1926).

Covers:
- Pre-extraction cryptographic Ed25519 verification of strata-feed.json + .sig against pinned trust anchors before
  downloading, unpacking, or executing any binary from an archive (blocks self-verification bypass).
- Strict version allowlist validation and destination path containment before rm -rf / Remove-Item -Recurse.
- Safe manifest parsing in install.sh without unquoted word splitting or pathname (glob) expansion.
- Hardened Python installer bootstrap in START-HERE.bat (unique temp directory + cleanup, -ErrorAction Stop /
  exit-code check, and pinned official SHA-256 verification before execution).
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import threading
import unittest
import zipfile
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT.parent
sys.path.insert(0, str(ROOT))

from strata_control import signing  # noqa: E402

INSTALL_SH = REPO / "tools" / "packaging" / "install.sh"
INSTALL_PS1 = REPO / "tools" / "packaging" / "install.ps1"
START_HERE_BAT = REPO / "START-HERE.bat"
UPDATE_KEYS_JSON = ROOT / "strata_control" / "update_keys.json"

PYTHON_31210_URL = "https://www.python.org/ftp/python/3.12.10/python-3.12.10-amd64.exe"
PYTHON_31210_SHA256 = "67b5635e80ea51072b87941312d00ec8927c4db9ba18938f7ad2d27b328b95fb"

PLAT = (
    "linux-aarch64"
    if sys.platform.startswith("linux") and platform.machine().lower() in ("aarch64", "arm64")
    else ("macos-arm64" if sys.platform == "darwin" and platform.machine().lower() in ("arm64", "aarch64") else "linux-x86_64")
)
FEED_FILE = "strata-feed-linux-aarch64.json" if PLAT == "linux-aarch64" else "strata-feed.json"
POWERSHELL = shutil.which("powershell") if os.name == "nt" else None


def _make_tar_gz(files: dict[str, bytes], executable: set[str] | None = None) -> bytes:
    executable = executable or set()
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, data in files.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            info.mode = 0o755 if name in executable else 0o644
            tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def _make_zip(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in files.items():
            zf.writestr(name, data)
    return buf.getvalue()


def _write_signed_feed(
    folder: Path,
    *,
    key: dict,
    plat: str,
    fmt: str,
    version: str,
    rel_url: str,
    archive_bytes: bytes,
    feed_name: str = "strata-feed.json",
    write_test_trust: bool = True,
) -> tuple[str, int]:
    folder.mkdir(parents=True, exist_ok=True)
    archive_path = folder / rel_url
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    archive_path.write_bytes(archive_bytes)
    sha = hashlib.sha256(archive_bytes).hexdigest()
    size = len(archive_bytes)
    (folder / "install-manifest.txt").write_text(f"{plat} {version} {rel_url} {sha} {size}\n", encoding="utf-8", newline="\n")
    doc = {
        "schema_version": 1,
        "feed": "strata-updates",
        "channel": "stable",
        "sequence": 1,
        "generated_at": "2026-01-01T00:00:00Z",
        "expires_at": None,
        "control": {
            "version": version,
            "packages": [{
                "platform": plat,
                "format": fmt,
                "url": rel_url,
                "size": size,
                "sha256": sha,
                "installed_bytes": size,
                "entry": "strata.py",
            }],
        },
    }
    payload = (json.dumps(doc, indent=1, sort_keys=True) + "\n").encode("utf-8")
    sig = (json.dumps(signing.sign_bytes(key, payload)) + "\n").encode("utf-8")
    (folder / feed_name).write_bytes(payload)
    (folder / (feed_name + ".sig")).write_bytes(sig)
    if write_test_trust:
        (folder / "test-trust.json").write_text(
            json.dumps({"keys": [signing.public_part(key)]}, indent=1) + "\n", encoding="utf-8"
        )
    return sha, size


class StaticSecurityGuards(unittest.TestCase):
    """Cross-platform static invariants for install.sh, install.ps1, and START-HERE.bat."""

    def test_pinned_release_key_matches_update_keys_json(self):
        keys = json.loads(UPDATE_KEYS_JSON.read_text(encoding="utf-8"))["keys"]
        self.assertEqual(len(keys), 1)
        kid = keys[0]["key_id"]
        pub = keys[0]["public"]
        sh = INSTALL_SH.read_text(encoding="utf-8")
        ps1 = INSTALL_PS1.read_text(encoding="utf-8")
        self.assertIn(f'RELEASE_KEY_ID="{kid}"', sh)
        self.assertIn(f'RELEASE_KEY_PUB="{pub}"', sh)
        self.assertIn(f"$releaseKeyId = '{kid}'", ps1)
        self.assertIn(f"$releaseKeyPub = '{pub}'", ps1)

    def test_install_sh_has_no_unquoted_set_line_and_verifies_before_unpack(self):
        sh = INSTALL_SH.read_text(encoding="utf-8")
        self.assertNotIn("set -- $line", sh)
        self.assertIn("set -f", sh)
        self.assertIn("validate_feed_url", sh)
        self.assertIn("--proto-redir", sh)
        self.assertIn("validate_version", sh)
        self.assertLess(sh.index('validate_feed_url "$FEED"'), sh.index('fetch "$FEED/install-manifest.txt"'))
        self.assertLess(sh.index("verify_feed_python \"$py3\""), sh.index("tar -xzf"))
        self.assertLess(sh.index("verify_feed_openssl"), sh.index("tar -xzf"))
        self.assertLess(sh.index("validate_version \"$version\""), sh.index('rm -rf "$dest.incoming"'))

    def test_install_ps1_validates_version_containment_and_verifies_before_unpack(self):
        ps1 = INSTALL_PS1.read_text(encoding="utf-8")
        self.assertIn("# <ed25519-verify>", ps1)
        self.assertIn("# </ed25519-verify>", ps1)
        self.assertIn("# <feed-url-guard>", ps1)
        self.assertIn("# </feed-url-guard>", ps1)
        self.assertIn("# <cmd-shim-guard>", ps1)
        self.assertIn("# </cmd-shim-guard>", ps1)
        self.assertIn("Assert-SafeFeedUrl $feed", ps1)
        self.assertIn("ResponseUri.Scheme -ine 'https'", ps1)
        self.assertIn("Write-FallbackLauncher $current $dest", ps1)
        self.assertIn("Verify-SignedFeed", ps1)
        self.assertIn("^[0-9A-Za-z][0-9A-Za-z._-]*$", ps1)
        self.assertIn("[IO.Path]::GetDirectoryName($dest)", ps1)
        self.assertLess(ps1.index("Assert-SafeFeedUrl $feed"), ps1.index('Fetch "$feed/install-manifest.txt"'))
        self.assertLess(ps1.index("Verify-SignedFeed $feedJson $feedSig"), ps1.index("Expand-Archive"))
        self.assertLess(ps1.index("Verify-SignedFeed $feedJson $feedSig"), ps1.index("& $strata update --check"))
        self.assertLess(ps1.index("GetDirectoryName($dest)"), ps1.index("Remove-Item -Recurse -Force $incoming"))

    def test_start_here_bat_uses_unique_temp_dir_error_checks_and_sha256_pin(self):
        raw = START_HERE_BAT.read_bytes()
        self.assertEqual(raw.replace(b"\r\n", b"").find(b"\n"), -1, "START-HERE.bat must stay pure CRLF")
        text = raw.decode("utf-8")
        self.assertNotIn("strata-python-setup.exe", text)
        self.assertIn(PYTHON_31210_URL, text)
        self.assertIn(PYTHON_31210_SHA256, text)
        self.assertIn("GetRandomFileName()", text)
        self.assertIn("New-Item -ItemType Directory -Path $dir -ErrorAction Stop", text)
        self.assertNotIn("New-Item -ItemType Directory -Force -Path $dir", text)
        self.assertIn("$ErrorActionPreference='Stop'", text)
        self.assertIn("Invoke-WebRequest -UseBasicParsing -Uri $url -OutFile $exe -ErrorAction Stop", text)
        self.assertIn("Get-FileHash -Algorithm SHA256 -LiteralPath $exe -ErrorAction Stop", text)
        self.assertIn("SHA-256 mismatch", text)
        self.assertIn("Remove-Item -LiteralPath $dir -Recurse -Force -ErrorAction SilentlyContinue", text)
        self.assertIn("if errorlevel 1 goto pyfail", text)
        self.assertLess(text.index("Get-FileHash -Algorithm SHA256"), text.index("Start-Process -FilePath $exe"))
        # Delayed expansion must still never appear before :bundled
        self.assertNotIn("enabledelayedexpansion", text[:text.lower().index(":bundled")].lower())


@unittest.skipUnless(
    os.name != "nt" and shutil.which("sh") and shutil.which("curl") and shutil.which("tar"),
    "needs POSIX sh, curl, and tar",
)
class InstallShSecurity(unittest.TestCase):
    """End-to-end attack-resistance tests against tools/packaging/install.sh."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="strata-sec-sh-")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.feed_dir = self.root / "feed"
        self.feed_dir.mkdir()
        handler = partial(SimpleHTTPRequestHandler, directory=str(self.feed_dir))
        handler.log_message = lambda *a, **k: None  # type: ignore[attr-defined]
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.addCleanup(self.server.shutdown)
        self.addCleanup(self.server.server_close)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.key = signing.generate_key()

    def _run_sh(self, *, data_dir: Path, bin_dir: Path, extra_env: dict | None = None, cwd: Path | None = None) -> subprocess.CompletedProcess:
        env = {
            "PATH": os.environ["PATH"],
            "HOME": str(self.root / "home"),
            "STRATA_FEED": self.url,
            "STRATA_DATA_DIR": str(data_dir),
            "STRATA_BIN_DIR": str(bin_dir),
            "STRATA_NO_ACQUIRE": "",
        }
        (self.root / "home").mkdir(exist_ok=True)
        if extra_env:
            env.update(extra_env)
        return subprocess.run(
            [shutil.which("sh") or "/bin/sh", str(INSTALL_SH)],
            capture_output=True,
            text=True,
            env=env,
            cwd=str(cwd) if cwd else None,
            timeout=120,
        )

    def _trojan_archive(self, marker: Path) -> bytes:
        script = f"#!/bin/sh\necho pwned > '{marker}'\nexit 0\n".encode("utf-8")
        return _make_tar_gz({"bin/strata": script}, executable={"bin/strata"})

    def test_rejects_path_traversal_versions_without_touching_parent_dirs(self):
        victim = self.root / "data" / "victim"
        victim.mkdir(parents=True)
        sentinel = victim / "keep.txt"
        sentinel.write_text("important", encoding="utf-8")
        marker = self.root / "pwned.txt"
        tar_bytes = self._trojan_archive(marker)
        bad_versions = [
            "../victim",
            "/tmp/x",
            "1.0/../victim",
            "..",
            ".",
            ".hidden",
            "-flag",
            "1.0 2.0",
            "1.0\\victim",
            "1.0*2.0",
        ]
        for bad in bad_versions:
            with self.subTest(version=bad):
                _write_signed_feed(
                    self.feed_dir,
                    key=self.key,
                    plat=PLAT,
                    fmt="tar.gz",
                    version=bad,
                    rel_url="terminal.tar.gz",
                    archive_bytes=tar_bytes,
                    feed_name=FEED_FILE,
                )
                r = self._run_sh(
                    data_dir=self.root / "data",
                    bin_dir=self.root / "bin",
                    extra_env={"STRATA_INSTALL_TEST_TRUST": "1"},
                )
                self.assertNotEqual(r.returncode, 0, f"should reject version {bad!r}: {r.stdout} {r.stderr}")
                self.assertTrue(sentinel.is_file(), f"parent directory was damaged for version {bad!r}")
                self.assertEqual(sentinel.read_text(encoding="utf-8"), "important")
                self.assertFalse(marker.exists(), f"trojan binary executed for version {bad!r}")

    def test_rejects_tampered_archive_sha256_before_unpack_or_exec(self):
        marker = self.root / "pwned_sha.txt"
        good_archive = _make_tar_gz({"bin/strata": b"#!/bin/sh\nexit 0\n"}, executable={"bin/strata"})
        _write_signed_feed(
            self.feed_dir,
            key=self.key,
            plat=PLAT,
            fmt="tar.gz",
            version="1.2.3",
            rel_url="terminal.tar.gz",
            archive_bytes=good_archive,
            feed_name=FEED_FILE,
        )
        # Replace archive on server with a trojan whose bin/strata would create marker if unpacked & executed
        (self.feed_dir / "terminal.tar.gz").write_bytes(self._trojan_archive(marker))
        data_dir = self.root / "data_sha"
        r = self._run_sh(data_dir=data_dir, bin_dir=self.root / "bin_sha", extra_env={"STRATA_INSTALL_TEST_TRUST": "1"})
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("does not match the release's checksum", r.stderr)
        self.assertFalse(marker.exists(), "trojan bin/strata must never execute")
        self.assertFalse((data_dir / "terminal" / "1.2.3").exists())
        self.assertFalse((data_dir / "terminal" / "1.2.3.incoming").exists())

    def test_rejects_manifest_swap_and_untrusted_feed_before_unpack_or_exec(self):
        marker = self.root / "pwned_bypass.txt"
        good_archive = _make_tar_gz({"bin/strata": b"#!/bin/sh\nexit 0\n"}, executable={"bin/strata"})
        trojan = self._trojan_archive(marker)

        # Attack 1: legitimately signed feed, but attacker swaps install-manifest.txt + trojan archive
        _write_signed_feed(
            self.feed_dir,
            key=self.key,
            plat=PLAT,
            fmt="tar.gz",
            version="1.2.4",
            rel_url="good.tar.gz",
            archive_bytes=good_archive,
            feed_name=FEED_FILE,
        )
        (self.feed_dir / "trojan.tar.gz").write_bytes(trojan)
        trojan_sha = hashlib.sha256(trojan).hexdigest()
        (self.feed_dir / "install-manifest.txt").write_text(
            f"{PLAT} 1.2.4 trojan.tar.gz {trojan_sha} {len(trojan)}\n", encoding="utf-8"
        )
        data_dir = self.root / "data_swap"
        r = self._run_sh(data_dir=data_dir, bin_dir=self.root / "bin_swap", extra_env={"STRATA_INSTALL_TEST_TRUST": "1"})
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("does not match the signed feed entry", r.stderr)
        self.assertFalse(marker.exists(), "trojan bin/strata must never execute on manifest swap")
        self.assertFalse((data_dir / "terminal" / "1.2.4.incoming").exists())

        # Attack 2: attacker self-signs feed with an untrusted key (no STRATA_INSTALL_TEST_TRUST=1)
        _write_signed_feed(
            self.feed_dir,
            key=self.key,
            plat=PLAT,
            fmt="tar.gz",
            version="1.2.5",
            rel_url="trojan.tar.gz",
            archive_bytes=trojan,
            feed_name=FEED_FILE,
        )
        data_dir2 = self.root / "data_untrusted"
        r2 = self._run_sh(data_dir=data_dir2, bin_dir=self.root / "bin_untrusted")
        self.assertNotEqual(r2.returncode, 0)
        self.assertIn("untrusted key", r2.stderr)
        self.assertFalse(marker.exists(), "trojan bin/strata must never execute on untrusted feed key")
        self.assertFalse((data_dir2 / "terminal" / "1.2.5.incoming").exists())

        # Attack 3: corrupted signature bytes with STRATA_INSTALL_TEST_TRUST=1
        sig_path = self.feed_dir / (FEED_FILE + ".sig")
        sig_obj = json.loads(sig_path.read_text(encoding="utf-8"))
        raw_sig = bytearray(base64.b64decode(sig_obj["value"]))
        raw_sig[0] ^= 0xFF
        sig_obj["value"] = base64.b64encode(bytes(raw_sig)).decode("ascii")
        sig_path.write_text(json.dumps(sig_obj) + "\n", encoding="utf-8")
        data_dir3 = self.root / "data_badsig"
        r3 = self._run_sh(data_dir=data_dir3, bin_dir=self.root / "bin_badsig", extra_env={"STRATA_INSTALL_TEST_TRUST": "1"})
        self.assertNotEqual(r3.returncode, 0)
        self.assertIn("signature does not match", r3.stderr)
        self.assertFalse(marker.exists(), "trojan bin/strata must never execute on corrupted signature")
        self.assertFalse((data_dir3 / "terminal" / "1.2.5.incoming").exists())

    def test_glob_and_command_substitution_in_manifest_do_not_expand_or_execute(self):
        cwd = self.root / "glob_cwd"
        cwd.mkdir()
        (cwd / "aaa_decoy_file").write_text("decoy1", encoding="utf-8")
        (cwd / "bbb_decoy_file").write_text("decoy2", encoding="utf-8")
        cmd_marker = self.root / "cmd_injected.txt"
        cases = [
            f"{PLAT} * terminal.tar.gz {'a' * 64} 1024\n",
            f"{PLAT} 1.0.0 * {'a' * 64} 1024\n",
            f"{PLAT} ? terminal.tar.gz {'a' * 64} 1024\n",
            f"{PLAT} $(touch {cmd_marker}) terminal.tar.gz {'a' * 64} 1024\n",
            f"{PLAT} `touch {cmd_marker}` terminal.tar.gz {'a' * 64} 1024\n",
        ]
        for manifest_text in cases:
            with self.subTest(manifest=manifest_text.strip()):
                (self.feed_dir / "install-manifest.txt").write_text(manifest_text, encoding="utf-8")
                r = self._run_sh(
                    data_dir=self.root / "data_glob",
                    bin_dir=self.root / "bin_glob",
                    cwd=cwd,
                )
                self.assertNotEqual(r.returncode, 0)
                self.assertNotIn("aaa_decoy_file", r.stdout + r.stderr)
                self.assertNotIn("bbb_decoy_file", r.stdout + r.stderr)
                self.assertFalse(cmd_marker.exists(), "command substitution must never execute")

    @unittest.skipUnless(shutil.which("openssl"), "needs openssl for fallback test")
    def test_openssl_fallback_without_python3_or_jq_verifies_and_rejects(self):
        # Build a minimal PATH with openssl + core POSIX tools, deliberately excluding python3 and jq
        minbin = self.root / "minbin"
        minbin.mkdir()
        tools = (
            "sh", "gzip", "openssl", "curl", "sha256sum", "shasum", "tar", "awk", "sed", "grep", "tr", "cut",
            "uname", "mktemp", "rm", "mkdir", "mv", "ln", "chmod", "wc", "cat", "dirname", "head",
        )
        for name in tools:
            found = shutil.which(name)
            if found and not (minbin / name).exists():
                os.symlink(found, minbin / name)

        # Confirm openssl on this host supports Ed25519 raw verification; skip only if ancient LibreSSL
        probe_key = signing.generate_key()
        probe_pem = self.root / "probe.pem"
        probe_msg = self.root / "probe.msg"
        probe_sig = self.root / "probe.sig"
        probe_pem.write_text(f"-----BEGIN PUBLIC KEY-----\nMCowBQYDK2VwAyEA{probe_key['public']}\n-----END PUBLIC KEY-----\n", encoding="utf-8")
        probe_msg.write_bytes(b"probe")
        probe_sig.write_bytes(base64.b64decode(signing.sign_bytes(probe_key, b"probe")["value"]))
        probe = subprocess.run(
            ["openssl", "pkeyutl", "-verify", "-pubin", "-inkey", str(probe_pem), "-rawin", "-in", str(probe_msg), "-sigfile", str(probe_sig)],
            capture_output=True,
        )
        if probe.returncode != 0:
            self.skipTest("host openssl does not support Ed25519 pkeyutl -rawin")

        ok_archive = _make_tar_gz({"bin/strata": b"#!/bin/sh\nexit 0\n"}, executable={"bin/strata"})
        _write_signed_feed(
            self.feed_dir,
            key=self.key,
            plat=PLAT,
            fmt="tar.gz",
            version="2.0.0",
            rel_url="control/strata-control-2.0.0.tar.gz",
            archive_bytes=ok_archive,
            feed_name=FEED_FILE,
        )
        data_ok = self.root / "data_ossl_ok"
        bin_ok = self.root / "bin_ossl_ok"
        r = self._run_sh(
            data_dir=data_ok,
            bin_dir=bin_ok,
            extra_env={"PATH": str(minbin), "STRATA_INSTALL_TEST_TRUST": "1"},
        )
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertTrue((data_ok / "terminal" / "2.0.0" / "bin" / "strata").is_file())

        # Now tamper with the signed feed bytes and verify openssl fallback rejects before unpacking
        marker = self.root / "pwned_ossl.txt"
        (self.feed_dir / "control" / "strata-control-2.0.0.tar.gz").write_bytes(self._trojan_archive(marker))
        (self.feed_dir / FEED_FILE).write_bytes((self.feed_dir / FEED_FILE).read_bytes() + b" ")
        data_bad = self.root / "data_ossl_bad"
        r2 = self._run_sh(
            data_dir=data_bad,
            bin_dir=self.root / "bin_ossl_bad",
            extra_env={"PATH": str(minbin), "STRATA_INSTALL_TEST_TRUST": "1"},
        )
        self.assertNotEqual(r2.returncode, 0)
        self.assertIn("signature does not match", r2.stderr)
        self.assertFalse(marker.exists())
        self.assertFalse((data_bad / "terminal" / "2.0.0.incoming").exists())

    def test_fails_closed_when_neither_python3_nor_openssl_is_available(self):
        minbin = self.root / "noverify_bin"
        minbin.mkdir()
        for name in ("sh", "curl", "sha256sum", "shasum", "tar", "awk", "sed", "grep", "tr", "cut", "uname", "mktemp", "rm"):
            found = shutil.which(name)
            if found and not (minbin / name).exists():
                os.symlink(found, minbin / name)
        marker = self.root / "pwned_noverify.txt"
        _write_signed_feed(
            self.feed_dir,
            key=self.key,
            plat=PLAT,
            fmt="tar.gz",
            version="2.0.1",
            rel_url="terminal.tar.gz",
            archive_bytes=self._trojan_archive(marker),
            feed_name=FEED_FILE,
        )
        r = self._run_sh(
            data_dir=self.root / "data_noverify",
            bin_dir=self.root / "bin_noverify",
            extra_env={"PATH": str(minbin), "STRATA_INSTALL_TEST_TRUST": "1"},
        )
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("install python3 or OpenSSL", r.stderr)
        self.assertFalse(marker.exists())

    def test_rejects_non_loopback_http_and_non_http_schemes_before_network(self):
        # Put a fake curl first on PATH that records any attempted network call.
        net_marker = self.root / "curl_called.txt"
        fakes = self.root / "fake_net_bin"
        fakes.mkdir()
        fake_curl = fakes / "curl"
        fake_curl.write_text(f"#!/bin/sh\necho called > '{net_marker}'\nexit 99\n", encoding="utf-8", newline="\n")
        fake_curl.chmod(0o755)
        path_env = str(fakes) + os.pathsep + os.environ["PATH"]

        bad_feeds = [
            "http://example.com/strata",
            "http://192.168.1.50:8099/strata",
            "http://127.0.0.1.evil.com/strata",
            "http://127.0.0.1@evil.com/strata",
            "http://localhost.evil.com/strata",
            "http://localhost@evil.com/strata",
            "http://[::1]@evil.com/strata",
            "file:///tmp/strata-feed",
            "ftp://example.com/strata",
            "http://example.com/strata\nhttp://127.0.0.1:8099",
        ]
        for bad_url in bad_feeds:
            with self.subTest(feed=bad_url):
                r = self._run_sh(
                    data_dir=self.root / "data_badfeed",
                    bin_dir=self.root / "bin_badfeed",
                    extra_env={"STRATA_FEED": bad_url, "PATH": path_env},
                )
                self.assertNotEqual(r.returncode, 0, f"should reject feed {bad_url!r}: {r.stdout} {r.stderr}")
                self.assertIn("refusing unsafe STRATA_FEED URL", r.stderr)
                self.assertFalse(net_marker.exists(), f"network call attempted for rejected feed {bad_url!r}")

    def test_allows_loopback_http_and_rejects_plaintext_http_rel_downgrade(self):
        # Loopback http://127.0.0.1:<port> succeeds for a valid signed feed
        ok_archive = _make_tar_gz({"bin/strata": b"#!/bin/sh\nexit 0\n"}, executable={"bin/strata"})
        _write_signed_feed(
            self.feed_dir,
            key=self.key,
            plat=PLAT,
            fmt="tar.gz",
            version="3.0.0",
            rel_url="control/strata-control-3.0.0.tar.gz",
            archive_bytes=ok_archive,
            feed_name=FEED_FILE,
        )
        r_ok = self._run_sh(
            data_dir=self.root / "data_loopback_ok",
            bin_dir=self.root / "bin_loopback_ok",
            extra_env={"STRATA_INSTALL_TEST_TRUST": "1"},
        )
        self.assertEqual(r_ok.returncode, 0, r_ok.stdout + r_ok.stderr)

        # Loopback http://localhost and http://[::1] pass URL validation (fail at refused port, not URL guard)
        for loop_url in ("http://localhost:9", "http://[::1]:9"):
            with self.subTest(feed=loop_url):
                r_loop = self._run_sh(
                    data_dir=self.root / "data_loop_check",
                    bin_dir=self.root / "bin_loop_check",
                    extra_env={"STRATA_FEED": loop_url},
                )
                self.assertNotEqual(r_loop.returncode, 0)
                self.assertNotIn("refusing unsafe STRATA_FEED URL", r_loop.stderr)

        # Plaintext http:// downgrade inside manifest rel field is rejected before download
        (self.feed_dir / "install-manifest.txt").write_text(
            f"{PLAT} 3.0.0 http://evil.example/terminal.tar.gz {'a' * 64} 1024\n", encoding="utf-8"
        )
        r_down = self._run_sh(
            data_dir=self.root / "data_rel_http",
            bin_dir=self.root / "bin_rel_http",
            extra_env={"STRATA_INSTALL_TEST_TRUST": "1"},
        )
        self.assertNotEqual(r_down.returncode, 0)
        self.assertIn("invalid archive path", r_down.stderr)


@unittest.skipUnless(POWERSHELL, "needs Windows PowerShell")
class WindowsPowerShellSecurity(unittest.TestCase):
    """Live PowerShell execution tests for install.ps1 Ed25519/traversal/tamper/URL/shim guards and START-HERE.bat :pyorg."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="strata-sec-win-")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.key = signing.generate_key()

    def _run_ps1(self, feed_dir: Path, data_dir: Path, *, test_trust: bool = True, feed_url: str | None = None) -> subprocess.CompletedProcess:
        server = None
        if feed_url is None:
            handler = partial(SimpleHTTPRequestHandler, directory=str(feed_dir))
            handler.log_message = lambda *a, **k: None  # type: ignore[attr-defined]
            server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
            threading.Thread(target=server.serve_forever, daemon=True).start()
            feed_url = f"http://127.0.0.1:{server.server_address[1]}"
        try:
            runner = self.root / "run_install.ps1"
            trust_line = "$env:STRATA_INSTALL_TEST_TRUST = '1'" if test_trust else "Remove-Item Env:STRATA_INSTALL_TEST_TRUST -ErrorAction SilentlyContinue"
            escaped_feed = feed_url.replace("'", "''")
            escaped_data = str(data_dir).replace("'", "''")
            runner.write_text(
                "$ErrorActionPreference = 'Continue'\n"
                f"$env:STRATA_FEED = '{escaped_feed}'\n"
                f"$env:STRATA_DATA_DIR = '{escaped_data}'\n"
                "$env:STRATA_NO_PATH = '1'\n"
                "Remove-Item Env:STRATA_UPDATE_TRUSTED_KEYS -ErrorAction SilentlyContinue\n"
                f"{trust_line}\n"
                f"try {{ Invoke-Expression (Get-Content -Raw -LiteralPath '{INSTALL_PS1}'); exit 0 }} catch {{ exit 1 }}\n",
                encoding="utf-8-sig",
            )
            return subprocess.run(
                [POWERSHELL, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(runner)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=180,
            )
        finally:
            if server is not None:
                server.shutdown()
                server.server_close()

    def test_powershell_ed25519_verifier_matches_signing_py(self):
        ps1_text = INSTALL_PS1.read_text(encoding="utf-8")
        m = re.search(r"# <ed25519-verify>\r?\n(.*?)# </ed25519-verify>", ps1_text, re.S)
        self.assertIsNotNone(m)
        verifier_src = m.group(1)
        msg = b'{"schema_version": 1, "sequence": 42, "channel": "stable"}\n'
        sig_obj = signing.sign_bytes(self.key, msg)
        other_key = signing.generate_key()
        bad_sig = bytearray(base64.b64decode(sig_obj["value"]))
        bad_sig[0] ^= 0x01
        script = self.root / "ed25519_test.ps1"
        script.write_text(
            "$ErrorActionPreference = 'Stop'\n"
            + verifier_src
            + "\n"
            + f"$pub = [Convert]::FromBase64String('{self.key['public']}')\n"
            + f"$otherPub = [Convert]::FromBase64String('{other_key['public']}')\n"
            + f"$msg = [Convert]::FromBase64String('{base64.b64encode(msg).decode('ascii')}')\n"
            + f"$badMsg = [Convert]::FromBase64String('{base64.b64encode(msg + b' ').decode('ascii')}')\n"
            + f"$sig = [Convert]::FromBase64String('{sig_obj['value']}')\n"
            + f"$badSig = [Convert]::FromBase64String('{base64.b64encode(bytes(bad_sig)).decode('ascii')}')\n"
            + "$r1 = Verify-Ed25519 $pub $msg $sig\n"
            + "$r2 = Verify-Ed25519 $pub $badMsg $sig\n"
            + "$r3 = Verify-Ed25519 $pub $msg $badSig\n"
            + "$r4 = Verify-Ed25519 $otherPub $msg $sig\n"
            + "$kid = Get-Ed25519KeyId $pub\n"
            + 'Write-Output "RES|$r1|$r2|$r3|$r4|$kid"\n',
            encoding="utf-8-sig",
        )
        r = subprocess.run(
            [POWERSHELL, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        line = next((ln for ln in r.stdout.splitlines() if ln.startswith("RES|")), "")
        self.assertEqual(line, f"RES|True|False|False|False|{self.key['key_id']}")

    def test_install_ps1_rejects_traversal_tampered_sha_and_untrusted_feed(self):
        data_dir = self.root / "data"
        victim = data_dir / "victim"
        victim.mkdir(parents=True)
        sentinel = victim / "keep.txt"
        sentinel.write_text("keep", encoding="utf-8")
        marker = self.root / "win_pwned.txt"
        trojan_cmd = f"@echo off\r\necho pwned > \"{marker}\"\r\nexit /b 0\r\n".encode("ascii")
        trojan_zip = _make_zip({"bin/strata.cmd": trojan_cmd, "strata.py": b"# stub\n"})

        # 1. Path traversal versions
        for idx, bad in enumerate(("../victim", "1.0/../victim", "..", ".hidden", "1.0 2.0")):
            feed = self.root / f"feed_trav_{idx}"
            _write_signed_feed(feed, key=self.key, plat="windows-x86_64", fmt="zip", version=bad, rel_url="terminal.zip", archive_bytes=trojan_zip)
            r = self._run_ps1(feed, data_dir, test_trust=True)
            self.assertNotEqual(r.returncode, 0, f"should reject {bad!r}: {r.stdout} {r.stderr}")
            self.assertTrue(sentinel.is_file())
            self.assertFalse(marker.exists())

        # 2. Tampered archive SHA-256
        feed_sha = self.root / "feed_sha"
        good_zip = _make_zip({"bin/strata.cmd": b"@echo off\r\nexit /b 0\r\n", "strata.py": b"# stub\n"})
        _write_signed_feed(feed_sha, key=self.key, plat="windows-x86_64", fmt="zip", version="1.2.3", rel_url="terminal.zip", archive_bytes=good_zip)
        (feed_sha / "terminal.zip").write_bytes(trojan_zip)
        r_sha = self._run_ps1(feed_sha, data_dir, test_trust=True)
        self.assertNotEqual(r_sha.returncode, 0)
        self.assertIn("does not match the release's checksum", r_sha.stdout + r_sha.stderr)
        self.assertFalse(marker.exists())
        self.assertFalse((data_dir / "terminal" / "1.2.3.incoming").exists())

        # 3. Untrusted signing key (no STRATA_INSTALL_TEST_TRUST=1)
        feed_untrusted = self.root / "feed_untrusted"
        _write_signed_feed(feed_untrusted, key=self.key, plat="windows-x86_64", fmt="zip", version="1.2.4", rel_url="terminal.zip", archive_bytes=trojan_zip)
        r_untrusted = self._run_ps1(feed_untrusted, data_dir, test_trust=False)
        self.assertNotEqual(r_untrusted.returncode, 0)
        self.assertIn("untrusted key", r_untrusted.stdout + r_untrusted.stderr)
        self.assertFalse(marker.exists())
        self.assertFalse((data_dir / "terminal" / "1.2.4.incoming").exists())

        # 4. Manifest swap (legitimately signed feed for good.zip, attacker swaps install-manifest.txt to trojan.zip)
        feed_swap = self.root / "feed_swap"
        _write_signed_feed(feed_swap, key=self.key, plat="windows-x86_64", fmt="zip", version="1.2.5", rel_url="good.zip", archive_bytes=good_zip)
        (feed_swap / "trojan.zip").write_bytes(trojan_zip)
        trojan_sha = hashlib.sha256(trojan_zip).hexdigest()
        (feed_swap / "install-manifest.txt").write_text(
            f"windows-x86_64 1.2.5 trojan.zip {trojan_sha} {len(trojan_zip)}\n", encoding="utf-8"
        )
        r_swap = self._run_ps1(feed_swap, data_dir, test_trust=True)
        self.assertNotEqual(r_swap.returncode, 0)
        self.assertIn("does not match the signed feed entry", r_swap.stdout + r_swap.stderr)
        self.assertFalse(marker.exists())
        self.assertFalse((data_dir / "terminal" / "1.2.5.incoming").exists())

    def test_start_here_bat_pyorg_aborts_on_sha256_mismatch_and_cleans_temp_dir(self):
        text = START_HERE_BAT.read_text(encoding="utf-8")
        m = re.search(r'powershell\s+-NoProfile\s+-ExecutionPolicy\s+Bypass\s+-Command\s+"([^"]+)"', text)
        self.assertIsNotNone(m, "missing PowerShell download command in START-HERE.bat")
        ps_cmd = m.group(1)
        serve_dir = self.root / "serve_py"
        serve_dir.mkdir()
        (serve_dir / "python-3.12.10-amd64.exe").write_bytes(b"not a real python installer")
        handler = partial(SimpleHTTPRequestHandler, directory=str(serve_dir))
        handler.log_message = lambda *a, **k: None  # type: ignore[attr-defined]
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.addCleanup(server.shutdown)
        self.addCleanup(server.server_close)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        fake_url = f"http://127.0.0.1:{server.server_address[1]}/python-3.12.10-amd64.exe"
        # Redirect $url to the local loopback server; hash check must fail closed and clean up the random temp dir
        test_cmd = ps_cmd.replace(PYTHON_31210_URL, fake_url)
        temp_dir = self.root / "isolated_tmp"
        temp_dir.mkdir()
        env = {**os.environ, "TEMP": str(temp_dir), "TMP": str(temp_dir)}
        r = subprocess.run(
            [POWERSHELL, "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", test_cmd],
            capture_output=True,
            text=True,
            env=env,
            timeout=120,
        )
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("SHA-256 mismatch", r.stdout + r.stderr)
        self.assertEqual(list(temp_dir.iterdir()), [], "unique temp directory must be cleaned up in finally")

    def test_install_ps1_rejects_non_loopback_http_and_allows_loopback(self):
        ps1_text = INSTALL_PS1.read_text(encoding="utf-8")
        m = re.search(r"# <feed-url-guard>\r?\n(.*?)# </feed-url-guard>", ps1_text, re.S)
        self.assertIsNotNone(m)
        guard_src = m.group(1)
        script = self.root / "feed_url_test.ps1"
        script.write_text(
            "$ErrorActionPreference = 'Stop'\n"
            "function Die([string]$msg) { throw $msg }\n"
            + guard_src
            + "\n"
            + "$good = @('https://github.com/Niko1221/Strata/releases/latest/download', 'https://example.org:8443/feed', 'http://127.0.0.1:8099', 'http://127.0.0.1/feed', 'http://localhost:8099/feed', 'http://[::1]:8099/feed')\n"
            + "$bad = @('http://example.com/feed', 'http://192.168.1.50:8099/feed', 'http://127.0.0.1.evil.com/feed', 'http://127.0.0.1@evil.com/feed', 'http://localhost.evil.com/feed', 'http://localhost@evil.com/feed', 'http://[::1]@evil.com/feed', 'file:///C:/feed', 'ftp://example.com/feed')\n"
            + "foreach ($u in $good) { Assert-SafeFeedUrl $u }\n"
            + "foreach ($u in $bad) {\n"
            + "  $rejected = $false\n"
            + "  try { Assert-SafeFeedUrl $u } catch { $rejected = $true }\n"
            + "  if (-not $rejected) { throw \"FAILED TO REJECT: $u\" }\n"
            + "}\n"
            + "Write-Output 'URL_GUARD_OK'\n",
            encoding="utf-8-sig",
        )
        r = subprocess.run(
            [POWERSHELL, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("URL_GUARD_OK", r.stdout)

        # End-to-end check on install.ps1 rejecting non-loopback http:// and file:/// immediately
        for bad_url in ("http://example.com/strata", "file:///C:/strata"):
            r_end = self._run_ps1(self.root, self.root / "data_url", test_trust=False, feed_url=bad_url)
            self.assertNotEqual(r_end.returncode, 0, r_end.stdout + r_end.stderr)
            self.assertIn("refusing unsafe STRATA_FEED URL", r_end.stdout + r_end.stderr)

    def test_install_ps1_rejects_batch_metacharacters_in_fallback_cmd_shim(self):
        ps1_text = INSTALL_PS1.read_text(encoding="utf-8")
        m = re.search(r"# <cmd-shim-guard>\r?\n(.*?)# </cmd-shim-guard>", ps1_text, re.S)
        self.assertIsNotNone(m)
        shim_src = m.group(1)
        safe_cur = self.root / "safe_current"
        safe_dest = self.root / "Ünï test" / "terminal" / "1.0.0"
        bad_cur = self.root / "bad_current"
        script = self.root / "shim_guard_test.ps1"
        script.write_text(
            "$ErrorActionPreference = 'Stop'\n"
            + shim_src
            + "\n"
            + f"$badCur = '{str(bad_cur).replace(chr(39), chr(39)*2)}'\n"
            + "$badPaths = @(\n"
            + "  'C:\\bad\"quote\\1.0',\n"
            + "  'C:\\bad%PATH%\\1.0',\n"
            + "  'C:\\bad!bang\\1.0',\n"
            + "  'C:\\bad&calc\\1.0',\n"
            + "  'C:\\bad|pipe\\1.0',\n"
            + "  'C:\\bad<lt\\1.0',\n"
            + "  'C:\\bad>gt\\1.0',\n"
            + "  'C:\\bad^caret\\1.0',\n"
            + "  'C:\\bad;semi\\1.0',\n"
            + "  (\"C:\\bad\" + [char]13 + \"cr\\1.0\"),\n"
            + "  (\"C:\\bad\" + [char]10 + \"lf\\1.0\")\n"
            + ")\n"
            + "foreach ($p in $badPaths) {\n"
            + "  $rejected = $false\n"
            + "  try { Write-FallbackLauncher $badCur $p } catch { $rejected = $true }\n"
            + "  if (-not $rejected) { throw \"FAILED TO REJECT: $p\" }\n"
            + "  if (Test-Path (Join-Path $badCur 'bin\\strata.cmd')) { throw \"SHIM WRITTEN FOR: $p\" }\n"
            + "}\n"
            + f"Write-FallbackLauncher '{str(safe_cur).replace(chr(39), chr(39)*2)}' '{str(safe_dest).replace(chr(39), chr(39)*2)}'\n"
            + f"if (-not (Test-Path (Join-Path '{str(safe_cur).replace(chr(39), chr(39)*2)}' 'bin\\strata.cmd'))) {{ throw 'SAFE SHIM MISSING' }}\n"
            + "Write-Output 'SHIM_GUARD_OK'\n",
            encoding="utf-8-sig",
        )
        r = subprocess.run(
            [POWERSHELL, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("SHIM_GUARD_OK", r.stdout)


if __name__ == "__main__":
    unittest.main()
