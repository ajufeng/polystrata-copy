"""serve/test_security.py - the Host check (DNS rebinding) and the Origin check for requests without an API key,
against the mock engine (no GPU, no pack).

    python -m unittest serve.test_security -v
"""
from __future__ import annotations

import contextlib
import errno
import http.client
import http.server
import io
import json
import os
import socket
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import server as serve_server  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import (ByteTokenizer, MockEngine, Server, Service, Vision, allowed_hosts_of, host_allowed,  # noqa: E402
                          host_name, host_names_for, origin_allowed, serve)

ROOT = Path(__file__).resolve().parents[1]
LOCAL = {"localhost", "127.0.0.1", "::1"}


class HostNames(unittest.TestCase):
    def test_host_name(self):
        self.assertEqual(host_name("Example.COM:8080"), "example.com")
        self.assertEqual(host_name("localhost"), "localhost")
        self.assertEqual(host_name("[::1]:8095"), "::1")
        self.assertEqual(host_name("[::1]"), "::1")
        self.assertEqual(host_name("strata.example.com."), "strata.example.com")
        for bad in ("", "a:b", "[::1", "[::1]x", "a b", "evil.com/x"):
            self.assertEqual(host_name(bad), "", bad)

    def test_allowed_hosts_of(self):
        self.assertEqual(allowed_hosts_of(None), [])
        self.assertEqual(allowed_hosts_of("Strata.Example.com"), ["strata.example.com"])
        self.assertEqual(allowed_hosts_of(["https://a.example.com:8443/x", ".example.org", "*"], "box, nas.lan "),
                         ["a.example.com", ".example.org", "*", "box", "nas.lan"])
        for bad in (["bad name"], 5, [3], "http://"):
            with self.assertRaises(ValueError):
                allowed_hosts_of(bad)

    def test_names_from_the_bind_address(self):
        with mock.patch("serve.server.lan_addresses", return_value=["192.168.1.20"]):
            self.assertEqual(host_names_for("127.0.0.1"), LOCAL)                 # this PC only: nothing else
            self.assertEqual(host_names_for("localhost"), LOCAL)
            names = host_names_for("0.0.0.0")                                    # other devices too
            self.assertIn(socket.gethostname().lower(), names)
            self.assertIn(socket.gethostname().lower() + ".local", names)
            self.assertIn("192.168.1.20", names)
            self.assertIn("10.0.0.7", host_names_for("10.0.0.7"))
            names = host_names_for("127.0.0.1", ["strata.example.com", "*"], ["https://chat.example.net"])
            self.assertTrue({"strata.example.com", "chat.example.net"} <= names)
            self.assertNotIn("*", names)


class ListenAddress(unittest.TestCase):
    def test_bind_does_not_look_up_a_host_name(self):
        """http.server's own server_bind asks socket.getfqdn for the address: on a Mac whose reverse lookup stalls (GitHub's macOS runner:
        35 s for the first lookup of every new process) a start listened that much later. No network answer may delay a start."""
        with mock.patch.object(socket, "getfqdn", side_effect=AssertionError("server_bind looked up a host name")), \
                mock.patch.object(socket, "gethostbyaddr", side_effect=AssertionError("server_bind looked up a host name")):
            with Server(("127.0.0.1", 0), BaseHTTPRequestHandler) as s:
                self.assertNotEqual(s.server_address[1], 0)

    def test_bind_sets_server_name_to_the_address_and_server_port(self):
        # (http.server set server_name to the looked-up name, "localhost" for 127.0.0.1; no PolyStrata code reads it)
        with Server(("127.0.0.1", 0), BaseHTTPRequestHandler) as s:
            self.assertEqual((s.server_name, s.server_port), ("127.0.0.1", s.server_address[1]))
            self.assertGreater(s.server_port, 0)

    def test_ipv4_address_family(self):
        with Server(("127.0.0.1", 0), BaseHTTPRequestHandler, bind_and_activate=False) as s:
            self.assertEqual(s.address_family, socket.AF_INET)

    @unittest.skipUnless(socket.has_ipv6, "IPv6 is not available")
    def test_ipv6_loopback(self):
        for host in ("::1", "2001:db8::7"):
            try:
                with Server((host, 0), BaseHTTPRequestHandler, bind_and_activate=False) as s:
                    self.assertEqual(s.address_family, socket.AF_INET6)
            except OSError as e:
                self.skipTest(f"IPv6 socket is not available: {e}")
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "</think>\n\nok", max_context=4096), tok,
                      ChatTemplate(ROOT / "serve/chat_template.jinja"))
        try:
            httpd = serve(svc, host="::", port=0)
        except OSError as e:
            self.skipTest(f"IPv6 loopback is not available: {e}")
        try:
            self.assertEqual(httpd.address_family, socket.AF_INET6)
            c = http.client.HTTPConnection("::1", httpd.server_address[1], timeout=10)
            try:
                try:
                    c.connect()
                except OSError as e:
                    # a box whose loopback has no ::1 (IPv6 off for lo: Boston) can listen on :: but not reach ::1
                    if e.errno in (errno.EADDRNOTAVAIL, errno.ENETUNREACH, errno.EAFNOSUPPORT):
                        self.skipTest(f"no IPv6 loopback address (::1) on this computer: {e}")
                    raise
                c.request("GET", "/health")
                r = c.getresponse()
                self.assertEqual(r.status, 200)
                r.read()
            finally:
                c.close()
        finally:
            httpd.shutdown()
            httpd.server_close()


class HostCheck(unittest.TestCase):
    def test_accepted(self):
        for host in ("localhost:8095", "LOCALHOST", "127.0.0.1:1", "[::1]:8095", "192.168.1.20:8095", "[fe80::1]",
                     "app.localhost:8095", None, "", "box:8095", "a.example.org", "example.org:443"):
            self.assertTrue(host_allowed(host, LOCAL | {"box", ".example.org"}), host)

    def test_refused(self):
        # a rebinding page sends its own name; lookalikes of allowed names stay out
        for host in ("evil.example.com", "evil.example.com:8095", "localhost.evil.com", "127.0.0.1.nip.io",
                     "box.evil.com", "xexample.org", "bad host", "a:b:c:d:e:f:g:h:i"):
            self.assertFalse(host_allowed(host, LOCAL | {"box", ".example.org"}), host)

    def test_any_host(self):
        self.assertTrue(host_allowed("evil.example.com", LOCAL, any_host=True))


class OriginCheck(unittest.TestCase):
    def test_accepted(self):
        names = LOCAL | {"box"}
        self.assertTrue(origin_allowed("http://127.0.0.1:8095", "127.0.0.1:8095", names))      # PolyStrata's own page
        self.assertTrue(origin_allowed("http://192.168.1.20:8095", "192.168.1.20:8095", names))  # ... by LAN IP
        self.assertTrue(origin_allowed("http://localhost:3000", "127.0.0.1:8095", names))      # a local app
        self.assertTrue(origin_allowed("http://[::1]:3000/", "127.0.0.1:8095", names))
        self.assertTrue(origin_allowed("https://box", "127.0.0.1:8095", names))
        self.assertTrue(origin_allowed("https://chat.example.com", "x", names, ["https://chat.example.com"]))
        self.assertTrue(origin_allowed("https://any.example.com", "x", names, ["*"]))           # cors_origins ["*"]
        # browser extensions and desktop apps: no web site can send another scheme than http(s) (or "null")
        for origin in ("chrome-extension://abcdef", "moz-extension://1234-5678", "app://."):
            self.assertTrue(origin_allowed(origin, "127.0.0.1:8095", names), origin)

    def test_refused(self):
        names = LOCAL | {"box"}
        for origin in ("http://evil.example.com", "http://1.2.3.4", "http://192.168.1.99:8095", "null", "",
                       "http://localhost.evil.com", "https://box.evil.com", "://x"):
            self.assertFalse(origin_allowed(origin, "127.0.0.1:8095", names, ["https://chat.example.com"]), origin)


class OverHttp(unittest.TestCase):
    """The checks in the running server, as a browser and as curl/the SDKs send their requests."""

    def setUp(self):
        tok = ByteTokenizer()
        self.svc = Service(MockEngine(tok, "</think>\n\nok", max_context=4096), tok,
                           ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.httpd = None

    def start(self, **attrs):
        for k, v in attrs.items():
            setattr(self.svc, k, v)
        self.httpd = serve(self.svc, port=0)
        self.port = self.httpd.server_address[1]

    def tearDown(self):
        if self.httpd:
            self.httpd.shutdown()
            self.httpd.server_close()

    def req(self, method, path, body=None, headers=None, host=None):
        """(status, JSON, what the server printed); `host` replaces the Host header http.client sends."""
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        h = dict(headers or {})
        if host is not None:
            h["Host"] = host
        data = body if isinstance(body, (bytes, type(None))) else json.dumps(body).encode()
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                c.request(method, path, body=data, headers=h)
                r = c.getresponse()
                raw = r.read()
            return r.status, json.loads(raw) if raw[:1] in (b"{", b"[") else raw, out.getvalue()
        finally:
            c.close()

    def chat_body(self):
        return {"model": "m", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 64}

    # --- Host
    def test_rebinding_name_is_refused_everywhere(self):
        self.start()
        for method, path in (("GET", "/status"), ("GET", "/metrics"), ("GET", "/"), ("GET", "/health"),
                             ("POST", "/settings"), ("POST", "/v1/chat/completions"), ("OPTIONS", "/v1/models")):
            code, body, log = self.req(method, path, {} if method == "POST" else None,
                                       {"Content-Type": "application/json"}, host=f"evil.example.com:{self.port}")
            self.assertEqual(code, 403, path)
            if method != "OPTIONS":
                self.assertIn("allowed_hosts", body["error"]["message"])
            self.assertEqual(log.count("\n"), 1, path)                          # one log line each
            self.assertIn("evil.example.com", log)

    def test_local_names_and_ips_pass(self):
        self.start()
        for host in (f"127.0.0.1:{self.port}", f"localhost:{self.port}", f"[::1]:{self.port}",
                     f"192.168.1.20:{self.port}"):
            self.assertEqual(self.req("GET", "/status", host=host)[0], 200, host)

    def test_no_host_header_passes(self):
        self.start()
        with socket.create_connection(("127.0.0.1", self.port), timeout=10) as s:      # an HTTP/1.0 client
            s.sendall(b"GET /health HTTP/1.0\r\n\r\n")
            raw = b""
            while chunk := s.recv(65536):
                raw += chunk
        self.assertTrue(raw.startswith(b"HTTP/1.0 200"), raw[:40])

    def test_allowed_hosts_and_wildcard(self):
        self.start(allowed_hosts=["strata.example.com", ".home.arpa"])
        self.assertEqual(self.req("GET", "/status", host="strata.example.com")[0], 200)
        self.assertEqual(self.req("GET", "/status", host="nas.home.arpa:8095")[0], 200)
        self.assertEqual(self.req("GET", "/status", host="evil.example.com")[0], 403)
        self.svc.allowed_hosts = ["*"]
        self.assertEqual(self.req("GET", "/status", host="evil.example.com")[0], 200)

    def test_refusal_names_both_ways_out(self):
        self.start()
        message = self.req("GET", "/status", host="evil.example.com")[1]["error"]["message"]
        self.assertIn("allowed_hosts", message)
        self.assertIn("api_key", message)

    def test_with_a_key_the_host_check_is_off(self):
        # a rebinding page cannot authenticate; tunnels and proxies that pass their own name on keep working
        self.start(api_key="s3cret")
        tunnel = "random-words.trycloudflare.com"
        self.assertEqual(self.req("GET", "/status", host=tunnel)[0], 401)
        self.assertEqual(self.req("GET", "/status", headers={"Authorization": "Bearer s3cret"}, host=tunnel)[0], 200)
        self.assertEqual(self.req("GET", "/health", host=tunnel)[0], 200)
        code, _, log = self.req("POST", "/v1/chat/completions", self.chat_body(),
                                {"Content-Type": "application/json", "Authorization": "Bearer s3cret"}, host=tunnel)
        self.assertEqual(code, 200)
        self.assertNotIn("refused", log)

    def test_a_trusted_origin_s_host_is_allowed(self):
        self.start(trusted_origins=["https://strata.example.com"])
        self.assertEqual(self.req("GET", "/status", host="strata.example.com")[0], 200)

    # --- Origin on /v1 without an API key
    def test_curl_and_sdks_without_origin(self):
        self.start()
        for ctype in ("application/json", "text/plain", None):              # curl -d sends a form type
            code, body, _ = self.req("POST", "/v1/chat/completions", self.chat_body(),
                                     {"Content-Type": ctype} if ctype else {})
            self.assertEqual(code, 200, ctype)
            self.assertEqual(body["choices"][0]["message"]["content"], "ok")

    def test_cross_site_page_is_refused(self):
        self.start()
        for path in ("/v1/chat/completions", "/v1/messages", "/v1/messages/count_tokens"):
            for ctype in ("text/plain", "application/json"):
                code, body, log = self.req("POST", path, self.chat_body(),
                                           {"Content-Type": ctype, "Origin": "http://evil.example.com"})
                self.assertEqual(code, 403, (path, ctype))
                self.assertIn("api_key", body["error"]["message"])
                self.assertIn("evil.example.com", log)
        self.assertEqual(self.req("POST", "/v1/chat/completions", self.chat_body(),
                                  {"Content-Type": "text/plain", "Origin": "null"})[0], 403)

    def test_own_and_local_pages_pass(self):
        self.start()
        json_type = {"Content-Type": "application/json"}
        for origin in (f"http://127.0.0.1:{self.port}", "http://localhost:3000", "chrome-extension://abcdef"):
            self.assertEqual(self.req("POST", "/v1/chat/completions", self.chat_body(),
                                      {**json_type, "Origin": origin})[0], 200, origin)
        # a browser page sends JSON; text/plain from a page is the cross-site "simple request" shape
        self.assertEqual(self.req("POST", "/v1/chat/completions", self.chat_body(),
                                  {"Content-Type": "text/plain", "Origin": f"http://127.0.0.1:{self.port}"})[0], 415)

    def test_configured_origins_pass(self):
        self.start(cors_origins=["https://chat.example.com"], trusted_origins=["https://strata.example.com"],
                   allowed_hosts=["webui.lan"])
        for origin in ("https://chat.example.com", "https://strata.example.com", "http://webui.lan:3000"):
            self.assertEqual(self.req("POST", "/v1/chat/completions", self.chat_body(),
                                      {"Content-Type": "application/json", "Origin": origin})[0], 200, origin)

    def test_with_a_key_the_key_decides(self):
        self.start(api_key="s3cret")
        headers = {"Content-Type": "text/plain", "Origin": "http://evil.example.com"}
        self.assertEqual(self.req("POST", "/v1/chat/completions", self.chat_body(), headers)[0], 401)
        self.assertEqual(self.req("POST", "/v1/chat/completions", self.chat_body(),
                                  {**headers, "Authorization": "Bearer s3cret"})[0], 200)

    def test_terminal_telemetry_requires_the_existing_key(self):
        self.start(api_key="s3cret")
        self.assertEqual(self.req("GET", "/v1/telemetry")[0], 401)
        code, body, _ = self.req("GET", "/v1/telemetry", headers={"Authorization": "Bearer s3cret"})
        self.assertEqual(code, 200)
        self.assertEqual(body["schema_version"], 1)
        self.assertNotIn("input", json.dumps(body))

    def test_read_only_telemetry_key_does_not_authorize_inference_or_management(self):
        self.start(api_key="inference-secret", telemetry_key="read-secret")
        header = {"Authorization": "Bearer read-secret"}
        self.assertEqual(self.req("GET", "/v1/telemetry", headers=header)[0], 200)
        self.assertEqual(self.req("GET", "/metrics", headers=header)[0], 401)
        self.assertEqual(self.req("GET", "/v1/models", headers=header)[0], 401)
        self.assertEqual(self.req("POST", "/v1/chat/completions", self.chat_body(),
                                  {**header, "Content-Type": "application/json"})[0], 401)
        self.assertEqual(self.req("POST", "/unload", {},
                                  {**header, "Content-Type": "application/json"})[0], 401)

    def test_read_only_key_gets_bounded_redacted_request_activity(self):
        self.start(api_key="inference-secret", telemetry_key="read-secret")
        prompt = "DO_NOT_LEAK_PROMPT_ACTIVITY"
        request = {**self.chat_body(), "messages": [{"role": "user", "content": prompt}]}
        self.assertEqual(self.req("POST", "/v1/chat/completions", request,
                                  {"Authorization": "Bearer inference-secret",
                                   "Content-Type": "application/json"})[0], 200)
        code, body, _ = self.req("GET", "/v1/telemetry",
                                 headers={"Authorization": "Bearer read-secret"})
        self.assertEqual(code, 200)
        activity = body["activity"]
        self.assertEqual(activity["last_seq"], len(activity["events"]))
        self.assertLessEqual(len(activity["events"]), 32)
        self.assertEqual(activity["events"][0]["event"], "queued")
        self.assertEqual(activity["events"][-1]["event"], "finished")
        self.assertEqual([e["seq"] for e in activity["events"]],
                         list(range(1, activity["last_seq"] + 1)))
        self.assertEqual(len({e["request_id"] for e in activity["events"]}), 1)
        serialized = json.dumps(activity)
        for secret in (prompt, "inference-secret", "read-secret", "</think>"):
            self.assertNotIn(secret, serialized)
        with self.svc.status_lock:
            for i in range(140):
                self.svc._terminal_event_locked(f"{i:012x}", "queued")
        bounded = self.req("GET", "/v1/telemetry",
                           headers={"Authorization": "Bearer read-secret"})[1]["activity"]
        self.assertEqual(len(self.svc.terminal_events), 128)
        self.assertEqual(len(bounded["events"]), 32)
        self.assertEqual(bounded["events"][-1]["seq"], bounded["last_seq"])

    # --- /unload and /load
    def test_control_body_arrives_before_the_operation_and_reply(self):
        self.start()
        for body, expected in ((b"{}", 200), (b"{", 400)):
            c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
            try:
                with mock.patch.object(self.svc, "unload", return_value="unloaded") as unload:
                    c.putrequest("POST", "/unload")
                    c.putheader("Content-Type", "application/json")
                    c.putheader("Content-Length", "2")
                    c.endheaders()
                    c.sock.settimeout(0.1)
                    with self.assertRaises(socket.timeout):
                        c.sock.recv(1)
                    unload.assert_not_called()
                    c.sock.settimeout(5)
                    c.send(body)
                    if len(body) < 2:
                        c.sock.shutdown(socket.SHUT_WR)
                    r = c.getresponse()
                    self.assertEqual(r.status, expected)
                    r.read()
                    self.assertEqual(unload.call_count, int(expected == 200))
            finally:
                c.close()

    def test_unload_and_load_need_json_from_the_own_page(self):
        self.start()
        form = {"Content-Type": "application/x-www-form-urlencoded"}
        for path in ("/unload", "/load"):
            self.assertEqual(self.req("POST", path, b"a=1", form)[0], 415, path)
            self.assertEqual(self.req("POST", path, b"", {})[0], 415, path)
            self.assertEqual(self.req("POST", path, {}, {"Content-Type": "application/json",
                                                         "Origin": "http://evil.example.com"})[0], 403, path)
        self.assertEqual(self.req("POST", "/unload", {}, {"Content-Type": "application/json"})[0], 200)
        self.assertEqual(self.req("POST", "/load", {}, {"Content-Type": "application/json",
                                                        "Origin": f"http://127.0.0.1:{self.port}"})[0], 200)

    # --- /slots/0?action=save|restore (session files)
    def test_slots_need_json_from_the_own_page(self):
        self.start()
        body = {"filename": "a.bin"}
        for action in ("save", "restore"):
            path = f"/slots/0?action={action}"
            self.assertEqual(self.req("POST", path, b"filename=a.bin",
                                      {"Content-Type": "application/x-www-form-urlencoded"})[0], 415, path)
            self.assertEqual(self.req("POST", path, body, {"Content-Type": "text/plain"})[0], 415, path)
            for origin in ("http://evil.example.com", "null"):
                self.assertEqual(self.req("POST", path, body, {"Content-Type": "application/json",
                                                               "Origin": origin})[0], 403, (path, origin))
            # JSON without an Origin (curl, scripts) or from the own page reaches the slot API: off here, so 501
            self.assertEqual(self.req("POST", path, body, {"Content-Type": "application/json"})[0], 501, path)
            self.assertEqual(self.req("POST", path, body, {"Content-Type": "application/json",
                                                           "Origin": f"http://127.0.0.1:{self.port}"})[0], 501, path)
        self.assertEqual(self.req("POST", "/slots/0?action=save", body, {"Content-Type": "application/json"},
                                  host="rebind.example.com")[0], 403)

    # --- POST /api/cvec CSRF guard (WHI-1927 / A1-04)
    def test_cvec_needs_json_from_the_own_page(self):
        self.start()
        cleared = []
        self.svc.engine._clear_recent_seqs = lambda: cleared.append(True)
        old_state = dict(serve_server.CVEC_STATE)
        try:
            serve_server.CVEC_STATE["loaded"] = True
            serve_server.CVEC_STATE["enabled"] = True
            # Non-JSON simple-request content types (cross-site form POST) -> 415 without mutating state
            for ctype in ("application/x-www-form-urlencoded", "text/plain", None):
                hdrs = {"Content-Type": ctype} if ctype else {}
                code, _, _ = self.req("POST", "/api/cvec", b'{"on":false}', hdrs)
                self.assertEqual(code, 415, ctype)
                self.assertTrue(serve_server.CVEC_STATE["enabled"], ctype)
                self.assertEqual(cleared, [], ctype)
            # Cross-origin JSON requests -> 403 without mutating state
            for origin in ("http://evil.example.com", "https://attacker.test", "null"):
                code, _, _ = self.req("POST", "/api/cvec", {"on": False},
                                      {"Content-Type": "application/json", "Origin": origin})
                self.assertEqual(code, 403, origin)
                self.assertTrue(serve_server.CVEC_STATE["enabled"], origin)
                self.assertEqual(cleared, [], origin)
            # Even when no control vector is loaded, foreign/non-JSON POST is blocked before touching CVEC_STATE
            serve_server.CVEC_STATE["loaded"] = False
            self.assertEqual(self.req("POST", "/api/cvec", {"on": False},
                                      {"Content-Type": "application/json", "Origin": "http://evil.example.com"})[0], 403)
            self.assertEqual(self.req("POST", "/api/cvec", b"on=false",
                                      {"Content-Type": "application/x-www-form-urlencoded"})[0], 415)
            # Legitimate same-origin, trusted-origin, and non-browser JSON requests succeed
            serve_server.CVEC_STATE["loaded"] = True
            serve_server.CVEC_STATE["enabled"] = True
            self.svc.trusted_origins = ["https://app.example.com"]
            code, body, _ = self.req("POST", "/api/cvec", {"on": False},
                                     {"Content-Type": "application/json", "Origin": f"http://127.0.0.1:{self.port}"})
            self.assertEqual((code, body), (200, {"loaded": True, "enabled": False}))
            self.assertFalse(serve_server.CVEC_STATE["enabled"])
            self.assertEqual(len(cleared), 1)
            code, body, _ = self.req("POST", "/api/cvec", {"on": True},
                                     {"Content-Type": "application/json", "Origin": "https://app.example.com"})
            self.assertEqual((code, body), (200, {"loaded": True, "enabled": True}))
            self.assertTrue(serve_server.CVEC_STATE["enabled"])
            self.assertEqual(len(cleared), 2)
            code, body, _ = self.req("POST", "/api/cvec", {"on": False}, {"Content-Type": "application/json"})
            self.assertEqual((code, body), (200, {"loaded": True, "enabled": False}))
            self.assertEqual(len(cleared), 3)
        finally:
            serve_server.CVEC_STATE.clear()
            serve_server.CVEC_STATE.update(old_state)

    # --- Local image path default-deny & allowlist over HTTP API (WHI-1927 / A1-03)
    def test_local_image_paths_blocked_by_default_for_non_browser_clients(self):
        self.start()
        with tempfile.TemporaryDirectory() as d:
            existing = Path(d) / "secret.png"
            existing.write_bytes(b"\x89PNG\r\n\x1a\n")
            missing = Path(d) / "does_not_exist.png"
            routes = [
                ("/v1/chat/completions", lambda src: {
                    "model": "m", "max_tokens": 8,
                    "messages": [{"role": "user", "content": [
                        {"type": "text", "text": "describe"},
                        {"type": "image_url", "image_url": {"url": src}},
                    ]}],
                }),
                ("/v1/messages", lambda src: {
                    "model": "m", "max_tokens": 8,
                    "messages": [{"role": "user", "content": [
                        {"type": "text", "text": "describe"},
                        {"type": "image", "source": {"type": "url", "url": src}},
                    ]}],
                }),
                ("/v1/responses", lambda src: {
                    "model": "m",
                    "input": [{"role": "user", "content": [
                        {"type": "input_text", "text": "describe"},
                        {"type": "input_image", "image_url": src},
                    ]}],
                }),
            ]
            with mock.patch.object(Vision, "load", side_effect=AssertionError("Vision.load must not be called")):
                for path, make_body in routes:
                    # No Origin header (curl / non-browser client): existing and missing paths yield identical 400
                    c1, b1, _ = self.req("POST", path, make_body(str(existing)), {"Content-Type": "application/json"})
                    c2, b2, _ = self.req("POST", path, make_body(str(missing)), {"Content-Type": "application/json"})
                    c3, b3, _ = self.req("POST", path, make_body("file://" + str(existing)),
                                         {"Content-Type": "application/json"})
                    self.assertEqual((c1, c2, c3), (400, 400, 400), path)
                    self.assertEqual(b1["error"]["message"], b2["error"]["message"], path)
                    self.assertEqual(b1["error"]["message"], b3["error"]["message"], path)
                    self.assertIn("disabled", b1["error"]["message"])

    def test_local_image_allowlist_enforces_directory_and_size_bounds(self):
        class RecordingVision:
            def __init__(self, workdir):
                self.dir = Path(workdir)
                self.max_size = None
                self.loaded = []

            def encode(self, source):
                raw = source if isinstance(source, bytes) else Vision.load(source)
                self.loaded.append(raw)
                out = self.dir / "emb.sve"
                out.write_bytes(b"emb")
                return out, 1

        with tempfile.TemporaryDirectory() as allowed_dir, tempfile.TemporaryDirectory() as outside_dir, \
                tempfile.TemporaryDirectory() as vdir:
            vision = RecordingVision(vdir)
            self.start(vision=vision, image_dirs=[Path(allowed_dir)], cors_origins=["*"])
            ok_file = Path(allowed_dir) / "ok.png"
            ok_file.write_bytes(b"small-image")
            big_file = Path(allowed_dir) / "big.png"
            big_file.write_bytes(b"x" * 2048)
            outside_existing = Path(outside_dir) / "secret.png"
            outside_existing.write_bytes(b"top-secret")
            outside_missing = Path(outside_dir) / "missing.png"

            def body(src):
                return {"model": "m", "max_tokens": 8, "messages": [{"role": "user", "content": [
                    {"type": "text", "text": "what"}, {"type": "image_url", "image_url": {"url": src}}]}]}

            # Allowed regular file works for non-browser caller
            code, _, _ = self.req("POST", "/v1/chat/completions", body(str(ok_file)),
                                  {"Content-Type": "application/json"})
            self.assertEqual(code, 200)
            self.assertEqual(vision.loaded, [b"small-image"])

            # Foreign origin is still rejected even for a file inside image_dirs
            code, b, _ = self.req("POST", "/v1/chat/completions", body(str(ok_file)),
                                  {"Content-Type": "application/json", "Origin": "https://evil.example.com"})
            self.assertEqual(code, 400)
            self.assertIn("another origin", b["error"]["message"])

            # Paths outside allowlist produce identical 400 error for existing vs missing (no existence oracle)
            c1, b1, _ = self.req("POST", "/v1/chat/completions", body(str(outside_existing)),
                                 {"Content-Type": "application/json"})
            c2, b2, _ = self.req("POST", "/v1/chat/completions", body(str(outside_missing)),
                                 {"Content-Type": "application/json"})
            self.assertEqual((c1, c2), (400, 400))
            self.assertEqual(b1["error"]["message"], b2["error"]["message"])

            # Symlinks inside allowlist (pointing outside or inside) are rejected
            if hasattr(os, "symlink"):
                esc_link = Path(allowed_dir) / "escape.png"
                in_link = Path(allowed_dir) / "alias.png"
                try:
                    os.symlink(outside_existing, esc_link)
                    os.symlink(ok_file, in_link)
                except OSError:
                    pass
                else:
                    self.assertEqual(self.req("POST", "/v1/chat/completions", body(str(esc_link)),
                                              {"Content-Type": "application/json"})[0], 400)
                    self.assertEqual(self.req("POST", "/v1/chat/completions", body(str(in_link)),
                                              {"Content-Type": "application/json"})[0], 400)

            # Oversized file inside allowlist is rejected before full read
            with mock.patch.object(serve_server, "IMAGE_URL_MAX", 1024):
                code, b, _ = self.req("POST", "/v1/chat/completions", body(str(big_file)),
                                      {"Content-Type": "application/json"})
                self.assertEqual(code, 400)
                self.assertIn("is over", b["error"]["message"])


class ImageUrlSecurity(unittest.TestCase):
    """SSRF, redirect, DNS rebinding, size-cap, and bounded local-file guards in Vision (WHI-1927 / A1-03)."""

    def test_download_rejects_disallowed_schemes_and_malformed_urls(self):
        bad_urls = [
            "file:///etc/passwd",
            "FILE:///etc/passwd",
            "ftp://93.184.216.34/a.png",
            "gopher://127.0.0.1:70/x",
            "data:image/png;base64,AA==",
            "http:///no-host.png",
            "http://user:pass@93.184.216.34/a.png",
            "http://93.184.216.34/a.png\r\nX-Injected: 1",
            "http://93.184.216.34:99999/a.png",
        ]
        with mock.patch("socket.socket", side_effect=AssertionError("socket must not be created")):
            for url in bad_urls:
                with self.subTest(url=url), self.assertRaises(ValueError):
                    Vision.download(url)

    def test_download_rejects_non_public_ips_before_connecting(self):
        blocked = [
            "http://127.0.0.1/a.png",
            "http://127.1.2.3/a.png",
            "http://[::1]/a.png",
            "http://10.0.0.1/a.png",
            "http://172.16.0.1/a.png",
            "http://192.168.1.1/a.png",
            "http://169.254.169.254/latest/meta-data/",
            "http://[fe80::1]/a.png",
            "http://100.64.0.1/a.png",
            "http://0.0.0.0/a.png",
            "http://[::]/a.png",
            "http://224.0.0.1/a.png",
            "http://[::ffff:127.0.0.1]/a.png",
            "http://[::ffff:169.254.169.254]/a.png",
            "http://[::ffff:10.0.0.1]/a.png",
            "http://[::ffff:100.64.0.1]/a.png",
            "http://[64:ff9b::127.0.0.1]/a.png",
        ]
        with mock.patch("socket.socket", side_effect=AssertionError("socket must not be created")):
            for url in blocked:
                with self.subTest(url=url), self.assertRaisesRegex(ValueError, "non-public"):
                    Vision.download(url)

    def test_download_rejects_mixed_public_and_private_dns_results(self):
        mixed = [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 80)),
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.169.254", 80)),
        ]
        with mock.patch("socket.getaddrinfo", return_value=mixed), \
                mock.patch("socket.socket", side_effect=AssertionError("socket must not be created")):
            with self.assertRaisesRegex(ValueError, "non-public"):
                Vision.download("http://dual.example.test/a.png")

    def test_download_rejects_redirect_to_non_public_ip_or_disallowed_scheme(self):
        secret_hits = []
        redirect_target = {"location": ""}

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                if self.path == "/redir":
                    self.send_response(302)
                    self.send_header("Location", redirect_target["location"])
                    self.end_headers()
                    return
                if self.path == "/secret":
                    secret_hits.append(self.path)
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b"secret")
                    return
                self.send_error(404)

        httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = httpd.server_address[1]
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        real_resolve = serve_server._resolve_public_image_addrs

        def fake_resolve(hostname, p):
            if hostname == "public.example.test":
                return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", p))]
            return real_resolve(hostname, p)

        try:
            targets = [
                f"http://127.0.0.1:{port}/secret",
                "http://169.254.169.254/latest/meta-data/",
                "http://10.0.0.1/secret",
                "http://100.64.0.1/secret",
                "http://[::1]/secret",
                "file:///etc/passwd",
                "ftp://93.184.216.34/a.png",
            ]
            with mock.patch.object(serve_server, "_resolve_public_image_addrs", side_effect=fake_resolve):
                for loc in targets:
                    redirect_target["location"] = loc
                    with self.subTest(location=loc), self.assertRaises(ValueError):
                        Vision.download(f"http://public.example.test:{port}/redir")
            self.assertEqual(secret_hits, [])
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_download_enforces_max_redirects(self):
        class LoopHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                self.send_response(302)
                self.send_header("Location", "/loop")
                self.end_headers()

        httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), LoopHandler)
        port = httpd.server_address[1]
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            with mock.patch.object(serve_server, "_is_public_image_ip", return_value=True):
                with self.assertRaisesRegex(ValueError, "redirected more than"):
                    Vision.download(f"http://127.0.0.1:{port}/loop")
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_download_pins_validated_ip_against_dns_rebinding(self):
        dns_calls = []
        connected_addrs = []

        def fake_getaddrinfo(host, port, *args, **kwargs):
            dns_calls.append((host, port))
            # If a second DNS lookup were ever made during connect, it would return loopback (rebinding)
            ip = "93.184.216.34" if len(dns_calls) == 1 else "127.0.0.1"
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port))]

        def fake_connect_pinned(addrs, timeout):
            connected_addrs.extend(a[4] for a in addrs)
            raise OSError("synthetic stop after pinning check")

        with mock.patch("socket.getaddrinfo", side_effect=fake_getaddrinfo), \
                mock.patch.object(serve_server, "_connect_pinned_addrs", side_effect=fake_connect_pinned):
            with self.assertRaisesRegex(ValueError, "synthetic stop"):
                Vision.download("http://rebind.example.test/image.png")
        self.assertEqual(len(dns_calls), 1)
        self.assertEqual(connected_addrs, [("93.184.216.34", 80)])

    def test_download_enforces_size_limit_and_timeout(self):
        class StreamHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                if self.path == "/slow":
                    self.send_response(200)
                    self.send_header("Content-Length", "100")
                    self.end_headers()
                    time.sleep(0.5)
                    return
                if self.path == "/huge-chunked":
                    self.send_response(200)
                    self.end_headers()
                    try:
                        for _ in range(10):
                            self.wfile.write(b"a" * 512)
                            self.wfile.flush()
                    except OSError:
                        pass
                    return
                self.send_error(404)

        httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), StreamHandler)
        port = httpd.server_address[1]
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            with mock.patch.object(serve_server, "_is_public_image_ip", return_value=True):
                with mock.patch.object(serve_server, "IMAGE_URL_MAX", 1024):
                    with self.assertRaisesRegex(ValueError, "is over"):
                        Vision.download(f"http://127.0.0.1:{port}/huge-chunked")
                with mock.patch.object(serve_server, "IMAGE_URL_READ_TIMEOUT", 0.1), \
                        mock.patch.object(serve_server, "IMAGE_URL_TIMEOUT", 0.15):
                    with self.assertRaises(ValueError):
                        Vision.download(f"http://127.0.0.1:{port}/slow")
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_local_file_load_is_bounded_and_rejects_symlinks_and_special_files(self):
        with tempfile.TemporaryDirectory() as d:
            big = Path(d) / "big.png"
            big.write_bytes(b"a" * 4096)
            # Oversized file must be rejected via fstat BEFORE opening a file stream / reading bytes
            with mock.patch.object(serve_server, "IMAGE_URL_MAX", 1024), \
                    mock.patch("os.fdopen", side_effect=AssertionError("must reject via fstat before reading")):
                with self.assertRaisesRegex(ValueError, "is over"):
                    Vision.load(str(big))

            # Even if st_size reports 0 (e.g. pseudo-file or growing file), chunked read still caps at IMAGE_URL_MAX
            real_fstat = os.fstat

            def zero_size_fstat(fd):
                st = real_fstat(fd)
                return os.stat_result((st.st_mode, st.st_ino, st.st_dev, st.st_nlink, st.st_uid, st.st_gid,
                                       0, st.st_atime, st.st_mtime, st.st_ctime))

            with mock.patch.object(serve_server, "IMAGE_URL_MAX", 1024), \
                    mock.patch("os.fstat", side_effect=zero_size_fstat):
                with self.assertRaisesRegex(ValueError, "is over"):
                    Vision.load(str(big))

            # Directories are rejected
            with self.assertRaises(ValueError):
                Vision.load(d)

            # Symlinks are rejected
            if hasattr(os, "symlink"):
                small = Path(d) / "small.png"
                small.write_bytes(b"png")
                link = Path(d) / "link.png"
                try:
                    os.symlink(small, link)
                except OSError:
                    pass
                else:
                    with self.assertRaisesRegex(ValueError, "symlinks"):
                        Vision.load(str(link))

            # Named pipes (FIFOs) are rejected without blocking
            if hasattr(os, "mkfifo"):
                fifo = Path(d) / "pipe.png"
                os.mkfifo(fifo)
                with self.assertRaises(ValueError):
                    Vision.load(str(fifo))


class NoApiKey(unittest.TestCase):
    """A key is recommended on a network, never required (owner decision 2026-10-20)."""

    def test_none_means_no_key_on_purpose(self):
        from serve.server import explicit_no_key
        for v in ("none", " None ", "NONE"):
            self.assertTrue(explicit_no_key(v))
        for v in ("", None, "sk-none", ["none"], "none,x"):
            self.assertFalse(explicit_no_key(v))

    def test_the_warning_is_plain(self):
        from serve.server import open_server_warning
        w = open_server_warning(8080)
        self.assertIn("anyone who can reach port 8080 can use the model", w)
        self.assertNotIn("tools", w)
        self.assertIn("and its tools", open_server_warning(8080, tools=True))
        self.assertIn("public internet", open_server_warning(8080, public=True))


if __name__ == "__main__":
    unittest.main()
