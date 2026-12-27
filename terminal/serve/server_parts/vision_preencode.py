"""Opt-in Skydive frame references. The actual embeddings stay in Vision.cache."""
from __future__ import annotations

import base64
import contextlib
import hashlib
import os
import re
import threading
import time
from collections import OrderedDict

from serve.server_parts import vision_shm

PREFIX = "linger-blob://"
VISION_SHM_PREFIX = "vision_shm://"
MAX_FRAME = 4 << 20
MAX_EXPANDED = 32 << 20


def frame_key(url: str) -> str:
    return hashlib.sha256(url.encode("ascii")).hexdigest()[:24]


def checked_data_bytes(url) -> tuple[str, bytes]:
    if not isinstance(url, str) or len(url) > MAX_FRAME or not url.isascii():
        raise ValueError("expected an inline image up to 4 MiB")
    header, _, data = url.partition(",")
    if header not in ("data:image/jpeg;base64", "data:image/png;base64") or not data:
        raise ValueError("expected a JPEG or PNG data URL")
    raw = base64.b64decode(data, validate=True)
    return url, raw


def checked_data(url):
    return checked_data_bytes(url)[0]


def _header(headers, name: str) -> str:
    value = headers.get(name)
    if value is not None:
        return value
    lower = name.lower()
    for key, val in headers.items():
        if key.lower() == lower:
            return val
    return ""


def api_credential(headers) -> str:
    """Match server._authorized(): normalize Bearer casing/whitespace and x-api-key."""
    auth = _header(headers, "Authorization")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return _header(headers, "x-api-key").strip()


def scope(headers):
    session = _header(headers, "x-linger-skydive-session-id")
    if not re.fullmatch(r"[a-zA-Z0-9_.:-]{1,128}", session):
        raise ValueError("missing or invalid Skydive session")
    credential = api_credential(headers)
    return (hashlib.sha256(credential.encode()).digest(), session)


class FrameStore:
    """Bounded, per-vision-reader staging for lossless rehydration and KV-prefix reuse."""

    def __init__(self, limit=32 << 20, ttl=120, clock=time.monotonic):
        self.entries = OrderedDict()
        self.size = 0
        self.limit, self.ttl, self.clock = limit, ttl, clock
        self.lock = threading.Lock()
        self.worker = threading.Lock()

    def _expire(self, now):
        while self.entries:
            _, deadline = next(iter(self.entries.values()))
            if deadline > now and self.size <= self.limit and len(self.entries) <= 128:
                break
            _, (url, _) = self.entries.popitem(last=False)
            self.size -= len(url)

    def remember(self, owner, key, url):
        with self.lock:
            now = self.clock()
            previous = self.entries.pop((owner, key), None)
            self.size += len(url) - (len(previous[0]) if previous else 0)
            self.entries[owner, key] = (url, now + self.ttl)
            self._expire(now)

    def hydrate(self, owner, messages):
        missing = set()
        expanded = 0
        pending_inline = {}
        to_remember = []
        to_replace = []
        to_refresh = []
        to_strip = []
        if not isinstance(messages, list):
            raise ValueError("messages must be a list")
        for message in messages:
            parts = message.get("content") if isinstance(message, dict) else None
            for part in parts if isinstance(parts, list) else ():
                if not isinstance(part, dict) or part.get("type") != "image_url":
                    continue
                image = part.get("image_url")
                if not isinstance(image, dict) or not isinstance(image.get("url"), str):
                    continue
                url = image["url"]
                resolved = url
                if url.startswith(PREFIX):
                    key = url[len(PREFIX):]
                    if not re.fullmatch("[0-9a-f]{24}", key):
                        raise ValueError("invalid image ID")
                    hit_url = pending_inline.get(key)
                    if hit_url is None:
                        with self.lock:
                            self._expire(self.clock())
                            hit = self.entries.get((owner, key))
                        if hit:
                            hit_url = hit[0]
                            to_refresh.append(key)
                    if hit_url is None:
                        missing.add(key)
                        continue
                    resolved = hit_url
                    to_replace.append((image, resolved))
                elif url.startswith(VISION_SHM_PREFIX):
                    if "blob_key" in image:
                        to_strip.append(image)
                    continue
                elif "blob_key" in image:
                    key = image.get("blob_key")
                    to_strip.append(image)
                    if key is not None:
                        if not isinstance(key, str) or frame_key(checked_data(url)) != key:
                            raise ValueError("incorrect image ID")
                        pending_inline[key] = url
                        to_remember.append((key, url))
                expanded += len(resolved)
                if expanded > MAX_EXPANDED:
                    raise ValueError("expanded image budget exceeded")
        # Apply store/message mutations only after every part passes validation.
        for image in to_strip:
            image.pop("blob_key", None)
        if to_refresh:
            with self.lock:
                now = self.clock()
                self._expire(now)
                for key in to_refresh:
                    hit = self.entries.get((owner, key))
                    if hit:
                        self.entries[owner, key] = (hit[0], now + self.ttl)
                        self.entries.move_to_end((owner, key))
        for key, url in to_remember:
            self.remember(owner, key, url)
        if not missing:
            for image, resolved in to_replace:
                image["url"] = resolved
        return sorted(missing)


def _foreground_busy_locked(service) -> bool:
    return bool(
        getattr(service, "admission_reserved", 0)
        or getattr(service, "live_reqs", None)
        or getattr(service, "_vision_quiescing", False)
        or service._batch_slots_busy()
    )


def preencode(service, owner, req, cancel):
    """One speculative job maximum. Never load another model or queue behind generation."""
    with service.try_use_loaded_model(req.get("model")) as (leased, reason):
        reader = service.vision
        if (not leased or reader is None or getattr(reader, "elastic", False)
                or not reader.alive() or service.draining):
            return 503, {"status": reason or "unavailable"}
        store = reader.frame_store
        if not store.worker.acquire(blocking=False):
            return 429, {"status": "busy"}
        try:
            # Keep the normal GPU turn policy. Skip instead of pausing an active batch.
            concurrent = service._concurrent_vision_encode_enabled()
            status_lock = getattr(service, "status_lock", None) or contextlib.nullcontext()
            if not concurrent:
                with status_lock:
                    if _foreground_busy_locked(service):
                        return 429, {"status": "busy"}
            raw_url = req.get("image_url")
            if isinstance(raw_url, str) and raw_url.startswith(VISION_SHM_PREFIX):
                if not vision_shm.shm_enabled() or not vision_shm.shm_available():
                    raise ValueError("vision_shm is unavailable")
                raw_bytes, fmt, _, _ = vision_shm.read_input_shm_url(raw_url, max_bytes=MAX_FRAME)
                prepared = reader.prepare_keys([raw_bytes], cancel)
                url = f"data:image/{fmt};base64,{base64.b64encode(raw_bytes).decode('ascii')}"
            else:
                url, raw_bytes = checked_data_bytes(raw_url)
                prepared = reader.prepare_keys([raw_bytes], cancel)
            key = frame_key(url)
            hit = reader.lookup_emb_cached(prepared[0][1])
            if hit is None:
                if not concurrent and not service.fifo.acquire(blocking=False):
                    return 429, {"status": "busy"}
                quiesced = False
                try:
                    if not concurrent:
                        with status_lock:
                            if _foreground_busy_locked(service):
                                return 429, {"status": "busy"}
                            if (getattr(getattr(service, "engine", None), "batch", 0)
                                    and hasattr(service, "_vision_quiesce_depth")):
                                service._vision_quiesce_depth += 1
                                service._vision_quiescing = True
                                quiesced = True
                    # Preencode rejects elastic readers, so never re-enter svc.fifo inside _encode_vision_items.
                    result = service._encode_vision_items(prepared, [0], [], cancel, {}, holding_fifo=True)[0]
                finally:
                    if quiesced:
                        with status_lock:
                            service._vision_quiesce_depth -= 1
                            if service._vision_quiesce_depth == 0:
                                service._vision_quiescing = False
                                cond = getattr(service, "_vision_cond", None)
                                if cond is not None:
                                    cond.notify_all()
                    if not concurrent:
                        service.fifo.release()
            else:
                result = hit
            store.remember(owner, key, url)
            return 200, {"status": "ready", "image_id": key, "tokens": result[1], "cached": hit is not None}
        finally:
            store.worker.release()


def enabled():
    return os.environ.get("STRATA_VISION_PREENCODE") == "1"
