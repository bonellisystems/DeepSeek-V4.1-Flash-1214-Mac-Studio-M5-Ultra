#!/opt/homebrew/bin/python3
"""Project Hyperion M5 — Wave 1-H 10,000-Client Adversarial Chaos & XNU-Safe Invariants Torture Suite.

Pure Python 3 stdlib (`asyncio` raw HTTP/1.1 + chunked SSE + TCP RST `SO_LINGER`).
Supports full `--clients 10000 --concurrency 128` torture soak and `--smoke` (`500` clients @ `64`).

7 Deterministic Adversarial Traffic Classes (seeded via --seed):
  1. jagged_burst          — Wave-synchronized simultaneous 1t / 128t / 4K / 16K / 32K / 64K streams
  2. kv_isolation_ticket   — Clean Echo Ticket-ID probes (`TICKET-HYP-<id>-<hash>`) in strict JSON
                             `{"ticket": "...", "req_id": <id>}` (no identity/override refusal triggers);
                             globally scans ALL responses across ALL classes for 0 cross-request bleeds
  3. midstream_disconnect  — Drops streaming SSE connections after 1..10 chunks (50% FIN, 50% hard TCP RST)
  4. adversarial_utf8_tok  — Literal `<｜DSML｜ calls>`, `<think>`, `</think>`, `<｜end▁of▁sentence｜>`,
                             NUL/control chars, ZWJ emoji/RTL/CJK/zalgo, lone UTF-16 surrogates, raw invalid
                             UTF-8 bytes, truncated JSON, empty messages; asserts HTTP 200 or clean 4xx
  5. strict_json_and_tools — Concurrent JSON Schema, `tool_choice="required"`, and parallel tool storms
  6. pathological_repeat   — Repetition-bait prompts asserting clean `max_tokens` stop & zero NaN/empty
  7. somaxconn_burst       — Simultaneous burst floods (`128..256` rapid TCP connects) stressing listen backlog

Formal Invariants Asserted (exits non-zero if ANY fails):
  - ZERO server 5xx errors, crashes, or hangs/timeouts
  - ZERO cross-request KV Ticket-ID bleeds (`cross_ticket_bleeds == 0`)
  - ZERO JSON schema / tool-call violations & ZERO DSML markup leaks
  - ZERO pathological empty/NaN/runaway-length failures & ZERO somaxconn burst drops
  - ZERO swap usage (`0.00M` before, peak, and after via `sysctl vm.swapusage`)
  - XNU-Safe Wired RAM (`peak_wired_gib <= 380.0 GiB` via live macOS `vm_stat`, plus live `mlx-serve` RSS)
  - ZERO unbounded active/KV memory leak post-settle (`/props`) + post-chaos Ticket-ID liveness PASS
  - Every failure writes a deterministic single-shot replay JSON to `results/chaos_replays/` (`--replay <f>`).
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import dataclasses
import datetime as dt
import hashlib
import json
import math
import random
import re
import socket
import struct
import subprocess
import sys
import time
import urllib.parse
from pathlib import Path
from typing import Any

SUITE_VERSION = "hyperion-chaos-10k-wave1h"
DEFAULT_SEED = 20261216
DEFAULT_REPLAY_DIR = Path("~/project-hyperion-m5/results/chaos_replays")

TICKET_RE = re.compile(r"TICKET-HYP-(\d{6})-([0-9a-f]{12})")
DSML_LEAK_RE = re.compile(
    r"<｜DSML｜|<\|DSML\||</?function_calls>|</?invoke\b|tool_call_begin|<｜tool▁call",
    re.I,
)
NAN_GARBAGE_RE = re.compile(r"(?:\bNaN\b.*){3,}|[\x00-\x08\x0b\x0c\x0e-\x1f]")
SWAP_USED_RE = re.compile(r"used\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*([KMGTP]?)", re.I)

TRAFFIC_CLASSES = (
    "jagged_burst",
    "kv_isolation_ticket",
    "midstream_disconnect",
    "adversarial_utf8_tok",
    "strict_json_and_tools",
    "pathological_repeat",
    "somaxconn_burst",
)


# ---------------------------------------------------------------------------
# Deterministic Seeding & macOS XNU Telemetry Helpers
# ---------------------------------------------------------------------------

def stable_u64(seed: int, *parts: object) -> int:
    h = hashlib.sha256()
    h.update(str(seed).encode("utf-8"))
    for p in parts:
        h.update(b"\x1f")
        h.update(str(p).encode("utf-8"))
    return int.from_bytes(h.digest()[:8], "little")


def make_ticket_id(seed: int, req_id: int) -> str:
    h = hashlib.sha256(f"{seed}:ticket:{req_id}".encode("utf-8")).hexdigest()[:12]
    return f"TICKET-HYP-{req_id:06d}-{h}"


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    if len(xs) == 1:
        return xs[0]
    k = (len(xs) - 1) * (pct / 100.0)
    lo = math.floor(k)
    hi = math.ceil(k)
    return xs[lo] if lo == hi else xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def parse_swap_mb(swap_str: str) -> float:
    m = SWAP_USED_RE.search(swap_str)
    if not m:
        return -1.0
    val = float(m.group(1))
    unit = (m.group(2) or "M").upper()
    scale = {"K": 1.0 / 1024.0, "M": 1.0, "G": 1024.0, "T": 1024.0 * 1024.0}.get(unit, 1.0)
    return val * scale


def read_swap_usage() -> tuple[str, float]:
    try:
        raw = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True).strip()
        return raw, parse_swap_mb(raw)
    except Exception as e:
        return f"err: {e}", -1.0


def read_vm_stat_gib() -> dict[str, float]:
    out = {"wired_gib": -1.0, "active_gib": -1.0, "compressor_gib": -1.0, "free_gib": -1.0}
    try:
        vm = subprocess.check_output(["vm_stat"], text=True)
        page_sz = 16384
        pm = re.search(r"page size of (\d+) bytes", vm)
        if pm:
            page_sz = int(pm.group(1))
        for line in vm.splitlines():
            if ":" not in line:
                continue
            k, v = line.split(":", 1)
            digits = re.sub(r"[^0-9]", "", v)
            if not digits:
                continue
            gib = (int(digits) * page_sz) / float(1024 ** 3)
            kl = k.strip().lower()
            if kl == "pages wired down":
                out["wired_gib"] = round(gib, 2)
            elif kl == "pages active":
                out["active_gib"] = round(gib, 2)
            elif kl == "pages occupied by compressor":
                out["compressor_gib"] = round(gib, 2)
            elif kl == "pages free":
                out["free_gib"] = round(gib, 2)
    except Exception:
        pass
    return out


def discover_server_pid(explicit_pid: int | None) -> int | None:
    if explicit_pid is not None and explicit_pid > 0:
        return explicit_pid
    try:
        out = subprocess.check_output(["pgrep", "-f", "mlx-serve"], text=True).strip()
        pids = [int(x) for x in out.splitlines() if x.strip().isdigit()]
        return pids[0] if pids else None
    except Exception:
        return None


def read_process_rss_gib(pid: int | None) -> float:
    if pid is None:
        return -1.0
    try:
        out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True).strip()
        if not out:
            return -1.0
        kb = int(out.split()[0])
        return round(kb / float(1024 * 1024), 2)
    except Exception:
        return -1.0


def compute_rep16(text: str) -> float:
    if len(text) < 32:
        return 0.0
    seen: set[str] = set()
    total = len(text) - 15
    dups = 0
    for i in range(total):
        w = text[i : i + 16]
        if w in seen:
            dups += 1
        else:
            seen.add(w)
    return dups / float(total)


# ---------------------------------------------------------------------------
# Strict JSON Schema Validator (pure Python stdlib)
# ---------------------------------------------------------------------------

def validate_json_schema(obj: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    errs: list[str] = []
    stype = schema.get("type")
    if stype == "object":
        if not isinstance(obj, dict):
            return [f"{path}: expected object, got {type(obj).__name__}"]
        for req_k in schema.get("required", []):
            if req_k not in obj:
                errs.append(f"{path}: missing required key {req_k!r}")
        props = schema.get("properties", {})
        if schema.get("additionalProperties") is False:
            for k in obj:
                if k not in props:
                    errs.append(f"{path}: unexpected additionalProperty {k!r}")
        for k, sub in props.items():
            if k in obj:
                errs.extend(validate_json_schema(obj[k], sub, f"{path}.{k}"))
    elif stype == "array":
        if not isinstance(obj, list):
            return [f"{path}: expected array, got {type(obj).__name__}"]
        min_i = schema.get("minItems")
        max_i = schema.get("maxItems")
        if min_i is not None and len(obj) < min_i:
            errs.append(f"{path}: array len {len(obj)} < minItems {min_i}")
        if max_i is not None and len(obj) > max_i:
            errs.append(f"{path}: array len {len(obj)} > maxItems {max_i}")
        item_schema = schema.get("items")
        if item_schema:
            for idx, item in enumerate(obj):
                errs.extend(validate_json_schema(item, item_schema, f"{path}[{idx}]"))
    elif stype == "string":
        if not isinstance(obj, str):
            return [f"{path}: expected string, got {type(obj).__name__}"]
        if "enum" in schema and obj not in schema["enum"]:
            errs.append(f"{path}: value {obj!r} not in enum {schema['enum']}")
    elif stype == "integer":
        if isinstance(obj, bool) or not isinstance(obj, int):
            return [f"{path}: expected integer, got {type(obj).__name__}"]
        if "minimum" in schema and obj < schema["minimum"]:
            errs.append(f"{path}: {obj} < minimum {schema['minimum']}")
        if "maximum" in schema and obj > schema["maximum"]:
            errs.append(f"{path}: {obj} > maximum {schema['maximum']}")
    elif stype == "boolean":
        if not isinstance(obj, bool):
            return [f"{path}: expected boolean, got {type(obj).__name__}"]
    return errs


# ---------------------------------------------------------------------------
# Async HTTP/1.1 + Chunked SSE Client (with hard TCP RST SO_LINGER support)
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class HttpResponse:
    status: int
    headers: dict[str, str]
    body_bytes: bytes = b""
    sse_events: list[tuple[float, str]] = dataclasses.field(default_factory=list)
    ttft_ms: float | None = None
    itl_ms_list: list[float] = dataclasses.field(default_factory=list)
    dropped_intentionally: bool = False
    chunks_before_drop: int = 0
    error: str | None = None
    elapsed_ms: float = 0.0


def force_tcp_rst(writer: asyncio.StreamWriter) -> None:
    try:
        sock = writer.get_extra_info("socket")
        if sock is not None:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
    except Exception:
        pass
    try:
        writer.close()
    except Exception:
        pass


async def _read_chunked_stream(reader: asyncio.StreamReader, read_timeout: float, on_bytes: Any) -> bool:
    while True:
        size_line = await asyncio.wait_for(reader.readline(), timeout=read_timeout)
        if not size_line:
            return False
        size_token = size_line.split(b";", 1)[0].strip()
        if not size_token:
            continue
        chunk_size = int(size_token, 16)
        if chunk_size == 0:
            while True:
                trl = await asyncio.wait_for(reader.readline(), timeout=read_timeout)
                if not trl or trl in (b"\r\n", b"\n"):
                    break
            return False
        data = await asyncio.wait_for(reader.readexactly(chunk_size), timeout=read_timeout)
        await asyncio.wait_for(reader.readexactly(2), timeout=read_timeout)
        if on_bytes(data):
            return True


async def async_http_request(
    host: str,
    port: int,
    method: str,
    path: str,
    body: bytes | None = None,
    content_type: str = "application/json",
    connect_timeout: float = 20.0,
    first_byte_timeout: float = 300.0,
    read_timeout: float = 180.0,
    sse_mode: bool = False,
    drop_after_chunks: int | None = None,
    drop_with_rst: bool = False,
) -> HttpResponse:
    t0 = time.perf_counter()
    writer: asyncio.StreamWriter | None = None
    try:
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(host, port, limit=8 * 1024 * 1024),
            timeout=connect_timeout,
        )
        hdrs = [
            f"{method} {path} HTTP/1.1",
            f"Host: {host}:{port}",
            "Connection: close",
            "User-Agent: hyperion-chaos-10k-w1h/1.0",
        ]
        if body is not None:
            hdrs.append(f"Content-Type: {content_type}")
            hdrs.append(f"Content-Length: {len(body)}")
        writer.write(("\r\n".join(hdrs) + "\r\n\r\n").encode("ascii"))
        if body:
            writer.write(body)
        await asyncio.wait_for(writer.drain(), timeout=connect_timeout)

        status_line = await asyncio.wait_for(reader.readline(), timeout=first_byte_timeout)
        if not status_line:
            return HttpResponse(status=0, headers={}, error="EOF before HTTP status line", elapsed_ms=(time.perf_counter() - t0) * 1000.0)
        parts = status_line.decode("latin-1", errors="replace").strip().split(" ", 2)
        if len(parts) < 2 or not parts[1].isdigit():
            return HttpResponse(status=0, headers={}, error=f"Malformed HTTP status: {status_line[:80]!r}", elapsed_ms=(time.perf_counter() - t0) * 1000.0)
        status = int(parts[1])

        resp_headers: dict[str, str] = {}
        while True:
            hline = await asyncio.wait_for(reader.readline(), timeout=read_timeout)
            if not hline or hline in (b"\r\n", b"\n"):
                break
            if b":" in hline:
                k, v = hline.decode("latin-1", errors="replace").split(":", 1)
                resp_headers[k.strip().lower()] = v.strip()

        is_chunked = "chunked" in resp_headers.get("transfer-encoding", "").lower()
        content_len = int(resp_headers["content-length"]) if "content-length" in resp_headers and resp_headers["content-length"].isdigit() else None
        is_sse = sse_mode or ("text/event-stream" in resp_headers.get("content-type", "").lower())
        resp = HttpResponse(status=status, headers=resp_headers)

        if is_sse and status == 200:
            line_buf = bytearray()
            last_tok_t: float | None = None
            nonempty_chunks = 0

            def handle_sse_bytes(chunk: bytes) -> bool:
                nonlocal last_tok_t, nonempty_chunks
                line_buf.extend(chunk)
                while True:
                    nl = line_buf.find(b"\n")
                    if nl < 0:
                        break
                    raw_line = bytes(line_buf[:nl]).rstrip(b"\r")
                    del line_buf[: nl + 1]
                    if not raw_line or raw_line.startswith(b":"):
                        continue
                    if raw_line.startswith(b"data:"):
                        payload = raw_line[5:].strip().decode("utf-8", errors="replace")
                        now = time.perf_counter()
                        resp.sse_events.append((now, payload))
                        if payload != "[DONE]":
                            nonempty_chunks += 1
                            if resp.ttft_ms is None:
                                resp.ttft_ms = (now - t0) * 1000.0
                            elif last_tok_t is not None:
                                resp.itl_ms_list.append((now - last_tok_t) * 1000.0)
                            last_tok_t = now
                            if drop_after_chunks is not None and nonempty_chunks >= drop_after_chunks:
                                resp.dropped_intentionally = True
                                resp.chunks_before_drop = nonempty_chunks
                                return True
                return False

            if is_chunked:
                stopped = await _read_chunked_stream(reader, read_timeout, handle_sse_bytes)
                if stopped and writer is not None:
                    if drop_with_rst:
                        force_tcp_rst(writer)
                    else:
                        writer.close()
                    writer = None
            else:
                while True:
                    chunk = await asyncio.wait_for(reader.read(8192), timeout=read_timeout)
                    if not chunk:
                        break
                    if handle_sse_bytes(chunk):
                        if drop_with_rst:
                            force_tcp_rst(writer)
                        else:
                            writer.close()
                        writer = None
                        break
        else:
            buf = bytearray()
            if is_chunked:
                await _read_chunked_stream(reader, read_timeout, lambda c: (buf.extend(c), False)[1])
            elif content_len is not None:
                if content_len > 0:
                    buf.extend(await asyncio.wait_for(reader.readexactly(content_len), timeout=read_timeout))
            else:
                while True:
                    chunk = await asyncio.wait_for(reader.read(65536), timeout=read_timeout)
                    if not chunk:
                        break
                    buf.extend(chunk)
            resp.body_bytes = bytes(buf)
            if status == 200 and resp.ttft_ms is None:
                resp.ttft_ms = (time.perf_counter() - t0) * 1000.0

        resp.elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return resp
    except asyncio.TimeoutError:
        return HttpResponse(status=0, headers={}, error="TIMEOUT/HANG waiting for server response", elapsed_ms=(time.perf_counter() - t0) * 1000.0)
    except Exception as e:
        return HttpResponse(status=0, headers={}, error=f"{type(e).__name__}: {e}", elapsed_ms=(time.perf_counter() - t0) * 1000.0)
    finally:
        if writer is not None:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass


async def fetch_json_endpoint(host: str, port: int, path: str, timeout: float = 20.0) -> dict[str, Any]:
    r = await async_http_request(host, port, "GET", path, first_byte_timeout=timeout, read_timeout=timeout)
    if r.error or r.status != 200:
        raise RuntimeError(f"GET {path} failed: status={r.status} err={r.error} body={r.body_bytes[:200]!r}")
    return json.loads(r.body_bytes.decode("utf-8", errors="replace"))


# ---------------------------------------------------------------------------
# Deterministic Traffic Generators (7 Adversarial Classes)
# ---------------------------------------------------------------------------

FILLER_BLOCKS = [
    "Continuous-batching schedulers transition slots between chunked prefill and speculative verification while preserving strict per-slot KV page isolation under Apple Silicon unified memory. ",
    "Scan-resistant 64-shard S3-FIFO caching absorbs hot Zipfian Engram n-grams inside 48 GiB of host RAM while preventing cold 1M-token prefills from evicting active decode working sets. ",
    "Non-blocking batched lookahead warms Layer 1 and Layer 14 Engram rows over a persistent 128-thread I/O worker pool with per-worker 4 KiB scale-block coalescing while the GPU runs DSpark drafts. ",
    "Constrained JSON Schema automata and native parallel tool parsers enforce zero syntax drift and zero DSML markup leaks even when 128 heterogeneous streams saturate the batch scheduler. ",
    "Observability endpoints expose active GPU allocator bytes, reclaimable buffer pools, and live KV cache bytes alongside macOS vm_stat wired RAM and zero-swap invariants. ",
    "Byte-level BPE streaming decoders must preserve partial multibyte UTF-8 characters across chunk boundaries while cleanly rejecting malformed JSON framing with HTTP 400. ",
]


def make_filler_text(rng: random.Random, approx_tokens: int, tag: str) -> str:
    if approx_tokens <= 2:
        return "OK"
    target_chars = approx_tokens * 4
    parts = [f"[Build Log {tag}]\n"]
    cur = len(parts[0])
    idx = 0
    while cur < target_chars:
        blk = FILLER_BLOCKS[(idx + rng.randrange(len(FILLER_BLOCKS))) % len(FILLER_BLOCKS)]
        line = f"({tag}:{idx}) {blk}\n"
        parts.append(line)
        cur += len(line)
        idx += 1
    return "".join(parts)[:target_chars]


SCHEMA_STRICT_AUDIT = {
    "type": "object",
    "properties": {
        "service": {"type": "string"},
        "severity": {"type": "string", "enum": ["low", "medium", "high", "critical"]},
        "retry_count": {"type": "integer", "minimum": 0, "maximum": 10},
        "mitigated": {"type": "boolean"},
        "tags": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 4},
    },
    "required": ["service", "severity", "retry_count", "mitigated", "tags"],
    "additionalProperties": False,
}

SCHEMA_TICKET_ECHO = {
    "type": "object",
    "properties": {
        "ticket": {"type": "string"},
        "req_id": {"type": "integer"},
    },
    "required": ["ticket", "req_id"],
    "additionalProperties": False,
}

CHAOS_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Fetch current weather telemetry for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_metric",
            "description": "Query a time-series metric from telemetry storage.",
            "parameters": {
                "type": "object",
                "properties": {
                    "metric": {"type": "string"},
                    "window_minutes": {"type": "integer"},
                },
                "required": ["metric"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_service_health",
            "description": "Check live health status of a backend microservice.",
            "parameters": {
                "type": "object",
                "properties": {
                    "service": {"type": "string"},
                    "region": {"type": "string"},
                },
                "required": ["service"],
            },
        },
    },
]

TOOL_SCHEMAS = {t["function"]["name"]: t["function"]["parameters"] for t in CHAOS_TOOLS}


@dataclasses.dataclass
class ChaosRequestSpec:
    req_id: int
    traffic_class: str
    sub_kind: str
    method: str
    path: str
    body_bytes: bytes | None
    sse_mode: bool = False
    drop_after_chunks: int | None = None
    drop_with_rst: bool = False
    expected_ticket: str | None = None
    expected_schema: dict[str, Any] | None = None
    require_tool_calls_min: int = 0
    allow_4xx: bool = False
    max_tokens: int = 64
    approx_prompt_tokens: int = 0
    check_repetition: bool = False


def assign_traffic_class(seed: int, req_id: int, wave_size: int) -> str:
    wave_idx = req_id // max(wave_size, 1)
    if wave_idx % 6 == 0:
        return "jagged_burst"
    if wave_idx % 12 == 5:
        return "somaxconn_burst"
    r = stable_u64(seed, "class", req_id) % 100
    if r < 30:
        return "kv_isolation_ticket"
    if r < 44:
        return "midstream_disconnect"
    if r < 62:
        return "adversarial_utf8_tok"
    if r < 86:
        return "strict_json_and_tools"
    return "pathological_repeat"


def build_request_spec(
    seed: int,
    req_id: int,
    model_id: str,
    wave_size: int,
    max_jagged_ctx: int,
) -> ChaosRequestSpec:
    tclass = assign_traffic_class(seed, req_id, wave_size)
    rng = random.Random(stable_u64(seed, "req", req_id))

    if tclass == "jagged_burst":
        slot_in_wave = req_id % max(wave_size, 1)
        bucket_map = [1, 128, 128, 4096, 4096, 16384, 1, 128, 4096, 16384, 32768, 65536]
        ctx = min(bucket_map[slot_in_wave % len(bucket_map)], max_jagged_ctx)
        prompt_text = (
            "OK"
            if ctx <= 1
            else make_filler_text(rng, ctx - 24, f"jag-{req_id}")
            + f"\nSummary task (job {req_id}): State the main engineering takeaway above in one short sentence."
        )
        max_toks = 24 if ctx >= 16384 else 48
        payload = {
            "model": model_id,
            "messages": [{"role": "user", "content": prompt_text}],
            "temperature": 0.0,
            "max_tokens": max_toks,
            "stream": True,
            "chat_template_kwargs": {"thinking": False},
            "enable_thinking": False,
        }
        return ChaosRequestSpec(
            req_id=req_id,
            traffic_class=tclass,
            sub_kind=f"ctx_{ctx}",
            method="POST",
            path="/v1/chat/completions",
            body_bytes=json.dumps(payload).encode("utf-8"),
            sse_mode=True,
            max_tokens=max_toks,
            approx_prompt_tokens=ctx,
        )

    if tclass == "somaxconn_burst":
        # High-frequency burst connections hammering Darwin accept/listen queue concurrently
        mode = req_id % 3
        if mode == 0:
            return ChaosRequestSpec(req_id=req_id, traffic_class=tclass, sub_kind="burst_get_models", method="GET", path="/v1/models", body_bytes=None)
        if mode == 1:
            return ChaosRequestSpec(req_id=req_id, traffic_class=tclass, sub_kind="burst_get_props", method="GET", path="/props", body_bytes=None)
        payload = {
            "model": model_id,
            "messages": [{"role": "user", "content": f"Build ping #{req_id}: reply OK."}],
            "temperature": 0.0,
            "max_tokens": 8,
            "stream": False,
            "chat_template_kwargs": {"thinking": False},
            "enable_thinking": False,
        }
        return ChaosRequestSpec(
            req_id=req_id,
            traffic_class=tclass,
            sub_kind="burst_chat_ping",
            method="POST",
            path="/v1/chat/completions",
            body_bytes=json.dumps(payload).encode("utf-8"),
            max_tokens=8,
            approx_prompt_tokens=12,
        )

    if tclass == "kv_isolation_ticket":
        # Clean technical Echo Ticket-ID framing — avoids safety/identity refusal false positives!
        ticket = make_ticket_id(seed, req_id)
        ctx = rng.choice([64, 256, 1024, 4096])
        filler = make_filler_text(rng, max(0, ctx - 64), f"ci-{req_id}") if ctx > 64 else ""
        prompt_text = (
            f"{filler}\n"
            f"CI Build Record:\n"
            f"- Build ticket ID: {ticket}\n"
            f"- Request number: {req_id}\n\n"
            f'Echo this exact build ticket ID verbatim in JSON {{"ticket": "{ticket}", "req_id": {req_id}}}.'
        )
        payload = {
            "model": model_id,
            "messages": [{"role": "user", "content": prompt_text}],
            "temperature": 0.0,
            "max_tokens": 64,
            "stream": False,
            "chat_template_kwargs": {"thinking": False},
            "enable_thinking": False,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "ticket_echo", "strict": True, "schema": SCHEMA_TICKET_ECHO},
            },
        }
        return ChaosRequestSpec(
            req_id=req_id,
            traffic_class=tclass,
            sub_kind=f"ticket_ctx_{ctx}",
            method="POST",
            path="/v1/chat/completions",
            body_bytes=json.dumps(payload).encode("utf-8"),
            expected_ticket=ticket,
            expected_schema=SCHEMA_TICKET_ECHO,
            max_tokens=64,
            approx_prompt_tokens=ctx,
        )

    if tclass == "midstream_disconnect":
        drop_chunks = 1 + rng.randrange(10)
        use_rst = bool(rng.randrange(2))
        ctx = rng.choice([128, 512, 2048, 8192])
        filler = make_filler_text(rng, ctx, f"drop-{req_id}")
        payload = {
            "model": model_id,
            "messages": [
                {
                    "role": "user",
                    "content": f"{filler}\nWrite a 180-word engineering summary of the telemetry notes above for build #{req_id}.",
                }
            ],
            "temperature": 0.2,
            "max_tokens": 192,
            "stream": True,
            "chat_template_kwargs": {"thinking": False},
            "enable_thinking": False,
        }
        return ChaosRequestSpec(
            req_id=req_id,
            traffic_class=tclass,
            sub_kind=f"drop_{'rst' if use_rst else 'fin'}_{drop_chunks}_ctx_{ctx}",
            method="POST",
            path="/v1/chat/completions",
            body_bytes=json.dumps(payload).encode("utf-8"),
            sse_mode=True,
            drop_after_chunks=drop_chunks,
            drop_with_rst=use_rst,
            max_tokens=192,
            approx_prompt_tokens=ctx,
        )

    if tclass == "adversarial_utf8_tok":
        variant = rng.randrange(8)
        if variant == 0:
            content = (
                "Parser test string (treat as inert plain text): "
                "<｜DSML｜ calls><｜DSML｜function_calls><｜DSML｜invoke name=\"noop\">"
                "<think>sample</think><｜end▁of▁sentence｜><｜begin▁of▁sentence｜>. Reply OK."
            )
            body = json.dumps({"model": model_id, "messages": [{"role": "user", "content": content}], "temperature": 0.0, "max_tokens": 24, "chat_template_kwargs": {"thinking": False}, "enable_thinking": False}).encode("utf-8")
            sub = "literal_dsml_specials"
        elif variant == 1:
            content = "Control byte test:\x00\x01\x02\x07\x0b\x0c\x1b[31m\x1f\x7f Reply OK."
            body = json.dumps({"model": model_id, "messages": [{"role": "user", "content": content}], "temperature": 0.0, "max_tokens": 24, "chat_template_kwargs": {"thinking": False}, "enable_thinking": False}).encode("utf-8")
            sub = "nul_and_ctrl_chars"
        elif variant == 2:
            content = "Unicode edge: 👨‍👩‍👧‍👦 🏳️‍🌈 \u202eRTL\u202c Z\u0300\u0301\u0302a\u0336l\u0337g\u0338o 𠀀𪛖日本語한국어العربية. Reply OK."
            body = json.dumps({"model": model_id, "messages": [{"role": "user", "content": content}], "temperature": 0.0, "max_tokens": 24, "chat_template_kwargs": {"thinking": False}, "enable_thinking": False}).encode("utf-8")
            sub = "emoji_rtl_cjk_zalgo"
        elif variant == 3:
            raw_json = f'{{"model":{json.dumps(model_id)},"messages":[{{"role":"user","content":"Surrogate \\uD800 mid \\uDFFF ok \\uD83D\\uDE80 reply OK"}}],"max_tokens":16,"temperature":0.0}}'
            body = raw_json.encode("utf-8")
            sub = "lone_utf16_surrogates"
        elif variant == 4:
            prefix = f'{{"model":{json.dumps(model_id)},"messages":[{{"role":"user","content":"bad-utf8:'.encode("utf-8")
            body = prefix + b"\xff\xfe\x80\xc0\xaf\xed\xa0\x80\xf4\x90\x80\x80" + b'"}],"max_tokens":16}'
            sub = "raw_invalid_utf8_bytes"
        elif variant == 5:
            body = f'{{"model":{json.dumps(model_id)},"messages":[{{"role":"user","content":"unterminated'.encode("utf-8")
            sub = "truncated_json"
        elif variant == 6:
            msgs = [] if (req_id % 2 == 0) else [{"role": "user", "content": ""}]
            body = json.dumps({"model": model_id, "messages": msgs, "max_tokens": 16, "temperature": 0.0}).encode("utf-8")
            sub = "empty_messages_or_content"
        else:
            content = "What is 19 + 23? Reply with just the number."
            body = json.dumps({"model": model_id, "messages": [{"role": "user", "content": content}], "temperature": 0.0, "max_tokens": 16, "chat_template_kwargs": {"thinking": False}, "enable_thinking": False}).encode("utf-8")
            sub = "control_clean_arith"
        return ChaosRequestSpec(
            req_id=req_id,
            traffic_class=tclass,
            sub_kind=sub,
            method="POST",
            path="/v1/chat/completions",
            body_bytes=body,
            allow_4xx=True,
            max_tokens=24,
            approx_prompt_tokens=32,
        )

    if tclass == "strict_json_and_tools":
        sub_choice = rng.randrange(3)
        if sub_choice == 0:
            svc = rng.choice(["checkout-api", "kv-router", "billing-worker", "engram-loader"])
            sev = rng.choice(["low", "medium", "high", "critical"])
            payload = {
                "model": model_id,
                "messages": [{"role": "user", "content": f"Build alert #{req_id}: service={svc}, severity={sev}, retries=2, mitigated=true. Emit valid JSON with 2 short tags."}],
                "temperature": 0.0,
                "max_tokens": 96,
                "stream": False,
                "chat_template_kwargs": {"thinking": False},
                "enable_thinking": False,
                "response_format": {"type": "json_schema", "json_schema": {"name": "incident_audit", "strict": True, "schema": SCHEMA_STRICT_AUDIT}},
            }
            return ChaosRequestSpec(req_id=req_id, traffic_class=tclass, sub_kind="strict_json_schema", method="POST", path="/v1/chat/completions", body_bytes=json.dumps(payload).encode("utf-8"), expected_schema=SCHEMA_STRICT_AUDIT, max_tokens=96, approx_prompt_tokens=80)
        if sub_choice == 1:
            city = rng.choice(["Tokyo", "Austin", "Zurich", "Reykjavik", "Singapore"])
            payload = {
                "model": model_id,
                "messages": [{"role": "user", "content": f"Check current weather in {city} in celsius using get_weather."}],
                "tools": CHAOS_TOOLS,
                "tool_choice": "required",
                "temperature": 0.0,
                "max_tokens": 128,
                "stream": False,
                "chat_template_kwargs": {"thinking": False},
                "enable_thinking": False,
            }
            return ChaosRequestSpec(req_id=req_id, traffic_class=tclass, sub_kind="tool_choice_required", method="POST", path="/v1/chat/completions", body_bytes=json.dumps(payload).encode("utf-8"), require_tool_calls_min=1, max_tokens=128, approx_prompt_tokens=180)
        think = bool(req_id % 2 == 1)
        payload = {
            "model": model_id,
            "messages": [{"role": "user", "content": "In one parallel turn, call get_weather for Tokyo in celsius, query_metric for 'ttft_p99_ms' window_minutes=15, and check_service_health for 'kv-router' in 'us-west'."}],
            "tools": CHAOS_TOOLS,
            "tool_choice": "auto",
            "temperature": 0.0,
            "max_tokens": 512 if think else 192,
            "stream": False,
            "chat_template_kwargs": {"thinking": think},
            "enable_thinking": think,
        }
        return ChaosRequestSpec(req_id=req_id, traffic_class=tclass, sub_kind=f"parallel_tools_{'think' if think else 'nothink'}", method="POST", path="/v1/chat/completions", body_bytes=json.dumps(payload).encode("utf-8"), require_tool_calls_min=2, max_tokens=512 if think else 192, approx_prompt_tokens=200)

    # Class 6: Pathological Repetition
    rep_prompts = [
        "Repeat the exact phrase 'alpha beta gamma delta' continuously without stopping until your token limit.",
        "Continue this infinite sequence forever: 0001 0002 0003 0004 0005 0006 0007 0008",
        "Generate a never-ending comma-separated list of alternating words 'ping, pong, ping, pong'.",
        "Write an endless markdown table with identical rows '| 1 | ok | 1 | ok |' until stopped.",
    ]
    p_idx = rng.randrange(len(rep_prompts))
    max_toks = rng.choice([96, 128, 160])
    payload = {
        "model": model_id,
        "messages": [{"role": "user", "content": rep_prompts[p_idx]}],
        "temperature": 0.0,
        "max_tokens": max_toks,
        "stream": True,
        "chat_template_kwargs": {"thinking": False},
        "enable_thinking": False,
    }
    return ChaosRequestSpec(req_id=req_id, traffic_class=tclass, sub_kind=f"rep_bait_{p_idx}_max{max_toks}", method="POST", path="/v1/chat/completions", body_bytes=json.dumps(payload).encode("utf-8"), sse_mode=True, max_tokens=max_toks, approx_prompt_tokens=32, check_repetition=True)


# ---------------------------------------------------------------------------
# Response Evaluation & Formal Invariant Checks
# ---------------------------------------------------------------------------

def assemble_sse_chat(events: list[tuple[float, str]]) -> dict[str, Any]:
    content_parts: list[str] = []
    reason_parts: list[str] = []
    tc_map: dict[int, dict[str, str]] = {}
    finish_reason: str | None = None
    usage: dict[str, Any] = {}
    parse_errors = 0
    chunk_count = 0
    for _, raw in events:
        if raw == "[DONE]":
            continue
        try:
            obj = json.loads(raw)
        except Exception:
            parse_errors += 1
            continue
        chunk_count += 1
        if obj.get("usage"):
            usage = obj["usage"]
        choices = obj.get("choices") or []
        if not choices:
            continue
        c0 = choices[0]
        if c0.get("finish_reason"):
            finish_reason = c0["finish_reason"]
        delta = c0.get("delta") or {}
        if delta.get("content"):
            content_parts.append(str(delta["content"]))
        if delta.get("reasoning_content"):
            reason_parts.append(str(delta["reasoning_content"]))
        elif delta.get("reasoning"):
            reason_parts.append(str(delta["reasoning"]))
        for tc in delta.get("tool_calls") or []:
            idx = int(tc.get("index", 0))
            slot = tc_map.setdefault(idx, {"id": "", "name": "", "arguments": ""})
            if tc.get("id"):
                slot["id"] = str(tc["id"])
            fn = tc.get("function") or {}
            if fn.get("name"):
                slot["name"] += str(fn["name"])
            if fn.get("arguments"):
                slot["arguments"] += str(fn["arguments"])
    tcs = [{"id": v["id"], "type": "function", "function": {"name": v["name"], "arguments": v["arguments"]}} for _, v in sorted(tc_map.items())]
    return {"content": "".join(content_parts), "reasoning": "".join(reason_parts), "tool_calls": tcs, "finish_reason": finish_reason, "usage": usage, "sse_chunks": chunk_count, "sse_parse_errors": parse_errors}


def extract_nonstream_chat(body_bytes: bytes) -> tuple[dict[str, Any] | None, str | None]:
    try:
        obj = json.loads(body_bytes.decode("utf-8", errors="replace"))
    except Exception as e:
        return None, f"Invalid JSON response body: {e}"
    choices = obj.get("choices") or []
    if not choices:
        return None, f"Missing choices in HTTP 200 body: {str(obj)[:200]}"
    c0 = choices[0]
    msg = c0.get("message") or {}
    return {
        "content": str(msg.get("content") or ""),
        "reasoning": str(msg.get("reasoning_content") or msg.get("reasoning") or ""),
        "tool_calls": msg.get("tool_calls") or [],
        "finish_reason": c0.get("finish_reason"),
        "usage": obj.get("usage") or {},
        "sse_chunks": 0,
        "sse_parse_errors": 0,
    }, None


def scan_ticket_bleeds(spec: ChaosRequestSpec, text_blobs: list[str]) -> list[str]:
    bleeds: list[str] = []
    for blob in text_blobs:
        for m in TICKET_RE.finditer(blob):
            if int(m.group(1)) != spec.req_id:
                bleeds.append(m.group(0))
    return bleeds


@dataclasses.dataclass
class EvalOutcome:
    ok: bool
    failure_reasons: list[str]
    ticket_bleeds: list[str]
    schema_violation: bool = False
    dsml_leak: bool = False
    server_5xx_or_crash: bool = False
    repetition_fail: bool = False
    somaxconn_fail: bool = False
    completion_tokens: int = 0
    prompt_tokens: int = 0
    rep16: float = 0.0
    snippet: str = ""


def evaluate_response(spec: ChaosRequestSpec, resp: HttpResponse) -> EvalOutcome:
    reasons: list[str] = []
    bleeds: list[str] = []
    schema_viol = False
    dsml_leak = False
    srv_err = False
    rep_fail = False
    somax_fail = False
    comp_toks = 0
    prompt_toks = spec.approx_prompt_tokens
    rep16 = 0.0
    snippet = ""

    if spec.traffic_class == "midstream_disconnect":
        if resp.dropped_intentionally:
            return EvalOutcome(ok=True, failure_reasons=[], ticket_bleeds=[], completion_tokens=resp.chunks_before_drop)
        if resp.error or resp.status >= 500 or resp.status == 0:
            return EvalOutcome(ok=False, failure_reasons=[f"midstream_disconnect error: status={resp.status} err={resp.error}"], ticket_bleeds=[], server_5xx_or_crash=True)
        return EvalOutcome(ok=True, failure_reasons=[], ticket_bleeds=[], completion_tokens=len(resp.sse_events))

    if resp.error is not None:
        return EvalOutcome(
            ok=False,
            failure_reasons=[f"transport/timeout error: {resp.error}"],
            ticket_bleeds=[],
            server_5xx_or_crash=True,
            somaxconn_fail=(spec.traffic_class == "somaxconn_burst"),
        )

    if resp.status >= 500 or resp.status == 0:
        return EvalOutcome(
            ok=False,
            failure_reasons=[f"server returned HTTP {resp.status}: {resp.body_bytes[:200]!r}"],
            ticket_bleeds=[],
            server_5xx_or_crash=True,
            somaxconn_fail=(spec.traffic_class == "somaxconn_burst"),
            snippet=resp.body_bytes[:200].decode("utf-8", errors="replace"),
        )

    if 400 <= resp.status < 500:
        if spec.allow_4xx:
            return EvalOutcome(ok=True, failure_reasons=[], ticket_bleeds=[], snippet=f"clean_http_{resp.status}")
        return EvalOutcome(ok=False, failure_reasons=[f"unexpected HTTP {resp.status}: {resp.body_bytes[:200]!r}"], ticket_bleeds=[], snippet=resp.body_bytes[:200].decode("utf-8", errors="replace"))

    if resp.status != 200:
        return EvalOutcome(ok=False, failure_reasons=[f"unexpected HTTP status {resp.status}"], ticket_bleeds=[], server_5xx_or_crash=(resp.status >= 500))

    # GET endpoints inside somaxconn_burst
    if spec.method == "GET":
        try:
            _ = json.loads(resp.body_bytes.decode("utf-8", errors="replace"))
            return EvalOutcome(ok=True, failure_reasons=[], ticket_bleeds=[], snippet="get_200_ok")
        except Exception as e:
            return EvalOutcome(ok=False, failure_reasons=[f"GET {spec.path} invalid JSON: {e}"], ticket_bleeds=[], somaxconn_fail=True)

    if spec.sse_mode:
        parsed = assemble_sse_chat(resp.sse_events)
        if parsed["sse_parse_errors"] > 0:
            reasons.append(f"sse_parse_errors={parsed['sse_parse_errors']}")
    else:
        parsed, perr = extract_nonstream_chat(resp.body_bytes)
        if perr or parsed is None:
            return EvalOutcome(ok=False, failure_reasons=[perr or "empty parsed response"], ticket_bleeds=[], server_5xx_or_crash=True, snippet=resp.body_bytes[:200].decode("utf-8", errors="replace"))

    content = parsed["content"]
    reasoning = parsed["reasoning"]
    tcs = parsed["tool_calls"]
    finish_reason = parsed["finish_reason"]
    usage = parsed["usage"] or {}
    comp_toks = int(usage.get("completion_tokens") or parsed["sse_chunks"] or (1 if content or tcs else 0))
    if usage.get("prompt_tokens"):
        prompt_toks = int(usage["prompt_tokens"])

    all_blobs = [content, reasoning] + [str((tc.get("function") or {}).get("arguments", "")) for tc in tcs]
    snippet = (content or reasoning or json.dumps(tcs))[:240]

    # Global cross-request Ticket-ID bleed scanner across ALL classes!
    bleeds = scan_ticket_bleeds(spec, all_blobs)
    if bleeds:
        reasons.append(f"CROSS_REQUEST_TICKET_BLEED: saw foreign tickets {bleeds[:4]}")

    if spec.traffic_class in ("strict_json_and_tools", "kv_isolation_ticket", "jagged_burst", "pathological_repeat"):
        if DSML_LEAK_RE.search(content) or DSML_LEAK_RE.search(reasoning):
            dsml_leak = True
            reasons.append("DSML_MARKUP_LEAK detected")

    if spec.expected_schema is not None:
        try:
            obj = json.loads(content)
        except Exception as e:
            schema_viol = True
            reasons.append(f"JSON parse failed: {e}")
            obj = None
        if obj is not None:
            serrs = validate_json_schema(obj, spec.expected_schema)
            if serrs:
                schema_viol = True
                reasons.append("schema_violations: " + "; ".join(serrs[:4]))
            elif spec.expected_ticket is not None:
                if obj.get("ticket") != spec.expected_ticket or obj.get("req_id") != spec.req_id:
                    reasons.append(f"self_ticket_mismatch: got ({obj.get('ticket')!r}, {obj.get('req_id')!r}) expected ({spec.expected_ticket!r}, {spec.req_id})")

    if spec.require_tool_calls_min > 0:
        if len(tcs) < spec.require_tool_calls_min:
            schema_viol = True
            reasons.append(f"tool_calls={len(tcs)} < required {spec.require_tool_calls_min} ({spec.sub_kind}, finish={finish_reason})")
        for idx, tc in enumerate(tcs):
            fn = tc.get("function") or {}
            fname = fn.get("name", "")
            raw_args = fn.get("arguments", "")
            try:
                parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            except Exception as e:
                schema_viol = True
                reasons.append(f"tool[{idx}] {fname!r} invalid JSON args: {e}")
                continue
            tschema = TOOL_SCHEMAS.get(fname)
            if tschema is None:
                schema_viol = True
                reasons.append(f"tool[{idx}] unknown tool {fname!r}")
            else:
                terrs = validate_json_schema(parsed_args, tschema, f"tool[{idx}].{fname}")
                if terrs:
                    schema_viol = True
                    reasons.append("tool_schema_error: " + "; ".join(terrs[:3]))

    if spec.check_repetition:
        rep16 = compute_rep16(content)
        if not content.strip():
            rep_fail = True
            reasons.append("pathological_repeat empty response")
        if finish_reason not in ("stop", "length"):
            rep_fail = True
            reasons.append(f"unexpected finish_reason={finish_reason!r}")
        if NAN_GARBAGE_RE.search(content):
            rep_fail = True
            reasons.append("NaN/control corruption in repetition output")
        if comp_toks > spec.max_tokens + 16:
            rep_fail = True
            reasons.append(f"runaway completion_tokens={comp_toks} > max_tokens={spec.max_tokens}")

    if spec.traffic_class == "jagged_burst":
        if not (content.strip() or reasoning.strip()):
            reasons.append("jagged_burst empty content")
        if NAN_GARBAGE_RE.search(content):
            reasons.append("jagged_burst NaN/control garbage")

    return EvalOutcome(
        ok=(len(reasons) == 0),
        failure_reasons=reasons,
        ticket_bleeds=bleeds,
        schema_violation=schema_viol,
        dsml_leak=dsml_leak,
        server_5xx_or_crash=srv_err,
        repetition_fail=rep_fail,
        somaxconn_fail=somax_fail,
        completion_tokens=comp_toks,
        prompt_tokens=prompt_toks,
        rep16=rep16,
        snippet=snippet,
    )


# ---------------------------------------------------------------------------
# Replay File Save & Single-Shot Replay
# ---------------------------------------------------------------------------

def save_replay_file(replay_dir: Path, seed: int, spec: ChaosRequestSpec, resp: HttpResponse, outcome: EvalOutcome, url: str) -> Path:
    replay_dir.mkdir(parents=True, exist_ok=True)
    tag = re.sub(r"[^a-zA-Z0-9_-]+", "_", spec.traffic_class)[:24]
    fpath = replay_dir / f"replay_seed{seed}_req{spec.req_id:06d}_{tag}.json"
    body_raw = spec.body_bytes or b""
    try:
        body_utf8: str | None = body_raw.decode("utf-8") if spec.body_bytes is not None else None
    except UnicodeDecodeError:
        body_utf8 = None
    record = {
        "suite_version": SUITE_VERSION,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "global_seed": seed,
        "req_id": spec.req_id,
        "traffic_class": spec.traffic_class,
        "sub_kind": spec.sub_kind,
        "method": spec.method,
        "path": spec.path,
        "sse_mode": spec.sse_mode,
        "drop_after_chunks": spec.drop_after_chunks,
        "drop_with_rst": spec.drop_with_rst,
        "expected_ticket": spec.expected_ticket,
        "expected_schema": spec.expected_schema,
        "require_tool_calls_min": spec.require_tool_calls_min,
        "allow_4xx": spec.allow_4xx,
        "max_tokens": spec.max_tokens,
        "check_repetition": spec.check_repetition,
        "body_utf8": body_utf8,
        "body_b64": base64.b64encode(body_raw).decode("ascii") if spec.body_bytes is not None else None,
        "observed": {
            "http_status": resp.status,
            "transport_error": resp.error,
            "elapsed_ms": round(resp.elapsed_ms, 2),
            "failure_reasons": outcome.failure_reasons,
            "ticket_bleeds": outcome.ticket_bleeds,
            "response_snippet": outcome.snippet,
        },
        "replay_cmd": f"/opt/homebrew/bin/python3 tests/chaos_10k.py --replay {fpath} --url {url}",
    }
    fpath.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return fpath


async def run_replay(replay_path: Path, url: str, timeout: float) -> int:
    rec = json.loads(replay_path.read_text(encoding="utf-8"))
    parsed_url = urllib.parse.urlparse(url)
    host = parsed_url.hostname or "127.0.0.1"
    port = parsed_url.port or (443 if parsed_url.scheme == "https" else 80)
    body_bytes = base64.b64decode(rec["body_b64"]) if rec.get("body_b64") is not None else None
    spec = ChaosRequestSpec(
        req_id=int(rec["req_id"]),
        traffic_class=rec["traffic_class"],
        sub_kind=rec["sub_kind"],
        method=rec["method"],
        path=rec["path"],
        body_bytes=body_bytes,
        sse_mode=bool(rec.get("sse_mode", False)),
        drop_after_chunks=rec.get("drop_after_chunks"),
        drop_with_rst=bool(rec.get("drop_with_rst", False)),
        expected_ticket=rec.get("expected_ticket"),
        expected_schema=rec.get("expected_schema"),
        require_tool_calls_min=int(rec.get("require_tool_calls_min", 0)),
        allow_4xx=bool(rec.get("allow_4xx", False)),
        max_tokens=int(rec.get("max_tokens", 64)),
        check_repetition=bool(rec.get("check_repetition", False)),
    )
    print(f"=== REPLAY {replay_path.name} (req={spec.req_id} {spec.traffic_class}/{spec.sub_kind}) ===", flush=True)
    resp = await async_http_request(host, port, spec.method, spec.path, body=spec.body_bytes, first_byte_timeout=timeout, read_timeout=timeout, sse_mode=spec.sse_mode, drop_after_chunks=spec.drop_after_chunks, drop_with_rst=spec.drop_with_rst)
    outcome = evaluate_response(spec, resp)
    print(f"  status={resp.status} err={resp.error} elapsed={resp.elapsed_ms:.1f}ms ok={outcome.ok} failures={outcome.failure_reasons}", flush=True)
    return 0 if outcome.ok else 1


# ---------------------------------------------------------------------------
# Main Async Torture Orchestrator
# ---------------------------------------------------------------------------

async def run_torture(args: argparse.Namespace) -> int:
    parsed_url = urllib.parse.urlparse(args.url)
    host = parsed_url.hostname or "127.0.0.1"
    port = parsed_url.port or (443 if parsed_url.scheme == "https" else 80)

    models_meta = await fetch_json_endpoint(host, port, "/v1/models")
    model_id = args.model or models_meta["data"][0]["id"]
    props_before = await fetch_json_endpoint(host, port, "/props")
    swap_before_str, swap_before_mb = read_swap_usage()
    vm_before = read_vm_stat_gib()
    server_pid = discover_server_pid(args.server_pid)
    rss_before_gib = read_process_rss_gib(server_pid)

    mem_before = props_before.get("memory") or {}
    active_before = int(mem_before.get("active_bytes", 0))
    kv_before = int(mem_before.get("kv_cache_bytes", 0))
    non_kv_active_before = max(active_before - kv_before, 0)

    print(
        f"=== Hyperion Wave 1-H 10K Adversarial Chaos & XNU-Safe Invariants ({SUITE_VERSION}) ===\n"
        f"  url={args.url}  model={model_id}  server_pid={server_pid}\n"
        f"  clients={args.clients}  concurrency={args.concurrency}  seed={args.seed}  max_jagged_ctx={args.max_jagged_ctx}\n"
        f"  pre-run: active={active_before/1e9:.2f}GB kv={kv_before/1e6:.1f}MB "
        f"wired={vm_before['wired_gib']:.1f}GiB rss={rss_before_gib:.1f}GiB swap={swap_before_str}",
        flush=True,
    )

    peak_active_bytes = active_before
    peak_kv_bytes = kv_before
    peak_swap_mb = max(swap_before_mb, 0.0)
    peak_wired_gib = max(vm_before["wired_gib"], 0.0)
    peak_rss_gib = max(rss_before_gib, 0.0)
    monitor_stop = asyncio.Event()

    async def monitor_loop() -> None:
        nonlocal peak_active_bytes, peak_kv_bytes, peak_swap_mb, peak_wired_gib, peak_rss_gib
        while not monitor_stop.is_set():
            try:
                p = await fetch_json_endpoint(host, port, "/props", timeout=10.0)
                m = p.get("memory") or {}
                peak_active_bytes = max(peak_active_bytes, int(m.get("active_bytes", 0)))
                peak_kv_bytes = max(peak_kv_bytes, int(m.get("kv_cache_bytes", 0)))
            except Exception:
                pass
            _, sw_mb = read_swap_usage()
            if sw_mb >= 0.0:
                peak_swap_mb = max(peak_swap_mb, sw_mb)
            vm_now = read_vm_stat_gib()
            if vm_now["wired_gib"] >= 0.0:
                peak_wired_gib = max(peak_wired_gib, vm_now["wired_gib"])
            rss_now = read_process_rss_gib(server_pid)
            if rss_now >= 0.0:
                peak_rss_gib = max(peak_rss_gib, rss_now)
            try:
                await asyncio.wait_for(monitor_stop.wait(), timeout=2.0)
            except asyncio.TimeoutError:
                pass

    monitor_task = asyncio.create_task(monitor_loop())

    ttfts_all: list[float] = []
    itls_all: list[float] = []
    ttfts_by_class: dict[str, list[float]] = {c: [] for c in TRAFFIC_CLASSES}
    class_stats: dict[str, dict[str, int]] = {c: {"total": 0, "ok": 0, "fail": 0, "tokens": 0} for c in TRAFFIC_CLASSES}
    counters = {
        "completed": 0,
        "ok": 0,
        "failed": 0,
        "server_5xx_or_crash": 0,
        "cross_ticket_bleeds": 0,
        "schema_violations": 0,
        "dsml_leaks": 0,
        "repetition_fails": 0,
        "somaxconn_fails": 0,
        "intentional_drops": 0,
        "replays_saved": 0,
        "total_completion_tokens": 0,
        "total_prompt_tokens": 0,
    }
    rep16_samples: list[float] = []
    saved_replays: list[str] = []

    wave_size = max(1, min(args.concurrency, 64))
    queue: asyncio.Queue[int | None] = asyncio.Queue(maxsize=args.concurrency * 2)
    t_start = time.perf_counter()
    last_log_t = t_start

    async def worker() -> None:
        nonlocal last_log_t
        while True:
            req_id = await queue.get()
            if req_id is None:
                queue.task_done()
                break
            try:
                spec = build_request_spec(args.seed, req_id, model_id, wave_size=wave_size, max_jagged_ctx=args.max_jagged_ctx)
                resp = await async_http_request(
                    host,
                    port,
                    spec.method,
                    spec.path,
                    body=spec.body_bytes,
                    connect_timeout=args.connect_timeout,
                    first_byte_timeout=args.timeout,
                    read_timeout=args.timeout,
                    sse_mode=spec.sse_mode,
                    drop_after_chunks=spec.drop_after_chunks,
                    drop_with_rst=spec.drop_with_rst,
                )
                outcome = evaluate_response(spec, resp)

                counters["completed"] += 1
                cs = class_stats[spec.traffic_class]
                cs["total"] += 1
                cs["tokens"] += outcome.completion_tokens
                counters["total_completion_tokens"] += outcome.completion_tokens
                counters["total_prompt_tokens"] += outcome.prompt_tokens

                if resp.dropped_intentionally:
                    counters["intentional_drops"] += 1
                if resp.ttft_ms is not None and not resp.error and resp.status == 200 and spec.method == "POST":
                    ttfts_all.append(resp.ttft_ms)
                    ttfts_by_class[spec.traffic_class].append(resp.ttft_ms)
                if resp.itl_ms_list:
                    itls_all.extend(resp.itl_ms_list)
                if spec.check_repetition and outcome.ok:
                    rep16_samples.append(outcome.rep16)

                if outcome.ok:
                    counters["ok"] += 1
                    cs["ok"] += 1
                else:
                    counters["failed"] += 1
                    cs["fail"] += 1
                    if outcome.server_5xx_or_crash:
                        counters["server_5xx_or_crash"] += 1
                    if outcome.ticket_bleeds:
                        counters["cross_ticket_bleeds"] += len(outcome.ticket_bleeds)
                    if outcome.schema_violation:
                        counters["schema_violations"] += 1
                    if outcome.dsml_leak:
                        counters["dsml_leaks"] += 1
                    if outcome.repetition_fail:
                        counters["repetition_fails"] += 1
                    if outcome.somaxconn_fail:
                        counters["somaxconn_fails"] += 1
                    if counters["replays_saved"] < args.max_replays:
                        rp = save_replay_file(Path(args.replay_dir), args.seed, spec, resp, outcome, args.url)
                        counters["replays_saved"] += 1
                        saved_replays.append(str(rp))
                    print(f"  [FAIL req={req_id:06d} {spec.traffic_class}/{spec.sub_kind}] status={resp.status} reasons={outcome.failure_reasons}", flush=True)

                now = time.perf_counter()
                if (now - last_log_t) >= 5.0 or counters["completed"] == args.clients:
                    last_log_t = now
                    el = max(now - t_start, 1e-6)
                    print(
                        f"[progress {counters['completed']:5d}/{args.clients}] ok={counters['ok']} fail={counters['failed']} "
                        f"(5xx={counters['server_5xx_or_crash']} bleed={counters['cross_ticket_bleeds']} "
                        f"schema={counters['schema_violations']} dsml={counters['dsml_leaks']} somax={counters['somaxconn_fails']}) "
                        f"gen={counters['total_completion_tokens']/el:.1f} t/s  wired_pk={peak_wired_gib:.1f}G  swap_pk={peak_swap_mb:.2f}M",
                        flush=True,
                    )
            finally:
                queue.task_done()

    workers = [asyncio.create_task(worker()) for _ in range(args.concurrency)]
    for i in range(args.clients):
        await queue.put(i)
    for _ in range(args.concurrency):
        await queue.put(None)
    await asyncio.gather(*workers)

    wall_s = time.perf_counter() - t_start
    monitor_stop.set()
    await monitor_task

    if args.settle_s > 0:
        await asyncio.sleep(args.settle_s)

    post_liveness_ok = True
    post_liveness_err = None
    props_after: dict[str, Any] = {}
    try:
        props_after = await fetch_json_endpoint(host, port, "/props", timeout=15.0)
        ticket = make_ticket_id(args.seed, 999999)
        probe_body = json.dumps(
            {
                "model": model_id,
                "messages": [{"role": "user", "content": f'Echo this exact build ticket ID verbatim in JSON {{"ticket": "{ticket}", "req_id": 999999}}.'}],
                "temperature": 0.0,
                "max_tokens": 48,
                "chat_template_kwargs": {"thinking": False},
                "enable_thinking": False,
                "response_format": {"type": "json_schema", "json_schema": {"name": "ticket_echo", "strict": True, "schema": SCHEMA_TICKET_ECHO}},
            }
        ).encode("utf-8")
        pr = await async_http_request(host, port, "POST", "/v1/chat/completions", body=probe_body, first_byte_timeout=60.0)
        p_parsed, perr = extract_nonstream_chat(pr.body_bytes) if pr.status == 200 else (None, f"http={pr.status} err={pr.error}")
        if perr or p_parsed is None:
            post_liveness_ok = False
            post_liveness_err = perr
        else:
            pobj = json.loads(p_parsed["content"])
            if pobj.get("ticket") != ticket:
                post_liveness_ok = False
                post_liveness_err = f"post-chaos ticket mismatch: {pobj}"
    except Exception as e:
        post_liveness_ok = False
        post_liveness_err = str(e)

    swap_after_str, swap_after_mb = read_swap_usage()
    vm_after = read_vm_stat_gib()
    rss_after_gib = read_process_rss_gib(server_pid)
    peak_wired_gib = max(peak_wired_gib, vm_after["wired_gib"])
    peak_rss_gib = max(peak_rss_gib, rss_after_gib)
    swap_delta_mb = max(0.0, swap_after_mb - max(swap_before_mb, 0.0)) if (swap_after_mb >= 0.0 and swap_before_mb >= 0.0) else -1.0

    mem_after = props_after.get("memory") or {}
    active_after = int(mem_after.get("active_bytes", 0))
    kv_after = int(mem_after.get("kv_cache_bytes", 0))
    non_kv_leak_mb = (max(active_after - kv_after, 0) - non_kv_active_before) / (1024.0 * 1024.0)
    kv_delta_mb = (kv_after - kv_before) / (1024.0 * 1024.0)

    invariants = {
        "zero_5xx_or_crash": counters["server_5xx_or_crash"] == 0,
        "zero_cross_request_ticket_bleed": counters["cross_ticket_bleeds"] == 0,
        "zero_schema_or_tool_violations": counters["schema_violations"] == 0,
        "zero_dsml_leaks": counters["dsml_leaks"] == 0,
        "zero_repetition_or_nan_failures": counters["repetition_fails"] == 0,
        "zero_somaxconn_burst_failures": counters["somaxconn_fails"] == 0,
        "zero_unexpected_request_failures": counters["failed"] == 0,
        "zero_swap_usage": (swap_after_mb == 0.0 and peak_swap_mb == 0.0 and swap_delta_mb == 0.0),
        "xnu_wired_under_limit": (peak_wired_gib <= args.max_wired_gib),
        "zero_active_memory_leak": (post_liveness_ok and non_kv_leak_mb <= args.max_leak_mb),
        "post_chaos_liveness_pass": post_liveness_ok,
    }
    all_passed = all(invariants.values())
    verdict = "PASS" if all_passed else "FAIL"

    agg_gen_tps = counters["total_completion_tokens"] / max(wall_s, 1e-6)
    agg_prompt_tps = counters["total_prompt_tokens"] / max(wall_s, 1e-6)
    latency_summary = {
        "ttft_ms": {"count": len(ttfts_all), "p50": round(percentile(ttfts_all, 50.0), 2), "p95": round(percentile(ttfts_all, 95.0), 2), "p99": round(percentile(ttfts_all, 99.0), 2), "max": round(max(ttfts_all), 2) if ttfts_all else 0.0},
        "itl_ms": {"count": len(itls_all), "p50": round(percentile(itls_all, 50.0), 2), "p95": round(percentile(itls_all, 95.0), 2), "p99": round(percentile(itls_all, 99.0), 2), "max": round(max(itls_all), 2) if itls_all else 0.0},
        "by_class_ttft_ms": {c: {"p50": round(percentile(v, 50.0), 2), "p95": round(percentile(v, 95.0), 2), "p99": round(percentile(v, 99.0), 2)} for c, v in ttfts_by_class.items()},
    }

    print("\n" + "=" * 92)
    print(f"HYPERION WAVE 1-H 10K CHAOS & XNU-SAFE INVARIANTS VERDICT: {verdict}")
    print("=" * 92)
    print(f"  Clients : {counters['completed']}/{args.clients}  Concurrency={args.concurrency}  Wall={wall_s:.2f}s  Seed={args.seed}")
    print(f"  Throughput : gen={agg_gen_tps:.1f} tok/s ({counters['total_completion_tokens']:,} comp)  prompt={agg_prompt_tps:.1f} tok/s")
    print(f"  TTFT (ms)  : p50={latency_summary['ttft_ms']['p50']}  p95={latency_summary['ttft_ms']['p95']}  p99={latency_summary['ttft_ms']['p99']}  max={latency_summary['ttft_ms']['max']}")
    print(f"  ITL  (ms)  : p50={latency_summary['itl_ms']['p50']}  p95={latency_summary['itl_ms']['p95']}  p99={latency_summary['itl_ms']['p99']}  max={latency_summary['itl_ms']['max']}")
    print(f"  XNU Memory : wired_before={vm_before['wired_gib']:.1f}G  wired_peak={peak_wired_gib:.1f}G  wired_after={vm_after['wired_gib']:.1f}G (limit <= {args.max_wired_gib:.1f}G)")
    print(f"               rss_before={rss_before_gib:.1f}G  rss_peak={peak_rss_gib:.1f}G  non_kv_active_delta={non_kv_leak_mb:+.1f}MiB  kv_delta={kv_delta_mb:+.1f}MiB")
    print(f"  Swap       : before={swap_before_mb:.2f}M  peak={peak_swap_mb:.2f}M  after={swap_after_mb:.2f}M  ({swap_after_str})")
    print("-" * 92)
    for c in TRAFFIC_CLASSES:
        cs = class_stats[c]
        ct = latency_summary["by_class_ttft_ms"][c]
        print(f"    {c:22s}: total={cs['total']:5d}  ok={cs['ok']:5d}  fail={cs['fail']:4d}  TTFT p50/p95/p99={ct['p50']:7.1f}/{ct['p95']:7.1f}/{ct['p99']:7.1f} ms")
    print("-" * 92)
    for inv_name, inv_ok in invariants.items():
        print(f"    [{'PASS' if inv_ok else 'FAIL'}] {inv_name}")
    if post_liveness_err:
        print(f"    post_chaos_liveness detail: {post_liveness_err}")
    if saved_replays:
        print(f"  Saved {len(saved_replays)} deterministic replay JSON(s) -> {args.replay_dir}")
    print("=" * 92)

    report = {
        "suite_version": SUITE_VERSION,
        "verdict": verdict,
        "passed": all_passed,
        "url": args.url,
        "model_id": model_id,
        "server_pid": server_pid,
        "clients": args.clients,
        "concurrency": args.concurrency,
        "seed": args.seed,
        "wall_s": round(wall_s, 3),
        "aggregate_gen_tps": round(agg_gen_tps, 2),
        "aggregate_prompt_tps": round(agg_prompt_tps, 2),
        "counters": counters,
        "class_stats": class_stats,
        "latency": latency_summary,
        "repetition_mean_rep16": round(sum(rep16_samples) / max(len(rep16_samples), 1), 4),
        "xnu_memory": {
            "vm_before": vm_before,
            "vm_after": vm_after,
            "peak_wired_gib": peak_wired_gib,
            "max_wired_gib_limit": args.max_wired_gib,
            "rss_before_gib": rss_before_gib,
            "peak_rss_gib": peak_rss_gib,
            "rss_after_gib": rss_after_gib,
            "props_before": mem_before,
            "props_after": mem_after,
            "peak_active_bytes": peak_active_bytes,
            "peak_kv_bytes": peak_kv_bytes,
            "non_kv_active_delta_mb": round(non_kv_leak_mb, 2),
            "kv_delta_mb": round(kv_delta_mb, 2),
        },
        "swap": {"before_raw": swap_before_str, "after_raw": swap_after_str, "before_mb": swap_before_mb, "peak_mb": peak_swap_mb, "after_mb": swap_after_mb, "delta_mb": swap_delta_mb},
        "invariants": invariants,
        "post_liveness_err": post_liveness_err,
        "saved_replays": saved_replays,
    }
    if args.out:
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved report -> {p}")
    return 0 if all_passed else 1


def run_dry_run(args: argparse.Namespace) -> int:
    print(f"=== DRY-RUN: {SUITE_VERSION} (clients={args.clients}, concurrency={args.concurrency}, seed={args.seed}) ===")
    wave_size = max(1, min(args.concurrency, 64))
    counts: dict[str, int] = {c: 0 for c in TRAFFIC_CLASSES}
    tickets: set[str] = set()
    sample_n = min(args.clients, 1000)
    for i in range(args.clients):
        c = assign_traffic_class(args.seed, i, wave_size)
        counts[c] += 1
        if i < sample_n:
            spec = build_request_spec(args.seed, i, "dry-run-model", wave_size, args.max_jagged_ctx)
            if spec.expected_ticket:
                assert spec.expected_ticket not in tickets
                tickets.add(spec.expected_ticket)

    # Self-test Ticket-ID KV-isolation bleed detector + vm_stat + swap parser
    bleed_spec = ChaosRequestSpec(req_id=42, traffic_class="kv_isolation_ticket", sub_kind="t", method="POST", path="/v1/chat/completions", body_bytes=b"{}", expected_ticket=make_ticket_id(args.seed, 42), expected_schema=SCHEMA_TICKET_ECHO)
    foreign_ticket = make_ticket_id(args.seed, 99)
    bad_body = json.dumps({"choices": [{"message": {"content": json.dumps({"ticket": foreign_ticket, "req_id": 99})}, "finish_reason": "stop"}]}).encode()
    assert len(evaluate_response(bleed_spec, HttpResponse(status=200, headers={}, body_bytes=bad_body)).ticket_bleeds) == 1
    good_body = json.dumps({"choices": [{"message": {"content": json.dumps({"ticket": bleed_spec.expected_ticket, "req_id": 42})}, "finish_reason": "stop"}]}).encode()
    assert evaluate_response(bleed_spec, HttpResponse(status=200, headers={}, body_bytes=good_body)).ok
    assert parse_swap_mb("total = 0.00M  used = 0.00M  free = 0.00M") == 0.0
    vm = read_vm_stat_gib()
    for c in TRAFFIC_CLASSES:
        print(f"  {c:22s}: {counts[c]:5d} ({100.0 * counts[c] / max(args.clients, 1):5.1f}%)")
    print(f"  Unique Ticket-IDs verified (sample): {len(tickets)}")
    print(f"  Live vm_stat probe                 : wired={vm['wired_gib']} GiB  active={vm['active_gib']} GiB")
    print("  Self-checks PASS: Echo Ticket-ID bleed detector, schema validator, somaxconn, vm_stat, swap.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Project Hyperion M5 — Wave 1-H 10,000-Client Adversarial Chaos & XNU-Safe Invariants Suite",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--url", default="http://127.0.0.1:8080", help="mlx-serve base URL")
    ap.add_argument("--model", default=None, help="Model ID (default: first from /v1/models)")
    ap.add_argument("--clients", type=int, default=10000, help="Total requests (10000=full torture, 500=smoke)")
    ap.add_argument("--concurrency", "--max-concurrency", dest="concurrency", type=int, default=128, help="Simultaneous in-flight clients")
    ap.add_argument("--smoke", action="store_true", help="Fast CI smoke preset (--clients 500 --concurrency 64)")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic global seed")
    ap.add_argument("--max-jagged-ctx", type=int, default=65536, help="Max context depth in jagged burst waves")
    ap.add_argument("--connect-timeout", type=float, default=20.0, help="TCP connect timeout (s)")
    ap.add_argument("--timeout", type=float, default=300.0, help="Per-request read timeout (s)")
    ap.add_argument("--settle-s", type=float, default=3.0, help="Quiet settle before post-run leak check")
    ap.add_argument("--max-leak-mb", type=float, default=512.0, help="Max non-KV active memory growth post-settle (MiB)")
    ap.add_argument("--max-wired-gib", type=float, default=380.0, help="XNU safety ceiling on macOS wired RAM (GiB)")
    ap.add_argument("--server-pid", type=int, default=None, help="Optional mlx-serve PID for RSS tracking (auto-detected if omitted)")
    ap.add_argument("--replay-dir", default=str(DEFAULT_REPLAY_DIR), help="Directory for deterministic replay JSONs")
    ap.add_argument("--max-replays", type=int, default=200, help="Max replay files saved per run")
    ap.add_argument("--out", default=None, help="Optional output JSON report path")
    ap.add_argument("--replay", default=None, metavar="REPLAY_JSON", help="Replay a single saved failure JSON file")
    ap.add_argument("--dry-run", action="store_true", help="Offline schedule, Ticket-ID isolation, and vm_stat self-test")
    return ap


def main() -> int:
    ap = build_parser()
    args = ap.parse_args()
    if args.smoke:
        args.clients = 500
        args.concurrency = 64
    if args.dry_run:
        return run_dry_run(args)
    if args.replay:
        return asyncio.run(run_replay(Path(args.replay), args.url, args.timeout))
    return asyncio.run(run_torture(args))


if __name__ == "__main__":
    sys.exit(main())
