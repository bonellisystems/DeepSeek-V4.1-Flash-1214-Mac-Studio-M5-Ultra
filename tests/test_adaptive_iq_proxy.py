#!/usr/bin/env python3
"""Comprehensive unit & integration test suite for `bench/adaptive_iq_proxy.py`.

Spins up a local mock OpenAI SSE upstream server + `AdaptiveIQProxy` on ephemeral
loopback ports (`127.0.0.1:0`) and validates ALL 3 adaptive modes + helpers:
  1. Health / Models / Passthrough (JSON & SSE)
  2. DeepConf: C=1 confident fast-path (zero extra calls), low-confidence fork +
     online low-conf & 16-gram loop pruning (early upstream disconnect) + weighted vote
  3. Race-Verify: Python AST+assert sandbox, JSON Schema verifier, Tool-call schema
     verifier, SymPy boxed math verifier, and immediate cancellation of slow sibling lanes
  4. Belief-Scaffold & SearchEvo: MuSR belief ledger injection, SearchEvo L1/L2/L3/L4
     harness (evidence memory, anti-thrash, verify-before-exit nudge, loop/size trim),
     and deterministic local CPU Python/SymPy `<calc>` hook (< 5 ms fast path)
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
import unittest
from pathlib import Path
from typing import Any, Callable
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = REPO_ROOT / "bench"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from adaptive_iq_proxy import (  # noqa: E402
    AdaptiveIQProxy,
    BELIEF_SCAFFOLD_PROMPT,
    BranchResult,
    ProxyConfig,
    RollingNgramRepetitionGuard,
    SEARCHEVO_ANTI_THRASH_DIRECTIVE,
    SEARCHEVO_MEMORY_HEADER,
    SlidingWindowConfidence,
    _read_http_body,
    _read_http_headers,
    canonical_answer_key,
    eval_local_calc,
    extract_last_boxed,
    trim_looped_tail,
    verify_branch,
)


# ---------------------------------------------------------------------------
# Local Mock OpenAI SSE Upstream Server
# ---------------------------------------------------------------------------


class MockOpenAIUpstream:
    """Controllable local asyncio OpenAI SSE server tracking exact requests & early disconnects."""

    def __init__(self, handler: Callable[[dict[str, Any], int], list[dict[str, Any]]]) -> None:
        self.handler = handler
        self.server: asyncio.AbstractServer | None = None
        self.port: int = 0
        self.requests: list[dict[str, Any]] = []
        self.aborted_streams: int = 0
        self._call_seq: int = 0

    async def start(self) -> int:
        self.server = await asyncio.start_server(self._handle, "127.0.0.1", 0)
        self.port = int(self.server.sockets[0].getsockname()[1])
        return self.port

    async def stop(self) -> None:
        if self.server is not None:
            self.server.close()
            await self.server.wait_closed()
            self.server = None

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            req_line, headers = await _read_http_headers(reader)
            parts = req_line.split(" ")
            method, path = parts[0].upper(), parts[1]
            body = await _read_http_body(reader, headers) if method == "POST" else b""

            if method == "GET" and path == "/v1/models":
                payload = json.dumps({"object": "list", "data": [{"id": "mock-dsv41", "object": "model"}]}).encode()
                writer.write(
                    b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                    + f"Content-Length: {len(payload)}\r\nConnection: close\r\n\r\n".encode()
                    + payload
                )
                await writer.drain()
                return

            if method == "POST" and path == "/v1/chat/completions":
                req_json = json.loads(body.decode("utf-8"))
                self._call_seq += 1
                seq = self._call_seq
                self.requests.append(req_json)
                plan = self.handler(req_json, seq)

                writer.write(
                    b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                    b"Cache-Control: no-cache\r\nConnection: close\r\n\r\n"
                )
                await writer.drain()

                try:
                    for step in plan:
                        delay = float(step.get("delay", 0.0))
                        if delay > 0:
                            await asyncio.sleep(delay)
                        chunk = {
                            "id": f"mock-{seq}",
                            "object": "chat.completion.chunk",
                            "created": int(time.time()),
                            "model": "mock-dsv41",
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": step.get("delta", {}),
                                    "finish_reason": step.get("finish_reason"),
                                    **(
                                        {"logprobs": {"content": step["logprobs"]}}
                                        if "logprobs" in step
                                        else {}
                                    ),
                                }
                            ],
                            **({"usage": step["usage"]} if "usage" in step else {}),
                        }
                        writer.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
                        await writer.drain()
                        # Check if peer closed early
                        if reader.at_eof():
                            self.aborted_streams += 1
                            return
                    writer.write(b"data: [DONE]\n\n")
                    await writer.drain()
                except (ConnectionResetError, BrokenPipeError, ConnectionAbortedError, asyncio.CancelledError):
                    self.aborted_streams += 1
                    return
                return

            writer.write(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            await writer.drain()
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass


async def _http_call(
    port: int,
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    try:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else b""
        lines = [
            f"{method} {path} HTTP/1.1",
            f"Host: 127.0.0.1:{port}",
            "Connection: close",
        ]
        if headers:
            for k, v in headers.items():
                lines.append(f"{k}: {v}")
        if body:
            lines.append("Content-Type: application/json")
            lines.append(f"Content-Length: {len(body)}")
        writer.write(("\r\n".join(lines) + "\r\n\r\n").encode("latin-1") + body)
        await writer.drain()
        status_line, resp_headers = await _read_http_headers(reader)
        status_code = int(status_line.split(" ", 2)[1])
        resp_body = await _read_http_body(reader, resp_headers)
        return status_code, resp_headers, resp_body
    finally:
        writer.close()
        try:
            await writer.wait_closed()
        except Exception:
            pass


def _make_tok_steps(
    tokens: list[str],
    logprob: float,
    *,
    field: str = "content",
    delay: float = 0.0,
    finish: bool = True,
) -> list[dict[str, Any]]:
    steps: list[dict[str, Any]] = []
    for tok in tokens:
        steps.append(
            {
                "delay": delay,
                "delta": {field: tok},
                "logprobs": [{"token": tok, "logprob": logprob}],
            }
        )
    if finish:
        steps.append(
            {
                "delta": {},
                "finish_reason": "stop",
                "usage": {"prompt_tokens": 20, "completion_tokens": len(tokens), "total_tokens": 20 + len(tokens)},
            }
        )
    return steps


# ---------------------------------------------------------------------------
# Pure Unit Tests for Components
# ---------------------------------------------------------------------------


class TestAdaptiveComponents(unittest.TestCase):
    def test_sliding_window_confidence_and_16gram_guard(self) -> None:
        sw = SlidingWindowConfidence(window=8, min_tokens_for_trigger=4)
        for _ in range(6):
            sw.update(-0.02)
        self.assertTrue(sw.ready)
        self.assertGreater(sw.min_group_conf, 0.95)
        for _ in range(8):
            sw.update(-2.2)
        self.assertLess(sw.last_group_conf, 0.20)
        self.assertLess(sw.min_group_conf, 0.20)

        lg = RollingNgramRepetitionGuard(n=16, repeat_limit=3)
        phrase = " ".join(f"tok{i}" for i in range(16)) + " "
        self.assertFalse(lg.feed(phrase))
        self.assertFalse(lg.feed(phrase))
        self.assertTrue(lg.feed(phrase))

    def test_extract_boxed_and_canonical_key(self) -> None:
        self.assertEqual(extract_last_boxed(r"Thus \boxed{\frac{1877}{10}}."), r"\frac{1877}{10}")
        self.assertEqual(canonical_answer_key(r"Result: \boxed{ 42 }"), "BOXED:42")
        self.assertEqual(canonical_answer_key("Final answer: (C)"), "MCQ:C")

    def test_local_cpu_calc_fast_and_sympy(self) -> None:
        ok, val, ms = eval_local_calc("(17**3 - 5) // 4 + gcd(84, 36)")
        self.assertTrue(ok)
        self.assertEqual(val, str((17**3 - 5) // 4 + 12))
        self.assertLess(ms, 5.0, f"Fast arithmetic calc exceeded 5 ms: {ms:.2f} ms")

        # SymPy symbolic fallback
        ok2, val2, _ = eval_local_calc("(x**2 - 1)/(x - 1)")
        self.assertTrue(ok2, val2)
        self.assertEqual(val2.replace(" ", ""), "x+1")

    def test_trim_looped_tail(self) -> None:
        phrase = " ".join(f"tok{i}" for i in range(16))
        looped = f"Start reasoning cleanly. {phrase} {phrase} {phrase}"
        ng = tuple(f"tok{i}" for i in range(16))
        trimmed = trim_looped_tail(looped, ng)
        self.assertEqual(trimmed, f"Start reasoning cleanly. {phrase}")
        self.assertEqual(trimmed.count("tok0"), 1)


# ---------------------------------------------------------------------------
# End-to-End Asyncio Proxy Integration Tests (All 3 Adaptive Modes)
# ---------------------------------------------------------------------------


class TestAdaptiveIQProxyE2E(unittest.IsolatedAsyncioTestCase):
    async def test_health_models_and_passthrough_sse(self) -> None:
        def handler(req: dict[str, Any], seq: int) -> list[dict[str, Any]]:
            return _make_tok_steps(["Hello ", "world!"], -0.02)

        up = MockOpenAIUpstream(handler)
        up_port = await up.start()
        proxy = AdaptiveIQProxy(ProxyConfig(upstream=f"http://127.0.0.1:{up_port}", port=0, mode="passthrough"))
        p_port = await proxy.start()
        try:
            st, _, raw = await _http_call(p_port, "GET", "/health")
            self.assertEqual(st, 200)
            self.assertEqual(json.loads(raw)["status"], "ok")

            st, _, raw = await _http_call(p_port, "GET", "/v1/models")
            self.assertEqual(st, 200)
            self.assertEqual(json.loads(raw)["data"][0]["id"], "mock-dsv41")

            # Streaming SSE client request
            st, hdrs, raw = await _http_call(
                p_port,
                "POST",
                "/v1/chat/completions",
                {"model": "mock-dsv41", "messages": [{"role": "user", "content": "Hi"}], "stream": True},
            )
            self.assertEqual(st, 200)
            self.assertIn("text/event-stream", hdrs.get("content-type", ""))
            text = raw.decode("utf-8")
            self.assertIn("Hello world!", text)
            self.assertIn("data: [DONE]", text)
        finally:
            await proxy.stop()
            await up.stop()

    async def test_deepconf_fast_path_c1_zero_extra_calls(self) -> None:
        def handler(req: dict[str, Any], seq: int) -> list[dict[str, Any]]:
            return _make_tok_steps(["The ", "answer ", "is ", r"\boxed{42}", "."] * 2, -0.03)

        up = MockOpenAIUpstream(handler)
        up_port = await up.start()
        proxy = AdaptiveIQProxy(
            ProxyConfig(
                upstream=f"http://127.0.0.1:{up_port}",
                port=0,
                mode="deepconf",
                branches=3,
                conf_threshold=0.55,
                min_window_tokens=4,
            )
        )
        p_port = await proxy.start()
        try:
            st, hdrs, raw = await _http_call(
                p_port,
                "POST",
                "/v1/chat/completions",
                {"model": "mock-dsv41", "messages": [{"role": "user", "content": "6*7?"}]},
            )
            self.assertEqual(st, 200)
            self.assertEqual(hdrs.get("x-adaptive-mode-applied"), "deepconf")
            resp = json.loads(raw)
            self.assertEqual(len(up.requests), 1, "Confident fast-path must use ONLY C=1 upstream call")
            self.assertTrue(up.requests[0].get("logprobs"))
            self.assertFalse(resp["adaptive_meta"]["forked"])
            self.assertEqual(resp["adaptive_meta"]["path"], "fast_c1")
            self.assertIn(r"\boxed{42}", resp["choices"][0]["message"]["content"])
        finally:
            await proxy.stop()
            await up.stop()

    async def test_deepconf_low_conf_fork_online_prune_and_weighted_vote(self) -> None:
        loop_chunk = " ".join(f"w{i}" for i in range(16)) + " "

        def handler(req: dict[str, Any], seq: int) -> list[dict[str, Any]]:
            if seq == 1:
                # Pass-0: low confidence wrong answer -> triggers DeepConf fork!
                return _make_tok_steps(["hmm ", "maybe ", "unsure ", "guess ", "probably ", r"\boxed{13}"], -1.8)
            if seq == 2:
                # Sibling 1: 16-gram repetition loop in reasoning -> should be pruned online!
                steps = _make_tok_steps([loop_chunk] * 8, -0.1, field="reasoning_content", delay=0.015, finish=False)
                steps += _make_tok_steps([r"\boxed{999}"], -0.1, delay=0.05)
                return steps
            if seq == 3:
                # Sibling 2: sustained low confidence -> should be pruned online!
                return _make_tok_steps(["bad "] * 20 + [r"\boxed{777}"], -2.5, delay=0.015)
            # Siblings 3 & 4: high confidence right answer \boxed{42}
            return _make_tok_steps(["Checking ", "carefully: ", "6*7=", "42. ", "So ", r"\boxed{42}"], -0.04, delay=0.005)

        up = MockOpenAIUpstream(handler)
        up_port = await up.start()
        proxy = AdaptiveIQProxy(
            ProxyConfig(
                upstream=f"http://127.0.0.1:{up_port}",
                port=0,
                mode="deepconf",
                branches=4,
                conf_threshold=0.55,
                prune_threshold=0.45,
                min_window_tokens=4,
                ngram=16,
                loop_repeats=3,
            )
        )
        p_port = await proxy.start()
        try:
            st, _, raw = await _http_call(
                p_port,
                "POST",
                "/v1/chat/completions",
                {"model": "mock-dsv41", "messages": [{"role": "user", "content": "Hard math"}]},
            )
            self.assertEqual(st, 200)
            resp = json.loads(raw)
            meta = resp["adaptive_meta"]
            self.assertTrue(meta["forked"])
            self.assertEqual(meta["branches_launched"], 4)
            self.assertGreaterEqual(meta["branches_pruned_online"], 2)
            reasons = {r["reason"] for r in meta["pruned_reasons"]}
            self.assertIn("16gram_loop", reasons)
            self.assertTrue(any(r.startswith("c_group=") for r in reasons))
            self.assertIn(r"\boxed{42}", resp["choices"][0]["message"]["content"])
            self.assertEqual(meta["winning_key"], "BOXED:42")
            # All branches share identical prompt prefix messages
            for r_up in up.requests[1:]:
                self.assertEqual(r_up["messages"], up.requests[0]["messages"])
        finally:
            await proxy.stop()
            await up.stop()

    async def test_race_verify_python_sandbox_first_pass_cancels_slow_branch(self) -> None:
        def handler(req: dict[str, Any], seq: int) -> list[dict[str, Any]]:
            if seq == 1:
                # Fast but WRONG implementation (fails prompt assert fib(10) == 55)
                return _make_tok_steps(["```python\ndef fib(n):\n    return n\n```"], -0.05, delay=0.005)
            if seq == 2:
                # Passes AST + prompt assert fib(10) == 55 quickly!
                code = "```python\ndef fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n```"
                return _make_tok_steps([code], -0.05, delay=0.04)
            # Slow branch (would take ~4s if not cancelled!)
            return _make_tok_steps(["slow "] * 40, -0.05, delay=0.10)

        up = MockOpenAIUpstream(handler)
        up_port = await up.start()
        proxy = AdaptiveIQProxy(
            ProxyConfig(
                upstream=f"http://127.0.0.1:{up_port}",
                port=0,
                mode="race-verify",
                branches=3,
                verify_timeout=3.0,
            )
        )
        p_port = await proxy.start()
        try:
            t0 = time.monotonic()
            st, _, raw = await _http_call(
                p_port,
                "POST",
                "/v1/chat/completions",
                {
                    "model": "mock-dsv41",
                    "messages": [
                        {
                            "role": "user",
                            "content": "Write fib(n) in Python.\nassert fib(0) == 0\nassert fib(10) == 55",
                        }
                    ],
                },
            )
            wall = time.monotonic() - t0
            self.assertEqual(st, 200)
            resp = json.loads(raw)
            meta = resp["adaptive_meta"]
            self.assertTrue(meta["verified"])
            self.assertIn("ast+asserts", meta["verify_detail"])
            self.assertEqual(meta["branches_cancelled"], 1)
            self.assertLess(wall, 1.8, f"Slow sibling should have been cancelled early; took {wall:.2f}s")
            self.assertIn("a, b = b, a + b", resp["choices"][0]["message"]["content"])
        finally:
            await proxy.stop()
            await up.stop()

    async def test_race_verify_json_schema_and_sympy_and_tools(self) -> None:
        # 1. JSON Schema verification
        def json_handler(req: dict[str, Any], seq: int) -> list[dict[str, Any]]:
            if seq == 1:
                return _make_tok_steps(['{"name": "ok"}'], -0.05, delay=0.005)  # missing required "count"
            if seq == 2:
                return _make_tok_steps(['{"name": "ok", "count": 7}'], -0.05, delay=0.03)
            return _make_tok_steps(["slow "] * 30, -0.05, delay=0.10)

        up = MockOpenAIUpstream(json_handler)
        up_port = await up.start()
        proxy = AdaptiveIQProxy(ProxyConfig(upstream=f"http://127.0.0.1:{up_port}", port=0, mode="passthrough", branches=3))
        p_port = await proxy.start()
        try:
            # Opt-in via X-Adaptive-Mode header!
            st, hdrs, raw = await _http_call(
                p_port,
                "POST",
                "/v1/chat/completions",
                {
                    "model": "mock-dsv41",
                    "messages": [{"role": "user", "content": "Return JSON"}],
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {
                            "name": "item",
                            "schema": {
                                "type": "object",
                                "properties": {"name": {"type": "string"}, "count": {"type": "integer"}},
                                "required": ["name", "count"],
                            },
                        },
                    },
                },
                headers={"X-Adaptive-Mode": "race-verify"},
            )
            self.assertEqual(st, 200)
            self.assertEqual(hdrs.get("x-adaptive-mode-applied"), "race-verify")
            resp = json.loads(raw)
            self.assertTrue(resp["adaptive_meta"]["verified"])
            self.assertEqual(json.loads(resp["choices"][0]["message"]["content"]), {"name": "ok", "count": 7})
            self.assertEqual(resp["adaptive_meta"]["branches_cancelled"], 1)
        finally:
            await proxy.stop()
            await up.stop()

        # 2. SymPy boxed math verification
        def math_handler(req: dict[str, Any], seq: int) -> list[dict[str, Any]]:
            if seq == 1:
                return _make_tok_steps([r"Answer: \boxed{NaN}"], -0.05, delay=0.005)
            if seq == 2:
                return _make_tok_steps([r"Answer: \boxed{\frac{1877}{10}}"], -0.05, delay=0.03)
            return _make_tok_steps(["slow "] * 30, -0.05, delay=0.10)

        up2 = MockOpenAIUpstream(math_handler)
        up2_port = await up2.start()
        proxy2 = AdaptiveIQProxy(ProxyConfig(upstream=f"http://127.0.0.1:{up2_port}", port=0, mode="race-verify", branches=3))
        p2_port = await proxy2.start()
        try:
            st, _, raw = await _http_call(
                p2_port,
                "POST",
                "/v1/chat/completions",
                {"model": "mock-dsv41", "messages": [{"role": "user", "content": "Compute sample variance."}]},
            )
            self.assertEqual(st, 200)
            resp = json.loads(raw)
            self.assertTrue(resp["adaptive_meta"]["verified"])
            self.assertIn(r"\frac{1877}{10}", resp["choices"][0]["message"]["content"])
        finally:
            await proxy2.stop()
            await up2.stop()

        # 3. BFCL-style tool-call schema verification (rejects wrong enum/type, accepts valid typed args)
        def tool_handler(req: dict[str, Any], seq: int) -> list[dict[str, Any]]:
            if seq == 1:
                # Wrong enum value + wrong boolean type -> verifier must REJECT
                return [
                    {
                        "delay": 0.005,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "tc_bad",
                                    "type": "function",
                                    "function": {
                                        "name": "flight_search",
                                        "arguments": '{"origin":"SFO","cabin":"spaceship","direct_only":"nope"}',
                                    },
                                }
                            ]
                        },
                        "finish_reason": "tool_calls",
                    }
                ]
            if seq == 2:
                return [
                    {
                        "delay": 0.03,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "tc_ok",
                                    "type": "function",
                                    "function": {
                                        "name": "flight_search",
                                        "arguments": '{"origin":"SFO","cabin":"business","direct_only":true}',
                                    },
                                }
                            ]
                        },
                        "finish_reason": "tool_calls",
                    }
                ]
            return _make_tok_steps(["slow "] * 30, -0.05, delay=0.10)

        up3 = MockOpenAIUpstream(tool_handler)
        up3_port = await up3.start()
        proxy3 = AdaptiveIQProxy(ProxyConfig(upstream=f"http://127.0.0.1:{up3_port}", port=0, mode="race-verify", branches=3))
        p3_port = await proxy3.start()
        try:
            st, _, raw = await _http_call(
                p3_port,
                "POST",
                "/v1/chat/completions",
                {
                    "model": "mock-dsv41",
                    "messages": [{"role": "user", "content": "Book nonstop business from SFO"}],
                    "tools": [
                        {
                            "type": "function",
                            "function": {
                                "name": "flight_search",
                                "parameters": {
                                    "type": "object",
                                    "properties": {
                                        "origin": {"type": "string"},
                                        "cabin": {"type": "string", "enum": ["economy", "business", "first"]},
                                        "direct_only": {"type": "boolean"},
                                    },
                                    "required": ["origin", "cabin"],
                                },
                            },
                        }
                    ],
                },
            )
            self.assertEqual(st, 200)
            resp = json.loads(raw)
            self.assertTrue(resp["adaptive_meta"]["verified"])
            self.assertIn("tool_calls", resp["adaptive_meta"]["verify_detail"])
            self.assertEqual(resp["adaptive_meta"]["branches_cancelled"], 1)
            tc0 = resp["choices"][0]["message"]["tool_calls"][0]
            self.assertEqual(json.loads(tc0["function"]["arguments"])["cabin"], "business")
        finally:
            await proxy3.stop()
            await up3.stop()

    async def test_belief_scaffold_and_cpu_calc_hook(self) -> None:
        def handler(req: dict[str, Any], seq: int) -> list[dict[str, Any]]:
            if seq == 1:
                return _make_tok_steps(
                    ["Let me compute <calc>(17**3 - 5) // 4</calc>."],
                    -0.05,
                    field="reasoning_content",
                )
            # Second turn should have received deterministic CPU <calc_result>1227</calc_result>
            last_user = req["messages"][-1]["content"]
            val = "1227" if "1227" in last_user else "WRONG"
            return _make_tok_steps([f"Alice believes the key is in the box; total={val}."], -0.02)

        up = MockOpenAIUpstream(handler)
        up_port = await up.start()
        proxy = AdaptiveIQProxy(ProxyConfig(upstream=f"http://127.0.0.1:{up_port}", port=0, mode="belief-scaffold"))
        p_port = await proxy.start()
        try:
            st, _, raw = await _http_call(
                p_port,
                "POST",
                "/v1/chat/completions",
                {
                    "model": "mock-dsv41",
                    "messages": [{"role": "user", "content": "Alice put the key in the box and left. Bob moved it to the drawer."}],
                },
            )
            self.assertEqual(st, 200)
            resp = json.loads(raw)
            sys_msg = up.requests[0]["messages"][0]["content"]
            self.assertIn(BELIEF_SCAFFOLD_PROMPT, sys_msg)
            self.assertEqual(len(up.requests), 2)
            self.assertEqual(resp["adaptive_meta"]["calc_events"][0]["result"], "1227")
            self.assertLess(resp["adaptive_meta"]["calc_events"][0]["elapsed_ms"], 5.0)
            self.assertIn("total=1227", resp["choices"][0]["message"]["content"])
        finally:
            await proxy.stop()
            await up.stop()

    async def test_searchevo_4layer_harness_and_verify_before_exit(self) -> None:
        def handler(req: dict[str, Any], seq: int) -> list[dict[str, Any]]:
            if seq == 1:
                # First attempt outputs invalid JSON -> triggers L3 Verify-Before-Exit nudge!
                return _make_tok_steps(["not valid json {"], -0.05)
            # Retry after L3 nudge fixes JSON cleanly
            return _make_tok_steps(['{"verified": true, "answer": 99}'], -0.02)

        up = MockOpenAIUpstream(handler)
        up_port = await up.start()
        proxy = AdaptiveIQProxy(ProxyConfig(upstream=f"http://127.0.0.1:{up_port}", port=0, mode="passthrough"))
        p_port = await proxy.start()
        try:
            huge_tool_out = "HEAD_DATA " + ("x" * 10000) + " TAIL_DATA"
            messages = [
                {"role": "user", "content": "Investigate and return JSON."},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "search", "arguments": '{"q":"foo"}'}}],
                },
                {"role": "tool", "tool_call_id": "c1", "content": huge_tool_out},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "search", "arguments": '{"q":"foo"}'}}],
                },
                {"role": "tool", "tool_call_id": "c2", "content": "No new hits."},
            ]
            st, _, raw = await _http_call(
                p_port,
                "POST",
                "/v1/chat/completions",
                {
                    "model": "mock-dsv41",
                    "messages": messages,
                    "response_format": {"type": "json_object"},
                    "extra_body": {"adaptive_mode": "searchevo"},
                },
            )
            self.assertEqual(st, 200)
            resp = json.loads(raw)
            meta = resp["adaptive_meta"]
            self.assertEqual(meta["mode"], "searchevo")
            self.assertGreaterEqual(meta["l1_evidence_items"], 2)
            self.assertTrue(meta["l2_anti_thrash_triggered"])
            self.assertGreaterEqual(meta["l4_trimmed_msgs"], 1)
            self.assertTrue(meta["l3_verify_nudge_triggered"])
            self.assertTrue(meta["verified"])
            self.assertEqual(json.loads(resp["choices"][0]["message"]["content"]), {"verified": True, "answer": 99})

            # Confirm L1 memory, L2 anti-thrash, and L4 trim were actually sent upstream
            sent0 = up.requests[0]["messages"]
            self.assertIn(SEARCHEVO_MEMORY_HEADER, sent0[0]["content"])
            self.assertTrue(any(SEARCHEVO_ANTI_THRASH_DIRECTIVE in str(m.get("content", "")) for m in sent0))
            tool_c1 = next(m for m in sent0 if m.get("tool_call_id") == "c1")["content"]
            self.assertIn("HEAD_DATA", tool_c1)
            self.assertIn("TAIL_DATA", tool_c1)
            self.assertIn("SearchEvo L4 trimmed", tool_c1)
            self.assertLess(len(tool_c1), 8500)
        finally:
            await proxy.stop()
            await up.stop()

    async def test_adaptive_mode_confident_suffix_single_call(self) -> None:
        def handler(req: dict[str, Any], seq: int) -> list[dict[str, Any]]:
            steps = _make_tok_steps(["Step 1: ", "6 * 7 = ", "42. ", "Verified."], -0.02, field="reasoning_content", finish=False)
            steps += _make_tok_steps([r"\boxed{42}"], -0.02, field="content")
            return steps

        up = MockOpenAIUpstream(handler)
        up_port = await up.start()
        # Proxy defaults to passthrough; `<model>-adaptive` suffix must activate adaptive & strip suffix!
        proxy = AdaptiveIQProxy(
            ProxyConfig(
                upstream=f"http://127.0.0.1:{up_port}",
                port=0,
                mode="passthrough",
                branches=3,
                conf_threshold=0.55,
                min_window_tokens=3,
            )
        )
        p_port = await proxy.start()
        try:
            st, hdrs, raw = await _http_call(
                p_port,
                "POST",
                "/v1/chat/completions",
                {"model": "mock-dsv41-adaptive", "messages": [{"role": "user", "content": "6*7?"}]},
            )
            self.assertEqual(st, 200)
            self.assertEqual(hdrs.get("x-adaptive-mode-applied"), "adaptive")
            resp = json.loads(raw)
            self.assertEqual(len(up.requests), 1, "Confident -adaptive request must make exactly 1 upstream call")
            self.assertEqual(up.requests[0]["model"], "mock-dsv41")
            self.assertTrue(up.requests[0].get("logprobs"))
            meta = resp["adaptive_meta"]
            self.assertEqual(meta["mode"], "adaptive")
            self.assertFalse(meta["forked"])
            self.assertEqual(meta["upstream_calls"], 1)
            self.assertEqual(meta["fork_prefix_chars"], 0)
            self.assertTrue(meta["model_suffix_stripped"])
            self.assertIn(r"\boxed{42}", resp["choices"][0]["message"]["content"])
        finally:
            await proxy.stop()
            await up.stop()

    async def test_adaptive_mode_midstream_kv_fork_and_loop_trim(self) -> None:
        # Part 1: Low-confidence drop mid-stream inside reasoning_content forks with continue_final_message=True
        def low_conf_handler(req: dict[str, Any], seq: int) -> list[dict[str, Any]]:
            if seq == 1:
                steps = _make_tok_steps(["Check ", "step 1: ", "hmm "], -0.05, field="reasoning_content", finish=False)
                steps += _make_tok_steps(["maybe ", "unsure ", "guess "], -2.2, field="reasoning_content", finish=False)
                steps += _make_tok_steps(["tail_must_not_be_reached "], -2.2, field="reasoning_content", delay=0.05, finish=False)
                steps += _make_tok_steps([r"\boxed{13}"], -2.2, field="content", delay=0.05)
                return steps
            if seq == 2:
                # Sibling 1: low confidence -> pruned online
                return _make_tok_steps(["bad "] * 12 + [r"\boxed{999}"], -2.6, field="reasoning_content", delay=0.01)
            # Siblings 2 & 3: high confidence continuation reaching \boxed{42}
            steps = _make_tok_steps(["Actually 6*7=42."], -0.03, field="reasoning_content", delay=0.005, finish=False)
            steps += _make_tok_steps([r"Answer: \boxed{42}"], -0.03, field="content")
            return steps

        up = MockOpenAIUpstream(low_conf_handler)
        up_port = await up.start()
        proxy = AdaptiveIQProxy(
            ProxyConfig(
                upstream=f"http://127.0.0.1:{up_port}",
                port=0,
                mode="passthrough",
                branches=3,
                conf_threshold=0.55,
                prune_threshold=0.45,
                window=3,
                min_window_tokens=3,
            )
        )
        p_port = await proxy.start()
        try:
            st, hdrs, raw = await _http_call(
                p_port,
                "POST",
                "/v1/chat/completions",
                {"model": "mock-dsv41-adaptive", "messages": [{"role": "user", "content": "Hard problem"}]},
            )
            self.assertEqual(st, 200)
            self.assertEqual(hdrs.get("x-adaptive-mode-applied"), "adaptive")
            resp = json.loads(raw)
            meta = resp["adaptive_meta"]
            self.assertEqual(meta["mode"], "adaptive")
            self.assertTrue(meta["forked"])
            self.assertEqual(meta["fork_reason"], "low_conf")
            self.assertEqual(meta["upstream_calls"], 4)
            self.assertEqual(len(up.requests), 4)
            self.assertGreater(meta["fork_prefix_chars"], 0)
            # With window=3, after [-0.05, -0.05, -0.05, -2.2, -2.2], C_group drops to ~0.391 < 0.55
            expected_prefix = "Check step 1: hmm maybe unsure "
            self.assertEqual(meta["fork_prefix_chars"], len(expected_prefix))
            self.assertEqual(meta["winning_key"], "BOXED:42")
            self.assertGreaterEqual(meta["branches_pruned_online"], 1)

            for sib_req in up.requests[1:]:
                self.assertEqual(sib_req["model"], "mock-dsv41")
                self.assertTrue(sib_req.get("continue_final_message"))
                self.assertIs(sib_req.get("add_generation_prompt"), False)
                self.assertEqual(sib_req["messages"][:-1], up.requests[0]["messages"])
                last_msg = sib_req["messages"][-1]
                self.assertEqual(last_msg["role"], "assistant")
                self.assertEqual(last_msg["content"], "")
                self.assertEqual(last_msg["reasoning_content"], expected_prefix)

            # Forked reasoning prefix must be re-attached onto final reasoning_content
            final_rc = resp["choices"][0]["message"]["reasoning_content"]
            self.assertTrue(final_rc.startswith(expected_prefix), repr(final_rc))
            self.assertIn("Actually 6*7=42.", final_rc)
            self.assertIn(r"\boxed{42}", resp["choices"][0]["message"]["content"])
        finally:
            await proxy.stop()
            await up.stop()

        # Part 2: 16-gram loop mid-stream trims looped tail before assistant-prefill fork
        loop_phrase = " ".join(f"lp{i}" for i in range(16)) + " "

        def loop_handler(req: dict[str, Any], seq: int) -> list[dict[str, Any]]:
            if seq == 1:
                steps = _make_tok_steps(["Prelude. "], -0.02, field="reasoning_content", finish=False)
                steps += _make_tok_steps([loop_phrase, loop_phrase, loop_phrase, loop_phrase], -0.02, field="reasoning_content", finish=False)
                steps += _make_tok_steps([r"\boxed{1}"], -0.02, field="content")
                return steps
            steps = _make_tok_steps(["Escaped loop."], -0.02, field="reasoning_content", finish=False)
            steps += _make_tok_steps([r"\boxed{7}"], -0.02, field="content")
            return steps

        up2 = MockOpenAIUpstream(loop_handler)
        up2_port = await up2.start()
        proxy2 = AdaptiveIQProxy(
            ProxyConfig(
                upstream=f"http://127.0.0.1:{up2_port}",
                port=0,
                mode="adaptive",
                branches=3,
                conf_threshold=0.55,
                min_window_tokens=3,
                ngram=16,
                loop_repeats=3,
            )
        )
        p2_port = await proxy2.start()
        try:
            st, _, raw = await _http_call(
                p2_port,
                "POST",
                "/v1/chat/completions",
                {"model": "mock-dsv41", "messages": [{"role": "user", "content": "Looping prompt"}]},
            )
            self.assertEqual(st, 200)
            resp2 = json.loads(raw)
            meta2 = resp2["adaptive_meta"]
            self.assertTrue(meta2["forked"])
            self.assertEqual(meta2["fork_reason"], "loop")
            self.assertGreater(meta2["fork_trimmed_chars"], 0)
            prefill_rc = up2.requests[1]["messages"][-1]["reasoning_content"]
            self.assertEqual(prefill_rc.count("lp0"), 1)
            self.assertTrue(up2.requests[1]["continue_final_message"])
            self.assertIs(up2.requests[1]["add_generation_prompt"], False)
            self.assertEqual(meta2["winning_key"], "BOXED:7")
        finally:
            await proxy2.stop()
            await up2.stop()

    async def test_race_verify_html_js_threejs_verifier_and_missing_node_skip(self) -> None:
        valid_threejs_html = (
            "<!DOCTYPE html><html><body><canvas id='c'></canvas>"
            "<script src='https://cdn.example.invalid/three.min.js'></script>"
            "<script type='x-shader/x-vertex'>void main() { gl_Position = vec4(1.0); }</script>"
            "<script type='module'>\n"
            "import * as THREE from 'three';\n"
            "const scene = new THREE.Scene();\n"
            "const camera = new THREE.PerspectiveCamera(75, 16 / 9, 0.1, 1000);\n"
            "const renderer = new THREE.WebGLRenderer({ canvas: document.getElementById('c') });\n"
            "console.log(scene, camera, renderer);\n"
            "</script></body></html>"
        )
        broken_html = (
            "<!DOCTYPE html><html><body>"
            "<script>const scene = new THREE.Scene(;</script>"
            "</body></html>"
        )

        # Direct verifier checks
        ok_good, detail_good = await verify_branch(BranchResult(branch_id=0, content=valid_threejs_html), {})
        self.assertTrue(ok_good, detail_good)
        self.assertIn("node --check verified", detail_good)

        ok_bad, detail_bad = await verify_branch(BranchResult(branch_id=1, content=broken_html), {})
        self.assertFalse(ok_bad)
        self.assertIn("js syntax error", detail_bad)

        ok_fence_bad, detail_fence_bad = await verify_branch(
            BranchResult(branch_id=2, content="```javascript\nfunction boom( { return 1;\n```"), {}
        )
        self.assertFalse(ok_fence_bad)
        self.assertIn("js syntax error", detail_fence_bad)

        ok_fence_good, detail_fence_good = await verify_branch(
            BranchResult(branch_id=3, content="```js\nconst geom = new THREE.BoxGeometry(1, 1, 1);\n```"), {}
        )
        self.assertTrue(ok_fence_good, detail_fence_good)
        self.assertIn("node --check verified", detail_fence_good)

        # Graceful skip when `node` is unavailable
        with patch("adaptive_iq_proxy._find_node_binary", return_value=None):
            ok_skip, detail_skip = await verify_branch(BranchResult(branch_id=4, content=broken_html), {})
            self.assertTrue(ok_skip)
            self.assertIn("skipped", detail_skip)

        # End-to-end race-verify picks valid Three.js HTML and cancels slow sibling
        def handler(req: dict[str, Any], seq: int) -> list[dict[str, Any]]:
            if seq == 1:
                return _make_tok_steps([broken_html], -0.05, delay=0.005)
            if seq == 2:
                return _make_tok_steps([valid_threejs_html], -0.05, delay=0.03)
            return _make_tok_steps(["slow "] * 30, -0.05, delay=0.10)

        up = MockOpenAIUpstream(handler)
        up_port = await up.start()
        proxy = AdaptiveIQProxy(ProxyConfig(upstream=f"http://127.0.0.1:{up_port}", port=0, mode="race-verify", branches=3))
        p_port = await proxy.start()
        try:
            st, _, raw = await _http_call(
                p_port,
                "POST",
                "/v1/chat/completions",
                {"model": "mock-dsv41", "messages": [{"role": "user", "content": "Create a Three.js cube page."}]},
            )
            self.assertEqual(st, 200)
            resp = json.loads(raw)
            self.assertTrue(resp["adaptive_meta"]["verified"])
            self.assertIn("node --check verified", resp["adaptive_meta"]["verify_detail"])
            self.assertEqual(resp["adaptive_meta"]["branches_cancelled"], 1)
            self.assertIn("THREE.WebGLRenderer", resp["choices"][0]["message"]["content"])
        finally:
            await proxy.stop()
            await up.stop()


if __name__ == "__main__":
    unittest.main(verbosity=2)
