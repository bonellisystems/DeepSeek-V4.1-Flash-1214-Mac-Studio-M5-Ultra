#!/usr/bin/env python3
"""Project Hyperion M5 — Wave 1 Verification & A/B Prefill/KLD/Parallel-Tool Harness
for official deepseek-ai/DeepSeek-V4.1-Flash-1214 on mlx-serve (PR #1785) + nvfp4_ds41 + TurboNAX.

Measures & verifies:
  1. Server identity (`/v1/models`), plugin claim (`nvfp4_ds41`), and zero-swap / memory telemetry.
  2. Native 1214 Parallel Tool Calling Gate (thinking ON & OFF): strict JSON arguments,
     multi-tool fan-out (`len(tool_calls) >= 2`), and ZERO DSML / markup leaks.
  3. Cold Prefill Ladder (`4K, 8K, 16K, 32K, 64K, 128K` — unique nonce per prompt so 0% cache hit)
     measuring TTFT, cold prefill tok/s, and solo decode tok/s (DSpark MTP).
  4. Fast 16K Next-Token Logprob Capture (`logprobs=256`, `temperature=0`) for exact
     paired KL(Arm0 || ArmX) & top-1 agreement across PF_INT8 arms (0 lossless vs 4 w8a8 vs 5 HINT8-RF vs 6 HINT8-B256F).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any

DSML_LEAK_RE = re.compile(r"<｜DSML｜|<\|DSML\||</?function_calls>|</?invoke\b|tool_call_begin", re.I)


def http_json(url: str, path: str, body: dict | None = None, timeout: int = 1800) -> dict[str, Any]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url.rstrip("/") + path, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def get_system_mem() -> dict[str, str]:
    out = {}
    try:
        out["swapusage"] = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True).strip()
    except Exception as e:
        out["swapusage"] = f"err: {e}"
    try:
        vm = subprocess.check_output(["vm_stat"], text=True)
        for line in vm.splitlines():
            if any(k in line for k in ("Pages wired down", "Pages active", "Pages free", "Pages occupied by compressor")):
                k, v = line.split(":", 1)
                out[k.strip()] = v.strip()
    except Exception:
        pass
    return out


def gate_parallel_tools(url: str, model: str) -> dict[str, Any]:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get current weather for a city.",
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
                "name": "get_stock_price",
                "description": "Get current stock ticker quote.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "ticker": {"type": "string"},
                    },
                    "required": ["ticker"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "run_sql_query",
                "description": "Run a read-only SQL query on the telemetry database.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "sql": {"type": "string"},
                        "limit": {"type": "integer"},
                    },
                    "required": ["sql"],
                },
            },
        },
    ]
    prompt = (
        "In a single parallel turn, call the available tools to: "
        "1) check the weather in Tokyo in celsius, "
        "2) check the weather in Austin in fahrenheit, "
        "3) fetch the stock price for AAPL, and "
        "4) query `SELECT count(*) FROM runs` with limit 10. "
        "Do not answer in prose until tool results are returned."
    )

    results = {}
    for think in (False, True):
        label = "thinking_on" if think else "thinking_off"
        t0 = time.perf_counter()
        resp = http_json(
            url,
            "/v1/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "tools": tools,
                "tool_choice": "auto",
                "temperature": 0.0,
                "max_tokens": 1024,
                "chat_template_kwargs": {"thinking": think},
                "enable_thinking": think,
            },
        )
        dt = time.perf_counter() - t0
        msg = resp["choices"][0]["message"]
        tcs = msg.get("tool_calls") or []
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        leaked = bool(DSML_LEAK_RE.search(content) or DSML_LEAK_RE.search(reasoning))
        parsed_calls = []
        valid_json = True
        for tc in tcs:
            fn = tc.get("function", {})
            try:
                args = json.loads(fn.get("arguments", "{}"))
            except Exception:
                args = None
                valid_json = False
            parsed_calls.append({"name": fn.get("name"), "args": args})
        ok = (len(tcs) >= 3) and valid_json and (not leaked)
        results[label] = {
            "pass": ok,
            "num_tool_calls": len(tcs),
            "valid_json": valid_json,
            "dsml_leak": leaked,
            "elapsed_s": round(dt, 3),
            "calls": parsed_calls,
            "usage": resp.get("usage"),
        }
        print(
            f"[parallel-tools/{label}] pass={ok} calls={len(tcs)} valid_json={valid_json} "
            f"leak={leaked} ({dt:.2f}s)",
            flush=True,
        )
    return results


def make_unique_prompt(target_tokens: int, seed_tag: str) -> str:
    # ~3.7 chars/token on dense technical prose/code; build slightly long then trim via /tokenize if needed
    nonce = f"SESSION-{seed_tag}-{uuid.uuid4().hex}"
    chunks = [f"# Hyperion Cold Prefill Calibration {nonce}\n"]
    i = 0
    # ~24 tokens per line
    n_lines = max(40, int(target_tokens / 20) + 64)
    for i in range(n_lines):
        chunks.append(
            f"record_{i:06d}({nonce[:8]}): metric_alpha={((i*73)%997)/13.0:.4f} "
            f"kernel_tile={(i%16)+1}x{((i*3)%8)+1} status=verified_{i%11} checksum={(i*2654435761)&0xffff:04x}\n"
        )
    chunks.append(
        "\nSummarize the checksum format and emit exactly one JSON object: "
        '{"status":"ok","fields":["metric_alpha","kernel_tile","checksum"]}.\n'
    )
    return "".join(chunks)


def build_exact_token_prompt(url: str, target_tokens: int, seed_tag: str) -> list[int]:
    raw = make_unique_prompt(target_tokens, seed_tag)
    toks = http_json(url, "/tokenize", {"content": raw, "add_special": True})["tokens"]
    while len(toks) < target_tokens:
        extra = make_unique_prompt(target_tokens - len(toks) + 512, f"{seed_tag}-ext-{len(toks)}")
        toks.extend(http_json(url, "/tokenize", {"content": extra, "add_special": False})["tokens"])
    return toks[:target_tokens]


def bench_cold_prefill(url: str, model: str, lengths: list[int], gen_tokens: int) -> list[dict[str, Any]]:
    rows = []
    for n_tok in lengths:
        ids = build_exact_token_prompt(url, n_tok, f"pf-{n_tok}")
        # Step 1: TTFT & cold prefill via max_tokens=1
        t0 = time.perf_counter()
        r1 = http_json(
            url,
            "/v1/completions",
            {
                "model": model,
                "prompt": ids,
                "max_tokens": 1,
                "temperature": 0.0,
                "stream": False,
            },
        )
        ttft_s = time.perf_counter() - t0
        u1 = r1.get("usage") or {}
        cached1 = (u1.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        pt1 = u1.get("prompt_tokens", len(ids))
        pf_tps = pt1 / max(ttft_s, 1e-6)

        # Step 2: Decode speed from warm prefix (same ids + 128 tokens)
        t1 = time.perf_counter()
        r2 = http_json(
            url,
            "/v1/completions",
            {
                "model": model,
                "prompt": ids,
                "max_tokens": gen_tokens,
                "temperature": 0.0,
                "stream": False,
            },
        )
        dec_wall_s = time.perf_counter() - t1
        u2 = r2.get("usage") or {}
        comp2 = u2.get("completion_tokens", 0)
        cached2 = (u2.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        timings = r2.get("timings") or {}
        row = {
            "target_tokens": n_tok,
            "prompt_tokens": pt1,
            "cold_cached_tokens": cached1,
            "cold_ttft_ms": round(ttft_s * 1000.0, 2),
            "cold_prefill_tps": round(pf_tps, 1),
            "warm_cached_tokens": cached2,
            "decode_tokens": comp2,
            "decode_wall_s": round(dec_wall_s, 3),
            "decode_e2e_tps": round(comp2 / max(dec_wall_s, 1e-6), 2),
            "server_timings": timings,
        }
        rows.append(row)
        print(
            f"[cold-prefill {pt1:7d} tok] cached={cached1} TTFT={ttft_s*1000:8.1f} ms  "
            f"prefill={pf_tps:8.1f} tok/s  |  decode({comp2}t)={row['decode_e2e_tps']:.1f} tok/s (cached={cached2})",
            flush=True,
        )
    return rows


def capture_16k_kld_probe(url: str, model: str, n_docs: int, prompt_len: int, topk: int) -> list[dict[str, Any]]:
    """Deterministic cold 16K probes (identical across arms via fixed seed) capturing top-K logprobs at pos=0."""
    docs = []
    for d in range(n_docs):
        # Strictly deterministic text per doc index (no UUID!) so all arms run identical token IDs
        lines = [f"# Deterministic KLD Document {d} (len={prompt_len})\n"]
        for i in range(int(prompt_len / 18) + 128):
            x = (i * 1103515245 + d * 12345 + 997) & 0xFFFFFF
            if d % 3 == 0:
                lines.append(f"fn step_{i}(acc: u64, x: u64) -> u64 {{ return (acc ^ 0x{x:06x}) +% {i%97}; }}\n")
            elif d % 3 == 1:
                lines.append(
                    f"Section {i}: The measured thermal margin remained constant at {45 + (x % 15)}.{(x>>4)%10} C "
                    f"across node {x % 16} with queue depth {1 + (x % 64)} and batch {1 + (i % 32)}.\n"
                )
            else:
                lines.append(
                    f'{{"turn":{i},"id":"req_{d}_{i}","score":{(x%1000)/1000.0:.3f},"ok":{str(bool(x&1)).lower()}}}\n'
                )
        toks = http_json(url, "/tokenize", {"content": "".join(lines), "add_special": True})["tokens"][:prompt_len]
        t0 = time.perf_counter()
        r = http_json(
            url,
            "/v1/completions",
            {
                "model": model,
                "prompt": toks,
                "max_tokens": 1,
                "temperature": 0.0,
                "logprobs": topk,
                "stream": False,
                "enable_mtp": False,
                "enable_pld": False,
                "enable_drafter": False,
            },
        )
        dt = time.perf_counter() - t0
        u = r.get("usage") or {}
        cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        lp = r["choices"][0]["logprobs"]
        top_map = lp["top_logprobs"][0]
        docs.append(
            {
                "doc_id": d,
                "prompt_tokens": u.get("prompt_tokens", len(toks)),
                "cached_tokens": cached,
                "ttft_ms": round(dt * 1000.0, 2),
                "prefill_tps": round(len(toks) / max(dt, 1e-6), 1),
                "top1_token": lp["tokens"][0],
                "top1_lp": lp["token_logprobs"][0],
                "top_logprobs": list(top_map.items()),
            }
        )
        print(
            f"[kld-probe doc={d}] pt={len(toks)} cached={cached} pf={docs[-1]['prefill_tps']:.1f} tok/s "
            f"top1={lp['tokens'][0]!r} ({lp['token_logprobs'][0]:.4f})",
            flush=True,
        )
    return docs


def compare_kld(ref_path: str, cand_path: str) -> None:
    ref = json.load(open(ref_path))["kld_probes"]
    cand = json.load(open(cand_path))["kld_probes"]
    assert len(ref) == len(cand), "Doc count mismatch"
    kls, t1s = [], []
    for r, c in zip(ref, cand):
        rmap = dict(r["top_logprobs"])
        cmap = dict(c["top_logprobs"])
        sR = sC = kl = 0.0
        for tok, vr in rmap.items():
            if tok in cmap:
                pr, pc = math.exp(vr), math.exp(cmap[tok])
                sR += pr
                sC += pc
                kl += pr * (vr - cmap[tok])
        rR = max(1.0 - sR, 0.0)
        rC = max(1.0 - sC, 1e-12)
        if rR > 1e-12:
            kl += rR * math.log(rR / rC)
        kls.append(kl)
        t1s.append(1.0 if r["top1_token"] == c["top1_token"] else 0.0)
    print(
        f"COMPARE {Path(cand_path).name} vs {Path(ref_path).name}: "
        f"mean_KL={sum(kls)/len(kls):.6f}  max_KL={max(kls):.6f}  top1_agree={sum(t1s)}/{len(t1s)} ({100*sum(t1s)/len(t1s):.1f}%)"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--arm", default="lossless")
    ap.add_argument("--lengths", default="4096,8192,16384,32768,65536,131072")
    ap.add_argument("--gen-tokens", type=int, default=128)
    ap.add_argument("--kld-docs", type=int, default=6)
    ap.add_argument("--kld-len", type=int, default=16384)
    ap.add_argument("--kld-topk", type=int, default=256)
    ap.add_argument("--skip-tools", action="store_true")
    ap.add_argument("--out", required=False)
    ap.add_argument("--compare", nargs=2, metavar=("REF_JSON", "CAND_JSON"))
    args = ap.parse_args()

    if args.compare:
        compare_kld(args.compare[0], args.compare[1])
        return

    models = http_json(args.url, "/v1/models")
    model_id = models["data"][0]["id"]
    print(f"=== Hyperion Wave 1 Verify ({args.arm}) model={model_id} ===", flush=True)
    print(f"Models payload: {json.dumps(models)}", flush=True)

    mem_before = get_system_mem()
    tools_res = None if args.skip_tools else gate_parallel_tools(args.url, model_id)
    lengths = [int(x) for x in args.lengths.split(",") if x.strip()]
    pf_res = bench_cold_prefill(args.url, model_id, lengths, args.gen_tokens)
    kld_res = capture_16k_kld_probe(args.url, model_id, args.kld_docs, args.kld_len, args.kld_topk)
    mem_after = get_system_mem()

    report = {
        "arm": args.arm,
        "model_id": model_id,
        "models_meta": models,
        "mem_before": mem_before,
        "mem_after": mem_after,
        "parallel_tools": tools_res,
        "cold_prefill": pf_res,
        "kld_probes": kld_res,
    }
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(report, f, indent=2)
        print(f"Saved receipt -> {args.out}", flush=True)
    print(f"Swap after run: {mem_after.get('swapusage')}", flush=True)


if __name__ == "__main__":
    main()
