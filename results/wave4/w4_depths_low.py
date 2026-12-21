#!/usr/bin/env python3
"""Wave 4 Effort=low (T=1.0, top_p=1.0) 4K..1M Cold + Warm Prefix-Cache Depth Sweep.
Reuses openllms-bench standard_bench.py haystack builder & MemMonitor for 100% apples-to-apples parity.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path.home() / "openllms-bench/benchmarks"))
import standard_bench as sb  # noqa: E402


def stream_effort_low(url: str, model: str, content: str, max_tokens: int, timeout: int) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "temperature": 1.0,
        "top_p": 1.0,
        "reasoning_effort": "low",
        "chat_template_kwargs": {"enable_thinking": True},
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    first_tok_t = None
    last_tok_t = None
    itls = []
    usage = {}
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data_s = line[5:].strip()
                if data_s == "[DONE]":
                    break
                obj = json.loads(data_s)
                if obj.get("usage"):
                    usage = obj["usage"]
                choices = obj.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                txt = (delta.get("content") or "") + (delta.get("reasoning_content") or "") + (delta.get("reasoning") or "")
                if txt:
                    now = time.perf_counter()
                    if first_tok_t is None:
                        first_tok_t = now
                    elif last_tok_t is not None:
                        itls.append(now - last_tok_t)
                    last_tok_t = now
    except Exception as exc:
        return {"ok": False, "error": str(exc)}

    t_end = time.perf_counter()
    pt = int(usage.get("prompt_tokens") or 0)
    pd = usage.get("prompt_tokens_details") or {}
    cached = int(pd.get("cached_tokens") or 0)
    ct = int(usage.get("completion_tokens") or 0)
    ttft_s = (first_tok_t - t0) if first_tok_t is not None else None
    gen_s = (last_tok_t - first_tok_t) if (first_tok_t is not None and last_tok_t is not None and last_tok_t > first_tok_t) else (t_end - t0)
    decode_tps = ((ct - 1) / gen_s) if (ct > 1 and gen_s > 0) else 0.0
    prefill_tps = (pt / ttft_s) if (pt > 0 and ttft_s and ttft_s > 0) else 0.0
    return {
        "ok": True,
        "prompt_tokens": pt,
        "cached_tokens": cached,
        "cache_hit_rate": round(cached / pt, 4) if pt else 0.0,
        "completion_tokens": ct,
        "ttft_s": ttft_s,
        "prefill_tps": prefill_tps,
        "decode_tps": decode_tps,
        "itls_s": itls,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", required=True)
    ap.add_argument("--depths", default="4096,8192,16384,32768,65536,131072,262144,524288,1048576")
    ap.add_argument("--decode-tokens", type=int, default=128)
    ap.add_argument("--timeout", type=int, default=3600)
    ap.add_argument("--label", default="Wave 4 Effort low (T=1.0, top_p=1.0) 4K..1M depths")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    depths = [int(x) for x in args.depths.split(",") if x.strip()]
    out_rows = []
    for d in depths:
        nonce = f"w4_depth_{d}_low_{int(time.time())}"
        lines = sb.make_haystack(max(d - 120, 256), seed=2000 + d, nonce=nonce)
        prefix = "Below is a system diagnostic log:\n" + "".join(lines)
        cold_msg = prefix + "\n\nSummarize the format of the log records above and explain how you would parse them in Python."
        cached_msg = prefix + "\n\nList three anomalies or edge cases to watch for when parsing logs like the ones above."

        with sb.MemMonitor(0) as mm:
            r_cold = stream_effort_low(args.url, args.model, cold_msg, args.decode_tokens, args.timeout)
        mem_cold = mm.summary()
        if not r_cold.get("ok"):
            print(f"[low d={d}] FAILED: {r_cold.get('error')}", flush=True)
            out_rows.append({"depth_requested": d, "ok": False, "error": r_cold.get("error"), "memory": mem_cold})
            break

        with sb.MemMonitor(0) as mm2:
            r_cached = stream_effort_low(args.url, args.model, cached_msg, 128, args.timeout)
        mem_cached = mm2.summary()

        rec = {
            "depth_requested": d,
            "ok": True,
            "thinking": True,
            "reasoning_effort": "low",
            "temperature": 1.0,
            "cold": {
                "prompt_tokens": r_cold["prompt_tokens"],
                "cached_tokens": r_cold["cached_tokens"],
                "ttft_s": round(r_cold["ttft_s"], 4) if r_cold["ttft_s"] is not None else None,
                "ttfat_s": None,
                "prefill_tps": round(r_cold["prefill_tps"], 1),
                "decode_tps": round(r_cold["decode_tps"], 2),
                "completion_tokens": r_cold["completion_tokens"],
                "itl": sb.stats_ms(r_cold["itls_s"]),
                "memory": mem_cold,
            },
            "cached": {
                "prompt_tokens": r_cached["prompt_tokens"],
                "cached_tokens": r_cached["cached_tokens"],
                "cache_hit_rate": r_cached["cache_hit_rate"],
                "ttft_s": round(r_cached["ttft_s"], 4) if r_cached.get("ttft_s") is not None else None,
                "effective_prefill_tps": round(r_cached["prefill_tps"], 1) if r_cached.get("ok") else None,
                "decode_tps": round(r_cached["decode_tps"], 2) if r_cached.get("ok") else None,
                "speedup_vs_cold": round(r_cold["ttft_s"] / r_cached["ttft_s"], 2) if (r_cold.get("ttft_s") and r_cached.get("ttft_s")) else None,
                "memory": mem_cached,
            } if r_cached.get("ok") else None,
        }
        out_rows.append(rec)
        print(
            f"[low d={d:>7}] tok={rec['cold']['prompt_tokens']:>7} pf={rec['cold']['prefill_tps']:>7} "
            f"ttft={rec['cold']['ttft_s']}s dec={rec['cold']['decode_tps']} "
            f"warm_ttft={rec['cached']['ttft_s'] if rec['cached'] else None}s "
            f"vram={mem_cold['peak_gpu_in_use_gib']}GiB",
            flush=True,
        )

    Path(args.out).write_text(json.dumps({
        "model": args.model,
        "label": args.label,
        "sampling": {"temperature": 1.0, "top_p": 1.0, "reasoning_effort": "low"},
        "depths": out_rows,
    }, indent=2), encoding="utf-8")
    print(f"Saved -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
