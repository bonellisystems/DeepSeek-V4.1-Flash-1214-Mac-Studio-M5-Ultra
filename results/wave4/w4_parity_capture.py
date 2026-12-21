#!/usr/bin/env python3
"""Wave 4 Deterministic 8-Prompt Greedy & 36-Turn Strict JSON Fidelity Capture + Compare.

Captures:
  1. 8 deterministic greedy prompts (T=0.0, enable_thinking=False, max_tokens=128)
     with per-token logprobs/token text for exact_texts (k/8), first_token_exact (k/8),
     and token_match_rate (%).
  2. 36-turn strict JSON schema extraction sequence (T=0.0, enable_thinking=False).

Usage:
  python3 w4_parity_capture.py capture --url http://127.0.0.1:8080 --arm primary --out-prefix results/wave4/w4
  python3 w4_parity_capture.py compare --pure-greedy ... --prim-greedy ... --pure-json ... --prim-json ... --kld-compare ... --out results/wave4/w4_fidelity_summary.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from typing import Any

GREEDY_PROMPTS = [
    ("g01_quicksort", "Write a concise Python function implementing quicksort using list comprehensions. Return only code."),
    ("g02_math_proof", "Prove briefly why there are infinitely many prime numbers in 4 numbered steps."),
    ("g03_sql_window", "Write a PostgreSQL query returning the top 3 employees per department by salary using a window function."),
    ("g04_rust_lru", "Define a Rust struct signature and brief get() method skeleton for a fixed-capacity cache."),
    ("g05_systems_dram", "Explain in 3 concise sentences why unified memory reduces PCIe overhead compared to discrete GPUs."),
    ("g06_json_schema", "Output a minified JSON object with keys host, cores, memory_gb, bandwidth_tbps for a Mac Studio M5 Ultra."),
    ("g07_algo_dp", "State the recurrence relation and time complexity of the 0/1 knapsack dynamic programming algorithm."),
    ("g08_networking", "Explain the difference between TCP listen backlog and SO_REUSEADDR in 3 bullet points."),
]

JSON36_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "ledger_event",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["turn", "status", "category", "score", "ok"],
            "properties": {
                "turn": {"type": "integer"},
                "status": {"type": "string", "enum": ["pending", "verified", "flagged"]},
                "category": {"type": "string", "enum": ["compute", "memory", "io", "routing"]},
                "score": {"type": "integer"},
                "ok": {"type": "boolean"},
            },
        },
    },
}


def post_json(url: str, path: str, payload: dict[str, Any], timeout: int = 120) -> dict[str, Any]:
    req = urllib.request.Request(
        url.rstrip("/") + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_model(url: str) -> str:
    req = urllib.request.Request(url.rstrip("/") + "/v1/models")
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["data"][0]["id"]


def do_capture(args: argparse.Namespace) -> int:
    model = args.model or get_model(args.url)
    greedy_items: list[dict[str, Any]] = []
    for pid, prompt in GREEDY_PROMPTS:
        t0 = time.perf_counter()
        res = post_json(args.url, "/v1/chat/completions", {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "top_p": 1.0,
            "max_tokens": 128,
            "logprobs": True,
            "top_logprobs": 1,
            "chat_template_kwargs": {"enable_thinking": False},
        })
        wall_s = time.perf_counter() - t0
        ch = res["choices"][0]
        text = ch["message"].get("content") or ""
        lp_content = (ch.get("logprobs") or {}).get("content") or []
        tokens = [entry.get("token", "") for entry in lp_content]
        greedy_items.append({
            "id": pid,
            "prompt": prompt,
            "text": text,
            "tokens": tokens,
            "completion_tokens": (res.get("usage") or {}).get("completion_tokens", len(tokens)),
            "finish_reason": ch.get("finish_reason"),
            "wall_s": round(wall_s, 4),
        })
        print(f"[greedy {args.arm}] {pid}: {len(tokens)} tok, {wall_s:.2f}s, first={tokens[0]!r}" if tokens else f"[greedy {args.arm}] {pid}: EMPTY")

    g_path = f"{args.out_prefix}_greedy_8p_{args.arm}.json"
    with open(g_path, "w", encoding="utf-8") as f:
        json.dump({
            "arm": args.arm,
            "model": model,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "items": greedy_items,
        }, f, indent=2)

    # 36-turn strict JSON sequence (independent + chained deterministic history).
    json_turns: list[dict[str, Any]] = []
    statuses = ["pending", "verified", "flagged"]
    cats = ["compute", "memory", "io", "routing"]
    valid_count = 0
    messages: list[dict[str, str]] = [
        {"role": "system", "content": "Emit only valid JSON matching the requested schema."}
    ]
    for turn in range(1, 37):
        st = statuses[(turn - 1) % len(statuses)]
        cat = cats[(turn - 1) % len(cats)]
        sc_val = (turn * 7) % 101
        ok_val = (turn % 3 != 0)
        messages.append({
            "role": "user",
            "content": f"Record event turn={turn}, status={st}, category={cat}, score={sc_val}, ok={str(ok_val).lower()}.",
        })
        res = post_json(args.url, "/v1/chat/completions", {
            "model": model,
            "messages": messages,
            "temperature": 0.0,
            "top_p": 1.0,
            "max_tokens": 96,
            "response_format": JSON36_SCHEMA,
            "chat_template_kwargs": {"enable_thinking": False},
        })
        raw = (res["choices"][0]["message"].get("content") or "").strip()
        messages.append({"role": "assistant", "content": raw})
        parsed_ok = False
        exact_ok = False
        try:
            obj = json.loads(raw)
            parsed_ok = isinstance(obj, dict) and set(obj.keys()) == {"turn", "status", "category", "score", "ok"}
            exact_ok = parsed_ok and (
                obj["turn"] == turn
                and obj["status"] == st
                and obj["category"] == cat
                and obj["score"] == sc_val
                and obj["ok"] is ok_val
            )
        except Exception:
            obj = None
        if parsed_ok and exact_ok:
            valid_count += 1
        json_turns.append({"turn": turn, "raw": raw, "parsed_ok": parsed_ok, "exact_ok": exact_ok})
    j_path = f"{args.out_prefix}_json36_{args.arm}.json"
    with open(j_path, "w", encoding="utf-8") as f:
        json.dump({
            "arm": args.arm,
            "model": model,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "valid_exact": valid_count,
            "total": 36,
            "turns": json_turns,
        }, f, indent=2)
    print(f"[json36 {args.arm}] {valid_count}/36 exact valid strict JSON -> {j_path}")
    return 0


def do_compare(args: argparse.Namespace) -> int:
    pure_g = json.load(open(args.pure_greedy, encoding="utf-8"))
    prim_g = json.load(open(args.prim_greedy, encoding="utf-8"))
    pure_j = json.load(open(args.pure_json, encoding="utf-8"))
    prim_j = json.load(open(args.prim_json, encoding="utf-8"))
    kld_cmp = json.load(open(args.kld_compare, encoding="utf-8"))

    exact_texts = 0
    first_tok_exact = 0
    matched_toks = 0
    total_toks = 0
    per_prompt: list[dict[str, Any]] = []

    for r_item, c_item in zip(pure_g["items"], prim_g["items"]):
        et = r_item["text"] == c_item["text"]
        if et:
            exact_texts += 1
        rt = r_item["tokens"]
        ct = c_item["tokens"]
        ft = bool(rt and ct and rt[0] == ct[0])
        if ft:
            first_tok_exact += 1
        n_max = max(len(rt), len(ct), 1)
        m = sum(1 for a, b in zip(rt, ct) if a == b)
        matched_toks += m
        total_toks += n_max
        per_prompt.append({
            "id": r_item["id"],
            "exact_text": et,
            "first_token_exact": ft,
            "matched_tokens": m,
            "total_tokens": n_max,
            "token_match_rate_pct": round(100.0 * m / n_max, 2),
        })

    json_exact_vs_pure = sum(
        1 for a, b in zip(pure_j["turns"], prim_j["turns"]) if a["raw"] == b["raw"]
    )
    # Extract mean/p95/max KL overall and split by context (4K vs 16K) from kld_natural_128.py schema.
    overall_kl = kld_cmp.get("overall") or kld_cmp.get("summary") or kld_cmp
    by_ctx = kld_cmp.get("by_context") or {}
    c4 = by_ctx.get("4096") or {}
    c16 = by_ctx.get("16384") or {}

    out = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "mean_prefix_kl": overall_kl.get("mean_KL", overall_kl.get("mean_kl")),
        "median_kl": overall_kl.get("median_KL", overall_kl.get("median_kl")),
        "p95_kl": overall_kl.get("p95_KL", overall_kl.get("p95_kl")),
        "max_kl": overall_kl.get("max_KL", overall_kl.get("max_kl")),
        "top1_agree_pct": overall_kl.get("top1_agree_pct"),
        "top5_overlap_pct": overall_kl.get("top5_overlap_pct"),
        "mean_kl_4k": c4.get("mean_KL"),
        "mean_kl_16k": c16.get("mean_KL"),
        "exact_texts": exact_texts,
        "exact_texts_total": len(pure_g["items"]),
        "first_token_exact": first_tok_exact,
        "token_match_rate_pct": round(100.0 * matched_toks / max(total_toks, 1), 2),
        "json36_primary_valid": prim_j["valid_exact"],
        "json36_pure_valid": pure_j["valid_exact"],
        "json36_byte_exact_vs_pure": json_exact_vs_pure,
        "per_prompt": per_prompt,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    cp = sub.add_parser("capture")
    cp.add_argument("--url", default="http://127.0.0.1:8080")
    cp.add_argument("--model", default=None)
    cp.add_argument("--arm", required=True)
    cp.add_argument("--out-prefix", required=True)
    cm = sub.add_parser("compare")
    cm.add_argument("--pure-greedy", required=True)
    cm.add_argument("--prim-greedy", required=True)
    cm.add_argument("--pure-json", required=True)
    cm.add_argument("--prim-json", required=True)
    cm.add_argument("--kld-compare", required=True)
    cm.add_argument("--out", required=True)
    args = ap.parse_args()
    return do_capture(args) if args.cmd == "capture" else do_compare(args)


if __name__ == "__main__":
    sys.exit(main())
