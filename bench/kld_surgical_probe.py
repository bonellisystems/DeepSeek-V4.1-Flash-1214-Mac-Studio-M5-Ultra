#!/usr/bin/env python3
"""[BETA — NOT BENCHMARKED YET] Surgical Late-Layer Prefill Quantization KLD-128 Probe.

Evaluates surgical late-layer prefill quantization candidates such as:
  - HINT8-B64F (`NVFP4_DS41_PF_INT8=10`, `NVFP4_DS41_PF_INT8_START_LAYER=14`,
    `NVFP4_DS41_PF_INT8_MASK=sh_gu,sh_dn`)
  - W4A8-H32 (`NVFP4_DS41_PF_W4A8_MOE=4`, `NVFP4_DS41_PF_W4A8_MOE_START_LAYER=14`,
    `NVFP4_DS41_PF_W4A8_MOE_DOWN_ONLY=1`)

against a saved strictly lossless (`PF_INT8=0`, `PF_W4A8_MOE=0`) gold logprobs baseline
over 128 real high-entropy continuation positions (`H >= 2.5 nats` default) at cold 32K
prefill length (`--prefill-len 32768`, `cached_tokens == 0`).

Reuses prompt corpora and pure-stdlib HTTP/entropy/hash helpers from `bench/kld_natural_128.py`.

Strict promotion gate:
  PASS iff `mean_KL <= 0.002` AND `top1_flips == 0` (over positions with gold `H >= min_entropy`).

Usage:
  # 1. Save lossless gold baseline (server booted with PF_INT8=0 PF_W4A8_MOE=0)
  python3 bench/kld_surgical_probe.py --mode gold --url http://127.0.0.1:8080 \
      --out results/wave4/kld_surgical_gold_32k.json

  # 2. Evaluate surgical candidate against saved gold baseline
  python3 bench/kld_surgical_probe.py --mode eval --url http://127.0.0.1:8080 \
      --compare results/wave4/kld_surgical_gold_32k.json \
      --out results/wave4/kld_surgical_hint8_b64f_l14.json

  # 3. Offline suite & promotion-gate self-check (no server required)
  python3 bench/kld_surgical_probe.py --dry-run
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

# Ensure sibling helpers in bench/ can be imported regardless of cwd.
_BENCH_DIR = Path(__file__).resolve().parent
if str(_BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(_BENCH_DIR))

from kld_natural_128 import (  # noqa: E402
    DEFAULT_SEED,
    DOC_SPECS,
    build_doc_body_paragraphs,
    compute_entropy_nats,
    get_swap_usage,
    http_json,
    percentile,
    sha256_ints,
    tokenize_text,
)

SUITE_VERSION = "hyperion-kld-surgical-probe-v1"
DEFAULT_PREFILL_LEN = 32768
DEFAULT_POSITIONS = 128
DEFAULT_MIN_ENTROPY = 2.5
DEFAULT_MAX_MEAN_KL = 0.002
DEFAULT_TOPK = 256

SURGICAL_ENV_KEYS = (
    "NVFP4_DS41_PF_INT8",
    "NVFP4_DS41_PF_INT8_START_LAYER",
    "NVFP4_DS41_PF_INT8_MASK",
    "NVFP4_DS41_PF_W4A8_MOE",
    "NVFP4_DS41_PF_W4A8_MOE_START_LAYER",
    "NVFP4_DS41_PF_W4A8_MOE_DOWN_ONLY",
)


def snapshot_surgical_env() -> dict[str, str]:
    return {k: os.environ.get(k, "") for k in SURGICAL_ENV_KEYS}


def build_probe_plan(positions: int, prefill_len: int) -> list[dict[str, Any]]:
    """Build deterministic list of `(doc_spec, pos_idx, tail_text, probe_id)` specs."""
    if positions <= 0:
        raise ValueError(f"--positions must be > 0, got {positions}")
    plan: list[dict[str, Any]] = []
    idx = 0
    round_num = 0
    while len(plan) < positions:
        for spec in DOC_SPECS:
            tails = spec["tails"]
            for pos_idx, tail_text in enumerate(tails):
                if len(plan) >= positions:
                    break
                pid = (
                    f"d{spec['doc_id']:02d}_p{pos_idx:02d}"
                    if round_num == 0
                    else f"d{spec['doc_id']:02d}_p{pos_idx:02d}_r{round_num}"
                )
                plan.append(
                    {
                        "probe_id": pid,
                        "doc_id": int(spec["doc_id"]),
                        "pos_idx": pos_idx,
                        "round": round_num,
                        "slug": spec["slug"],
                        "domain": spec["domain"],
                        "prefill_len": prefill_len,
                        "tail_text": tail_text,
                        "spec": spec,
                    }
                )
                idx += 1
            if len(plan) >= positions:
                break
        round_num += 1
    return plan


def build_cold_probe_tokens(
    url: str,
    entry: dict[str, Any],
    *,
    seed: int,
    body_cache: dict[int, list[int]],
) -> list[int]:
    """Construct exact `prefill_len`-token cold prompt ending at a natural branching tail."""
    spec = entry["spec"]
    doc_id = int(entry["doc_id"])
    pos_idx = int(entry["pos_idx"])
    round_num = int(entry["round"])
    prefill_len = int(entry["prefill_len"])

    tail_ids = tokenize_text(url, "\n## Final Assessment & Continuation\n" + entry["tail_text"], add_special=False)
    cold_header = (
        f"[Hyperion Surgical KLD Probe | Doc {doc_id:02d} ({entry['slug']}) | "
        f"Pos {pos_idx + 1}/8 | R{round_num} | Ctx {prefill_len}]\n"
    )
    header_ids = tokenize_text(url, cold_header, add_special=True)
    need_body = prefill_len - len(header_ids) - len(tail_ids)
    if need_body < 0:
        raise RuntimeError(f"Header+tail ({len(header_ids) + len(tail_ids)}) exceeds --prefill-len {prefill_len}")

    cached = body_cache.get(doc_id)
    if cached is None:
        body_text = "".join(build_doc_body_paragraphs(spec, seed, prefill_len))
        cached = tokenize_text(url, body_text, add_special=False)
        body_cache[doc_id] = cached

    ext_round = 0
    while len(cached) < need_body + 1024:
        ext_round += 1
        extra_chars = max(4096, (need_body + 1536 - len(cached)) * 4)
        extra_text = "".join(build_doc_body_paragraphs(spec, seed + ext_round * 997, extra_chars // 4))
        cached.extend(tokenize_text(url, extra_text, add_special=False))

    max_shift = max(0, len(cached) - need_body)
    shift = min(max_shift, (pos_idx * 131 + round_num * 313)) if max_shift > 0 else 0
    prompt_ids = header_ids + cached[shift : shift + need_body] + tail_ids
    if len(prompt_ids) != prefill_len:
        raise RuntimeError(f"Expected {prefill_len} tokens for {entry['probe_id']}, got {len(prompt_ids)}")
    return prompt_ids


def compare_distributions(gold_probe: dict[str, Any], cand_probe: dict[str, Any]) -> dict[str, Any]:
    """Compute exact KL(P_gold || P_cand), top-1 flip, and top-5 overlap for one position."""
    gold_ordered = sorted(((t, float(v)) for t, v in gold_probe["top_logprobs"]), key=lambda kv: (-kv[1], kv[0]))
    cand_ordered = sorted(((t, float(v)) for t, v in cand_probe["top_logprobs"]), key=lambda kv: (-kv[1], kv[0]))
    cmap = dict(cand_ordered)

    s_g = 0.0
    s_c = 0.0
    kl = 0.0
    for tok, vg in gold_ordered:
        vc = cmap.get(tok)
        if vc is not None:
            pg = math.exp(vg)
            pc = math.exp(vc)
            s_g += pg
            s_c += pc
            kl += pg * (vg - vc)
    tail_g = max(1.0 - s_g, 0.0)
    tail_c = max(1.0 - s_c, 1e-12)
    if tail_g > 1e-12:
        kl += tail_g * math.log(tail_g / tail_c)
    kl = max(kl, 0.0)

    gold_top1 = gold_probe.get("top1_token", gold_ordered[0][0])
    cand_top1 = cand_probe.get("top1_token", cand_ordered[0][0])
    top1_flip = 0 if gold_top1 == cand_top1 else 1

    gold_top5 = {t for t, _ in gold_ordered[:5]}
    cand_top5 = {t for t, _ in cand_ordered[:5]}
    top5_overlap = len(gold_top5 & cand_top5) / float(max(1, min(5, len(gold_top5))))

    h_gold = float(gold_probe.get("entropy_nats", compute_entropy_nats(gold_ordered)))
    h_cand = float(cand_probe.get("entropy_nats", compute_entropy_nats(cand_ordered)))
    return {
        "probe_id": gold_probe["probe_id"],
        "domain": gold_probe.get("domain", "unknown"),
        "prefill_len": int(gold_probe.get("prompt_tokens", gold_probe.get("prefill_len", 0))),
        "kl": kl,
        "entropy_gold_nats": h_gold,
        "entropy_cand_nats": h_cand,
        "top1_flip": top1_flip,
        "top5_overlap": top5_overlap,
        "gold_top1": gold_top1,
        "cand_top1": cand_top1,
        "cand_prefill_tps": float(cand_probe.get("prefill_tps", 0.0)),
        "gold_prefill_tps": float(gold_probe.get("prefill_tps", 0.0)),
    }


def evaluate_promotion_gate(
    gold_doc: dict[str, Any],
    cand_doc: dict[str, Any],
    *,
    min_entropy: float = DEFAULT_MIN_ENTROPY,
    max_mean_kl: float = DEFAULT_MAX_MEAN_KL,
) -> dict[str, Any]:
    """Compare candidate vs gold over `H >= min_entropy` positions and apply strict PASS/FAIL gate."""
    gold_by_id = {p["probe_id"]: p for p in (gold_doc.get("probes") or [])}
    cand_by_id = {p["probe_id"]: p for p in (cand_doc.get("probes") or [])}
    if not gold_by_id or not cand_by_id:
        raise ValueError("Both gold and candidate documents must contain non-empty 'probes'")

    all_rows: list[dict[str, Any]] = []
    for pid, gp in gold_by_id.items():
        cp = cand_by_id.get(pid)
        if cp is None:
            continue
        if gp.get("prompt_sha256") and cp.get("prompt_sha256") and gp["prompt_sha256"] != cp["prompt_sha256"]:
            raise ValueError(
                f"Prompt token mismatch on {pid}: gold={gp['prompt_sha256']} vs cand={cp['prompt_sha256']}"
            )
        all_rows.append(compare_distributions(gp, cp))

    if not all_rows:
        raise ValueError("No overlapping probe_ids between gold and candidate captures")

    hi_rows = [r for r in all_rows if r["entropy_gold_nats"] >= min_entropy]
    eval_rows = hi_rows

    def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
        if not rows:
            return {
                "n": 0,
                "mean_KL": float("inf"),
                "p95_KL": float("inf"),
                "max_KL": float("inf"),
                "top1_flips": -1,
                "top1_agree_pct": 0.0,
                "top5_overlap": 0.0,
                "mean_entropy_nats": 0.0,
                "min_entropy_nats": 0.0,
                "mean_prefill_tps": 0.0,
                "median_prefill_tps": 0.0,
            }
        kls = [r["kl"] for r in rows]
        flips = sum(r["top1_flip"] for r in rows)
        tps = [r["cand_prefill_tps"] for r in rows if r["cand_prefill_tps"] > 0]
        hs = [r["entropy_gold_nats"] for r in rows]
        return {
            "n": len(rows),
            "mean_KL": sum(kls) / len(kls),
            "p95_KL": percentile(kls, 95.0),
            "max_KL": max(kls),
            "top1_flips": flips,
            "top1_agree_pct": 100.0 * (len(rows) - flips) / len(rows),
            "top5_overlap": sum(r["top5_overlap"] for r in rows) / len(rows),
            "mean_entropy_nats": sum(hs) / len(hs),
            "min_entropy_nats": min(hs),
            "mean_prefill_tps": (sum(tps) / len(tps)) if tps else 0.0,
            "median_prefill_tps": percentile(tps, 50.0) if tps else 0.0,
        }

    hi_summary = _summarize(eval_rows)
    all_summary = _summarize(all_rows)
    failures: list[str] = []
    if hi_summary["n"] == 0:
        failures.append(f"no gold positions satisfied H >= {min_entropy:.2f} nats (all={len(all_rows)})")
    else:
        if hi_summary["mean_KL"] > max_mean_kl:
            failures.append(f"mean_KL={hi_summary['mean_KL']:.6f} > {max_mean_kl:.6f}")
        if hi_summary["top1_flips"] != 0:
            failures.append(f"top1_flips={hi_summary['top1_flips']} != 0")

    passed = len(failures) == 0
    return {
        "suite_version": SUITE_VERSION,
        "verdict": "PASS" if passed else "FAIL",
        "passed": passed,
        "failures": failures,
        "thresholds": {"min_entropy_nats": min_entropy, "max_mean_kl": max_mean_kl, "max_top1_flips": 0},
        "high_entropy": hi_summary,
        "all_positions": all_summary,
        "top_outliers": sorted(eval_rows or all_rows, key=lambda r: -r["kl"])[:5],
        "per_probe": all_rows,
    }


def print_gate_report(report: dict[str, Any], *, label: str = "") -> None:
    hi = report["high_entropy"]
    all_s = report["all_positions"]
    th = report["thresholds"]
    print("=" * 84)
    print(f"SURGICAL HIGH-ENTROPY KLD-128 PROMOTION GATE: {report['verdict']}" + (f" [{label}]" if label else ""))
    print("=" * 84)
    print(
        f"  High-Entropy Subset (H >= {th['min_entropy_nats']:.2f} nats): n={hi['n']} / {all_s['n']} total"
    )
    if hi["n"] > 0:
        print(
            f"    mean_KL={hi['mean_KL']:.6f}  p95_KL={hi['p95_KL']:.6f}  max_KL={hi['max_KL']:.6f}"
        )
        print(
            f"    top1_flips={hi['top1_flips']}  top1_agree={hi['top1_agree_pct']:.2f}%  "
            f"top5_overlap={hi['top5_overlap'] * 100.0:.2f}%"
        )
        print(
            f"    entropy_gold: mean={hi['mean_entropy_nats']:.3f}  min={hi['min_entropy_nats']:.3f} nats"
        )
        print(
            f"    cold_prefill_tps: mean={hi['mean_prefill_tps']:.1f}  median={hi['median_prefill_tps']:.1f} tok/s"
        )
    print(
        f"  All-Positions Ref (n={all_s['n']}): mean_KL={all_s['mean_KL']:.6f}  "
        f"max_KL={all_s['max_KL']:.6f}  top1_flips={all_s['top1_flips']}  "
        f"top5_overlap={all_s['top5_overlap'] * 100.0:.2f}%"
    )
    if report["failures"]:
        print("  Gate Failures:")
        for msg in report["failures"]:
            print(f"    - {msg}")
    else:
        print(
            f"  Gate Check: PASS (mean_KL={hi['mean_KL']:.6f} <= {th['max_mean_kl']:.6f} AND top1_flips == 0)"
        )
    print("=" * 84)


def capture_from_server(args: argparse.Namespace, *, restrict_ids: set[str] | None = None) -> dict[str, Any]:
    models = http_json(args.url, "/v1/models")
    model_id = args.model or models["data"][0]["id"]
    plan = build_probe_plan(args.positions, args.prefill_len)
    if restrict_ids is not None:
        plan = [e for e in plan if e["probe_id"] in restrict_ids]

    env_snap = snapshot_surgical_env()
    print(
        f"=== Hyperion Surgical KLD Probe Capture ({SUITE_VERSION}) ===\n"
        f"  mode={args.mode}  arm={args.arm}  model={model_id}  url={args.url}\n"
        f"  positions={len(plan)}  prefill_len={args.prefill_len}  min_entropy={args.min_entropy}  topk={args.topk}\n"
        f"  env={env_snap}",
        flush=True,
    )

    swap_before = get_swap_usage()
    t0_suite = time.perf_counter()
    body_cache: dict[int, list[int]] = {}
    probes: list[dict[str, Any]] = []
    entropies: list[float] = []
    pf_tps_list: list[float] = []

    for idx, entry in enumerate(plan, start=1):
        prompt_ids = build_cold_probe_tokens(args.url, entry, seed=args.seed, body_cache=body_cache)
        prompt_sha = sha256_ints(prompt_ids)
        t0 = time.perf_counter()
        resp = http_json(
            args.url,
            "/v1/completions",
            {
                "model": model_id,
                "prompt": prompt_ids,
                "max_tokens": 1,
                "temperature": 0.0,
                "logprobs": args.topk,
                "stream": False,
                "enable_mtp": False,
                "enable_pld": False,
                "enable_drafter": False,
            },
            timeout=args.timeout,
        )
        dt = time.perf_counter() - t0
        usage = resp.get("usage") or {}
        cached_toks = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
        pt = int(usage.get("prompt_tokens", len(prompt_ids)))
        pf_tps = pt / max(dt, 1e-6)
        pf_tps_list.append(pf_tps)

        choice = resp["choices"][0]
        lp = choice.get("logprobs")
        if not lp or not lp.get("top_logprobs"):
            raise RuntimeError(f"Missing logprobs on {entry['probe_id']}: {choice}")
        top_map: dict[str, float] = lp["top_logprobs"][0]
        ordered_top = sorted(top_map.items(), key=lambda kv: (-kv[1], kv[0]))
        top1_tok = lp["tokens"][0] if lp.get("tokens") else ordered_top[0][0]
        top1_lp = float(lp["token_logprobs"][0]) if lp.get("token_logprobs") else float(ordered_top[0][1])
        ent = compute_entropy_nats(ordered_top)
        entropies.append(ent)

        rec = {
            "probe_id": entry["probe_id"],
            "doc_id": entry["doc_id"],
            "pos_id": entry["pos_idx"],
            "slug": entry["slug"],
            "domain": entry["domain"],
            "prefill_len": args.prefill_len,
            "prompt_tokens": pt,
            "prompt_sha256": prompt_sha,
            "cached_tokens": cached_toks,
            "ttft_ms": round(dt * 1000.0, 2),
            "prefill_tps": round(pf_tps, 1),
            "entropy_nats": round(ent, 6),
            "top1_token": top1_tok,
            "top1_lp": top1_lp,
            "n_top_logprobs": len(ordered_top),
            "top_logprobs": ordered_top,
        }
        probes.append(rec)
        hi_mark = "HI" if ent >= args.min_entropy else "lo"
        print(
            f"[{idx:3d}/{len(plan)}] {rec['probe_id']} ({hi_mark} {pt}t cached={cached_toks}) "
            f"pf={pf_tps:7.1f} t/s  H={ent:.3f}  top1={top1_tok!r}",
            flush=True,
        )

    elapsed_s = time.perf_counter() - t0_suite
    swap_after = get_swap_usage()
    hi_count = sum(1 for h in entropies if h >= args.min_entropy)
    suite_sha = hashlib.sha256(
        "\n".join(f"{p['probe_id']}:{p['prompt_sha256']}" for p in probes).encode("ascii")
    ).hexdigest()

    return {
        "suite_version": SUITE_VERSION,
        "suite_sha256": suite_sha,
        "mode": args.mode,
        "arm": args.arm,
        "model_id": model_id,
        "seed": args.seed,
        "prefill_len": args.prefill_len,
        "positions": args.positions,
        "min_entropy": args.min_entropy,
        "topk": args.topk,
        "env": env_snap,
        "n_probes": len(probes),
        "n_high_entropy": hi_count,
        "elapsed_s": round(elapsed_s, 2),
        "mean_prefill_tps": round(sum(pf_tps_list) / max(len(pf_tps_list), 1), 1),
        "median_prefill_tps": round(percentile(pf_tps_list, 50.0), 1),
        "entropy_summary": {
            "mean_entropy_nats": round(sum(entropies) / max(len(entropies), 1), 6),
            "median_entropy_nats": round(percentile(entropies, 50.0), 6),
            "min_entropy_nats": round(min(entropies) if entropies else 0.0, 6),
            "high_entropy_count": hi_count,
        },
        "swap_before": swap_before,
        "swap_after": swap_after,
        "probes": probes,
    }


def _make_synthetic_dist(logits: list[tuple[str, float]]) -> list[list[Any]]:
    z = math.log(sum(math.exp(v) for _, v in logits))
    return [[t, v - z] for t, v in logits]


def run_dry_run(args: argparse.Namespace) -> int:
    plan = build_probe_plan(args.positions, args.prefill_len)
    domains: dict[str, int] = {}
    for e in plan:
        domains[e["domain"]] = domains.get(e["domain"], 0) + 1
    print(f"=== DRY-RUN: {SUITE_VERSION} ===")
    print(
        f"  mode={args.mode}  prefill_len={args.prefill_len}  positions={len(plan)}  "
        f"min_entropy={args.min_entropy}  max_mean_kl={args.max_mean_kl}"
    )
    print(f"  domains={dict(sorted(domains.items()))}")
    print("  surgical_presets:")
    print("    HINT8-B64F : NVFP4_DS41_PF_INT8=10 NVFP4_DS41_PF_INT8_START_LAYER=14 NVFP4_DS41_PF_INT8_MASK=sh_gu,sh_dn")
    print("    W4A8-H32   : NVFP4_DS41_PF_W4A8_MOE=4 NVFP4_DS41_PF_W4A8_MOE_START_LAYER=14 NVFP4_DS41_PF_W4A8_MOE_DOWN_ONLY=1")

    # Self-test promotion gate with synthetic high-entropy distribution (H > 2.5 nats)
    vocab = [(f"tok_{i}", -0.05 * i) for i in range(16)]
    gold_dist = _make_synthetic_dist(vocab)
    h_gold = compute_entropy_nats([(t, v) for t, v in gold_dist])
    assert h_gold >= 2.5, f"Expected synthetic H >= 2.5 nats, got {h_gold:.3f}"

    pass_cand_dist = _make_synthetic_dist([(t, v + (0.015 if i % 2 == 0 else -0.015)) for i, (t, v) in enumerate(vocab)])
    flip_cand_dist = _make_synthetic_dist(
        [(t, (vocab[1][1] + 0.05 if i == 0 else (vocab[0][1] + 0.1 if i == 1 else v))) for i, (t, v) in enumerate(vocab)]
    )

    def _doc(dist: list[list[Any]], arm: str) -> dict[str, Any]:
        top1 = max(dist, key=lambda kv: kv[1])[0]
        return {
            "arm": arm,
            "probes": [
                {
                    "probe_id": "d00_p00",
                    "domain": "technical_prose",
                    "prompt_tokens": args.prefill_len,
                    "prompt_sha256": "deadbeef",
                    "prefill_tps": 1234.5,
                    "entropy_nats": compute_entropy_nats([(t, v) for t, v in dist]),
                    "top1_token": top1,
                    "top_logprobs": dist,
                }
            ],
        }

    rep_pass = evaluate_promotion_gate(_doc(gold_dist, "gold"), _doc(pass_cand_dist, "hint8_ok"), min_entropy=args.min_entropy, max_mean_kl=args.max_mean_kl)
    rep_flip = evaluate_promotion_gate(_doc(gold_dist, "gold"), _doc(flip_cand_dist, "hint8_flip"), min_entropy=args.min_entropy, max_mean_kl=args.max_mean_kl)
    assert rep_pass["passed"] is True, rep_pass
    assert rep_flip["passed"] is False and rep_flip["high_entropy"]["top1_flips"] == 1, rep_flip
    print_gate_report(rep_pass, label="dry-run-pass-check")
    print_gate_report(rep_flip, label="dry-run-flip-reject-check")
    print("DRY-RUN SELF-CHECK: OK")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Surgical Late-Layer Prefill Quantization High-Entropy KLD-128 Probe",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--mode", choices=("gold", "eval"), default="eval", help="Capture gold baseline or evaluate surgical candidate")
    ap.add_argument("--url", default="http://127.0.0.1:8080", help="mlx-serve base URL")
    ap.add_argument("--model", default=None, help="Explicit model id (default: first from /v1/models)")
    ap.add_argument("--arm", default=None, help="Optional label for saved artifact")
    ap.add_argument("--out", default=None, help="Output JSON path")
    ap.add_argument("--compare", default=None, help="Saved gold baseline JSON path (for --mode eval)")
    ap.add_argument("--prefill-len", type=int, default=DEFAULT_PREFILL_LEN, help="Cold prefill context length in tokens")
    ap.add_argument("--positions", type=int, default=DEFAULT_POSITIONS, help="Number of natural continuation positions")
    ap.add_argument("--min-entropy", type=float, default=DEFAULT_MIN_ENTROPY, help="Minimum gold entropy (nats) for promotion gate subset")
    ap.add_argument("--max-mean-kl", type=float, default=DEFAULT_MAX_MEAN_KL, help="Maximum allowed mean_KL for PASS gate")
    ap.add_argument("--topk", type=int, default=DEFAULT_TOPK, help="Top logprobs captured per position")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic corpus synthesis seed")
    ap.add_argument("--timeout", type=int, default=1800, help="Per-request HTTP timeout in seconds")
    ap.add_argument("--dry-run", action="store_true", help="Verify probe plan & strict PASS/FAIL gate offline (no server needed)")
    return ap


def main() -> int:
    ap = build_parser()
    args = ap.parse_args()
    if args.arm is None:
        args.arm = "gold_lossless" if args.mode == "gold" else "surgical_candidate"
    if args.dry_run:
        return run_dry_run(args)

    if args.mode == "gold":
        if not args.out:
            ap.error("--mode gold requires --out <gold.json>")
        data = capture_from_server(args)
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        print(
            f"Saved gold baseline -> {out_path} "
            f"(n={data['n_probes']}, high_entropy={data['n_high_entropy']}, "
            f"mean_prefill_tps={data['mean_prefill_tps']})"
        )
        return 0

    # --mode eval
    if not args.compare:
        ap.error("--mode eval requires --compare <gold.json>")
    gold_doc = json.loads(Path(args.compare).read_text(encoding="utf-8"))
    gold_probes = gold_doc.get("probes") or []
    restrict_ids = {p["probe_id"] for p in gold_probes}
    cand_doc = capture_from_server(args, restrict_ids=restrict_ids)
    report = evaluate_promotion_gate(
        gold_doc,
        cand_doc,
        min_entropy=args.min_entropy,
        max_mean_kl=args.max_mean_kl,
    )
    print_gate_report(report, label=args.arm)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"capture": cand_doc, "gate_report": report, "gold_path": str(args.compare)}
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved eval report -> {out_path}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
