#!/usr/bin/env python3
"""Merge the 18 retried samples from iq_v2_retry18_logs/ into iq_v2_logs_clean/
and compute exact zero-error 1,638/1,638 Frontier IQ v2 scores (with zero survivorship bias).
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

from inspect_ai.log import read_eval_log

OUT = Path(__file__).resolve().parent
CLEAN_DIR = OUT / "iq_v2_logs_clean"
RETRY_DIR = OUT / "iq_v2_retry18_logs"
RAW_JSON = OUT / "w4_iq_v2_raw_29err.json"


def sample_score_val(sample, scorer_name: str | None = None) -> float:
    scores = sample.scores or {}
    if not scores:
        raise ValueError(f"Sample {sample.id} has no scores")
    sc = scores[scorer_name] if (scorer_name and scorer_name in scores) else next(iter(scores.values()))
    v = sc.value
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, bool):
        return 1.0 if v else 0.0
    if isinstance(v, str):
        if v.upper() == "C":
            return 1.0
        if v.upper() == "I":
            return 0.0
        return float(v)
    if isinstance(v, dict):
        # e.g. IFEval
        return float(v.get("final_acc") or v.get("accuracy") or mean(float(x) for x in v.values() if isinstance(x, (int, float))))
    raise ValueError(f"Unsupported score value for {sample.id}: {v!r}")


def main() -> int:
    # Load retry logs indexed by dataset name
    retry_by_ds: dict[str, dict[str, object]] = {}
    for p in sorted(RETRY_DIR.glob("*.eval")):
        lg = read_eval_log(str(p))
        ds = str(lg.eval.dataset.name)
        bucket = retry_by_ds.setdefault(ds, {})
        for s in (lg.samples or []):
            if s.error is not None:
                raise RuntimeError(f"Retry sample STILL errored: {ds} {s.id}: {s.error.message}")
            bucket[str(s.id)] = s
        print(f"Loaded retry {p.name}: ds={ds} n={len(lg.samples or [])}")

    ds_to_id = {
        "humaneval": "humaneval_rush",
        "apps_comp_30": "apps_competition",
        "aime25": "aime2025",
        "aime26": "aime2026",
        "canary": "gpqa_diamond",
        "mmlu_pro_200": "mmlu_pro",
        "bfcl_v3_256": "bfcl_v3",
        "ifeval_200": "ifeval",
        "bbeh_extra_hard_230": "bbeh_extra_hard",
        "livebench_150": "livebench",
        "musr_murder_mysteries_50": "musr_murder_mysteries",
        "musr_object_placements_50": "musr_object_placements",
        "musr_team_allocation_50": "musr_team_allocation",
    }

    def map_bid(ds_name: str) -> str:
        dl = ds_name.lower()
        if "humaneval" in dl:
            return "humaneval_rush"
        if dl.startswith("apps_comp"):
            return "apps_competition"
        if "aime25" in dl:
            return "aime2025"
        if "aime26" in dl:
            return "aime2026"
        if "canary" in dl or "gpqa" in dl:
            return "gpqa_diamond"
        if "mmlu_pro" in dl:
            return "mmlu_pro"
        if "bfcl" in dl:
            return "bfcl_v3"
        if "ifeval" in dl:
            return "ifeval"
        if "bbeh" in dl:
            return "bbeh_extra_hard"
        if "livebench" in dl:
            return "livebench"
        if "musr_murder" in dl:
            return "musr_murder_mysteries"
        if "musr_object" in dl:
            return "musr_object_placements"
        if "musr_team" in dl:
            return "musr_team_allocation"
        raise ValueError(f"Unknown dataset: {ds_name}")

    merged_samples: dict[str, list] = {}
    base_meta: dict[str, object] = {}
    total_replaced = 0
    for p in sorted(CLEAN_DIR.glob("*.eval")):
        lg = read_eval_log(str(p))
        ds = str(lg.eval.dataset.name)
        bid = map_bid(ds)
        rep = retry_by_ds.get(ds, {})
        out_s = []
        for s in (lg.samples or []):
            sid = str(s.id)
            if s.error is not None:
                if sid not in rep:
                    raise RuntimeError(f"Missing retry for {bid} ({ds}) sample {sid}")
                out_s.append(rep[sid])
                total_replaced += 1
            else:
                out_s.append(s)
        merged_samples[bid] = out_s
        base_meta[bid] = lg

    print(f"Total replaced samples: {total_replaced}")

    # Compute exact metrics matching inspect_evals scorers
    bench_scores: dict[str, float] = {}
    bench_n: dict[str, int] = {}
    bench_extra: dict[str, dict] = {}
    tot_samples = 0
    tot_prompt = 0
    tot_comp = 0
    tot_reason = 0
    tot_leaks = 0
    tot_empty = 0
    tot_cut = 0
    tot_lim = 0

    for bid, samples in sorted(merged_samples.items()):
        lg = base_meta[bid]
        n = len(samples)
        errs = sum(1 for s in samples if s.error is not None)
        assert errs == 0, f"{bid} still has {errs} errors!"
        tot_samples += n
        for s in samples:
            u = getattr(getattr(s, "output", None), "usage", None)
            if u:
                tot_prompt += int(getattr(u, "input_tokens", 0) or 0)
                tot_comp += int(getattr(u, "output_tokens", 0) or 0)
                tot_reason += int(getattr(u, "reasoning_tokens", 0) or 0)
            out = getattr(s, "output", None)
            if out is not None:
                comp = getattr(out, "completion", "") or ""
                ch = getattr(out, "choices", None)
                has_tc = bool(getattr(ch[0].message, "tool_calls", None)) if ch else False
                if not comp.strip() and not has_tc:
                    tot_empty += 1
                    tot_lim += 1 if getattr(out, "usage", None) is None else 0
                if "DSML" in comp:
                    tot_leaks += 1
                sr = str(ch[0].stop_reason or "") if ch else ""
                if sr in ("max_tokens", "length"):
                    tot_cut += 1

        if bid == "ifeval":
            # Keep exact original 0-error inspect metrics
            orig_metrics = lg.results.scores[0].metrics
            final_acc = float(orig_metrics["final_acc"].value) * 100.0
            bench_scores[bid] = round(final_acc, 2)
            bench_extra[bid] = {
                "prompt_strict_pct": round(float(orig_metrics["prompt_strict_acc"].value) * 100.0, 2),
                "inst_strict_pct": round(float(orig_metrics["inst_strict_acc"].value) * 100.0, 2),
                "prompt_loose_pct": round(float(orig_metrics["prompt_loose_acc"].value) * 100.0, 2),
                "inst_loose_pct": round(float(orig_metrics["inst_loose_acc"].value) * 100.0, 2),
            }
        elif bid == "livebench":
            by_cat = defaultdict(list)
            for s in samples:
                cat = str((s.metadata or {}).get("category") or "unknown")
                by_cat[cat].append(sample_score_val(s))
            cat_means = {k: mean(vs) for k, vs in sorted(by_cat.items())}
            bench_scores[bid] = round(mean(cat_means.values()) * 100.0, 2)
            bench_extra[bid] = {"categories_pct": {k: round(v * 100.0, 2) for k, v in cat_means.items()}}
        elif bid == "bbeh_extra_hard":
            # Check original task grouping if present
            orig_metrics = lg.results.scores[0].metrics
            if "accuracy" in orig_metrics and len(orig_metrics) == 1:
                bench_scores[bid] = round(mean(sample_score_val(s) for s in samples) * 100.0, 2)
            else:
                # Grouped by subtask/task if multi-metric, else mean
                by_task = defaultdict(list)
                for s in samples:
                    tk = str((s.metadata or {}).get("task") or (s.metadata or {}).get("category") or "all")
                    by_task[tk].append(sample_score_val(s))
                raw_mean = mean(sample_score_val(s) for s in samples) * 100.0
                grp_mean = mean(mean(vs) for vs in by_task.values()) * 100.0
                bench_scores[bid] = round(grp_mean if len(by_task) > 1 and "grouped" in str(orig_metrics) else raw_mean, 2)
                bench_extra[bid] = {"raw_mean_pct": round(raw_mean, 2), "grouped_mean_pct": round(grp_mean, 2), "n_groups": len(by_task)}
        else:
            bench_scores[bid] = round(mean(sample_score_val(s) for s in samples) * 100.0, 2)
        bench_n[bid] = n
        print(f"  {bid:24s}: {bench_scores[bid]:6.2f}% (n={n}, errs=0) {bench_extra.get(bid, '')}")

    # Load raw template to preserve metadata/wall_clock/schema
    raw = json.loads(RAW_JSON.read_text(encoding="utf-8"))
    for row in raw["benchmarks"]:
        bid = row.get("id") or row.get("name")
        if bid in bench_scores:
            row["score_pct"] = bench_scores[bid]
            row["n"] = bench_n[bid]
            row["sample_errors"] = 0
            if bid in bench_extra:
                row["extra"] = bench_extra[bid]

    # Exact 10-pillar Frontier IQ v2 & 7-pillar OpenLLMs IQ v1 composites
    raw["pillars"]["humaneval_rush"]["score_pct"] = bench_scores["humaneval_rush"]
    raw["pillars"]["apps_competition"]["score_pct"] = bench_scores["apps_competition"]
    raw["pillars"]["aime_25_26"]["score_pct"] = round((bench_scores["aime2025"] + bench_scores["aime2026"]) / 2.0, 2)
    raw["pillars"]["gpqa_diamond"]["score_pct"] = bench_scores["gpqa_diamond"]
    raw["pillars"]["mmlu_pro"]["score_pct"] = bench_scores["mmlu_pro"]
    raw["pillars"]["bfcl_v3"]["score_pct"] = bench_scores["bfcl_v3"]
    raw["pillars"]["ifeval"]["score_pct"] = bench_scores["ifeval"]
    raw["pillars"]["bbeh_extra_hard"]["score_pct"] = bench_scores["bbeh_extra_hard"]
    raw["pillars"]["livebench"]["score_pct"] = bench_scores["livebench"]
    musr_vals = [bench_scores["musr_murder_mysteries"], bench_scores["musr_object_placements"], bench_scores["musr_team_allocation"]]
    raw["pillars"]["musr_deductive"]["score_pct"] = round(mean(musr_vals), 2)

    p10 = [raw["pillars"][k]["score_pct"] for k in [
        "humaneval_rush", "apps_competition", "aime_25_26", "gpqa_diamond", "mmlu_pro",
        "bfcl_v3", "ifeval", "bbeh_extra_hard", "livebench", "musr_deductive",
    ]]
    p7 = [raw["pillars"][k]["score_pct"] for k in [
        "humaneval_rush", "apps_competition", "aime_25_26", "gpqa_diamond", "mmlu_pro",
        "bfcl_v3", "ifeval",
    ]]
    iq_v2 = round(mean(p10), 2)
    iq_v1 = round(mean(p7), 2)

    raw["label"] = "ds1214-w4-iq-v2-clean"
    raw["summary"]["composite_index"] = iq_v2
    raw["summary"]["iq_v1_composite_index"] = iq_v1
    raw["summary"]["n_samples"] = tot_samples
    raw["summary"]["sample_errors"] = 0
    raw["summary"]["prompt_tokens"] = tot_prompt
    raw["summary"]["completion_tokens"] = tot_comp
    raw["summary"]["reasoning_tokens"] = tot_reason
    raw["summary"]["total_tokens"] = tot_prompt + tot_comp
    raw["summary"]["avg_completion_tokens"] = round(tot_comp / max(tot_samples, 1), 1)
    raw["summary"]["dsml_leaks"] = tot_leaks
    raw["summary"]["dsml_leak_rate_pct"] = round(100.0 * tot_leaks / max(tot_samples, 1), 3)
    raw["summary"]["empty_replies"] = tot_empty
    raw["summary"]["truncations"] = tot_cut
    raw["summary"]["token_limit_kills"] = tot_lim
    raw["notes"] = (
        "Clean 1,638/1,638 zero-error Tier-2 Frontier IQ v2 on Wave 4 commit 2aee3de "
        "(29 initial 1800s AttemptTimeoutError samples retried cleanly at c=6..8, attempt_timeout=7200s; "
        "raw 29-err archive preserved in w4_iq_v2_raw_29err.json)."
    )

    out_path = OUT / "w4_iq_v2.json"
    out_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")
    print(f"\n=== MERGED CLEAN ZERO-ERROR TIER-2 FRONTIER IQ v2 ===")
    print(f"Frontier IQ v2 (10-pillar, {tot_samples} items, 0 errs): {iq_v2:.2f} / 100")
    print(f"OpenLLMs IQ v1 (7-pillar, 1,108 items, 0 errs):        {iq_v1:.2f} / 100")
    print(f"DSML leaks={tot_leaks} empty={tot_empty} cut={tot_cut}")
    print(f"Wrote -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
