#!/usr/bin/env python3
"""Comprehensive offline unit tests for `scripts/dspark_self_distill.py`.

Validates all 3 DSpark (`mtp.0..2`) lossless self-distillation stages + verifier:
  (a) Stage 1 (`collect`): Local mock HTTP OpenAI server returning top-K logprobs across
      coding, math `<think>`, DSML tool calls, and prose (both JSON and SSE streaming),
      round-tripping `.jsonl.gz` and `.npz` teacher caches.
  (b) Stage 2 (`distill`): Finite-difference gradient audit + synthetic teacher top-K
      distillation proving KL divergence decreases monotonically (forward, reverse, hybrid,
      and large-vocab candidate modes), simulated exact speculative acceptance rate
      (`E[accepted_tokens_per_round]`) strictly increases on held-out validation blocks,
      confidence head calibrates acceptance, and frozen target `embed`/`lm_head` tensors
      remain byte-identical (`target_tensors_modified == 0`).
  (c) Stage 3 (`export` & `verify`): Read-only (`0o444`) sidecar safetensors + strict
      manifest + APFS CoW overlay pack helper that strictly refuses ANY target tensor name
      (`layers.*`, `engram.*`, `lm_head.*`, `head.*`, `embed.*`, `norm.*`, `vision.*`)
      and only permits `mtp.*` / `dspark.*`, leaving the stock model directory untouched.

Runs 100% offline with stdlib + NumPy (`unittest`). Zero hardcoded user paths.
"""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import dspark_self_distill as dsd  # noqa: E402


# ---------------------------------------------------------------------------
# Local Mock OpenAI HTTP Logprobs Server (JSON + SSE Streaming)
# ---------------------------------------------------------------------------


class MockTeacherOpenAIServer:
    """Ephemeral loopback OpenAI server emitting deterministic top-K teacher logprobs."""

    def __init__(self, vocab_size: int = 64, seq_len: int = 15) -> None:
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.requests: list[dict[str, Any]] = []
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.port: int = 0

    def _build_token_items(self, req_idx: int, top_k: int) -> list[dict[str, Any]]:
        rng = np.random.default_rng(1000 + req_idx)
        items: list[dict[str, Any]] = []
        prev = 1 + (req_idx % 7)
        for t in range(self.seq_len):
            # Deterministic Markov-like teacher transition peaking on a small set of successors
            primary = (prev * 3 + 5 + (t % 5)) % self.vocab_size
            k = min(top_k, self.vocab_size)
            cands = [(primary + j) % self.vocab_size for j in range(k)]
            # Sharp Zipf-like logits so teacher distribution is peaked & learnable
            raw_logits = np.array([-0.55 * j - float(rng.uniform(0.0, 0.1)) for j in range(k)], dtype=np.float64)
            lse = float(np.log(np.sum(np.exp(raw_logits))))
            lps = [float(x - lse) for x in raw_logits]
            top_entries = [
                {
                    "token": f"tok_{cid}",
                    "token_id": int(cid),
                    "logprob": round(lp, 6),
                    "bytes": list(f"tok_{cid}".encode("utf-8")),
                }
                for cid, lp in zip(cands, lps)
            ]
            items.append(
                {
                    "token": f"tok_{primary}",
                    "token_id": int(primary),
                    "logprob": round(lps[0], 6),
                    "bytes": list(f"tok_{primary}".encode("utf-8")),
                    "top_logprobs": top_entries,
                }
            )
            prev = primary
        return items

    def start(self) -> str:
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/v1/models":
                    payload = json.dumps(
                        {"object": "list", "data": [{"id": "deepseek-v4.1-flash-mock", "object": "model"}]}
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self) -> None:  # noqa: N802
                if self.path != "/v1/chat/completions":
                    self.send_response(404)
                    self.end_headers()
                    return
                clen = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(clen).decode("utf-8"))
                req_idx = len(parent.requests)
                parent.requests.append(body)
                top_k = int(body.get("top_logprobs", 8))
                items = parent._build_token_items(req_idx, top_k)

                if body.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    for idx, item in enumerate(items):
                        chunk = {
                            "id": f"chatcmpl-mock-{req_idx}",
                            "object": "chat.completion.chunk",
                            "model": body.get("model", "deepseek-v4.1-flash-mock"),
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"content": item["token"]},
                                    "finish_reason": "stop" if idx == len(items) - 1 else None,
                                    "logprobs": {"content": [item]},
                                }
                            ],
                        }
                        self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    return

                # Non-streaming response; if thinking enabled, split first 3 tokens into reasoning_content logprobs
                use_split = bool(body.get("enable_thinking"))
                lp_block = (
                    {"reasoning_content": items[:3], "content": items[3:]}
                    if use_split
                    else {"content": items}
                )
                resp = {
                    "id": f"chatcmpl-mock-{req_idx}",
                    "object": "chat.completion",
                    "model": body.get("model", "deepseek-v4.1-flash-mock"),
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "".join(x["token"] for x in items)},
                            "finish_reason": "stop",
                            "logprobs": lp_block,
                        }
                    ],
                }
                payload = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = int(self._server.server_address[1])
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return f"http://127.0.0.1:{self.port}"

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None


# ---------------------------------------------------------------------------
# Synthetic Teacher Distribution Generator (Structured Markov + Hidden Signal)
# ---------------------------------------------------------------------------


def make_synthetic_teacher_dataset(
    model: dsd.DSparkDraftModel,
    *,
    num_blocks: int = 80,
    block_size: int = dsd.DSPARK_BLOCK_SIZE,
    top_k: int = 12,
    seed: int = 123,
) -> dsd.TeacherDataset:
    """Generate realistic teacher top-K distributions driven by a ground-truth hidden+Markov law."""
    rng = np.random.default_rng(seed)
    v = model.vocab_size
    d = model.hidden_size
    r = model.markov_rank
    n = num_blocks * block_size

    # Ground-truth teacher delta transformation (different from student init -> high initial KL)
    true_proj = rng.normal(0.0, 1.4 / np.sqrt(d), size=(d, d)).astype(np.float32)
    true_markov_e = rng.normal(0.0, 1.5 / np.sqrt(r), size=(v, r)).astype(np.float32)
    true_markov_h = rng.normal(0.0, 1.5 / np.sqrt(r), size=(v, r)).astype(np.float32)

    # Generate structured repeating contexts so train & held-out validation share learnable law
    prev_ids = rng.integers(0, min(v, 48), size=(n,), dtype=np.int32)
    pos_in_blk = (np.arange(n, dtype=np.int16) % block_size).astype(np.int16)

    h_in = model.build_input_hidden(prev_ids, pos_in_blk, None)
    h_teacher = h_in @ true_proj.T
    h_teacher /= np.sqrt(np.mean(h_teacher * h_teacher, axis=-1, keepdims=True) + 1e-6)
    logits = (
        h_teacher.astype(np.float64) @ model.lm_head_weight.astype(np.float64).T * 3.0
        + true_markov_e[prev_ids].astype(np.float64) @ true_markov_h.astype(np.float64).T * 2.5
    )
    log_probs = dsd._log_softmax(logits, axis=-1)

    k = min(top_k, v)
    part = np.argpartition(-log_probs, kth=k - 1, axis=-1)[:, :k]
    row_idx = np.arange(n)[:, None]
    part_lps = log_probs[row_idx, part]
    order = np.argsort(-part_lps, axis=-1)
    top_k_ids = part[row_idx, order].astype(np.int32)
    top_k_lps = part_lps[row_idx, order].astype(np.float32)
    chosen_ids = top_k_ids[:, 0].copy()

    return dsd.TeacherDataset(
        token_ids=chosen_ids,
        prev_token_ids=prev_ids,
        pos_in_block=pos_in_blk,
        top_k_ids=top_k_ids,
        top_k_logprobs=top_k_lps,
        sample_ids=(np.arange(n, dtype=np.int32) // block_size),
        domain_ids=(np.arange(n, dtype=np.int16) % 4),
        domains=["coding", "math_think", "dsml_tool", "prose"],
        block_size=block_size,
    )


# ---------------------------------------------------------------------------
# Unit Test Suites
# ---------------------------------------------------------------------------


class TestStage1Collect(unittest.TestCase):
    """Prove Stage 1 teacher top-K collection works end-to-end (JSON, SSE, caches, resolver)."""

    def test_collect_json_and_sse_roundtrip(self) -> None:
        srv = MockTeacherOpenAIServer(vocab_size=64, seq_len=15)
        url = srv.start()
        try:
            with tempfile.TemporaryDirectory() as td:
                tdir = Path(td)
                corpus_path = tdir / "corpus.jsonl"
                rows = [
                    {"id": "c1", "domain": "coding", "messages": [{"role": "user", "content": "def fib(n):"}], "enable_thinking": False},
                    {"id": "m1", "domain": "math_think", "messages": [{"role": "user", "content": "Prove sqrt(2) irrational"}], "enable_thinking": True, "reasoning_effort": "high"},
                    {
                        "id": "t1",
                        "domain": "dsml_tool",
                        "messages": [{"role": "user", "content": "Weather in Paris?"}],
                        "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}}}],
                        "enable_thinking": True,
                    },
                    {"id": "p1", "domain": "prose", "prompt": "Explain speculative decoding briefly."},
                ]
                corpus_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

                gz_path = tdir / "teacher_cache.jsonl.gz"
                npz_path = tdir / "teacher_cache.npz"
                records, ds = dsd.collect_teacher_logprobs(
                    url=url,
                    corpus_path=corpus_path,
                    out_path=gz_path,
                    out_npz_path=npz_path,
                    top_k=16,
                    max_tokens=32,
                    stream=False,
                )

                self.assertEqual(len(records), 4)
                self.assertEqual(ds.num_tokens, 4 * 15)
                self.assertEqual(ds.top_k, 16)
                self.assertEqual(set(ds.domains), {"coding", "math_think", "dsml_tool", "prose"})
                self.assertTrue(gz_path.is_file())
                self.assertTrue(npz_path.is_file())

                # Verify HTTP requests carried logprobs=True, top_logprobs=16, tools, reasoning_effort
                self.assertEqual(len(srv.requests), 4)
                for req in srv.requests:
                    self.assertTrue(req["logprobs"])
                    self.assertEqual(req["top_logprobs"], 16)
                self.assertIn("tools", srv.requests[2])
                self.assertEqual(srv.requests[1]["reasoning_effort"], "high")

                # Verify lossless reload from BOTH .jsonl.gz and .npz
                ds_gz = dsd.load_teacher_cache(gz_path)
                ds_npz = dsd.load_teacher_cache(npz_path)
                np.testing.assert_array_equal(ds_gz.token_ids, ds_npz.token_ids)
                np.testing.assert_array_equal(ds_gz.prev_token_ids, ds_npz.prev_token_ids)
                np.testing.assert_array_equal(ds_gz.top_k_ids, ds_npz.top_k_ids)
                np.testing.assert_allclose(ds_gz.top_k_logprobs, ds_npz.top_k_logprobs, atol=1e-6)

                # Verify SSE streaming mode matches exact same token count & top-K structure
                sse_path = tdir / "teacher_sse.jsonl.gz"
                sse_records, sse_ds = dsd.collect_teacher_logprobs(
                    url=url,
                    corpus_path=corpus_path,
                    out_path=sse_path,
                    top_k=16,
                    stream=True,
                )
                self.assertEqual(len(sse_records), 4)
                self.assertEqual(sse_ds.num_tokens, 4 * 15)
                self.assertEqual(sse_ds.top_k, 16)
        finally:
            srv.stop()

    def test_token_id_resolver_bytelevel_and_added_tokens(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tok_json = Path(td) / "tokenizer.json"
            b2u = dsd._bytes_to_unicode()
            sp_hello = "".join(b2u[b] for b in b" hello")
            tok_json.write_text(
                json.dumps(
                    {
                        "added_tokens": [{"id": 128001, "content": "<think>"}],
                        "model": {"vocab": {sp_hello: 42, "world": 77}},
                    }
                ),
                encoding="utf-8",
            )
            res = dsd.TokenIdResolver(tok_json)
            self.assertEqual(res.resolve({"token": "<think>"}), 128001)
            self.assertEqual(res.resolve({"token": " hello", "bytes": list(b" hello")}), 42)
            self.assertEqual(res.resolve({"token": "world"}), 77)
            self.assertEqual(res.resolve({"token": "override", "token_id": 999}), 999)


class TestStage2Distill(unittest.TestCase):
    """Prove Stage 2 KL distillation lowers KL, increases exact E[accept], and never mutates target."""

    def test_analytic_gradients_match_finite_differences(self) -> None:
        model = dsd.DSparkDraftModel.synthetic(vocab_size=20, hidden_size=8, markov_rank=4, lora_rank=3, seed=7)
        # Non-zero LoRA B so gradients flow non-trivially through all 3 stages
        rng = np.random.default_rng(8)
        for k in ("mtp.0.main_proj.lora_b", "mtp.1.attn.wo_b.lora_b", "mtp.2.attn.wo_b.lora_b"):
            model.params[k] = rng.normal(0.0, 0.2, size=model.params[k].shape).astype(np.float32)

        ds = make_synthetic_teacher_dataset(model, num_blocks=2, block_size=5, top_k=6, seed=9)
        eps = 1e-3

        for kl_mode in ("forward", "reverse", "both"):
            cfg = dsd.DistillConfig(backend="numpy", kl_mode=kl_mode, conf_loss_weight=0.0, full_vocab_threshold=64)
            _, grads, _ = model.forward_and_loss(
                prev_token_ids=ds.prev_token_ids,
                pos_in_block=ds.pos_in_block,
                top_k_ids=ds.top_k_ids,
                top_k_logprobs=ds.top_k_logprobs,
                hidden_states=None,
                cfg=cfg,
                compute_grads=True,
            )
            for pname in (
                "mtp.0.main_proj.lora_a",
                "mtp.1.attn.wo_b.lora_b",
                "mtp.2.norm.weight",
                "mtp.2.markov_head.embed.weight",
                "mtp.2.markov_head.head.weight",
            ):
                p = model.params[pname]
                idx = tuple(0 for _ in p.shape)
                if pname == "mtp.2.markov_head.embed.weight":
                    idx = (int(ds.prev_token_ids[0]), 0)
                orig = float(p[idx])
                p[idx] = np.float32(orig + eps)
                lp, _, _ = model.forward_and_loss(
                    prev_token_ids=ds.prev_token_ids,
                    pos_in_block=ds.pos_in_block,
                    top_k_ids=ds.top_k_ids,
                    top_k_logprobs=ds.top_k_logprobs,
                    hidden_states=None,
                    cfg=cfg,
                    compute_grads=False,
                )
                p[idx] = np.float32(orig - eps)
                lm, _, _ = model.forward_and_loss(
                    prev_token_ids=ds.prev_token_ids,
                    pos_in_block=ds.pos_in_block,
                    top_k_ids=ds.top_k_ids,
                    top_k_logprobs=ds.top_k_logprobs,
                    hidden_states=None,
                    cfg=cfg,
                    compute_grads=False,
                )
                p[idx] = np.float32(orig)
                num_g = (lp - lm) / (2.0 * eps)
                ana_g = float(grads[pname][idx])
                self.assertAlmostEqual(
                    ana_g,
                    num_g,
                    delta=max(3e-3, 0.05 * abs(num_g)),
                    msg=f"Grad mismatch ({kl_mode}) for {pname}[{idx}]: analytic={ana_g} numeric={num_g}",
                )

    def test_forward_kl_distillation_monotonically_lowers_kl_and_raises_exact_acceptance(self) -> None:
        model = dsd.DSparkDraftModel.synthetic(vocab_size=64, hidden_size=32, markov_rank=16, lora_rank=8, seed=42)
        ds = make_synthetic_teacher_dataset(model, num_blocks=60, block_size=5, top_k=12, seed=42)

        embed_before = model.embed_weight.copy()
        head_before = model.lm_head_weight.copy()

        cfg = dsd.DistillConfig(
            backend="auto",
            kl_mode="forward",
            steps=80,
            batch_size=240,  # full train batch -> strictly monotonic KL trajectory
            lr=0.06,
            min_lr=0.005,
            warmup_steps=5,
            eval_every=10,
            patience=10,
            val_ratio=0.2,
            seed=42,
        )
        res = dsd.distill_dspark_mtp(model, ds, cfg)

        self.assertEqual(res.target_tensors_modified, 0)
        np.testing.assert_array_equal(model.embed_weight, embed_before)
        np.testing.assert_array_equal(model.lm_head_weight, head_before)

        # Monotonic decrease in validation KL across evaluation checkpoints
        val_kls = [h["val_forward_kl"] for h in res.history]
        self.assertGreaterEqual(len(val_kls), 5)
        for prev_kl, next_kl in zip(val_kls, val_kls[1:]):
            self.assertLessEqual(
                next_kl,
                prev_kl + 1e-3,
                f"Validation KL failed monotonic decrease: {val_kls}",
            )

        # Substantial KL drop on both train & held-out validation
        self.assertLess(res.final_train_metrics.forward_kl, res.initial_train_metrics.forward_kl * 0.25)
        self.assertLess(res.final_val_metrics.forward_kl, res.initial_val_metrics.forward_kl * 0.35)

        # Strict increase in simulated exact speculative acceptance rate E[accept]
        self.assertGreater(
            res.final_train_metrics.expected_tokens_per_round,
            res.initial_train_metrics.expected_tokens_per_round + 1.0,
        )
        self.assertGreater(
            res.final_val_metrics.expected_tokens_per_round,
            res.initial_val_metrics.expected_tokens_per_round + 0.8,
        )
        self.assertGreater(res.final_val_metrics.mean_alpha, res.initial_val_metrics.mean_alpha + 0.2)

        # Confidence head calibrates acceptance probability (lower Brier error)
        self.assertLess(res.final_val_metrics.confidence_brier, res.initial_val_metrics.confidence_brier)

    def test_reverse_kl_hybrid_kl_and_candidate_large_vocab_path(self) -> None:
        # 1. Reverse + hybrid KL modes
        for mode in ("reverse", "both"):
            model = dsd.DSparkDraftModel.synthetic(vocab_size=48, hidden_size=24, markov_rank=12, lora_rank=6, seed=11)
            ds = make_synthetic_teacher_dataset(model, num_blocks=40, block_size=5, top_k=10, seed=11)
            cfg = dsd.DistillConfig(
                backend="numpy",
                kl_mode=mode,
                steps=50,
                batch_size=160,
                lr=0.05,
                warmup_steps=4,
                eval_every=10,
                patience=8,
                seed=11,
            )
            res = dsd.distill_dspark_mtp(model, ds, cfg)
            self.assertLess(res.final_val_metrics.reverse_kl, res.initial_val_metrics.reverse_kl * 0.6)
            self.assertGreater(
                res.final_val_metrics.expected_tokens_per_round,
                res.initial_val_metrics.expected_tokens_per_round + 0.3,
            )

        # 2. Candidate-set + negative-sampling path (simulating 129,280 vocab via low full_vocab_threshold)
        model_big = dsd.DSparkDraftModel.synthetic(vocab_size=128, hidden_size=24, markov_rank=12, lora_rank=6, seed=21)
        ds_big = make_synthetic_teacher_dataset(model_big, num_blocks=40, block_size=5, top_k=10, seed=21)
        cfg_big = dsd.DistillConfig(
            backend="numpy",
            kl_mode="forward",
            full_vocab_threshold=32,  # forces candidate + negative-sample path
            candidate_negatives=12,
            steps=50,
            batch_size=160,
            lr=0.05,
            warmup_steps=4,
            eval_every=10,
            seed=21,
        )
        res_big = dsd.distill_dspark_mtp(model_big, ds_big, cfg_big)
        self.assertLess(res_big.final_val_metrics.forward_kl, res_big.initial_val_metrics.forward_kl * 0.5)
        self.assertGreater(
            res_big.final_val_metrics.expected_tokens_per_round,
            res_big.initial_val_metrics.expected_tokens_per_round + 0.4,
        )

    def test_cosine_lr_schedule_and_early_stopping(self) -> None:
        self.assertAlmostEqual(dsd.cosine_lr_schedule(0, 100, 0.1, 0.01, 10), 0.01, places=6)
        self.assertAlmostEqual(dsd.cosine_lr_schedule(9, 100, 0.1, 0.01, 10), 0.1, places=6)
        self.assertAlmostEqual(dsd.cosine_lr_schedule(100, 100, 0.1, 0.01, 10), 0.01, places=6)

        # Zero learning rate cannot improve validation acceptance -> early stopping MUST fire
        model = dsd.DSparkDraftModel.synthetic(vocab_size=32, hidden_size=16, markov_rank=8, lora_rank=4, seed=5)
        ds = make_synthetic_teacher_dataset(model, num_blocks=20, block_size=5, top_k=8, seed=5)
        cfg = dsd.DistillConfig(steps=60, lr=0.0, min_lr=0.0, warmup_steps=0, eval_every=5, patience=2, seed=5)
        res = dsd.distill_dspark_mtp(model, ds, cfg)
        self.assertTrue(res.early_stopped)
        self.assertLess(res.steps_completed, 60)
        self.assertEqual(res.best_step, 0)


class TestStage3ExportAndGuard(unittest.TestCase):
    """Prove Stage 3 strictly refuses ANY target tensor name and builds safe read-only overlays."""

    def test_export_strictly_refuses_all_target_tensor_names(self) -> None:
        forbidden_names = [
            "layers.0.attn.wo_b.weight",
            "layers.39.ffn.experts.0.w1.weight",
            "model.layers.10.mlp.gate_proj.weight",
            "layers.1.engram.embed.weight",
            "layers.14.engram.embed.scale",
            "engram.table.weight",
            "mtp.0.engram.weight",
            "lm_head.weight",
            "head.weight",
            "embed.weight",
            "model.embed_tokens.weight",
            "norm.weight",
            "model.norm.weight",
            "vision.patch_embed.proj.weight",
            "mtp_fake.weight",
            "mtp.weight",
            "mtp.a.norm.weight",
        ]
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            for bad_name in forbidden_names:
                out_sidecar = tdir / f"bad_{re.sub(r'[^a-zA-Z0-9]', '_', bad_name)}.safetensors"
                tensors = {
                    "mtp.2.norm.weight": np.ones((16,), dtype=np.float32),
                    bad_name: np.zeros((4, 4), dtype=np.float32),
                }
                with self.assertRaises(dsd.TargetWeightMutationError, msg=f"Failed to refuse {bad_name!r}"):
                    dsd.export_draft_sidecar(tensors, out_sidecar)
                self.assertFalse(out_sidecar.exists(), f"Sidecar file must NOT be written on refusal of {bad_name!r}")
                self.assertFalse(
                    dsd.default_manifest_path(out_sidecar).exists(),
                    f"Manifest must NOT be written on refusal of {bad_name!r}",
                )

    def test_export_permits_only_mtp_and_dspark_and_verifies_readonly_and_tamper(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            sidecar = tdir / dsd.DEFAULT_SIDECAR_NAME
            tensors = {
                "mtp.0.main_proj.lora_a": np.linspace(-1.0, 1.0, 32, dtype=np.float32).reshape(4, 8),
                "mtp.0.main_proj.lora_b": np.zeros((8, 4), dtype=np.float32),
                "mtp.1.attn.wo_b.lora_a": np.ones((4, 8), dtype=np.float32) * 0.25,
                "mtp.2.markov_head.embed.weight": np.ones((32, 8), dtype=np.float32) * 0.5,
                "mtp.2.markov_head.head.weight": np.ones((32, 8), dtype=np.float32) * -0.5,
                "mtp.2.confidence_head.proj.weight": np.ones((1, 16), dtype=np.float32) * 0.125,
                "dspark.draft_head.scale": np.array([1.0], dtype=np.float32),
            }
            manifest = dsd.export_draft_sidecar(tensors, sidecar, dtype="BF16", readonly=True)
            mpath = dsd.default_manifest_path(sidecar)

            self.assertEqual(manifest["target_tensors_modified"], 0)
            self.assertEqual(manifest["guaranteed_target_kl"], 0.0)
            self.assertEqual(manifest["draft_tensor_count"], len(tensors))
            self.assertTrue(manifest["sidecar_readonly"])

            # Verify read-only 0o444 mode on sidecar & manifest
            self.assertEqual(sidecar.stat().st_mode & 0o222, 0)
            self.assertEqual(mpath.stat().st_mode & 0o222, 0)

            # Independent verifier passes
            ver = dsd.verify_sidecar_and_manifest(sidecar, mpath)
            self.assertTrue(ver["ok"])
            self.assertEqual(ver["target_tensors_modified"], 0)

            # BF16 round-trip exactness check
            loaded_a, dt_a = dsd.load_safetensors_tensor(sidecar, "mtp.0.main_proj.lora_a")
            self.assertEqual(dt_a, "BF16")
            np.testing.assert_allclose(loaded_a, tensors["mtp.0.main_proj.lora_a"], atol=1e-2)

            # Tampering manifest `target_tensors_modified` -> TargetWeightMutationError
            os.chmod(mpath, 0o644)
            bad_m = dict(manifest)
            bad_m["target_tensors_modified"] = 1
            mpath.write_text(json.dumps(bad_m), encoding="utf-8")
            with self.assertRaises(dsd.TargetWeightMutationError):
                dsd.verify_sidecar_and_manifest(sidecar, mpath)

    def test_apfs_cow_overlay_pack_helper_never_mutates_stock(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            stock_dir = tdir / "stock_model"
            stock_dir.mkdir()

            # Build mini synthetic stock model dir (target shard + engram shard + mtp shard)
            dsd.write_safetensors_file(
                stock_dir / "model-00001-of-00048.safetensors",
                {
                    "embed.weight": (np.ones((32, 16), dtype=np.float32), "BF16"),
                    "head.weight": (np.ones((32, 16), dtype=np.float32), "BF16"),
                    "layers.0.attn.wo_b.weight": (np.zeros((16, 16), dtype=np.float32), "F32"),
                },
                draft_only=False,
                readonly=False,
            )
            dsd.write_safetensors_file(
                stock_dir / "model-00046-of-00048.safetensors",
                {
                    "mtp.2.norm.weight": (np.ones((16,), dtype=np.float32), "BF16"),
                    "mtp.2.markov_head.embed.weight": (np.zeros((32, 8), dtype=np.float32), "BF16"),
                    "mtp.2.markov_head.head.weight": (np.zeros((32, 8), dtype=np.float32), "BF16"),
                    "mtp.2.confidence_head.proj.weight": (np.zeros((1, 24), dtype=np.float32), "BF16"),
                },
                draft_only=False,
                readonly=False,
            )
            (stock_dir / "model-00047-of-00048.safetensors").write_bytes(b"RAW_ENGRAM_FP8_UNTOUCHED")
            (stock_dir / "config.json").write_text('{"model_type": "deepseek_v41"}\n', encoding="utf-8")
            stock_wmap = {
                "embed.weight": "model-00001-of-00048.safetensors",
                "head.weight": "model-00001-of-00048.safetensors",
                "layers.0.attn.wo_b.weight": "model-00001-of-00048.safetensors",
                "mtp.2.norm.weight": "model-00046-of-00048.safetensors",
                "mtp.2.markov_head.embed.weight": "model-00046-of-00048.safetensors",
                "mtp.2.markov_head.head.weight": "model-00046-of-00048.safetensors",
                "mtp.2.confidence_head.proj.weight": "model-00046-of-00048.safetensors",
            }
            stock_idx_bytes = (json.dumps({"metadata": {}, "weight_map": stock_wmap}, indent=2) + "\n").encode("utf-8")
            (stock_dir / "model.safetensors.index.json").write_bytes(stock_idx_bytes)

            # Verify DSparkDraftModel.from_model_dir loads ONLY draft + read-only target tensors
            loaded_model = dsd.DSparkDraftModel.from_model_dir(stock_dir, lora_rank=4)
            self.assertEqual(loaded_model.vocab_size, 32)
            self.assertEqual(loaded_model.hidden_size, 16)
            self.assertEqual(loaded_model.markov_rank, 8)
            with self.assertRaises(ValueError):
                loaded_model.lm_head_weight[0, 0] = 9.0  # locked read-only!

            # Export sidecar
            sidecar = tdir / dsd.DEFAULT_SIDECAR_NAME
            dsd.export_draft_sidecar(loaded_model.params, sidecar, dtype="BF16", readonly=True)

            # Safety guard: refuse in-place or nested pack destination
            with self.assertRaises(dsd.TargetWeightMutationError):
                dsd.build_apfs_cow_overlay_pack(stock_dir, sidecar, stock_dir)
            with self.assertRaises(dsd.TargetWeightMutationError):
                dsd.build_apfs_cow_overlay_pack(stock_dir, sidecar, stock_dir / "nested")

            # Build separate overlay pack
            pack_dst = tdir / "dspark_overlay_pack"
            plan = dsd.build_apfs_cow_overlay_pack(stock_dir, sidecar, pack_dst)
            self.assertEqual(plan["target_tensors_modified"], 0)
            self.assertEqual(plan["draft_keys_mapped"], len(loaded_model.params))

            # Stock directory MUST be 100% untouched
            self.assertEqual((stock_dir / "model.safetensors.index.json").read_bytes(), stock_idx_bytes)
            self.assertFalse((stock_dir / dsd.DEFAULT_SIDECAR_NAME).exists())

            # Untouched shards & Engram symlinked; sidecar read-only; ONLY mtp.* keys remapped
            self.assertTrue((pack_dst / "model-00001-of-00048.safetensors").is_symlink())
            self.assertTrue((pack_dst / "model-00047-of-00048.safetensors").is_symlink())
            self.assertTrue((pack_dst / "config.json").is_symlink())
            self.assertFalse((pack_dst / dsd.DEFAULT_SIDECAR_NAME).is_symlink())
            self.assertEqual((pack_dst / dsd.DEFAULT_SIDECAR_NAME).stat().st_mode & 0o222, 0)

            dst_idx = json.loads((pack_dst / "model.safetensors.index.json").read_text(encoding="utf-8"))
            self.assertEqual(dst_idx["metadata"]["target_tensors_modified"], 0)
            self.assertEqual(dst_idx["weight_map"]["embed.weight"], "model-00001-of-00048.safetensors")
            self.assertEqual(dst_idx["weight_map"]["head.weight"], "model-00001-of-00048.safetensors")
            self.assertEqual(dst_idx["weight_map"]["layers.0.attn.wo_b.weight"], "model-00001-of-00048.safetensors")
            for k in loaded_model.params:
                self.assertEqual(dst_idx["weight_map"][k], dsd.DEFAULT_SIDECAR_NAME)


class TestEndToEndCLIAndOpSec(unittest.TestCase):
    """Run all 4 CLI subcommands end-to-end and verify strict OpSec cleanliness."""

    def test_full_cli_collect_distill_export_verify_pipeline(self) -> None:
        srv = MockTeacherOpenAIServer(vocab_size=32, seq_len=15)
        url = srv.start()
        try:
            with tempfile.TemporaryDirectory() as td:
                tdir = Path(td)
                stock_dir = tdir / "stock"
                stock_dir.mkdir()
                synth = dsd.DSparkDraftModel.synthetic(vocab_size=32, hidden_size=16, markov_rank=8, lora_rank=4, seed=3)
                dsd.write_safetensors_file(
                    stock_dir / "model-00001-of-00048.safetensors",
                    {
                        "embed.weight": (synth.embed_weight, "F32"),
                        "head.weight": (synth.lm_head_weight, "F32"),
                        "layers.0.attn.wo_b.weight": (np.zeros((8, 8), dtype=np.float32), "F32"),
                    },
                    draft_only=False,
                    readonly=False,
                )
                dsd.write_safetensors_file(
                    stock_dir / "model-00046-of-00048.safetensors",
                    {
                        "mtp.2.norm.weight": (synth.params["mtp.2.norm.weight"], "F32"),
                        "mtp.2.markov_head.embed.weight": (synth.params["mtp.2.markov_head.embed.weight"], "F32"),
                        "mtp.2.markov_head.head.weight": (synth.params["mtp.2.markov_head.head.weight"], "F32"),
                        "mtp.2.confidence_head.proj.weight": (synth.params["mtp.2.confidence_head.proj.weight"], "F32"),
                    },
                    draft_only=False,
                    readonly=False,
                )
                (stock_dir / "model.safetensors.index.json").write_text(
                    json.dumps(
                        {
                            "metadata": {},
                            "weight_map": {
                                "embed.weight": "model-00001-of-00048.safetensors",
                                "head.weight": "model-00001-of-00048.safetensors",
                                "layers.0.attn.wo_b.weight": "model-00001-of-00048.safetensors",
                                "mtp.2.norm.weight": "model-00046-of-00048.safetensors",
                                "mtp.2.markov_head.embed.weight": "model-00046-of-00048.safetensors",
                                "mtp.2.markov_head.head.weight": "model-00046-of-00048.safetensors",
                                "mtp.2.confidence_head.proj.weight": "model-00046-of-00048.safetensors",
                            },
                        }
                    ),
                    encoding="utf-8",
                )

                cache_gz = tdir / "teacher.jsonl.gz"
                ckpt_npz = tdir / "mtp_ckpt.npz"
                sidecar = tdir / dsd.DEFAULT_SIDECAR_NAME
                pack_dst = tdir / "overlay_pack"

                rc1 = dsd.main(["collect", "--url", url, "--logprobs", "8", "--out", str(cache_gz), "--limit", "4"])
                self.assertEqual(rc1, 0)
                rc2 = dsd.main(
                    [
                        "distill",
                        "--cache",
                        str(cache_gz),
                        "--model-dir",
                        str(stock_dir),
                        "--out-ckpt",
                        str(ckpt_npz),
                        "--steps",
                        "20",
                        "--eval-every",
                        "5",
                        "--lora-rank",
                        "4",
                    ]
                )
                self.assertEqual(rc2, 0)
                rc3 = dsd.main(
                    [
                        "export",
                        "--ckpt",
                        str(ckpt_npz),
                        "--out-sidecar",
                        str(sidecar),
                        "--stock-dir",
                        str(stock_dir),
                        "--pack-dst",
                        str(pack_dst),
                    ]
                )
                self.assertEqual(rc3, 0)
                rc4 = dsd.main(["verify", "--sidecar", str(sidecar)])
                self.assertEqual(rc4, 0)
                self.assertTrue((pack_dst / "model.safetensors.index.json").is_file())
        finally:
            srv.stop()

    def test_zero_hardcoded_user_home_paths(self) -> None:
        home_marker = str(Path.home())
        for rel in ("scripts/dspark_self_distill.py", "tests/test_dspark_self_distill.py"):
            txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
            self.assertNotIn(home_marker, txt, f"Hardcoded home path leaked in {rel}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
