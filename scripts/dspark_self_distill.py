#!/usr/bin/env python3
"""[BETA — NOT BENCHMARKED YET] Offline Lossless DSpark (`mtp.0..2`) Self-Distillation Pipeline for DeepSeek-V4.1-Flash-1214.

Status: Experimental Wave 4 tool (unit-tested only; full benchmark verification is pending).

Mathematical 0.000000-KL Guarantee:
  This pipeline optimizes ONLY DeepSeek-V4.1-Flash-1214's 3-layer DSpark MTP draft
  weights (`mtp.0..2` low-rank adapters, `mtp.2.norm.weight`, `mtp.2.markov_head.{embed,head}`,
  and `mtp.2.confidence_head.proj.weight` / `dspark.*` aliases). It NEVER mutates a single
  552B target trunk, MoE, Engram, embedding, norm, or LM-head weight. Under exact speculative
  verification, the target model distribution is mathematically identical (0.000000 KL).

Three Production Stages + Verifier:
  1. `collect`: Streams prompts from a JSONL corpus (coding, math `<think>`, DSML tool calls,
     prose) against a live OpenAI endpoint (`--url http://127.0.0.1:8080`, `--logprobs 64`)
     to gather teacher top-K logprob distributions (`token_ids`, `top_k_ids`, `top_k_logprobs`)
     into a compact `.jsonl.gz` and/or `.npz` teacher cache.
  2. `distill`: Loads ONLY `mtp.0..2` draft tensors + read-only frozen target `embed`/`lm_head`
     (runtime-detected backend: MLX -> PyTorch -> pure NumPy) and optimizes ONLY draft weights
     via forward/reverse/hybrid KL divergence on teacher top-K targets with cosine LR schedule,
     confidence-head acceptance calibration, and early stopping on held-out simulated exact
     speculative acceptance rate (`E[accepted_tokens_per_round]`).
  3. `export`: Exports a safe, read-only (`0o444`) sidecar safetensors overlay (`--out-sidecar`)
     plus a strict manifest asserting `target_tensors_modified == 0` and an APFS CoW overlay
     pack helper (`--pack-dst`) that NEVER modifies the stock model directory in place.
  4. `verify`: Independently verifies any exported sidecar + manifest byte-for-byte.

Zero hardcoded user paths (strictly uses `Path.home()`).
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# OpSec-clean defaults & DeepSeek-V4.1-Flash-1214 DSpark architecture constants
# ---------------------------------------------------------------------------

DEFAULT_STOCK_MODEL_DIR = Path.home() / "models" / "hyperion--DeepSeek-V4.1-Flash-1214-lossless"
DEFAULT_TOKENIZER_DIR = Path.home() / "models" / "deepseek-ai--DeepSeek-V4.1-Flash-1214"
DEFAULT_SIDECAR_NAME = "model-dspark-mtp-distill.safetensors"
MANIFEST_SCHEMA = "hyperion-dspark-sidecar/v1"

DSPARK_BLOCK_SIZE = 5
DSPARK_MARKOV_RANK = 256
DSPARK_HIDDEN_SIZE = 5120
DSPARK_VOCAB_SIZE = 129280

# Strict allowlist: ONLY `mtp.<layer_idx>.*` and `dspark.*` tensors may ever be
# trained or exported. Target trunk (`layers.*`), Engram (`*engram*`), LM head
# (`lm_head.*`, `head.*`), embeddings (`embed.*`, `model.embed_tokens.*`), norms,
# and vision tensors are strictly forbidden.
DRAFT_TENSOR_RE = re.compile(r"^(?:mtp\.[0-9]+\.|dspark\.)[A-Za-z0-9_.-]+$")
FORBIDDEN_SUBSTRINGS = (
    "engram",
    "layers.",
    "lm_head",
    "embed_tokens",
    "vision.",
    "..",
    "/",
    "\\",
)

DTYPE_BYTES: dict[str, int] = {
    "F32": 4,
    "F16": 2,
    "BF16": 2,
    "U8": 1,
    "I8": 1,
    "U32": 4,
    "I32": 4,
    "I64": 8,
}

# Curated starter prompts spanning all 4 target distillation domains
BUILTIN_CORPUS: list[dict[str, Any]] = [
    {
        "id": "coding_001",
        "domain": "coding",
        "messages": [
            {"role": "user", "content": "Write a concise Python function implementing Tarjan's strongly connected components algorithm with type annotations."}
        ],
        "enable_thinking": True,
        "reasoning_effort": "high",
        "max_tokens": 256,
        "temperature": 0.0,
    },
    {
        "id": "coding_002",
        "domain": "coding",
        "messages": [
            {"role": "user", "content": "Implement a lock-free ring buffer in C++20 with acquire/release atomics and explain memory ordering."}
        ],
        "enable_thinking": False,
        "max_tokens": 256,
        "temperature": 0.0,
    },
    {
        "id": "math_think_001",
        "domain": "math_think",
        "messages": [
            {"role": "user", "content": "Find all prime numbers p such that p^2 + 2 is also prime. Show your full derivation and box the final answer."}
        ],
        "enable_thinking": True,
        "reasoning_effort": "max",
        "max_tokens": 256,
        "temperature": 0.0,
    },
    {
        "id": "math_think_002",
        "domain": "math_think",
        "messages": [
            {"role": "user", "content": "Evaluate the integral from 0 to pi/2 of ln(sin(x)) dx using symmetry."}
        ],
        "enable_thinking": True,
        "reasoning_effort": "high",
        "max_tokens": 256,
        "temperature": 0.0,
    },
    {
        "id": "dsml_tool_001",
        "domain": "dsml_tool",
        "messages": [
            {"role": "system", "content": "You are a precise tool-calling assistant."},
            {"role": "user", "content": "Look up current weather in Zurich for 3 days and check service health."},
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get forecast for a city.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string"},
                            "days": {"type": "integer"},
                        },
                        "required": ["city"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "ping_status",
                    "description": "Check backend service health.",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
        ],
        "enable_thinking": True,
        "reasoning_effort": "high",
        "max_tokens": 256,
        "temperature": 0.0,
    },
    {
        "id": "prose_001",
        "domain": "prose",
        "messages": [
            {"role": "user", "content": "Summarize how speculative decoding preserves the exact target model distribution via rejection sampling."}
        ],
        "enable_thinking": False,
        "max_tokens": 256,
        "temperature": 0.0,
    },
]


class TargetWeightMutationError(ValueError):
    """Raised whenever a non-draft (552B target) tensor is passed to training or export."""


# ---------------------------------------------------------------------------
# Strict Draft-Only Tensor Gatekeeper
# ---------------------------------------------------------------------------


def is_draft_only_tensor(name: str) -> bool:
    """Return True iff `name` is strictly a DSpark MTP draft tensor (`mtp.<n>.*` or `dspark.*`)."""
    if not isinstance(name, str) or not name:
        return False
    low = name.lower()
    if any(bad in low for bad in FORBIDDEN_SUBSTRINGS):
        return False
    return DRAFT_TENSOR_RE.match(name) is not None


def validate_draft_only_tensors(names: Iterable[str]) -> list[str]:
    """Validate that EVERY tensor name belongs strictly to `mtp.*` / `dspark.*`.

    Raises `TargetWeightMutationError` immediately if ANY target trunk, MoE,
    Engram, embedding, LM head, norm, or vision tensor name is encountered.
    """
    name_list = list(names)
    if not name_list:
        raise ValueError("Draft tensor collection is empty; refusing empty export/update.")
    forbidden = sorted(n for n in name_list if not is_draft_only_tensor(n))
    if forbidden:
        raise TargetWeightMutationError(
            "SAFETY ABORT: Refusing to mutate or export non-draft target tensor(s): "
            f"{forbidden}. Only `mtp.<idx>.*` and `dspark.*` draft tensors are permitted "
            "(target_tensors_modified must remain strictly 0)."
        )
    return sorted(name_list)


# ---------------------------------------------------------------------------
# Runtime Backend Auto-Detection (MLX -> PyTorch -> NumPy)
# ---------------------------------------------------------------------------


_AUTO_BACKEND_CACHE: str | None = None


def detect_backend(preferred: str = "auto") -> str:
    """Detect best available tensor backend at runtime: `mlx`, `torch`, or `numpy`."""
    global _AUTO_BACKEND_CACHE
    choice = preferred.lower().strip()
    if choice not in ("auto", "mlx", "torch", "numpy"):
        raise ValueError(f"Unsupported backend {preferred!r}; expected auto|mlx|torch|numpy")

    def _has_module(mod_name: str) -> bool:
        try:
            __import__(mod_name)
            return True
        except Exception:
            return False

    if choice == "auto":
        if _AUTO_BACKEND_CACHE is None:
            if _has_module("mlx.core"):
                _AUTO_BACKEND_CACHE = "mlx"
            elif _has_module("torch"):
                _AUTO_BACKEND_CACHE = "torch"
            else:
                _AUTO_BACKEND_CACHE = "numpy"
        return _AUTO_BACKEND_CACHE

    if choice == "mlx" and not _has_module("mlx.core"):
        raise RuntimeError("Requested backend 'mlx' is not installed in this Python environment.")
    if choice == "torch" and not _has_module("torch"):
        raise RuntimeError("Requested backend 'torch' is not installed in this Python environment.")
    return choice


def _backend_matmul(a: np.ndarray, b: np.ndarray, backend: str = "numpy") -> np.ndarray:
    """Execute `a @ b` via detected MLX, PyTorch, or pure NumPy backend."""
    if backend == "mlx":
        import mlx.core as mx  # type: ignore

        out = mx.matmul(mx.array(a.astype(np.float32)), mx.array(b.astype(np.float32)))
        mx.eval(out)
        return np.asarray(out, dtype=np.float64)
    if backend == "torch":
        import torch  # type: ignore

        with torch.no_grad():
            ta = torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))
            tb = torch.from_numpy(np.ascontiguousarray(b, dtype=np.float32))
            return (ta @ tb).numpy().astype(np.float64)
    return a.astype(np.float64) @ b.astype(np.float64)


# ---------------------------------------------------------------------------
# Pure-Python Exact Safetensors Codec (Zero External Dependencies)
# ---------------------------------------------------------------------------


def f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    """Convert FP32 array to IEEE-754 BF16 raw bytes using round-to-nearest-even."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    # Handle NaNs without turning them into Inf; round finite values to nearest-even
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = u32 + np.uint32(0x7FFF) + lsb
    bf16 = np.where(is_nan, (u32 >> np.uint32(16)) | np.uint32(0x0040), rounded >> np.uint32(16))
    return np.ascontiguousarray(bf16.astype(np.uint16), dtype="<u2").tobytes()


def bf16_bytes_to_f32(raw: bytes, shape: Sequence[int]) -> np.ndarray:
    """Convert raw little-endian BF16 bytes to contiguous FP32 NumPy array."""
    u16 = np.frombuffer(raw, dtype="<u2")
    u32 = u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32).reshape(tuple(shape)).copy()


def encode_array_for_safetensors(arr: np.ndarray, dtype: str) -> tuple[str, list[int], bytes]:
    """Serialize a NumPy array into safetensors `(dtype, shape, raw_bytes)`."""
    dt = dtype.upper()
    if dt == "BF16":
        return "BF16", [int(d) for d in arr.shape], f32_to_bf16_bytes(arr)
    if dt == "F32":
        a = np.ascontiguousarray(arr, dtype="<f4")
        return "F32", [int(d) for d in a.shape], a.tobytes()
    if dt == "F16":
        a = np.ascontiguousarray(arr, dtype="<f2")
        return "F16", [int(d) for d in a.shape], a.tobytes()
    if dt == "U8":
        a = np.ascontiguousarray(arr, dtype=np.uint8)
        return "U8", [int(d) for d in a.shape], a.tobytes()
    if dt == "I32":
        a = np.ascontiguousarray(arr, dtype="<i4")
        return "I32", [int(d) for d in a.shape], a.tobytes()
    if dt == "U32":
        a = np.ascontiguousarray(arr, dtype="<u4")
        return "U32", [int(d) for d in a.shape], a.tobytes()
    if dt == "I64":
        a = np.ascontiguousarray(arr, dtype="<i8")
        return "I64", [int(d) for d in a.shape], a.tobytes()
    raise ValueError(f"Unsupported safetensors dtype: {dtype}")


def decode_safetensors_bytes(raw: bytes, dtype: str, shape: Sequence[int]) -> np.ndarray:
    """Decode raw safetensors payload bytes into a NumPy array (BF16/F16 promoted to F32)."""
    dt = dtype.upper()
    shp = tuple(int(d) for d in shape)
    if dt == "BF16":
        return bf16_bytes_to_f32(raw, shp)
    if dt == "F32":
        return np.frombuffer(raw, dtype="<f4").reshape(shp).copy()
    if dt == "F16":
        return np.frombuffer(raw, dtype="<f2").reshape(shp).astype(np.float32)
    if dt == "U8":
        return np.frombuffer(raw, dtype=np.uint8).reshape(shp).copy()
    if dt == "I8":
        return np.frombuffer(raw, dtype=np.int8).reshape(shp).copy()
    if dt == "I32":
        return np.frombuffer(raw, dtype="<i4").reshape(shp).copy()
    if dt == "U32":
        return np.frombuffer(raw, dtype="<u4").reshape(shp).copy()
    if dt == "I64":
        return np.frombuffer(raw, dtype="<i8").reshape(shp).copy()
    raise ValueError(f"Unsupported safetensors dtype for decode: {dtype}")


def read_safetensors_header(path: Path) -> tuple[int, dict[str, Any]]:
    """Read `(header_len, header_dict)` from a binary `.safetensors` file."""
    with open(path, "rb") as f:
        prefix = f.read(8)
        if len(prefix) != 8:
            raise ValueError(f"{path}: truncated safetensors header length")
        hdr_len = struct.unpack("<Q", prefix)[0]
        hdr_raw = f.read(hdr_len)
        if len(hdr_raw) != hdr_len:
            raise ValueError(f"{path}: truncated safetensors JSON header")
    return hdr_len, json.loads(hdr_raw.decode("utf-8"))


def read_safetensors_tensor_bytes(path: Path, hdr_len: int, meta: dict[str, Any]) -> bytes:
    """Read exact raw byte slice for a single tensor from a `.safetensors` file."""
    start, end = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
    with open(path, "rb") as f:
        f.seek(8 + hdr_len + start)
        data = f.read(end - start)
    if len(data) != end - start:
        raise IOError(f"{path}: short read ({len(data)} != {end - start})")
    return data


def load_safetensors_tensor(path: Path, key: str) -> tuple[np.ndarray, str]:
    """Load a single named tensor from a `.safetensors` file as `(array, original_dtype)`."""
    hdr_len, hdr = read_safetensors_header(path)
    if key not in hdr or key == "__metadata__":
        raise KeyError(f"Tensor {key!r} not found in {path}")
    meta = hdr[key]
    raw = read_safetensors_tensor_bytes(path, hdr_len, meta)
    return decode_safetensors_bytes(raw, meta["dtype"], meta["shape"]), str(meta["dtype"])


def write_safetensors_file(
    path: Path,
    tensors: dict[str, tuple[np.ndarray, str]],
    *,
    metadata: dict[str, str] | None = None,
    draft_only: bool = True,
    readonly: bool = True,
) -> dict[str, Any]:
    """Atomically write a safetensors file with optional strict draft-only guard & `0o444` lock."""
    if draft_only:
        validate_draft_only_tensors(tensors.keys())
    elif not tensors:
        raise ValueError("Cannot write empty safetensors file")

    path.parent.mkdir(parents=True, exist_ok=True)
    # Remove an existing read-only target only after validation succeeds
    hdr: dict[str, Any] = {}
    payloads: list[bytes] = []
    tensor_digests: dict[str, dict[str, Any]] = {}
    offset = 0

    for name in sorted(tensors.keys()):
        arr, req_dtype = tensors[name]
        dt, shape, raw = encode_array_for_safetensors(arr, req_dtype)
        hdr[name] = {
            "dtype": dt,
            "shape": shape,
            "data_offsets": [offset, offset + len(raw)],
        }
        payloads.append(raw)
        tensor_digests[name] = {
            "dtype": dt,
            "shape": shape,
            "nbytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
        offset += len(raw)

    meta_block = {"format": "pt"}
    if metadata:
        for k, v in metadata.items():
            meta_block[str(k)] = str(v)
    hdr["__metadata__"] = meta_block

    hdr_bytes = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    hdr_bytes += b" " * (-len(hdr_bytes) % 8)

    tmp_path = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    file_hasher = hashlib.sha256()
    with open(tmp_path, "wb") as f:
        prefix = struct.pack("<Q", len(hdr_bytes))
        f.write(prefix)
        file_hasher.update(prefix)
        f.write(hdr_bytes)
        file_hasher.update(hdr_bytes)
        for chunk in payloads:
            f.write(chunk)
            file_hasher.update(chunk)

    if path.exists():
        os.chmod(path, 0o644)
    os.replace(tmp_path, path)
    if readonly:
        os.chmod(path, 0o444)

    return {
        "file_sha256": file_hasher.hexdigest(),
        "total_tensor_bytes": offset,
        "tensors": tensor_digests,
    }


# ---------------------------------------------------------------------------
# Stage 1 (`collect`): OpenAI Live Top-K Teacher Logprobs Collector
# ---------------------------------------------------------------------------


def _bytes_to_unicode() -> dict[int, str]:
    """Standard GPT-2 / DeepSeek ByteLevel BPE byte->unicode bijection."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


class TokenIdResolver:
    """Resolve OpenAI logprobs entries (`token_id` / `bytes` / `token`) to exact vocab IDs."""

    def __init__(self, tokenizer_json: Path | None = None, vocab_size: int = DSPARK_VOCAB_SIZE) -> None:
        self.vocab_size = int(vocab_size)
        self._b2u = _bytes_to_unicode()
        self._added: dict[str, int] = {}
        self._bpe_vocab: dict[str, int] = {}
        self._fallback_map: dict[str, int] = {}
        self._next_fallback_id = 3

        if tokenizer_json is not None and tokenizer_json.is_file():
            raw = json.loads(tokenizer_json.read_text(encoding="utf-8"))
            for item in raw.get("added_tokens", []):
                self._added[str(item["content"])] = int(item["id"])
            vocab = (raw.get("model") or {}).get("vocab") or {}
            self._bpe_vocab = {str(k): int(v) for k, v in vocab.items()}
            if self._bpe_vocab or self._added:
                max_id = max(
                    [0]
                    + list(self._bpe_vocab.values())
                    + list(self._added.values())
                )
                self.vocab_size = max(self.vocab_size, max_id + 1)

    def _bytes_to_bpe_str(self, raw_bytes: Sequence[int]) -> str:
        return "".join(self._b2u[int(b) & 0xFF] for b in raw_bytes)

    def resolve(self, entry: dict[str, Any]) -> int:
        """Resolve a single OpenAI logprob or top_logprob item to a nonnegative integer token ID."""
        for id_key in ("token_id", "id"):
            if id_key in entry and isinstance(entry[id_key], int) and entry[id_key] >= 0:
                return int(entry[id_key])

        tok_str = entry.get("token")
        if isinstance(tok_str, str) and tok_str in self._added:
            return self._added[tok_str]

        raw_bytes = entry.get("bytes")
        if isinstance(raw_bytes, list) and raw_bytes and self._bpe_vocab:
            bpe_key = self._bytes_to_bpe_str(raw_bytes)
            if bpe_key in self._bpe_vocab:
                return self._bpe_vocab[bpe_key]

        if isinstance(tok_str, str) and self._bpe_vocab:
            if tok_str in self._bpe_vocab:
                return self._bpe_vocab[tok_str]
            bpe_key = self._bytes_to_bpe_str(tok_str.encode("utf-8"))
            if bpe_key in self._bpe_vocab:
                return self._bpe_vocab[bpe_key]

        # Deterministic fallback when running without tokenizer.json (e.g. unit tests / mocks)
        key = (
            f"bytes:{bytes(int(b) & 0xFF for b in raw_bytes).hex()}"
            if isinstance(raw_bytes, list) and raw_bytes
            else f"tok:{tok_str!r}"
        )
        if key not in self._fallback_map:
            self._fallback_map[key] = self._next_fallback_id % max(1, self.vocab_size)
            self._next_fallback_id += 1
        return self._fallback_map[key]


@dataclass
class TeacherRecord:
    """One collected prompt trajectory with per-position teacher top-K logprobs."""

    prompt_id: str
    domain: str
    model: str
    block_size: int
    top_k: int
    token_ids: list[int]
    prev_token_ids: list[int]
    pos_in_block: list[int]
    top_k_ids: list[list[int]]
    top_k_logprobs: list[list[float]]

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "prompt_id": self.prompt_id,
            "domain": self.domain,
            "model": self.model,
            "block_size": self.block_size,
            "top_k": self.top_k,
            "token_ids": self.token_ids,
            "prev_token_ids": self.prev_token_ids,
            "pos_in_block": self.pos_in_block,
            "top_k_ids": self.top_k_ids,
            "top_k_logprobs": self.top_k_logprobs,
        }

    @classmethod
    def from_json_dict(cls, d: dict[str, Any]) -> "TeacherRecord":
        return cls(
            prompt_id=str(d.get("prompt_id", "")),
            domain=str(d.get("domain", "unknown")),
            model=str(d.get("model", "")),
            block_size=int(d.get("block_size", DSPARK_BLOCK_SIZE)),
            top_k=int(d.get("top_k", len(d["top_k_ids"][0]) if d.get("top_k_ids") else 0)),
            token_ids=[int(x) for x in d["token_ids"]],
            prev_token_ids=[int(x) for x in d["prev_token_ids"]],
            pos_in_block=[int(x) for x in d["pos_in_block"]],
            top_k_ids=[[int(x) for x in row] for row in d["top_k_ids"]],
            top_k_logprobs=[[float(x) for x in row] for row in d["top_k_logprobs"]],
        )


@dataclass
class TeacherDataset:
    """Flattened dense teacher top-K dataset ready for Stage 2 distillation."""

    token_ids: np.ndarray        # [N] int32
    prev_token_ids: np.ndarray   # [N] int32
    pos_in_block: np.ndarray     # [N] int16
    top_k_ids: np.ndarray        # [N, K] int32
    top_k_logprobs: np.ndarray   # [N, K] float32
    sample_ids: np.ndarray       # [N] int32
    domain_ids: np.ndarray       # [N] int16
    domains: list[str]
    block_size: int = DSPARK_BLOCK_SIZE
    hidden_states: np.ndarray | None = None  # optional [N, D] float32

    @property
    def num_tokens(self) -> int:
        return int(self.token_ids.shape[0])

    @property
    def top_k(self) -> int:
        return int(self.top_k_ids.shape[1])


def records_to_dataset(records: Sequence[TeacherRecord]) -> TeacherDataset:
    """Pack a sequence of `TeacherRecord`s into a contiguous `TeacherDataset`."""
    non_empty = [r for r in records if r.token_ids]
    if not non_empty:
        raise ValueError("No teacher token logprobs were collected.")

    max_k = max(len(row) for r in non_empty for row in r.top_k_ids)
    block_size = non_empty[0].block_size
    domain_to_idx: dict[str, int] = {}
    domains: list[str] = []

    tok_list: list[int] = []
    prev_list: list[int] = []
    pos_list: list[int] = []
    sample_list: list[int] = []
    dom_list: list[int] = []
    tk_ids_rows: list[list[int]] = []
    tk_lp_rows: list[list[float]] = []

    for s_idx, rec in enumerate(non_empty):
        if rec.domain not in domain_to_idx:
            domain_to_idx[rec.domain] = len(domains)
            domains.append(rec.domain)
        d_idx = domain_to_idx[rec.domain]
        for tid, pid, pib, tids, tlps in zip(
            rec.token_ids,
            rec.prev_token_ids,
            rec.pos_in_block,
            rec.top_k_ids,
            rec.top_k_logprobs,
        ):
            row_ids = list(tids[:max_k])
            row_lps = [float(x) for x in tlps[:max_k]]
            while len(row_ids) < max_k:
                row_ids.append(row_ids[-1] if row_ids else tid)
                row_lps.append(-30.0)
            tok_list.append(int(tid))
            prev_list.append(int(pid))
            pos_list.append(int(pib))
            sample_list.append(s_idx)
            dom_list.append(d_idx)
            tk_ids_rows.append(row_ids)
            tk_lp_rows.append(row_lps)

    return TeacherDataset(
        token_ids=np.asarray(tok_list, dtype=np.int32),
        prev_token_ids=np.asarray(prev_list, dtype=np.int32),
        pos_in_block=np.asarray(pos_list, dtype=np.int16),
        top_k_ids=np.asarray(tk_ids_rows, dtype=np.int32),
        top_k_logprobs=np.asarray(tk_lp_rows, dtype=np.float32),
        sample_ids=np.asarray(sample_list, dtype=np.int32),
        domain_ids=np.asarray(dom_list, dtype=np.int16),
        domains=domains,
        block_size=block_size,
    )


def save_teacher_cache_jsonl_gz(records: Sequence[TeacherRecord], path: Path) -> Path:
    """Save collected teacher records as compact gzipped JSONL (`.jsonl.gz`)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with gzip.open(tmp, "wt", encoding="utf-8") as gz:
        for rec in records:
            gz.write(json.dumps(rec.to_json_dict(), separators=(",", ":"), ensure_ascii=False) + "\n")
    os.replace(tmp, path)
    return path


def save_teacher_cache_npz(dataset: TeacherDataset, path: Path) -> Path:
    """Save flattened `TeacherDataset` as a compressed `.npz` archive."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "token_ids": dataset.token_ids,
        "prev_token_ids": dataset.prev_token_ids,
        "pos_in_block": dataset.pos_in_block,
        "top_k_ids": dataset.top_k_ids,
        "top_k_logprobs": dataset.top_k_logprobs,
        "sample_ids": dataset.sample_ids,
        "domain_ids": dataset.domain_ids,
        "metadata_json": np.asarray(
            json.dumps({"domains": dataset.domains, "block_size": dataset.block_size}),
            dtype=np.str_,
        ),
    }
    if dataset.hidden_states is not None:
        payload["hidden_states"] = np.asarray(dataset.hidden_states, dtype=np.float32)
    tmp = path.with_name(path.stem + f".tmp.{os.getpid()}.npz")
    np.savez_compressed(tmp, **payload)
    os.replace(tmp, path)
    return path


def load_teacher_cache(path: Path) -> TeacherDataset:
    """Load teacher cache transparently from `.npz`, `.jsonl.gz`, or `.jsonl`."""
    name = path.name.lower()
    if name.endswith(".npz"):
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["metadata_json"].item())) if "metadata_json" in z else {}
            hs = np.asarray(z["hidden_states"], dtype=np.float32) if "hidden_states" in z else None
            return TeacherDataset(
                token_ids=np.asarray(z["token_ids"], dtype=np.int32),
                prev_token_ids=np.asarray(z["prev_token_ids"], dtype=np.int32),
                pos_in_block=np.asarray(z["pos_in_block"], dtype=np.int16),
                top_k_ids=np.asarray(z["top_k_ids"], dtype=np.int32),
                top_k_logprobs=np.asarray(z["top_k_logprobs"], dtype=np.float32),
                sample_ids=np.asarray(z["sample_ids"], dtype=np.int32),
                domain_ids=np.asarray(z["domain_ids"], dtype=np.int16),
                domains=list(meta.get("domains", ["unknown"])),
                block_size=int(meta.get("block_size", DSPARK_BLOCK_SIZE)),
                hidden_states=hs,
            )

    records: list[TeacherRecord] = []
    opener = gzip.open if name.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(TeacherRecord.from_json_dict(json.loads(line)))
    return records_to_dataset(records)


def _extract_logprob_items_from_response(resp_obj: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract ordered per-token OpenAI logprob entries from a chat completion payload."""
    choices = resp_obj.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        return []
    lp_obj = choices[0].get("logprobs")
    if not isinstance(lp_obj, dict):
        return []
    items: list[dict[str, Any]] = []
    # Preserve reasoning logprobs before answer logprobs if server splits them
    for field_name in ("reasoning_content", "content"):
        seq = lp_obj.get(field_name)
        if isinstance(seq, list):
            items.extend(x for x in seq if isinstance(x, dict))
    return items


def _normalize_single_token_topk(
    item: dict[str, Any],
    resolver: TokenIdResolver,
    top_k: int,
) -> tuple[int, list[int], list[float]]:
    """Convert one OpenAI logprob item into `(chosen_id, top_k_ids, top_k_logprobs)`."""
    chosen_id = resolver.resolve(item)
    raw_chosen_lp = item.get("logprob")
    chosen_lp = float(raw_chosen_lp) if isinstance(raw_chosen_lp, (int, float)) and math.isfinite(raw_chosen_lp) else -10.0

    # Deduplicate by token_id while keeping highest logprob per token_id
    by_id: dict[int, float] = {}
    for cand in item.get("top_logprobs") or []:
        if not isinstance(cand, dict):
            continue
        cid = resolver.resolve(cand)
        clp_raw = cand.get("logprob")
        if not isinstance(clp_raw, (int, float)) or not math.isfinite(clp_raw):
            continue
        clp = max(float(clp_raw), -30.0)
        if cid not in by_id or clp > by_id[cid]:
            by_id[cid] = clp

    if chosen_id not in by_id:
        by_id[chosen_id] = max(chosen_lp, -30.0)

    ranked = sorted(by_id.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
    ids = [k for k, _ in ranked]
    lps = [v for _, v in ranked]
    if chosen_id not in ids and ids:
        ids[-1] = chosen_id
        lps[-1] = max(chosen_lp, -30.0)

    while len(ids) < top_k:
        ids.append(ids[-1] if ids else chosen_id)
        lps.append(-30.0)
    return chosen_id, ids, lps


def _discover_served_model(base_url: str, timeout: float = 15.0, api_key: str = "") -> str:
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(f"{base_url.rstrip('/')}/v1/models", method="GET", headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    data = body.get("data") or []
    if not data or not isinstance(data[0], dict) or not data[0].get("id"):
        raise RuntimeError(f"GET /v1/models returned no served models: {body}")
    return str(data[0]["id"])


def _request_chat_logprobs(
    base_url: str,
    payload: dict[str, Any],
    *,
    stream: bool,
    timeout: float,
    api_key: str = "",
) -> list[dict[str, Any]]:
    """Execute one `/v1/chat/completions` call (streaming SSE or JSON) and return logprob items."""
    body_bytes = json.dumps({**payload, "stream": stream}, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=body_bytes,
        method="POST",
        headers=headers,
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        if not stream:
            parsed = json.loads(resp.read().decode("utf-8"))
            return _extract_logprob_items_from_response(parsed)

        items: list[dict[str, Any]] = []
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if not data_str or data_str == "[DONE]":
                break
            chunk = json.loads(data_str)
            items.extend(_extract_logprob_items_from_response(chunk))
        return items


def iter_prompt_corpus(corpus_path: Path | None) -> Iterable[dict[str, Any]]:
    """Stream prompt rows from a JSONL corpus (or built-in 4-domain starter corpus)."""
    if corpus_path is None:
        yield from BUILTIN_CORPUS
        return
    opener = gzip.open if corpus_path.name.lower().endswith(".gz") else open
    with opener(corpus_path, "rt", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "messages" not in row:
                prompt_text = str(row.get("prompt", ""))
                row = {**row, "messages": [{"role": "user", "content": prompt_text}]}
            row.setdefault("id", f"prompt_{idx:05d}")
            row.setdefault("domain", "prose")
            yield row


def collect_teacher_logprobs(
    *,
    url: str,
    corpus_path: Path | None,
    out_path: Path,
    out_npz_path: Path | None = None,
    model: str = "",
    top_k: int = 64,
    max_tokens: int = 256,
    temperature: float = 0.0,
    block_size: int = DSPARK_BLOCK_SIZE,
    stream: bool = False,
    timeout: float = 120.0,
    limit: int = 0,
    tokenizer_json: Path | None = None,
    api_key: str = "",
) -> tuple[list[TeacherRecord], TeacherDataset]:
    """Stage 1: Stream prompts against live OpenAI endpoint and save teacher top-K cache."""
    resolved_model = model or _discover_served_model(url, timeout=min(timeout, 30.0), api_key=api_key)
    resolver = TokenIdResolver(tokenizer_json=tokenizer_json)
    records: list[TeacherRecord] = []

    for idx, row in enumerate(iter_prompt_corpus(corpus_path)):
        if limit > 0 and idx >= limit:
            break
        req_payload: dict[str, Any] = {
            "model": resolved_model,
            "messages": row["messages"],
            "max_tokens": int(row.get("max_tokens", max_tokens)),
            "temperature": float(row.get("temperature", temperature)),
            "logprobs": True,
            "top_logprobs": int(top_k),
        }
        if row.get("tools") is not None:
            req_payload["tools"] = row["tools"]
        if row.get("enable_thinking") is not None:
            req_payload["enable_thinking"] = bool(row["enable_thinking"])
        if row.get("reasoning_effort") is not None:
            req_payload["reasoning_effort"] = row["reasoning_effort"]

        items = _request_chat_logprobs(
            url,
            req_payload,
            stream=stream,
            timeout=timeout,
            api_key=api_key,
        )
        if not items:
            continue

        tok_ids: list[int] = []
        prev_ids: list[int] = []
        pos_in_blk: list[int] = []
        tk_ids_all: list[list[int]] = []
        tk_lps_all: list[list[float]] = []

        prev_tok = 0  # BOS token ID in DeepSeek-V4.1
        for pos, item in enumerate(items):
            cid, tids, tlps = _normalize_single_token_topk(item, resolver, int(top_k))
            tok_ids.append(cid)
            prev_ids.append(prev_tok)
            pos_in_blk.append(pos % int(block_size))
            tk_ids_all.append(tids)
            tk_lps_all.append(tlps)
            prev_tok = cid

        records.append(
            TeacherRecord(
                prompt_id=str(row.get("id", f"prompt_{idx:05d}")),
                domain=str(row.get("domain", "prose")),
                model=resolved_model,
                block_size=int(block_size),
                top_k=int(top_k),
                token_ids=tok_ids,
                prev_token_ids=prev_ids,
                pos_in_block=pos_in_blk,
                top_k_ids=tk_ids_all,
                top_k_logprobs=tk_lps_all,
            )
        )

    dataset = records_to_dataset(records)

    out_low = out_path.name.lower()
    if out_low.endswith(".npz"):
        save_teacher_cache_npz(dataset, out_path)
    else:
        save_teacher_cache_jsonl_gz(records, out_path)
    if out_npz_path is not None:
        save_teacher_cache_npz(dataset, out_npz_path)

    return records, dataset


# ---------------------------------------------------------------------------
# Stage 2 (`distill`): Lossless Draft-Only `mtp.0..2` / DSpark Self-Distillation
# ---------------------------------------------------------------------------


def _log_softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    shifted = x - m
    return shifted - np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def cosine_lr_schedule(
    step: int,
    total_steps: int,
    base_lr: float,
    min_lr: float,
    warmup_steps: int,
) -> float:
    """Linear warmup followed by half-cosine decay down to `min_lr`."""
    if total_steps <= 1:
        return base_lr
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    decay_steps = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, float(step - warmup_steps) / float(decay_steps)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (base_lr - min_lr) * cosine


def _sinusoidal_pos_encoding(positions: np.ndarray, dim: int, scale: float = 0.1) -> np.ndarray:
    """Deterministic block-position embedding for DSpark draft steps `0..B-1`."""
    pos = positions.astype(np.float32)[:, None]
    half = dim // 2
    freq = np.exp(-math.log(10000.0) * np.arange(half, dtype=np.float32) / max(1, half))
    angles = pos * freq[None, :]
    enc = np.zeros((positions.shape[0], dim), dtype=np.float32)
    enc[:, 0 : 2 * half : 2] = np.sin(angles)
    enc[:, 1 : 2 * half : 2] = np.cos(angles)
    return enc * np.float32(scale)


@dataclass
class DistillConfig:
    backend: str = "auto"
    kl_mode: str = "forward"      # "forward" | "reverse" | "both"
    kl_alpha: float = 0.5         # weight on forward KL when kl_mode == "both"
    temperature: float = 1.0
    lora_rank: int = 16
    lora_alpha: float = 16.0
    markov_rank: int = DSPARK_MARKOV_RANK
    steps: int = 120
    batch_size: int = 64
    lr: float = 3e-2
    min_lr: float = 1e-3
    warmup_steps: int = 10
    weight_decay: float = 1e-4
    grad_clip: float = 5.0
    conf_loss_weight: float = 0.25
    val_ratio: float = 0.2
    eval_every: int = 10
    patience: int = 5
    min_delta: float = 1e-4
    full_vocab_threshold: int = 4096
    candidate_negatives: int = 16
    seed: int = 42
    export_dtype: str = "BF16"


@dataclass
class SpeculativeMetrics:
    forward_kl: float
    reverse_kl: float
    mean_alpha: float
    expected_draft_accepted: float
    expected_tokens_per_round: float
    greedy_top1_acc: float
    greedy_expected_tokens_per_round: float
    confidence_brier: float

    def to_dict(self) -> dict[str, float]:
        return {
            "forward_kl": float(self.forward_kl),
            "reverse_kl": float(self.reverse_kl),
            "mean_alpha": float(self.mean_alpha),
            "expected_draft_accepted": float(self.expected_draft_accepted),
            "expected_tokens_per_round": float(self.expected_tokens_per_round),
            "greedy_top1_acc": float(self.greedy_top1_acc),
            "greedy_expected_tokens_per_round": float(self.greedy_expected_tokens_per_round),
            "confidence_brier": float(self.confidence_brier),
        }


def compute_expected_block_acceptance(alphas: np.ndarray, block_size: int) -> tuple[float, float]:
    """Compute exact Leviathan/Chen expected accepted draft tokens & total tokens/round.

    For a block of draft positions `0..B-1` with per-position acceptance probabilities
    `alpha_0..alpha_{B-1}`, the expected accepted draft tokens is:
        E[draft_accept] = sum_{j=1..B} prod_{k=0..j-1} alpha_k
    and total tokens emitted per verification round (including the 1 bonus/resampled token) is:
        E[tokens_per_round] = 1 + E[draft_accept].
    """
    a = np.clip(np.asarray(alphas, dtype=np.float64), 0.0, 1.0)
    n = a.shape[0]
    b = max(1, int(block_size))
    n_blocks = n // b
    if n_blocks == 0:
        # Single partial block fallback
        surv = np.cumprod(a)
        draft_acc = float(np.sum(surv))
        return draft_acc, 1.0 + draft_acc
    blocks = a[: n_blocks * b].reshape(n_blocks, b)
    surv = np.cumprod(blocks, axis=1)  # [n_blocks, B]
    draft_acc = float(np.mean(np.sum(surv, axis=1)))
    return draft_acc, 1.0 + draft_acc


class DSparkDraftModel:
    """Lossless DSpark (`mtp.0..2`) draft model holding frozen target embeddings/head + trainable draft params.

    Trainable parameters (100% under `mtp.*`, strictly checked by `validate_draft_only_tensors`):
      - `mtp.0.main_proj.lora_a` `[r, D]`, `mtp.0.main_proj.lora_b` `[D, r]`
      - `mtp.1.attn.wo_b.lora_a` `[r, D]`, `mtp.1.attn.wo_b.lora_b` `[D, r]`
      - `mtp.2.attn.wo_b.lora_a` `[r, D]`, `mtp.2.attn.wo_b.lora_b` `[D, r]`
      - `mtp.2.norm.weight` `[D]`
      - `mtp.2.markov_head.embed.weight` `[V, R]`
      - `mtp.2.markov_head.head.weight` `[V, R]`
      - `mtp.2.confidence_head.proj.weight` `[1, D + R]`

    Read-only frozen target tensors (NEVER modified, NEVER exported):
      - `embed_weight` `[V, D]`
      - `lm_head_weight` `[V, D]`
    """

    def __init__(
        self,
        *,
        embed_weight: np.ndarray,
        lm_head_weight: np.ndarray,
        markov_embed: np.ndarray,
        markov_head: np.ndarray,
        confidence_proj: np.ndarray,
        mtp2_norm: np.ndarray,
        lora_rank: int = 16,
        lora_alpha: float = 16.0,
        seed: int = 42,
    ) -> None:
        self.embed_weight = np.asarray(embed_weight, dtype=np.float32).copy()
        self.lm_head_weight = np.asarray(lm_head_weight, dtype=np.float32).copy()
        # Lock target arrays read-only in NumPy so any accidental in-place mutation fails loudly!
        self.embed_weight.setflags(write=False)
        self.lm_head_weight.setflags(write=False)

        self.vocab_size, self.hidden_size = self.lm_head_weight.shape
        self.markov_rank = int(markov_embed.shape[1])
        self.lora_rank = int(lora_rank)
        self.lora_scale = float(lora_alpha) / float(max(1, self.lora_rank))
        self.rms_eps = 1e-6

        rng = np.random.default_rng(seed)
        r = self.lora_rank
        d = self.hidden_size
        kaiming = float(1.0 / math.sqrt(max(1, d)))

        self.params: dict[str, np.ndarray] = {
            "mtp.0.main_proj.lora_a": rng.normal(0.0, kaiming, size=(r, d)).astype(np.float32),
            "mtp.0.main_proj.lora_b": np.zeros((d, r), dtype=np.float32),
            "mtp.1.attn.wo_b.lora_a": rng.normal(0.0, kaiming, size=(r, d)).astype(np.float32),
            "mtp.1.attn.wo_b.lora_b": np.zeros((d, r), dtype=np.float32),
            "mtp.2.attn.wo_b.lora_a": rng.normal(0.0, kaiming, size=(r, d)).astype(np.float32),
            "mtp.2.attn.wo_b.lora_b": np.zeros((d, r), dtype=np.float32),
            "mtp.2.norm.weight": np.asarray(mtp2_norm, dtype=np.float32).copy(),
            "mtp.2.markov_head.embed.weight": np.asarray(markov_embed, dtype=np.float32).copy(),
            "mtp.2.markov_head.head.weight": np.asarray(markov_head, dtype=np.float32).copy(),
            "mtp.2.confidence_head.proj.weight": np.asarray(confidence_proj, dtype=np.float32).reshape(1, d + self.markov_rank).copy(),
        }
        # Hard invariant at construction time: EVERY trainable tensor must be strictly draft-only
        validate_draft_only_tensors(self.params.keys())

    @classmethod
    def from_model_dir(
        cls,
        model_dir: Path,
        *,
        lora_rank: int = 16,
        lora_alpha: float = 16.0,
        seed: int = 42,
    ) -> "DSparkDraftModel":
        """Load ONLY `mtp.0..2` draft tensors + frozen `embed`/`lm_head` from a sharded model dir."""
        idx_path = model_dir / "model.safetensors.index.json"
        if not idx_path.is_file():
            raise FileNotFoundError(f"model.safetensors.index.json not found in {model_dir}")
        wmap: dict[str, str] = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]

        def _load_first(candidates: Sequence[str]) -> np.ndarray:
            for k in candidates:
                if k in wmap:
                    arr, _ = load_safetensors_tensor(model_dir / wmap[k], k)
                    return arr.astype(np.float32)
            raise KeyError(f"None of {candidates} found in {idx_path}")

        embed_w = _load_first(("embed.weight", "model.embed_tokens.weight"))
        head_w = _load_first(("head.weight", "lm_head.weight"))
        mtp2_norm = _load_first(("mtp.2.norm.weight",))
        markov_emb = _load_first(("mtp.2.markov_head.embed.weight",))
        markov_hd = _load_first(("mtp.2.markov_head.head.weight",))
        conf_w = _load_first(("mtp.2.confidence_head.proj.weight",))

        return cls(
            embed_weight=embed_w,
            lm_head_weight=head_w,
            markov_embed=markov_emb,
            markov_head=markov_hd,
            confidence_proj=conf_w,
            mtp2_norm=mtp2_norm,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            seed=seed,
        )

    @classmethod
    def synthetic(
        cls,
        *,
        vocab_size: int = 256,
        hidden_size: int = 64,
        markov_rank: int = 24,
        lora_rank: int = 8,
        lora_alpha: float = 8.0,
        seed: int = 42,
    ) -> "DSparkDraftModel":
        """Construct a compact synthetic DSpark draft model for offline unit testing."""
        rng = np.random.default_rng(seed)
        scale_d = 1.0 / math.sqrt(hidden_size)
        scale_r = 1.0 / math.sqrt(markov_rank)
        return cls(
            embed_weight=rng.normal(0.0, scale_d, size=(vocab_size, hidden_size)).astype(np.float32),
            lm_head_weight=rng.normal(0.0, scale_d, size=(vocab_size, hidden_size)).astype(np.float32),
            markov_embed=rng.normal(0.0, scale_r * 0.25, size=(vocab_size, markov_rank)).astype(np.float32),
            markov_head=rng.normal(0.0, scale_r * 0.25, size=(vocab_size, markov_rank)).astype(np.float32),
            confidence_proj=np.zeros((1, hidden_size + markov_rank), dtype=np.float32),
            mtp2_norm=np.ones((hidden_size,), dtype=np.float32),
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            seed=seed + 1,
        )

    def snapshot_params(self) -> dict[str, np.ndarray]:
        return {k: v.copy() for k, v in self.params.items()}

    def restore_params(self, snap: dict[str, np.ndarray]) -> None:
        validate_draft_only_tensors(snap.keys())
        for k, v in snap.items():
            self.params[k] = v.copy()

    def build_input_hidden(
        self,
        prev_token_ids: np.ndarray,
        pos_in_block: np.ndarray,
        hidden_states: np.ndarray | None = None,
    ) -> np.ndarray:
        """Build MTP input state from cached target hidden states or frozen token+pos embeddings."""
        if hidden_states is not None:
            return np.asarray(hidden_states, dtype=np.float32)
        emb = self.embed_weight[prev_token_ids]
        pos_enc = _sinusoidal_pos_encoding(pos_in_block, self.hidden_size)
        return (emb + pos_enc).astype(np.float32)

    def _forward_backbone(self, h_in: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        """Run 3-stage `mtp.0..2` residual LoRA stack + `mtp.2.norm`."""
        s = np.float32(self.lora_scale)
        h0 = h_in
        u0 = h0 @ self.params["mtp.0.main_proj.lora_a"].T
        h1 = h0 + s * (u0 @ self.params["mtp.0.main_proj.lora_b"].T)

        u1 = h1 @ self.params["mtp.1.attn.wo_b.lora_a"].T
        h2 = h1 + s * (u1 @ self.params["mtp.1.attn.wo_b.lora_b"].T)

        u2 = h2 @ self.params["mtp.2.attn.wo_b.lora_a"].T
        h3 = h2 + s * (u2 @ self.params["mtp.2.attn.wo_b.lora_b"].T)

        rms = np.sqrt(np.mean(h3 * h3, axis=-1, keepdims=True) + np.float32(self.rms_eps))
        h_hat = h3 / rms
        h_out = h_hat * self.params["mtp.2.norm.weight"][None, :]
        cache = {
            "h0": h0,
            "u0": u0,
            "h1": h1,
            "u1": u1,
            "h2": h2,
            "u2": u2,
            "h3": h3,
            "rms": rms,
            "h_hat": h_hat,
        }
        return h_out, cache

    def _backward_backbone(
        self,
        grad_h_out: np.ndarray,
        cache: dict[str, Any],
    ) -> dict[str, np.ndarray]:
        """Exact analytic backward pass through `mtp.2.norm` and `mtp.0..2` LoRA stages."""
        grads: dict[str, np.ndarray] = {}
        h_hat = cache["h_hat"]
        rms = cache["rms"]
        norm_w = self.params["mtp.2.norm.weight"]

        grads["mtp.2.norm.weight"] = np.sum(grad_h_out * h_hat, axis=0)
        v = grad_h_out * norm_w[None, :]
        dot = np.mean(v * h_hat, axis=-1, keepdims=True)
        g = (v - h_hat * dot) / rms

        s = np.float32(self.lora_scale)
        for prefix, h_prev, u in (
            ("mtp.2.attn.wo_b", cache["h2"], cache["u2"]),
            ("mtp.1.attn.wo_b", cache["h1"], cache["u1"]),
            ("mtp.0.main_proj", cache["h0"], cache["u0"]),
        ):
            a_name = f"{prefix}.lora_a"
            b_name = f"{prefix}.lora_b"
            grads[b_name] = s * (g.T @ u)
            g_u = s * (g @ self.params[b_name])
            grads[a_name] = g_u.T @ h_prev
            g = g + (g_u @ self.params[a_name])

        return grads

    def forward_and_loss(
        self,
        *,
        prev_token_ids: np.ndarray,
        pos_in_block: np.ndarray,
        top_k_ids: np.ndarray,
        top_k_logprobs: np.ndarray,
        hidden_states: np.ndarray | None,
        cfg: DistillConfig,
        rng: np.random.Generator | None = None,
        compute_grads: bool = True,
    ) -> tuple[float, dict[str, np.ndarray], SpeculativeMetrics]:
        """Forward pass, KL + confidence loss, exact speculative metrics, and analytic gradients."""
        n = int(prev_token_ids.shape[0])
        tau = float(max(cfg.temperature, 1e-4))
        h_in = self.build_input_hidden(prev_token_ids, pos_in_block, hidden_states)
        h_out, bb_cache = self._forward_backbone(h_in)

        markov_emb = self.params["mtp.2.markov_head.embed.weight"]
        markov_hd = self.params["mtp.2.markov_head.head.weight"]
        e_prev = markov_emb[prev_token_ids]  # [N, R]

        use_full_vocab = self.vocab_size <= int(cfg.full_vocab_threshold)

        # Normalize teacher distribution over collected top-K support
        teacher_log_p_k = _log_softmax(top_k_logprobs.astype(np.float64) / tau, axis=-1)
        teacher_p_k = np.exp(teacher_log_p_k)  # [N, K]

        if use_full_vocab:
            active_backend = detect_backend(cfg.backend)
            logits = (
                _backend_matmul(h_out, self.lm_head_weight.T, active_backend)
                + _backend_matmul(e_prev, markov_hd.T, active_backend)
            )  # [N, V]
            log_q = _log_softmax(logits / tau, axis=-1)
            q = np.exp(log_q)

            # Embed sparse teacher top-K distribution cleanly into full vocab [N, V]
            p_full = np.zeros_like(q)
            row_idx = np.arange(n)[:, None]
            np.add.at(p_full, (row_idx, top_k_ids), teacher_p_k)
            p_full /= np.maximum(np.sum(p_full, axis=-1, keepdims=True), 1e-12)
            log_p_full = np.log(np.maximum(p_full, 1e-12))

            fwd_kl_per_tok = np.sum(np.where(p_full > 0.0, p_full * (log_p_full - log_q), 0.0), axis=-1)
            rev_kl_per_tok = np.sum(q * (log_q - log_p_full), axis=-1)
            fwd_kl = float(np.mean(fwd_kl_per_tok))
            rev_kl = float(np.mean(rev_kl_per_tok))

            # Exact Leviathan/Chen per-position acceptance probability alpha = sum_v min(p(v), q(v))
            alphas = np.sum(np.minimum(p_full, q), axis=-1)
            greedy_match = (np.argmax(q, axis=-1) == np.argmax(p_full, axis=-1)).astype(np.float64)

            if cfg.kl_mode == "forward":
                loss_kl = fwd_kl
                grad_logits = (q - p_full) / (float(n) * tau)
            elif cfg.kl_mode == "reverse":
                loss_kl = rev_kl
                r = log_q - log_p_full
                grad_logits = q * (r - rev_kl_per_tok[:, None]) / (float(n) * tau)
            elif cfg.kl_mode == "both":
                a_w = float(cfg.kl_alpha)
                loss_kl = a_w * fwd_kl + (1.0 - a_w) * rev_kl
                r = log_q - log_p_full
                grad_logits = (
                    a_w * (q - p_full)
                    + (1.0 - a_w) * q * (r - rev_kl_per_tok[:, None])
                ) / (float(n) * tau)
            else:
                raise ValueError(f"Unsupported kl_mode: {cfg.kl_mode!r}")

            grads: dict[str, np.ndarray] = {}
            if compute_grads:
                g32 = grad_logits.astype(np.float32)
                grad_h_out = g32 @ self.lm_head_weight  # frozen lm_head: NO grad for lm_head!
                grads.update(self._backward_backbone(grad_h_out, bb_cache))
                grads["mtp.2.markov_head.head.weight"] = g32.T @ e_prev
                grad_e = g32 @ markov_hd
                grad_m_emb = np.zeros_like(markov_emb)
                np.add.at(grad_m_emb, prev_token_ids, grad_e)
                grads["mtp.2.markov_head.embed.weight"] = grad_m_emb
        else:
            # Large-vocab candidate-set mode (`V = 129,280`): top-K teacher targets + random negatives
            k = int(top_k_ids.shape[1])
            n_neg = int(max(0, cfg.candidate_negatives))
            if n_neg > 0:
                neg_rng = rng if rng is not None else np.random.default_rng(cfg.seed)
                neg_ids = neg_rng.integers(0, self.vocab_size, size=(n, n_neg), dtype=np.int32)
                cand_ids = np.concatenate([top_k_ids, neg_ids], axis=1)  # [N, K + n_neg]
                p_cand = np.concatenate([teacher_p_k, np.zeros((n, n_neg), dtype=np.float64)], axis=1)
            else:
                cand_ids = top_k_ids
                p_cand = teacher_p_k

            w_head_c = self.lm_head_weight[cand_ids]   # [N, C, D] (frozen)
            m_head_c = markov_hd[cand_ids]             # [N, C, R]
            logits_c = (
                np.einsum("nd,ncd->nc", h_out.astype(np.float64), w_head_c.astype(np.float64))
                + np.einsum("nr,ncr->nc", e_prev.astype(np.float64), m_head_c.astype(np.float64))
            )
            log_q_c = _log_softmax(logits_c / tau, axis=-1)
            q_c = np.exp(log_q_c)
            log_p_c = np.log(np.maximum(p_cand, 1e-12))

            fwd_kl_per_tok = np.sum(np.where(p_cand > 0.0, p_cand * (log_p_c - log_q_c), 0.0), axis=-1)
            rev_kl_per_tok = np.sum(q_c * (log_q_c - log_p_c), axis=-1)
            fwd_kl = float(np.mean(fwd_kl_per_tok))
            rev_kl = float(np.mean(rev_kl_per_tok))
            alphas = np.sum(np.minimum(p_cand, q_c), axis=-1)
            greedy_match = (np.argmax(q_c, axis=-1) == np.argmax(p_cand, axis=-1)).astype(np.float64)

            if cfg.kl_mode == "forward":
                loss_kl = fwd_kl
                g_c = (q_c - p_cand) / (float(n) * tau)
            elif cfg.kl_mode == "reverse":
                loss_kl = rev_kl
                r_c = log_q_c - log_p_c
                g_c = q_c * (r_c - rev_kl_per_tok[:, None]) / (float(n) * tau)
            elif cfg.kl_mode == "both":
                a_w = float(cfg.kl_alpha)
                loss_kl = a_w * fwd_kl + (1.0 - a_w) * rev_kl
                r_c = log_q_c - log_p_c
                g_c = (a_w * (q_c - p_cand) + (1.0 - a_w) * q_c * (r_c - rev_kl_per_tok[:, None])) / (float(n) * tau)
            else:
                raise ValueError(f"Unsupported kl_mode: {cfg.kl_mode!r}")

            grads = {}
            if compute_grads:
                g32 = g_c.astype(np.float32)
                grad_h_out = np.einsum("nc,ncd->nd", g32, w_head_c)
                grads.update(self._backward_backbone(grad_h_out, bb_cache))
                grad_m_hd = np.zeros_like(markov_hd)
                np.add.at(grad_m_hd, cand_ids, g32[:, :, None] * e_prev[:, None, :])
                grads["mtp.2.markov_head.head.weight"] = grad_m_hd
                grad_e = np.einsum("nc,ncr->nr", g32, m_head_c)
                grad_m_emb = np.zeros_like(markov_emb)
                np.add.at(grad_m_emb, prev_token_ids, grad_e)
                grads["mtp.2.markov_head.embed.weight"] = grad_m_emb

        # DSpark Confidence Head (`mtp.2.confidence_head.proj.weight` [1, D + R]):
        # Matches `markov.zig` exact dot product `[h_out, e_prev] @ cw.T`, detached from KL graph.
        conf_feat = np.concatenate([h_out, e_prev], axis=-1)  # [N, D + R]
        conf_w = self.params["mtp.2.confidence_head.proj.weight"]  # [1, D + R]
        conf_logits = (conf_feat @ conf_w.T).reshape(-1)
        conf_probs = _sigmoid(conf_logits.astype(np.float64))
        target_y = np.clip(alphas, 0.0, 1.0)
        conf_bce = float(
            -np.mean(
                target_y * np.log(np.maximum(conf_probs, 1e-12))
                + (1.0 - target_y) * np.log(np.maximum(1.0 - conf_probs, 1e-12))
            )
        )
        conf_brier = float(np.mean((conf_probs - target_y) ** 2))
        total_loss = loss_kl + float(cfg.conf_loss_weight) * conf_bce

        if compute_grads:
            d_conf = ((conf_probs - target_y) * (float(cfg.conf_loss_weight) / float(n))).astype(np.float32)
            grads["mtp.2.confidence_head.proj.weight"] = (d_conf[None, :] @ conf_feat).astype(np.float32)

        exp_draft_acc, exp_toks_round = compute_expected_block_acceptance(alphas, DSPARK_BLOCK_SIZE)
        _, greedy_toks_round = compute_expected_block_acceptance(greedy_match, DSPARK_BLOCK_SIZE)

        metrics = SpeculativeMetrics(
            forward_kl=fwd_kl,
            reverse_kl=rev_kl,
            mean_alpha=float(np.mean(alphas)),
            expected_draft_accepted=exp_draft_acc,
            expected_tokens_per_round=exp_toks_round,
            greedy_top1_acc=float(np.mean(greedy_match)),
            greedy_expected_tokens_per_round=greedy_toks_round,
            confidence_brier=conf_brier,
        )
        return total_loss, grads, metrics


@dataclass
class DistillResult:
    backend: str
    initial_train_metrics: SpeculativeMetrics
    final_train_metrics: SpeculativeMetrics
    initial_val_metrics: SpeculativeMetrics
    final_val_metrics: SpeculativeMetrics
    best_step: int
    steps_completed: int
    early_stopped: bool
    history: list[dict[str, Any]]
    draft_tensors: dict[str, np.ndarray]
    target_tensors_modified: int = 0


def _split_train_val(dataset: TeacherDataset, val_ratio: float) -> tuple[np.ndarray, np.ndarray]:
    """Block-aligned deterministic train/validation split so block metrics stay contiguous."""
    n = dataset.num_tokens
    b = max(1, dataset.block_size)
    n_blocks = n // b
    if n_blocks >= 4 and val_ratio > 0.0:
        n_val_blocks = max(1, int(round(n_blocks * val_ratio)))
        n_val_blocks = min(n_val_blocks, n_blocks - 1)
        split_tok = (n_blocks - n_val_blocks) * b
        return np.arange(0, split_tok, dtype=np.int64), np.arange(split_tok, n_blocks * b, dtype=np.int64)
    split_tok = max(1, int(round(n * (1.0 - val_ratio))))
    if split_tok >= n:
        split_tok = max(1, n - 1)
    return np.arange(0, split_tok, dtype=np.int64), np.arange(split_tok, n, dtype=np.int64)


def distill_dspark_mtp(
    model: DSparkDraftModel,
    dataset: TeacherDataset,
    cfg: DistillConfig | None = None,
) -> DistillResult:
    """Stage 2: Optimize ONLY `mtp.0..2` draft weights via KL distillation + cosine LR + early stopping."""
    cfg = cfg or DistillConfig()
    active_backend = detect_backend(cfg.backend)
    validate_draft_only_tensors(model.params.keys())

    # Snapshot read-only target fingerprints to prove 0 target weights were mutated
    embed_digest_before = hashlib.sha256(model.embed_weight.tobytes()).hexdigest()
    head_digest_before = hashlib.sha256(model.lm_head_weight.tobytes()).hexdigest()

    train_idx, val_idx = _split_train_val(dataset, cfg.val_ratio)
    rng = np.random.default_rng(cfg.seed)

    def _eval_slice(indices: np.ndarray) -> SpeculativeMetrics:
        hs = dataset.hidden_states[indices] if dataset.hidden_states is not None else None
        _, _, m = model.forward_and_loss(
            prev_token_ids=dataset.prev_token_ids[indices],
            pos_in_block=dataset.pos_in_block[indices],
            top_k_ids=dataset.top_k_ids[indices],
            top_k_logprobs=dataset.top_k_logprobs[indices],
            hidden_states=hs,
            cfg=cfg,
            rng=np.random.default_rng(cfg.seed + 999),
            compute_grads=False,
        )
        return m

    init_train_m = _eval_slice(train_idx)
    init_val_m = _eval_slice(val_idx)

    # AdamW state exclusively for draft-only tensors
    m1 = {k: np.zeros_like(v, dtype=np.float32) for k, v in model.params.items()}
    m2 = {k: np.zeros_like(v, dtype=np.float32) for k, v in model.params.items()}
    beta1 = np.float32(0.9)
    beta2 = np.float32(0.999)
    eps = np.float32(1e-8)

    best_val_score = init_val_m.expected_tokens_per_round
    best_val_kl = init_val_m.forward_kl if cfg.kl_mode != "reverse" else init_val_m.reverse_kl
    best_step = 0
    best_snap = model.snapshot_params()
    no_improve = 0
    early_stopped = False
    history: list[dict[str, Any]] = [
        {
            "step": 0,
            "lr": 0.0,
            "train_forward_kl": init_train_m.forward_kl,
            "val_forward_kl": init_val_m.forward_kl,
            "val_reverse_kl": init_val_m.reverse_kl,
            "val_expected_tokens_per_round": init_val_m.expected_tokens_per_round,
            "val_mean_alpha": init_val_m.mean_alpha,
        }
    ]

    steps_completed = 0
    n_train = int(train_idx.shape[0])
    batch_sz = min(int(cfg.batch_size), n_train)

    for step in range(1, int(cfg.steps) + 1):
        steps_completed = step
        lr = cosine_lr_schedule(step - 1, int(cfg.steps), cfg.lr, cfg.min_lr, cfg.warmup_steps)

        if batch_sz >= n_train:
            b_idx = train_idx
        else:
            b_idx = rng.choice(train_idx, size=batch_sz, replace=False)

        hs = dataset.hidden_states[b_idx] if dataset.hidden_states is not None else None
        _, grads, step_m = model.forward_and_loss(
            prev_token_ids=dataset.prev_token_ids[b_idx],
            pos_in_block=dataset.pos_in_block[b_idx],
            top_k_ids=dataset.top_k_ids[b_idx],
            top_k_logprobs=dataset.top_k_logprobs[b_idx],
            hidden_states=hs,
            cfg=cfg,
            rng=rng,
            compute_grads=True,
        )

        # Global L2 gradient clipping
        if cfg.grad_clip > 0.0:
            sq_norm = sum(float(np.sum(g * g)) for g in grads.values())
            gnorm = math.sqrt(sq_norm)
            if gnorm > cfg.grad_clip:
                clip_scale = np.float32(cfg.grad_clip / (gnorm + 1e-12))
                for k in grads:
                    grads[k] = grads[k] * clip_scale

        # AdamW update strictly on draft-only parameters
        bc1 = np.float32(1.0 - float(beta1) ** step)
        bc2 = np.float32(1.0 - float(beta2) ** step)
        lr32 = np.float32(lr)
        wd32 = np.float32(cfg.weight_decay)

        for k, p in model.params.items():
            g = grads[k]
            m1[k] = beta1 * m1[k] + (np.float32(1.0) - beta1) * g
            m2[k] = beta2 * m2[k] + (np.float32(1.0) - beta2) * (g * g)
            m_hat = m1[k] / bc1
            v_hat = m2[k] / bc2
            if wd32 > 0.0 and not k.endswith("norm.weight"):
                p -= lr32 * wd32 * p
            p -= lr32 * (m_hat / (np.sqrt(v_hat) + eps))

        if step % max(1, int(cfg.eval_every)) == 0 or step == int(cfg.steps):
            val_m = _eval_slice(val_idx)
            val_kl_cmp = val_m.forward_kl if cfg.kl_mode != "reverse" else val_m.reverse_kl
            history.append(
                {
                    "step": step,
                    "lr": float(lr),
                    "train_forward_kl": step_m.forward_kl,
                    "val_forward_kl": val_m.forward_kl,
                    "val_reverse_kl": val_m.reverse_kl,
                    "val_expected_tokens_per_round": val_m.expected_tokens_per_round,
                    "val_mean_alpha": val_m.mean_alpha,
                }
            )
            improved = (val_m.expected_tokens_per_round > best_val_score + cfg.min_delta) or (
                abs(val_m.expected_tokens_per_round - best_val_score) <= cfg.min_delta
                and val_kl_cmp < best_val_kl - cfg.min_delta
            )
            if improved:
                best_val_score = val_m.expected_tokens_per_round
                best_val_kl = val_kl_cmp
                best_step = step
                best_snap = model.snapshot_params()
                no_improve = 0
            else:
                no_improve += 1
                if cfg.patience > 0 and no_improve >= int(cfg.patience):
                    early_stopped = True
                    break

    # Restore best checkpoint weights
    model.restore_params(best_snap)
    final_train_m = _eval_slice(train_idx)
    final_val_m = _eval_slice(val_idx)

    # Hard post-condition: target tensors MUST be byte-for-byte untouched
    assert hashlib.sha256(model.embed_weight.tobytes()).hexdigest() == embed_digest_before
    assert hashlib.sha256(model.lm_head_weight.tobytes()).hexdigest() == head_digest_before

    return DistillResult(
        backend=active_backend,
        initial_train_metrics=init_train_m,
        final_train_metrics=final_train_m,
        initial_val_metrics=init_val_m,
        final_val_metrics=final_val_m,
        best_step=best_step,
        steps_completed=steps_completed,
        early_stopped=early_stopped,
        history=history,
        draft_tensors=model.snapshot_params(),
        target_tensors_modified=0,
    )


def save_distill_checkpoint(result: DistillResult, out_ckpt: Path) -> Path:
    """Save Stage 2 draft-only checkpoint `.npz` ready for Stage 3 export."""
    validate_draft_only_tensors(result.draft_tensors.keys())
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "backend": result.backend,
        "best_step": result.best_step,
        "steps_completed": result.steps_completed,
        "early_stopped": result.early_stopped,
        "target_tensors_modified": 0,
        "guaranteed_target_kl": 0.0,
        "initial_train": result.initial_train_metrics.to_dict(),
        "final_train": result.final_train_metrics.to_dict(),
        "initial_val": result.initial_val_metrics.to_dict(),
        "final_val": result.final_val_metrics.to_dict(),
    }
    payload: dict[str, Any] = {k: v for k, v in result.draft_tensors.items()}
    payload["__distill_meta_json__"] = np.asarray(json.dumps(meta), dtype=np.str_)
    tmp = out_ckpt.with_name(out_ckpt.stem + f".tmp.{os.getpid()}.npz")
    np.savez_compressed(tmp, **payload)
    os.replace(tmp, out_ckpt)
    return out_ckpt


def load_distill_checkpoint(ckpt_path: Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Load Stage 2 draft checkpoint `.npz` and validate draft-only tensor names."""
    with np.load(ckpt_path, allow_pickle=False) as z:
        meta = (
            json.loads(str(z["__distill_meta_json__"].item()))
            if "__distill_meta_json__" in z
            else {}
        )
        tensors = {k: np.asarray(z[k], dtype=np.float32) for k in z.files if k != "__distill_meta_json__"}
    validate_draft_only_tensors(tensors.keys())
    return tensors, meta


# ---------------------------------------------------------------------------
# Stage 3 (`export` & `verify`): Read-Only Sidecar Overlay + APFS CoW Pack Helper
# ---------------------------------------------------------------------------


def default_manifest_path(sidecar_path: Path) -> Path:
    return sidecar_path.with_name(sidecar_path.name + ".manifest.json")


def export_draft_sidecar(
    draft_tensors: dict[str, np.ndarray],
    out_sidecar: Path,
    *,
    out_manifest: Path | None = None,
    dtype: str = "BF16",
    metrics: dict[str, Any] | None = None,
    readonly: bool = True,
) -> dict[str, Any]:
    """Stage 3: Export strictly draft-only (`mtp.*`/`dspark.*`) read-only sidecar + manifest.

    Raises `TargetWeightMutationError` BEFORE writing a single byte if any target
    tensor (`layers.*`, `engram.*`, `lm_head.*`, `head.*`, `embed.*`, etc.) is present.
    """
    validated_names = validate_draft_only_tensors(draft_tensors.keys())
    typed_tensors = {k: (np.asarray(draft_tensors[k], dtype=np.float32), dtype) for k in validated_names}

    write_info = write_safetensors_file(
        out_sidecar,
        typed_tensors,
        metadata={
            "pipeline": "project-hyperion-m5/scripts/dspark_self_distill.py",
            "schema": MANIFEST_SCHEMA,
            "target_tensors_modified": "0",
            "guaranteed_target_kl": "0.000000",
        },
        draft_only=True,
        readonly=readonly,
    )

    manifest_path = out_manifest or default_manifest_path(out_sidecar)
    manifest: dict[str, Any] = {
        "schema": MANIFEST_SCHEMA,
        "sidecar_file": out_sidecar.name,
        "sidecar_sha256": write_info["file_sha256"],
        "sidecar_readonly": bool(readonly),
        "target_tensors_modified": 0,
        "guaranteed_target_kl": 0.0,
        "stock_model_untouched": True,
        "allowed_prefixes": ["mtp.", "dspark."],
        "draft_tensor_count": len(validated_names),
        "total_tensor_bytes": write_info["total_tensor_bytes"],
        "draft_tensors": write_info["tensors"],
        "metrics": metrics or {},
        "exported_unix_ts": int(time.time()),
    }

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_m = manifest_path.with_suffix(manifest_path.suffix + f".tmp.{os.getpid()}")
    tmp_m.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if manifest_path.exists():
        os.chmod(manifest_path, 0o644)
    os.replace(tmp_m, manifest_path)
    if readonly:
        os.chmod(manifest_path, 0o444)

    return manifest


def verify_sidecar_and_manifest(
    sidecar_path: Path,
    manifest_path: Path | None = None,
) -> dict[str, Any]:
    """Independently verify sidecar safetensors, draft-only allowlist, digests, and `0o444` lock."""
    mpath = manifest_path or default_manifest_path(sidecar_path)
    if not sidecar_path.is_file():
        raise FileNotFoundError(f"Sidecar not found: {sidecar_path}")
    if not mpath.is_file():
        raise FileNotFoundError(f"Manifest not found: {mpath}")

    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    if manifest.get("target_tensors_modified") != 0:
        raise TargetWeightMutationError(
            f"Manifest violates lossless invariant: target_tensors_modified={manifest.get('target_tensors_modified')!r}"
        )

    hdr_len, hdr = read_safetensors_header(sidecar_path)
    actual_keys = sorted(k for k in hdr if k != "__metadata__")
    validate_draft_only_tensors(actual_keys)

    expected_tensors = manifest.get("draft_tensors") or {}
    if sorted(expected_tensors.keys()) != actual_keys:
        raise ValueError(
            f"Sidecar keys mismatch manifest: sidecar={actual_keys} vs manifest={sorted(expected_tensors.keys())}"
        )

    file_sha = hashlib.sha256(sidecar_path.read_bytes()).hexdigest()
    if file_sha != manifest.get("sidecar_sha256"):
        raise ValueError(f"Sidecar SHA-256 mismatch: got {file_sha}, manifest expects {manifest.get('sidecar_sha256')}")

    for k in actual_keys:
        meta = hdr[k]
        exp = expected_tensors[k]
        if meta["dtype"] != exp["dtype"] or list(meta["shape"]) != list(exp["shape"]):
            raise ValueError(f"Tensor {k} metadata mismatch: {meta} vs {exp}")
        raw = read_safetensors_tensor_bytes(sidecar_path, hdr_len, meta)
        t_sha = hashlib.sha256(raw).hexdigest()
        if t_sha != exp["sha256"]:
            raise ValueError(f"Tensor {k} SHA-256 mismatch: got {t_sha}, manifest expects {exp['sha256']}")

    mode = sidecar_path.stat().st_mode & 0o777
    if manifest.get("sidecar_readonly") and (mode & 0o222) != 0:
        raise PermissionError(f"Sidecar {sidecar_path} expected read-only (0o444), found mode {oct(mode)}")

    return {
        "ok": True,
        "sidecar": str(sidecar_path),
        "manifest": str(mpath),
        "draft_tensor_count": len(actual_keys),
        "target_tensors_modified": 0,
        "guaranteed_target_kl": 0.0,
        "sidecar_sha256": file_sha,
        "mode": oct(mode),
    }


def _apfs_cow_copy(src: Path, dst: Path) -> str:
    """Copy `src` -> `dst` via APFS CoW (`cp -c`) on macOS with clean fallback."""
    if dst.exists() or dst.is_symlink():
        if dst.exists() and not dst.is_symlink():
            os.chmod(dst, 0o644)
        dst.unlink()
    if sys.platform == "darwin":
        cp = subprocess.run(["cp", "-c", str(src), str(dst)], capture_output=True, text=True)
        if cp.returncode == 0:
            return "apfs-cow"
    shutil.copyfile(src, dst)
    return "copyfile"


def build_apfs_cow_overlay_pack(
    stock_dir: Path,
    sidecar_path: Path,
    dst_dir: Path,
    *,
    manifest_path: Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Build a zero-duplication overlay pack directory without EVER modifying `stock_dir`.

    - Aborts if `dst_dir` equals or overlaps `stock_dir`.
    - Validates EVERY tensor in `sidecar_path` is strictly `mtp.*` / `dspark.*`.
    - Symlinks ALL untouched stock shards, Engram tables, scales, tokenizer, and configs.
    - Places the read-only sidecar into `dst_dir` using APFS CoW `cp -c` (or copyfile fallback).
    - Writes a fresh `model.safetensors.index.json` in `dst_dir` remapping ONLY the exported
      draft keys to the sidecar, verifying `target_tensors_modified == 0`.
    """
    stock_abs = stock_dir.resolve()
    dst_abs = dst_dir.resolve()
    if dst_abs == stock_abs or stock_abs in dst_abs.parents or dst_abs in stock_abs.parents:
        raise TargetWeightMutationError(
            f"SAFETY ABORT: --pack-dst ({dst_abs}) must be completely separate from --stock-dir ({stock_abs})!"
        )

    stock_idx_path = stock_abs / "model.safetensors.index.json"
    if not stock_idx_path.is_file():
        raise FileNotFoundError(f"Stock index not found: {stock_idx_path}")

    mpath = manifest_path or default_manifest_path(sidecar_path)
    verify_sidecar_and_manifest(sidecar_path, mpath)

    _, side_hdr = read_safetensors_header(sidecar_path)
    draft_keys = validate_draft_only_tensors(k for k in side_hdr if k != "__metadata__")

    stock_idx = json.loads(stock_idx_path.read_text(encoding="utf-8"))
    stock_wmap: dict[str, str] = dict(stock_idx["weight_map"])

    # Verify zero non-draft keys are touched
    new_wmap = dict(stock_wmap)
    for k in draft_keys:
        new_wmap[k] = sidecar_path.name

    non_draft_changed = [
        k
        for k in set(stock_wmap) | set(new_wmap)
        if not is_draft_only_tensor(k) and stock_wmap.get(k) != new_wmap.get(k)
    ]
    if non_draft_changed:
        raise TargetWeightMutationError(f"Non-draft keys unexpectedly changed: {non_draft_changed}")

    skip_entries = {"model.safetensors.index.json", sidecar_path.name, mpath.name}
    stock_entries = sorted(
        e for e in os.listdir(stock_abs) if e not in skip_entries and not e.startswith(".")
    )

    plan = {
        "stock_dir": str(stock_abs),
        "dst_dir": str(dst_abs),
        "sidecar_file": sidecar_path.name,
        "symlinked_stock_entries": len(stock_entries),
        "draft_keys_mapped": len(draft_keys),
        "target_tensors_modified": 0,
        "dry_run": dry_run,
    }
    if dry_run:
        return plan

    dst_abs.mkdir(parents=True, exist_ok=True)
    for entry in stock_entries:
        dp = dst_abs / entry
        if dp.exists() or dp.is_symlink():
            dp.unlink()
        os.symlink(str(stock_abs / entry), str(dp))

    dst_sidecar = dst_abs / sidecar_path.name
    copy_mode = _apfs_cow_copy(sidecar_path, dst_sidecar)
    os.chmod(dst_sidecar, 0o444)

    dst_manifest = dst_abs / mpath.name
    _apfs_cow_copy(mpath, dst_manifest)
    os.chmod(dst_manifest, 0o444)

    new_meta = dict(stock_idx.get("metadata", {}))
    new_meta["dspark_overlay_by"] = "project-hyperion-m5/scripts/dspark_self_distill.py"
    new_meta["dspark_overlay_sidecar"] = sidecar_path.name
    new_meta["dspark_draft_tensors"] = len(draft_keys)
    new_meta["target_tensors_modified"] = 0
    new_meta["guaranteed_target_kl"] = 0.0

    idx_tmp = dst_abs / f"model.safetensors.index.json.tmp.{os.getpid()}"
    idx_tmp.write_text(
        json.dumps({"metadata": new_meta, "weight_map": dict(sorted(new_wmap.items()))}, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(idx_tmp, dst_abs / "model.safetensors.index.json")

    plan["copy_mode"] = copy_mode
    return plan


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Offline Lossless DSpark (mtp.0..2) Self-Distillation Pipeline (0.000000 Target KL)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    sub = ap.add_subparsers(dest="stage", required=True)

    # Stage 1: collect
    p_col = sub.add_parser("collect", help="Stage 1: Collect teacher top-K logprobs from live OpenAI endpoint")
    p_col.add_argument("--url", default="http://127.0.0.1:8080", help="OpenAI-compatible server base URL")
    p_col.add_argument("--corpus", type=Path, default=None, help="Input JSONL corpus (omit for built-in 4-domain corpus)")
    p_col.add_argument("--out", type=Path, required=True, help="Output teacher cache path (.jsonl.gz or .npz)")
    p_col.add_argument("--out-npz", type=Path, default=None, help="Optional companion .npz teacher cache path")
    p_col.add_argument("--model", default="", help="Model ID (auto-discovered via /v1/models if omitted)")
    p_col.add_argument("--logprobs", type=int, default=64, help="Teacher top-K logprobs per generated token")
    p_col.add_argument("--max-tokens", type=int, default=256, help="Default max_tokens per prompt")
    p_col.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature during teacher rollout")
    p_col.add_argument("--block-size", type=int, default=DSPARK_BLOCK_SIZE, help="DSpark speculative block size")
    p_col.add_argument("--stream", action="store_true", help="Use SSE streaming collection")
    p_col.add_argument("--timeout", type=float, default=120.0, help="Per-request HTTP timeout (seconds)")
    p_col.add_argument("--limit", type=int, default=0, help="Optional max number of prompts to collect (0 = all)")
    p_col.add_argument(
        "--tokenizer-json",
        type=Path,
        default=DEFAULT_TOKENIZER_DIR / "tokenizer.json",
        help="Path to model tokenizer.json for exact token ID resolution",
    )
    p_col.add_argument("--api-key", default="", help="Optional Bearer API key")

    # Stage 2: distill
    p_dis = sub.add_parser("distill", help="Stage 2: Distill ONLY mtp.0..2 DSpark draft weights on teacher cache")
    p_dis.add_argument("--cache", type=Path, required=True, help="Teacher cache path (.jsonl.gz or .npz)")
    p_dis.add_argument("--model-dir", type=Path, default=DEFAULT_STOCK_MODEL_DIR, help="Stock model directory (read-only)")
    p_dis.add_argument("--out-ckpt", type=Path, required=True, help="Output draft-only checkpoint (.npz)")
    p_dis.add_argument("--backend", choices=("auto", "mlx", "torch", "numpy"), default="auto")
    p_dis.add_argument("--kl-mode", choices=("forward", "reverse", "both"), default="forward")
    p_dis.add_argument("--kl-alpha", type=float, default=0.5, help="Forward KL weight when --kl-mode=both")
    p_dis.add_argument("--temperature", type=float, default=1.0)
    p_dis.add_argument("--lora-rank", type=int, default=16)
    p_dis.add_argument("--lora-alpha", type=float, default=16.0)
    p_dis.add_argument("--steps", type=int, default=120)
    p_dis.add_argument("--batch-size", type=int, default=64)
    p_dis.add_argument("--lr", type=float, default=3e-2)
    p_dis.add_argument("--min-lr", type=float, default=1e-3)
    p_dis.add_argument("--warmup-steps", type=int, default=10)
    p_dis.add_argument("--weight-decay", type=float, default=1e-4)
    p_dis.add_argument("--grad-clip", type=float, default=5.0)
    p_dis.add_argument("--val-ratio", type=float, default=0.2)
    p_dis.add_argument("--eval-every", type=int, default=10)
    p_dis.add_argument("--patience", type=int, default=5)
    p_dis.add_argument("--seed", type=int, default=42)

    # Stage 3: export
    p_exp = sub.add_parser("export", help="Stage 3: Export read-only sidecar safetensors + manifest + optional APFS CoW pack")
    p_exp.add_argument("--ckpt", type=Path, required=True, help="Stage 2 draft checkpoint (.npz)")
    p_exp.add_argument("--out-sidecar", type=Path, required=True, help="Output read-only sidecar .safetensors")
    p_exp.add_argument("--out-manifest", type=Path, default=None, help="Optional explicit manifest JSON path")
    p_exp.add_argument("--dtype", choices=("BF16", "F32", "F16"), default="BF16")
    p_exp.add_argument("--stock-dir", type=Path, default=DEFAULT_STOCK_MODEL_DIR, help="Stock model dir for CoW pack")
    p_exp.add_argument("--pack-dst", type=Path, default=None, help="Optional separate APFS CoW overlay pack directory")
    p_exp.add_argument("--dry-run", action="store_true", help="Plan CoW pack without creating pack directory")

    # Stage 4: verify
    p_ver = sub.add_parser("verify", help="Verify exported read-only sidecar and strict draft-only manifest")
    p_ver.add_argument("--sidecar", type=Path, required=True)
    p_ver.add_argument("--manifest", type=Path, default=None)

    return ap


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)

    if args.stage == "collect":
        tok_path = args.tokenizer_json if args.tokenizer_json and args.tokenizer_json.is_file() else None
        records, ds = collect_teacher_logprobs(
            url=args.url,
            corpus_path=args.corpus,
            out_path=args.out,
            out_npz_path=args.out_npz,
            model=args.model,
            top_k=args.logprobs,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            block_size=args.block_size,
            stream=args.stream,
            timeout=args.timeout,
            limit=args.limit,
            tokenizer_json=tok_path,
            api_key=args.api_key,
        )
        print(
            json.dumps(
                {
                    "stage": "collect",
                    "records": len(records),
                    "tokens": ds.num_tokens,
                    "top_k": ds.top_k,
                    "domains": ds.domains,
                    "out": str(args.out),
                },
                indent=2,
            )
        )
        return 0

    if args.stage == "distill":
        ds = load_teacher_cache(args.cache)
        model = DSparkDraftModel.from_model_dir(
            args.model_dir,
            lora_rank=args.lora_rank,
            lora_alpha=args.lora_alpha,
            seed=args.seed,
        )
        cfg = DistillConfig(
            backend=args.backend,
            kl_mode=args.kl_mode,
            kl_alpha=args.kl_alpha,
            temperature=args.temperature,
            lora_rank=args.lora_rank,
            lora_alpha=args.lora_alpha,
            steps=args.steps,
            batch_size=args.batch_size,
            lr=args.lr,
            min_lr=args.min_lr,
            warmup_steps=args.warmup_steps,
            weight_decay=args.weight_decay,
            grad_clip=args.grad_clip,
            val_ratio=args.val_ratio,
            eval_every=args.eval_every,
            patience=args.patience,
            seed=args.seed,
        )
        res = distill_dspark_mtp(model, ds, cfg)
        save_distill_checkpoint(res, args.out_ckpt)
        print(
            json.dumps(
                {
                    "stage": "distill",
                    "backend": res.backend,
                    "target_tensors_modified": res.target_tensors_modified,
                    "best_step": res.best_step,
                    "steps_completed": res.steps_completed,
                    "early_stopped": res.early_stopped,
                    "initial_val": res.initial_val_metrics.to_dict(),
                    "final_val": res.final_val_metrics.to_dict(),
                    "out_ckpt": str(args.out_ckpt),
                },
                indent=2,
            )
        )
        return 0

    if args.stage == "export":
        tensors, meta = load_distill_checkpoint(args.ckpt)
        manifest = export_draft_sidecar(
            tensors,
            args.out_sidecar,
            out_manifest=args.out_manifest,
            dtype=args.dtype,
            metrics=meta,
            readonly=True,
        )
        ver = verify_sidecar_and_manifest(args.out_sidecar, args.out_manifest)
        out_obj: dict[str, Any] = {
            "stage": "export",
            "verify": ver,
            "manifest_draft_tensors": manifest["draft_tensor_count"],
        }
        if args.pack_dst is not None:
            out_obj["cow_pack"] = build_apfs_cow_overlay_pack(
                args.stock_dir,
                args.out_sidecar,
                args.pack_dst,
                manifest_path=args.out_manifest,
                dry_run=args.dry_run,
            )
        print(json.dumps(out_obj, indent=2))
        return 0

    if args.stage == "verify":
        ver = verify_sidecar_and_manifest(args.sidecar, args.manifest)
        print(json.dumps(ver, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
