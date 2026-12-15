#!/usr/bin/env python3
"""Convert official deepseek-ai/DeepSeek-V4.1-Flash-1214 into a 100% lossless
mlx-serve / nvfp4_ds41 pack with untouched FP8 Engram tables streamed from NVMe.

Zero re-quantization anywhere:
  - Routed experts & DSpark MTP experts: exact official MXFP4 E2M1 bytes + E8M0
    per-32 scales, header-relabeled to MLX U32 [out, in/8] + .scales (U8).
  - Trunk / attention / shared-expert / indexer FP8 linears: exact official
    F8_E4M3 bytes header-relabeled to U32 [out, in/4] + .block_scale (U8), with
    32x32 E8M0 block grids expanded losslessly to per-row [out, in/32] in
    `model-mxfp8-scales.safetensors`.
  - Engram tables (layers 1 & 14, 188.83 GiB FP8): symlinked UNTOUCHED
    (`model-00047/48`) and declared via `config.json` `omlx_deepseek_v41.engram_tables`
    so `engram.zig:openRawTable()` streams them directly from SSD with 0 GiB GPU
    wired memory and 0.000000 quantization loss.
  - BF16 / FP32 tensors (embeddings, LM head, vision tower, norms, routers, mHC):
    byte-identical (pure-BF16 shards are direct symlinks).

Usage:
  python3 dsv41_1214_lossless_pack.py SRC_DIR DST_DIR [--workers 8]
  python3 dsv41_1214_lossless_pack.py SRC_DIR DST_DIR --check
"""
from __future__ import annotations

import argparse
import concurrent.futures
import fcntl
import json
import os
import random
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

SIDE = "model-mxfp8-scales.safetensors"
ENGRAM_PROJ_SIDE = "model-engram-proj.safetensors"
DRAFT_VOCAB = "draft-vocab.txt"
DEFAULT_DRAFT_VOCAB_SRC = (
    Path.home()
    / "tools/CommunityServe-plugins/plugins/nvfp4_ds41/scripts/dsv41_draft_vocab.txt"
)
BLOCK = 32
DTYPE_BYTES = {
    "F8_E4M3": 1,
    "F8_E8M0": 1,
    "U8": 1,
    "I8": 1,
    "U32": 4,
    "F32": 4,
    "BF16": 2,
    "F16": 2,
    "I32": 4,
    "I64": 8,
}


def read_header(path: str) -> tuple[int, dict]:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    return n, h


def nbytes(t: dict) -> int:
    n = DTYPE_BYTES[t["dtype"]]
    for d in t["shape"]:
        n *= d
    return n


def read_tensor(path: str, n: int, t: dict) -> bytes:
    a, b = t["data_offsets"]
    fd = os.open(path, os.O_RDONLY)
    try:
        if sys.platform == "darwin":
            fcntl.fcntl(fd, 48, 1)  # F_NOCACHE
        out = bytearray(b - a)
        mv = memoryview(out)
        got = 0
        while got < len(out):
            k = os.preadv(fd, [mv[got : got + (1 << 30)]], 8 + n + a + got)
            if k <= 0:
                raise RuntimeError(f"{path}: short read at offset {8 + n + a + got}")
            got += k
        return bytes(out)
    finally:
        os.close(fd)


def expand_block_scales(grid: bytes, out: int, inn: int) -> bytes:
    gc = -(-inn // BLOCK)
    return b"".join(grid[(r // BLOCK) * gc : (r // BLOCK + 1) * gc] for r in range(out))


def has_engram_embed(h: dict) -> bool:
    return any(".engram.embed." in k for k in h if k != "__metadata__")


def plan_shard(h: dict) -> tuple[dict, list[tuple[str, int, int, str]], bool]:
    meta = h.get("__metadata__")
    t = {k: v for k, v in h.items() if k != "__metadata__"}
    if has_engram_embed(h):
        # Handled separately: symlink raw shard untouched + extract tiny non-embed GPU tensors into ENGRAM_PROJ_SIDE
        return h, [], False
    new: dict = {}
    side: list[tuple[str, int, int, str]] = []
    changed = False
    for k, v in t.items():
        v = dict(v)
        if k.endswith(".scale") and k[:-6] + ".weight" in t and ".engram.embed." not in k:
            base = k[:-6]
            w = t[base + ".weight"]
            if w["dtype"] == "F8_E4M3":
                out, inn = w["shape"]
                if v["dtype"] != "F8_E8M0" or v["shape"] != [-(-out // BLOCK), -(-inn // BLOCK)] or inn % BLOCK:
                    raise RuntimeError(f"{k}: unexpected FP8 scale grid {v} for weight {w}")
                v["dtype"] = "U8"
                new[base + ".block_scale"] = v
                side.append((base, out, inn, base + ".block_scale"))
                changed = True
                continue
            if w["dtype"] in ("I8", "U8"):
                out, half = w["shape"]
                if v["dtype"] != "F8_E8M0" or v["shape"] != [out, half * 2 // BLOCK] or (half * 2) % BLOCK:
                    raise RuntimeError(f"{k}: unexpected FP4 scale {v} for weight {w}")
                v["dtype"] = "U8"
                new[base + ".scales"] = v
                changed = True
                continue
            raise RuntimeError(f"{k}: unsupported scale beside {w['dtype']}")
        if k.endswith(".weight") and k[:-7] + ".scale" in t and ".engram.embed." not in k:
            out, cols = v["shape"]
            if v["dtype"] in ("F8_E4M3", "I8", "U8"):
                if cols % 4:
                    raise RuntimeError(f"{k}: cols {cols} not multiple of 4")
                v["dtype"] = "U32"
                v["shape"] = [out, cols // 4]
                changed = True
                new[k] = v
                continue
        if v["dtype"] in ("F8_E4M3", "F8_E8M0"):
            v["dtype"] = "U8"
            changed = True
        new[k] = v
    if meta is not None:
        new["__metadata__"] = meta
    return new, side, changed


def write_safetensors_side(path: str, tensors: list[tuple[str, str, list[int], bytes]]) -> int:
    """Write a side safetensors file from [(name, dtype, shape, raw_bytes), ...]."""
    hdr: dict = {}
    off = 0
    for k, dt, shape, data in tensors:
        hdr[k] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + len(data)]}
        off += len(data)
    hdr["__metadata__"] = {"format": "pt"}
    raw = json.dumps(hdr, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(raw)))
        f.write(raw)
        for _, _, _, data in tensors:
            f.write(data)
    return off


def process_shard(
    job: tuple[str, str, str],
) -> tuple[
    str,
    dict[str, str],
    list[tuple[str, str, list[int], bytes]],
    list[tuple[str, str, list[int], bytes]],
    int,
    str,
]:
    name, sp, dp = job
    n, h = read_header(sp)
    if has_engram_embed(h):
        # Symlink the 94.56 GiB raw FP8 Engram shard 100% untouched for engram.zig:openRawTable().
        # Extract ONLY the tiny non-embed GPU tensors (engram.q_weight, k_weight, wkv) into ENGRAM_PROJ_SIDE.
        if os.path.lexists(dp):
            os.remove(dp)
        os.symlink(sp, dp)
        t = {k: v for k, v in h.items() if k != "__metadata__" and ".engram.embed." not in k}
        engram_proj: list[tuple[str, str, list[int], bytes]] = []
        side_tensors: list[tuple[str, str, list[int], bytes]] = []
        for k, v in sorted(t.items()):
            data = read_tensor(sp, n, v)
            if k.endswith(".scale") and k[:-6] + ".weight" in t:
                base = k[:-6]
                w = t[base + ".weight"]
                if w["dtype"] != "F8_E4M3":
                    raise RuntimeError(f"{k}: unexpected engram proj scale beside {w['dtype']}")
                out, inn = w["shape"]
                if v["dtype"] != "F8_E8M0" or v["shape"] != [-(-out // BLOCK), -(-inn // BLOCK)] or inn % BLOCK:
                    raise RuntimeError(f"{k}: unexpected FP8 scale grid {v} for {w}")
                engram_proj.append((base + ".block_scale", "U8", list(v["shape"]), data))
                side_tensors.append((base + ".scales", "U8", [out, inn // BLOCK], expand_block_scales(data, out, inn)))
            elif k.endswith(".weight") and k[:-7] + ".scale" in t:
                out, cols = v["shape"]
                if v["dtype"] != "F8_E4M3" or cols % 4:
                    raise RuntimeError(f"{k}: unexpected engram proj weight {v}")
                engram_proj.append((k, "U32", [out, cols // 4], data))
            else:
                dt = "U8" if v["dtype"] in ("F8_E4M3", "F8_E8M0") else v["dtype"]
                engram_proj.append((k, dt, list(v["shape"]), data))
        return (
            name,
            {},
            side_tensors,
            engram_proj,
            0,
            f"engram-symlink (raw FP8 untouched) + extracted {len(engram_proj)} GPU proj tensors",
        )

    new, side, changed = plan_shard(h)
    side_tensors = []
    for base, out, inn, _ in side:
        grid = read_tensor(sp, n, h[base + ".scale"])
        side_tensors.append((base + ".scales", "U8", [out, inn // BLOCK], expand_block_scales(grid, out, inn)))

    if os.path.lexists(dp):
        os.remove(dp)

    if not changed:
        os.symlink(sp, dp)
        mode = "symlink"
    else:
        raw = json.dumps(new, separators=(",", ":")).encode()
        if len(raw) <= n:
            # Fits in existing header padding -> zero-copy APFS clone!
            subprocess.run(["cp", "-c", sp, dp], check=True)
            raw += b" " * (n - len(raw))
            with open(dp, "r+b") as f:
                f.seek(8)
                f.write(raw)
            mode = "apfs-clone+header"
        else:
            # Rewrite header + stream-copy untouched exact tensor bytes (offsets preserved in order)
            raw += b" " * (-len(raw) % 8)
            src_fd = os.open(sp, os.O_RDONLY)
            out_fd = os.open(dp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
            try:
                if sys.platform == "darwin":
                    fcntl.fcntl(src_fd, 48, 1)
                    fcntl.fcntl(out_fd, 48, 1)
                os.write(out_fd, struct.pack("<Q", len(raw)) + raw)
                file_size = os.fstat(src_fd).st_size
                pos = 8 + n
                buf = bytearray(64 << 20)
                mv = memoryview(buf)
                while pos < file_size:
                    k = os.preadv(src_fd, [mv[: min(len(buf), file_size - pos)]], pos)
                    if k <= 0:
                        raise RuntimeError(f"{sp}: short read during copy at {pos}")
                    w = 0
                    while w < k:
                        w += os.write(out_fd, mv[w:k])
                    pos += k
            finally:
                os.close(src_fd)
                os.close(out_fd)
            mode = "stream-reheader"

    wmap: dict[str, str] = {}
    tot = 0
    for k, v in new.items():
        if k == "__metadata__":
            continue
        wmap[k] = name
        tot += nbytes(v)
    return name, wmap, side_tensors, [], tot, f"{mode} ({len(side)} fp8 grids)"


def convert(src: str, dst: str, draft_vocab_src: Path, workers: int) -> None:
    t0 = time.time()
    os.makedirs(dst, exist_ok=True)
    idx = json.load(open(os.path.join(src, "model.safetensors.index.json")))
    shards = sorted(set(idx["weight_map"].values()))
    for name in shards:
        if not os.path.exists(os.path.join(src, name)):
            raise SystemExit(f"Missing shard in {src}: {name}")

    # Discover Engram shard mapping from official index
    engram_tables: dict[str, dict[str, str]] = {}
    for layer in (1, 14):
        wk = f"layers.{layer}.engram.embed.weight"
        sk = f"layers.{layer}.engram.embed.scale"
        wf = idx["weight_map"].get(wk)
        sf = idx["weight_map"].get(sk)
        if wf and sf:
            if wf != sf:
                raise SystemExit(f"Engram layer {layer} weight/scale split across {wf} vs {sf}")
            engram_tables[f"language_model.layers.{layer}.engram.embed"] = {
                "weight_file": wf,
                "weight_key": wk,
                "scale_file": sf,
                "scale_key": sk,
            }

    jobs = [(name, os.path.join(src, name), os.path.join(dst, name)) for name in shards]
    weight_map: dict[str, str] = {}
    all_side: list[tuple[str, str, list[int], bytes]] = []
    all_engram_proj: list[tuple[str, str, list[int], bytes]] = []
    total_bytes = 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for name, wmap, sides, eprojs, tot, note in ex.map(process_shard, jobs):
            weight_map.update(wmap)
            all_side.extend(sides)
            all_engram_proj.extend(eprojs)
            total_bytes += tot
            print(f"  {name}: {note}", flush=True)

    all_side.sort(key=lambda x: x[0])
    side_bytes = write_safetensors_side(os.path.join(dst, SIDE), all_side)
    for k, _, _, _ in all_side:
        weight_map[k] = SIDE
    total_bytes += side_bytes
    print(f"  {SIDE}: {len(all_side)} row-scale tensors ({side_bytes / (1024**2):.2f} MiB)", flush=True)

    if all_engram_proj:
        all_engram_proj.sort(key=lambda x: x[0])
        ep_bytes = write_safetensors_side(os.path.join(dst, ENGRAM_PROJ_SIDE), all_engram_proj)
        for k, _, _, _ in all_engram_proj:
            weight_map[k] = ENGRAM_PROJ_SIDE
        total_bytes += ep_bytes
        print(f"  {ENGRAM_PROJ_SIDE}: {len(all_engram_proj)} GPU engram proj tensors ({ep_bytes / (1024**2):.2f} MiB)", flush=True)

    meta = dict(idx.get("metadata", {}))
    meta["total_size"] = total_bytes
    meta["converted_by"] = "project-hyperion-m5/scripts/dsv41_1214_lossless_pack.py"
    with open(os.path.join(dst, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": meta, "weight_map": dict(sorted(weight_map.items()))}, f, indent=2)

    # Write config.json with omlx_deepseek_v41.engram_tables for untouched SSD FP8 Engram streaming
    cfg = json.load(open(os.path.join(src, "config.json")))
    cfg["omlx_deepseek_v41"] = {"engram_tables": engram_tables}
    cfg["bonelli_lossless_pack"] = {
        "source": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
        "experts": "mxfp4_exact",
        "trunk": "mxfp8_exact",
        "engram": "fp8_exact_ssd",
    }
    with open(os.path.join(dst, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    # Draft vocab for DSpark
    dv = os.path.join(dst, DRAFT_VOCAB)
    if os.path.lexists(dv):
        os.remove(dv)
    if draft_vocab_src.is_file():
        shutil.copyfile(draft_vocab_src, dv)
        print(f"  {DRAFT_VOCAB}: {len(open(dv).read().split())} ids", flush=True)
    else:
        print(f"  WARNING: draft vocab source not found at {draft_vocab_src}", file=sys.stderr)

    # Symlink remaining assets (tokenizer, chat_template.jinja, encoding/, LICENSE, etc.)
    skip = set(shards) | {"model.safetensors.index.json", "config.json", SIDE, ENGRAM_PROJ_SIDE, DRAFT_VOCAB}
    for entry in os.listdir(src):
        if entry in skip or entry.startswith("."):
            continue
        dp = os.path.join(dst, entry)
        if os.path.lexists(dp):
            os.remove(dp)
        os.symlink(os.path.join(src, entry), dp)

    print(f"Conversion finished in {time.time() - t0:.1f}s -> {dst}", flush=True)


def check(src: str, dst: str) -> None:
    idx = json.load(open(os.path.join(dst, "model.safetensors.index.json")))
    sidx = json.load(open(os.path.join(src, "model.safetensors.index.json")))
    cfg = json.load(open(os.path.join(dst, "config.json")))
    sn, sh = read_header(os.path.join(dst, SIDE))
    ep_path = os.path.join(dst, ENGRAM_PROJ_SIDE)
    en, eh = read_header(ep_path) if os.path.exists(ep_path) else (0, {})
    rng = random.Random(1234)
    n_fp8 = n_fp4 = n_engram = n_checked_bytes = 0

    for name in sorted(set(sidx["weight_map"].values())):
        sp = os.path.join(src, name)
        dp = os.path.join(dst, name)
        on, oh = read_header(sp)
        nn, nh = read_header(dp)
        if has_engram_embed(oh):
            assert os.path.realpath(dp) == os.path.realpath(sp), f"{name}: Engram shard must symlink raw official FP8"
            for k, v in oh.items():
                if k == "__metadata__":
                    continue
                if ".engram.embed." in k:
                    assert k not in idx["weight_map"], f"{k}: Engram embed key should stay off GPU resident index"
                    continue
                if k.endswith(".scale") and k[:-6] + ".weight" in oh:
                    base = k[:-6]
                    assert idx["weight_map"].get(base + ".block_scale") == ENGRAM_PROJ_SIDE
                    assert idx["weight_map"].get(base + ".scales") == SIDE
                    out, inn = oh[base + ".weight"]["shape"]
                    grid = read_tensor(sp, on, v)
                    assert read_tensor(ep_path, en, eh[base + ".block_scale"]) == grid
                    rows = read_tensor(os.path.join(dst, SIDE), sn, sh[base + ".scales"])
                    gc = -(-inn // BLOCK)
                    assert sh[base + ".scales"]["shape"] == [out, gc]
                    for r in range(out):
                        if rows[r * gc : (r + 1) * gc] != grid[(r // BLOCK) * gc : (r // BLOCK + 1) * gc]:
                            raise SystemExit(f"{base}.scales row {r} mismatch!")
                    n_fp8 += 1
                    n_checked_bytes += 1
                else:
                    assert idx["weight_map"].get(k) == ENGRAM_PROJ_SIDE, f"{k} missing from {ENGRAM_PROJ_SIDE}"
                    assert read_tensor(ep_path, en, eh[k]) == read_tensor(sp, on, v), f"BYTE MISMATCH in {k}!"
                    n_checked_bytes += 1
            n_engram += 1
            continue

        for k, v in oh.items():
            if k == "__metadata__":
                continue
            if k.endswith(".scale") and k[:-6] + ".weight" in oh:
                base = k[:-6]
                if oh[base + ".weight"]["dtype"] == "F8_E4M3":
                    assert base + ".block_scale" in nh, f"{base}.block_scale missing in {name}"
                    assert nh[base + ".block_scale"]["data_offsets"] == v["data_offsets"]
                    out, inn = oh[base + ".weight"]["shape"]
                    grid = read_tensor(sp, on, v)
                    rows = read_tensor(os.path.join(dst, SIDE), sn, sh[base + ".scales"])
                    gc = -(-inn // BLOCK)
                    assert sh[base + ".scales"]["shape"] == [out, gc]
                    for r in range(out):
                        if rows[r * gc : (r + 1) * gc] != grid[(r // BLOCK) * gc : (r // BLOCK + 1) * gc]:
                            raise SystemExit(f"{base}.scales row {r} mismatch!")
                    n_fp8 += 1
                else:
                    assert base + ".scales" in nh and nh[base + ".scales"]["dtype"] == "U8"
                    assert nh[base + ".scales"]["data_offsets"] == v["data_offsets"]
                    n_fp4 += 1
                continue
            assert k in nh, f"{k} missing in {name}"
            assert nh[k]["data_offsets"] == v["data_offsets"], f"{k} data_offsets shifted in {name}"
            assert nbytes(nh[k]) == nbytes(v), f"{k} byte size changed in {name}"
            assert idx["weight_map"].get(k) == name, f"{k} missing from index"

        # Spot-check exact byte equality across 4 random tensors per shard
        sample_keys = [k for k in oh if k != "__metadata__" and k in nh]
        for k in rng.sample(sample_keys, min(4, len(sample_keys))):
            if read_tensor(sp, on, oh[k]) != read_tensor(dp, nn, nh[k]):
                raise SystemExit(f"BYTE MISMATCH in {name}:{k}!")
            n_checked_bytes += 1

    et = cfg.get("omlx_deepseek_v41", {}).get("engram_tables", {})
    for layer in (1, 14):
        key = f"language_model.layers.{layer}.engram.embed"
        assert key in et, f"{key} missing from config.json omlx_deepseek_v41.engram_tables"

    print(
        f"CHECK PASS: {n_fp8} FP8 grids expanded exact, {n_fp4} MXFP4 scales relabeled exact, "
        f"{n_engram} raw FP8 Engram shards symlinked untouched, {n_checked_bytes} byte spot-checks 100% identical."
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("src", help="Official deepseek-ai/DeepSeek-V4.1-Flash-1214 directory")
    ap.add_argument("dst", help="Output lossless mlx-serve / nvfp4_ds41 pack directory")
    ap.add_argument("--check", action="store_true", help="Only verify existing DST against SRC")
    ap.add_argument("--workers", type=int, default=8, help="Parallel shard workers (default 8)")
    ap.add_argument("--draft-vocab", type=Path, default=DEFAULT_DRAFT_VOCAB_SRC)
    args = ap.parse_args()
    if not args.check:
        convert(args.src, args.dst, args.draft_vocab, args.workers)
    check(args.src, args.dst)


if __name__ == "__main__":
    main()
