#!/opt/homebrew/bin/python3
"""Zero-Duplication `drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo` Overlay Pack Builder.

Builds a separate 100% lossless `mlx-serve` / `nvfp4_ds41` pack directory from:
  - Stock lossless pack (`~/models/hyperion--DeepSeek-V4.1-Flash-1214-lossless`)
  - Diablo `wo_b` sidecar (`~/models/drowzeys--keys-DeepSeekv4.1-1214-unleashed-diablo/wo_b_l10_35_1214.safetensors`)

Zero duplication and zero stock mutation:
  - Symlinks ALL 48 untouched stock shards (`model-00001..00046`, raw FP8 SSD Engram
    `model-00047/00048`), `model-engram-proj.safetensors`, `config.json`, `draft-vocab.txt`,
    tokenizer files, and assets directly from the stock lossless pack.
  - Converts `wo_b_l10_35_1214.safetensors` (52 tensors: `layers.10..35.attn.wo_b.{weight,scale}`):
      * `F8_E4M3 [5120, 8192]` -> `U32 [5120, 2048]` (`layers.{L}.attn.wo_b.weight`)
      * `F8_E8M0 [160, 256]`   -> `U8  [160, 256]`  (`layers.{L}.attn.wo_b.block_scale`)
    into `model-diablo-wob.safetensors` (~1.02 GiB logical; uses APFS CoW `cp -c` header-patch
    when header fits, falling back cleanly to streaming byte copy).
  - Generates an updated `model-mxfp8-scales.safetensors` (~220.6 MiB) replacing ONLY the 26
    `layers.10..35.attn.wo_b.scales` expanded row-scale tensors (`U8 [5120, 256]`) while copying
    all 329 other scale tensors byte-for-byte unchanged from stock.
  - Writes updated `model.safetensors.index.json` remapping ONLY the 52
    `layers.10..35.attn.wo_b.{weight,block_scale}` keys to `model-diablo-wob.safetensors`
    (mlx-serve's `sdk/weights/load.zig` resolves duplicate `.weight` carriers strictly via
    `model.safetensors.index.json`, dropping foreign copies from `model-00013..00038`).

Usage:
  # Build overlay pack + run exhaustive byte-exact --check
  python3 scripts/dsv41_1214_diablo_overlay.py

  # Custom paths
  python3 scripts/dsv41_1214_diablo_overlay.py --stock <STOCK_DIR> --diablo <WOB_SAFETENSORS> --dst <DST_DIR>

  # Dry-run inspection (no writes)
  python3 scripts/dsv41_1214_diablo_overlay.py --dry-run

  # Verify existing overlay pack byte-for-byte
  python3 scripts/dsv41_1214_diablo_overlay.py --check
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

DEFAULT_STOCK = Path.home() / "models/hyperion--DeepSeek-V4.1-Flash-1214-lossless"
DEFAULT_DIABLO = (
    Path.home()
    / "models/drowzeys--keys-DeepSeekv4.1-1214-unleashed-diablo/wo_b_l10_35_1214.safetensors"
)
DEFAULT_DST = Path.home() / "models/hyperion--DeepSeek-V4.1-Flash-1214-diablo-lossless"

DIABLO_SIDE = "model-diablo-wob.safetensors"
MXFP8_SCALES = "model-mxfp8-scales.safetensors"
INDEX_NAME = "model.safetensors.index.json"
EXPECTED_LAYERS = tuple(range(10, 36))  # layers 10..35 inclusive (26 layers)
BLOCK = 32
EXPECTED_WEIGHT_SHAPE = [5120, 8192]
EXPECTED_PACKED_SHAPE = [5120, 2048]
EXPECTED_SCALE_GRID_SHAPE = [160, 256]
EXPECTED_ROW_SCALE_SHAPE = [5120, 256]


def resolve_diablo_file(path: Path) -> Path:
    if path.is_dir():
        cand = path / "wo_b_l10_35_1214.safetensors"
        if cand.is_file():
            return cand
        raise SystemExit(f"ERROR: Could not find wo_b_l10_35_1214.safetensors inside {path}")
    if not path.is_file():
        raise SystemExit(f"ERROR: Diablo sidecar file not found: {path}")
    return path


def read_header(path: Path) -> tuple[int, dict[str, Any]]:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    return n, h


def read_tensor(path: Path, hdr_len: int, meta: dict[str, Any]) -> bytes:
    a, b = meta["data_offsets"]
    fd = os.open(str(path), os.O_RDONLY)
    try:
        if sys.platform == "darwin":
            fcntl.fcntl(fd, 48, 1)  # F_NOCACHE
        out = bytearray(b - a)
        mv = memoryview(out)
        got = 0
        while got < len(out):
            k = os.preadv(fd, [mv[got : got + (1 << 30)]], 8 + hdr_len + a + got)
            if k <= 0:
                raise RuntimeError(f"{path}: short read at offset {8 + hdr_len + a + got}")
            got += k
        return bytes(out)
    finally:
        os.close(fd)


def expand_block_scales(grid: bytes, out_dim: int, in_dim: int) -> bytes:
    gc = -(-in_dim // BLOCK)
    expected = -(-out_dim // BLOCK) * gc
    if len(grid) != expected:
        raise ValueError(f"Expected grid length {expected}, got {len(grid)}")
    return b"".join(grid[(r // BLOCK) * gc : (r // BLOCK + 1) * gc] for r in range(out_dim))


def write_safetensors(path: Path, tensors: list[tuple[str, str, list[int], bytes]]) -> int:
    hdr: dict[str, Any] = {}
    off = 0
    for k, dt, shape, data in tensors:
        hdr[k] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + len(data)]}
        off += len(data)
    hdr["__metadata__"] = {"format": "pt"}
    raw = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    raw += b" " * (-len(raw) % 8)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "wb") as f:
        f.write(struct.pack("<Q", len(raw)))
        f.write(raw)
        for _, _, _, data in tensors:
            f.write(data)
    os.replace(tmp_path, path)
    return off


def validate_diablo_header(h: dict[str, Any]) -> list[int]:
    keys = {k for k in h if k != "__metadata__"}
    expected_keys: set[str] = set()
    for lyr in EXPECTED_LAYERS:
        wk = f"layers.{lyr}.attn.wo_b.weight"
        sk = f"layers.{lyr}.attn.wo_b.scale"
        expected_keys.add(wk)
        expected_keys.add(sk)
        if wk not in h or sk not in h:
            raise SystemExit(f"ERROR: Missing expected Diablo tensor for layer {lyr}")
        w = h[wk]
        s = h[sk]
        if w["dtype"] != "F8_E4M3" or w["shape"] != EXPECTED_WEIGHT_SHAPE:
            raise SystemExit(f"ERROR: Unexpected {wk} metadata: {w}")
        if s["dtype"] != "F8_E8M0" or s["shape"] != EXPECTED_SCALE_GRID_SHAPE:
            raise SystemExit(f"ERROR: Unexpected {sk} metadata: {s}")
    extra = keys - expected_keys
    if extra:
        raise SystemExit(f"ERROR: Unexpected extra keys in Diablo sidecar: {sorted(extra)[:5]}")
    return list(EXPECTED_LAYERS)


def build_relabeled_diablo_header(orig_h: dict[str, Any]) -> dict[str, Any]:
    new_h: dict[str, Any] = {}
    for k, v in orig_h.items():
        if k == "__metadata__":
            continue
        nv = dict(v)
        if k.endswith(".weight"):
            out, cols = nv["shape"]
            if cols % 4 != 0:
                raise RuntimeError(f"{k}: cols {cols} not divisible by 4")
            nv["dtype"] = "U32"
            nv["shape"] = [out, cols // 4]
            new_h[k] = nv
        elif k.endswith(".scale"):
            nv["dtype"] = "U8"
            new_h[k[:-6] + ".block_scale"] = nv
        else:
            raise RuntimeError(f"Unexpected tensor key in Diablo sidecar: {k}")
    new_h["__metadata__"] = {"format": "pt"}
    return new_h


def write_diablo_sidecar(diablo_src: Path, dst_sidecar: Path, orig_n: int, orig_h: dict[str, Any]) -> str:
    """Create `model-diablo-wob.safetensors` preserving exact tensor bytes."""
    new_h = build_relabeled_diablo_header(orig_h)
    raw = json.dumps(new_h, separators=(",", ":")).encode("utf-8")

    if dst_sidecar.exists() or dst_sidecar.is_symlink():
        dst_sidecar.unlink()

    # Fast path: APFS CoW clone + in-place header overwrite when relabeled header fits in orig_n
    if sys.platform == "darwin" and len(raw) <= orig_n:
        tmp = dst_sidecar.with_suffix(".safetensors.tmp")
        if tmp.exists() or tmp.is_symlink():
            tmp.unlink()
        cp = subprocess.run(["cp", "-c", str(diablo_src), str(tmp)], capture_output=True, text=True)
        if cp.returncode == 0:
            padded = raw + b" " * (orig_n - len(raw))
            with open(tmp, "r+b") as f:
                f.seek(8)
                f.write(padded)
            os.replace(tmp, dst_sidecar)
            return f"apfs-cow-reheader (hdr {len(raw)} <= {orig_n}B)"
        if tmp.exists():
            tmp.unlink()

    # Fallback: write aligned header + stream-copy untouched tensor payload bytes (identical offsets!)
    raw += b" " * (-len(raw) % 8)
    tmp = dst_sidecar.with_suffix(".safetensors.tmp")
    src_fd = os.open(str(diablo_src), os.O_RDONLY)
    out_fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        if sys.platform == "darwin":
            fcntl.fcntl(src_fd, 48, 1)
            fcntl.fcntl(out_fd, 48, 1)
        os.write(out_fd, struct.pack("<Q", len(raw)) + raw)
        file_size = os.fstat(src_fd).st_size
        pos = 8 + orig_n
        buf = bytearray(64 << 20)
        mv = memoryview(buf)
        while pos < file_size:
            k = os.preadv(src_fd, [mv[: min(len(buf), file_size - pos)]], pos)
            if k <= 0:
                raise RuntimeError(f"Short read copying {diablo_src} at {pos}")
            w = 0
            while w < k:
                w += os.write(out_fd, mv[w:k])
            pos += k
    finally:
        os.close(src_fd)
        os.close(out_fd)
    os.replace(tmp, dst_sidecar)
    return f"stream-reheader (hdr {len(raw)}B)"


def build_overlay(stock_dir: Path, diablo_file: Path, dst_dir: Path, dry_run: bool) -> None:
    t0 = time.perf_counter()
    stock_abs = stock_dir.resolve()
    dst_abs = dst_dir.resolve()
    if dst_abs == stock_abs or stock_abs in dst_abs.parents or dst_abs in stock_abs.parents:
        raise SystemExit(
            f"SAFETY ABORT: --dst ({dst_abs}) must be completely separate from --stock ({stock_abs})!"
        )

    stock_index_path = stock_abs / INDEX_NAME
    stock_scales_path = stock_abs / MXFP8_SCALES
    if not stock_index_path.is_file() or not stock_scales_path.is_file():
        raise SystemExit(f"ERROR: Stock lossless pack incomplete in {stock_abs}")

    diablo_n, diablo_h = read_header(diablo_file)
    layers = validate_diablo_header(diablo_h)
    stock_idx = json.loads(stock_index_path.read_text(encoding="utf-8"))
    stock_sn, stock_sh = read_header(stock_scales_path)
    stock_wmap: dict[str, str] = stock_idx["weight_map"]

    # Validate stock has every target wo_b key
    replaced_scale_keys: set[str] = set()
    remapped_wob_keys: list[str] = []
    for lyr in layers:
        wk = f"layers.{lyr}.attn.wo_b.weight"
        bk = f"layers.{lyr}.attn.wo_b.block_scale"
        sk = f"layers.{lyr}.attn.wo_b.scales"
        if wk not in stock_wmap or bk not in stock_wmap or sk not in stock_wmap:
            raise SystemExit(f"ERROR: Stock index missing {wk}/{bk}/{sk}")
        if sk not in stock_sh:
            raise SystemExit(f"ERROR: Stock {MXFP8_SCALES} missing {sk}")
        if stock_sh[sk]["shape"] != EXPECTED_ROW_SCALE_SHAPE or stock_sh[sk]["dtype"] != "U8":
            raise SystemExit(f"ERROR: Unexpected stock {sk} metadata: {stock_sh[sk]}")
        replaced_scale_keys.add(sk)
        remapped_wob_keys.extend([wk, bk])

    # Identify all stock entries to symlink untouched
    skip_entries = {INDEX_NAME, MXFP8_SCALES, DIABLO_SIDE}
    stock_entries = sorted(e for e in os.listdir(stock_abs) if e not in skip_entries and not e.startswith("."))

    print(f"=== Hyperion Diablo Lossless Overlay Plan ({'DRY-RUN' if dry_run else 'BUILD'}) ===")
    print(f"  stock  : {stock_abs}")
    print(f"  diablo : {diablo_file} ({diablo_file.stat().st_size / (1024**3):.2f} GiB, {len(layers)*2} tensors)")
    print(f"  dst    : {dst_dir}")
    print(f"  action : symlink {len(stock_entries)} untouched entries (all 48 shards + engram-proj + config/tokenizer)")
    print(f"           write {DIABLO_SIDE} (52 relabeled tensors: layers {layers[0]}..{layers[-1]} attn.wo_b)")
    print(f"           write {MXFP8_SCALES} ({len(stock_sh) - 1} tensors: replace 26 wo_b.scales, keep {len(stock_sh) - 1 - 26} stock)")
    print(f"           write {INDEX_NAME} (remap 52 keys -> {DIABLO_SIDE}; {len(stock_wmap)} total keys)")

    if dry_run:
        print("DRY-RUN complete (zero files written).")
        return

    dst_dir.mkdir(parents=True, exist_ok=True)

    # 1. Symlink ALL untouched stock entries
    for entry in stock_entries:
        src_entry = stock_abs / entry
        dst_entry = dst_dir / entry
        if dst_entry.exists() or dst_entry.is_symlink():
            dst_entry.unlink()
        os.symlink(str(src_entry), str(dst_entry))
    print(f"  [1/4] Symlinked {len(stock_entries)} untouched stock entries -> {dst_dir}", flush=True)

    # 2. Write model-diablo-wob.safetensors
    wob_mode = write_diablo_sidecar(diablo_file, dst_dir / DIABLO_SIDE, diablo_n, diablo_h)
    print(f"  [2/4] Created {DIABLO_SIDE} via {wob_mode}", flush=True)

    # 3. Build updated model-mxfp8-scales.safetensors (replace ONLY 26 layers.10..35.attn.wo_b.scales)
    expanded_diablo_scales: dict[str, bytes] = {}
    for lyr in layers:
        grid = read_tensor(diablo_file, diablo_n, diablo_h[f"layers.{lyr}.attn.wo_b.scale"])
        expanded_diablo_scales[f"layers.{lyr}.attn.wo_b.scales"] = expand_block_scales(
            grid, EXPECTED_WEIGHT_SHAPE[0], EXPECTED_WEIGHT_SHAPE[1]
        )

    scale_tensors: list[tuple[str, str, list[int], bytes]] = []
    n_replaced = 0
    n_kept = 0
    for k, meta in sorted(stock_sh.items()):
        if k == "__metadata__":
            continue
        if k in expanded_diablo_scales:
            scale_tensors.append((k, "U8", list(EXPECTED_ROW_SCALE_SHAPE), expanded_diablo_scales[k]))
            n_replaced += 1
        else:
            raw_bytes = read_tensor(stock_scales_path, stock_sn, meta)
            scale_tensors.append((k, meta["dtype"], list(meta["shape"]), raw_bytes))
            n_kept += 1

    scales_bytes = write_safetensors(dst_dir / MXFP8_SCALES, scale_tensors)
    print(
        f"  [3/4] Wrote {MXFP8_SCALES}: {n_replaced} Diablo wo_b.scales + {n_kept} untouched stock scales "
        f"({scales_bytes / (1024**2):.2f} MiB)",
        flush=True,
    )

    # 4. Write updated model.safetensors.index.json
    new_wmap = dict(stock_wmap)
    for k in remapped_wob_keys:
        new_wmap[k] = DIABLO_SIDE
    new_meta = dict(stock_idx.get("metadata", {}))
    new_meta["overlay_by"] = "project-hyperion-m5/scripts/dsv41_1214_diablo_overlay.py"
    new_meta["overlay_source"] = "drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo"
    new_meta["overlay_sidecar"] = DIABLO_SIDE
    new_meta["overlay_layers"] = f"{layers[0]}..{layers[-1]}"
    new_meta["overlay_tensors"] = len(remapped_wob_keys)

    idx_tmp = (dst_dir / INDEX_NAME).with_suffix(".json.tmp")
    with open(idx_tmp, "w", encoding="utf-8") as f:
        json.dump({"metadata": new_meta, "weight_map": dict(sorted(new_wmap.items()))}, f, indent=2)
    os.replace(idx_tmp, dst_dir / INDEX_NAME)
    print(
        f"  [4/4] Wrote {INDEX_NAME} ({len(new_wmap)} keys, 52 remapped -> {DIABLO_SIDE}) "
        f"in {time.perf_counter() - t0:.2f}s",
        flush=True,
    )


def check_overlay(stock_dir: Path, diablo_file: Path, dst_dir: Path) -> None:
    t0 = time.perf_counter()
    stock_abs = stock_dir.resolve()
    dst_abs = dst_dir.resolve()
    if not dst_abs.is_dir():
        raise SystemExit(f"ERROR: Overlay destination directory does not exist: {dst_abs}")

    stock_idx = json.loads((stock_abs / INDEX_NAME).read_text(encoding="utf-8"))
    dst_idx = json.loads((dst_abs / INDEX_NAME).read_text(encoding="utf-8"))
    stock_wmap: dict[str, str] = stock_idx["weight_map"]
    dst_wmap: dict[str, str] = dst_idx["weight_map"]

    diablo_n, diablo_h = read_header(diablo_file)
    layers = validate_diablo_header(diablo_h)

    dst_wob_path = dst_abs / DIABLO_SIDE
    dst_scales_path = dst_abs / MXFP8_SCALES
    stock_scales_path = stock_abs / MXFP8_SCALES

    assert dst_wob_path.is_file() and not dst_wob_path.is_symlink(), f"{DIABLO_SIDE} must be a regular file"
    assert dst_scales_path.is_file() and not dst_scales_path.is_symlink(), f"{MXFP8_SCALES} must be a regular file"

    # 1. Verify ALL untouched shards & assets are symlinks pointing to exact same realpath as stock
    skip_entries = {INDEX_NAME, MXFP8_SCALES, DIABLO_SIDE}
    expected_symlinks = sorted(e for e in os.listdir(stock_abs) if e not in skip_entries and not e.startswith("."))
    n_symlinks = 0
    for entry in expected_symlinks:
        dp = dst_abs / entry
        sp = stock_abs / entry
        assert dp.is_symlink(), f"{entry} in dst must be a symlink (zero duplication)"
        assert os.path.realpath(dp) == os.path.realpath(sp), f"{entry} symlink target mismatch!"
        n_symlinks += 1

    # Explicitly confirm Engram shards 47/48 stay off weight_map and symlink raw FP8
    for engram_shard in ("model-00047-of-00048.safetensors", "model-00048-of-00048.safetensors"):
        assert (dst_abs / engram_shard).is_symlink(), f"{engram_shard} missing symlink"
        assert engram_shard not in set(dst_wmap.values()), f"{engram_shard} must stay off GPU weight_map"

    # 2. Verify model.safetensors.index.json exact mapping
    assert set(dst_wmap.keys()) == set(stock_wmap.keys()), "weight_map key set drifted from stock!"
    remapped_set: set[str] = set()
    for lyr in layers:
        wk = f"layers.{lyr}.attn.wo_b.weight"
        bk = f"layers.{lyr}.attn.wo_b.block_scale"
        sk = f"layers.{lyr}.attn.wo_b.scales"
        assert dst_wmap[wk] == DIABLO_SIDE, f"{wk} mapped to {dst_wmap[wk]} != {DIABLO_SIDE}"
        assert dst_wmap[bk] == DIABLO_SIDE, f"{bk} mapped to {dst_wmap[bk]} != {DIABLO_SIDE}"
        assert dst_wmap[sk] == MXFP8_SCALES, f"{sk} mapped to {dst_wmap[sk]} != {MXFP8_SCALES}"
        remapped_set.add(wk)
        remapped_set.add(bk)
    for k, v in dst_wmap.items():
        if k not in remapped_set:
            assert v == stock_wmap[k], f"Untouched key {k} remapped from {stock_wmap[k]} to {v}!"
    for shard_name in set(dst_wmap.values()):
        assert (dst_abs / shard_name).exists(), f"Referenced shard missing in dst: {shard_name}"

    # 3. Exhaustive byte-for-byte check of all 52 tensors in model-diablo-wob.safetensors
    wob_n, wob_h = read_header(dst_wob_path)
    wob_keys = {k for k in wob_h if k != "__metadata__"}
    assert wob_keys == remapped_set, f"Unexpected keys in {DIABLO_SIDE}"

    dst_sn, dst_sh = read_header(dst_scales_path)
    stock_sn, stock_sh = read_header(stock_scales_path)
    assert {k for k in dst_sh if k != "__metadata__"} == {k for k in stock_sh if k != "__metadata__"}

    overlay_digest = hashlib.sha256()
    n_weights_differ_from_stock = 0
    n_scales_differ_from_stock = 0

    for lyr in layers:
        wk = f"layers.{lyr}.attn.wo_b.weight"
        sk_raw = f"layers.{lyr}.attn.wo_b.scale"
        bk = f"layers.{lyr}.attn.wo_b.block_scale"
        sk_exp = f"layers.{lyr}.attn.wo_b.scales"

        assert wob_h[wk]["dtype"] == "U32" and wob_h[wk]["shape"] == EXPECTED_PACKED_SHAPE, wob_h[wk]
        assert wob_h[bk]["dtype"] == "U8" and wob_h[bk]["shape"] == EXPECTED_SCALE_GRID_SHAPE, wob_h[bk]
        assert dst_sh[sk_exp]["dtype"] == "U8" and dst_sh[sk_exp]["shape"] == EXPECTED_ROW_SCALE_SHAPE, dst_sh[sk_exp]

        src_w_bytes = read_tensor(diablo_file, diablo_n, diablo_h[wk])
        dst_w_bytes = read_tensor(dst_wob_path, wob_n, wob_h[wk])
        assert dst_w_bytes == src_w_bytes, f"BYTE MISMATCH in grafted {wk}!"
        overlay_digest.update(dst_w_bytes)

        src_s_grid = read_tensor(diablo_file, diablo_n, diablo_h[sk_raw])
        dst_b_grid = read_tensor(dst_wob_path, wob_n, wob_h[bk])
        assert dst_b_grid == src_s_grid, f"BYTE MISMATCH in grafted {bk}!"

        expected_row_scales = expand_block_scales(src_s_grid, EXPECTED_WEIGHT_SHAPE[0], EXPECTED_WEIGHT_SHAPE[1])
        dst_row_scales = read_tensor(dst_scales_path, dst_sn, dst_sh[sk_exp])
        assert dst_row_scales == expected_row_scales, f"BYTE MISMATCH in expanded {sk_exp}!"
        overlay_digest.update(dst_row_scales)

        # Verify grafted weight genuinely differs from stock shard (non-trivial overlay check)
        stock_shard_path = stock_abs / stock_wmap[wk]
        ssn, ssh = read_header(stock_shard_path)
        stock_w_bytes = read_tensor(stock_shard_path, ssn, ssh[wk])
        if dst_w_bytes != stock_w_bytes:
            n_weights_differ_from_stock += 1
        stock_row_scales = read_tensor(stock_scales_path, stock_sn, stock_sh[sk_exp])
        if dst_row_scales != stock_row_scales:
            n_scales_differ_from_stock += 1

    assert n_weights_differ_from_stock == len(layers), (
        f"Expected all {len(layers)} Diablo weights to differ from stock, only {n_weights_differ_from_stock} differed!"
    )

    # 4. Exhaustive byte-for-byte check of ALL 329 untouched scale tensors in model-mxfp8-scales.safetensors
    replaced_scales = {f"layers.{lyr}.attn.wo_b.scales" for lyr in layers}
    n_untouched_scales = 0
    for k, meta in stock_sh.items():
        if k == "__metadata__" or k in replaced_scales:
            continue
        assert dst_sh[k]["dtype"] == meta["dtype"] and dst_sh[k]["shape"] == meta["shape"]
        a_bytes = read_tensor(stock_scales_path, stock_sn, meta)
        b_bytes = read_tensor(dst_scales_path, dst_sn, dst_sh[k])
        assert a_bytes == b_bytes, f"UNTOUCHED SCALE CORRUPTED: {k}!"
        n_untouched_scales += 1

    dt_s = time.perf_counter() - t0
    print(
        f"CHECK PASS ({dt_s:.2f}s): "
        f"26/26 Diablo wo_b weights & block_scales byte-identical to sidecar (26/26 differ vs stock; "
        f"{n_scales_differ_from_stock}/26 expanded row-scales differ vs stock), "
        f"26/26 expanded row-scales exact, {n_untouched_scales}/{n_untouched_scales} untouched stock scales exact, "
        f"{n_symlinks} untouched stock shards/assets symlinked (0 stock mutations), "
        f"index {len(dst_wmap)} keys verified, overlay_sha256={overlay_digest.hexdigest()[:16]}."
    )


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Zero-Duplication drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo Overlay Pack Builder",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--stock", type=Path, default=DEFAULT_STOCK, help="Stock lossless DeepSeek-V4.1-Flash-1214 pack directory")
    ap.add_argument("--diablo", type=Path, default=DEFAULT_DIABLO, help="Path to wo_b_l10_35_1214.safetensors (or its directory)")
    ap.add_argument("--dst", type=Path, default=DEFAULT_DST, help="Output Diablo lossless overlay pack directory")
    ap.add_argument("--check", action="store_true", help="Only verify existing overlay pack byte-for-byte against stock + Diablo sidecar")
    ap.add_argument("--dry-run", action="store_true", help="Validate inputs and print plan without writing any files")
    return ap


def main() -> int:
    ap = build_parser()
    args = ap.parse_args()
    diablo_file = resolve_diablo_file(args.diablo)
    if args.dry_run:
        build_overlay(args.stock, diablo_file, args.dst, dry_run=True)
        return 0
    if not args.check:
        build_overlay(args.stock, diablo_file, args.dst, dry_run=False)
    check_overlay(args.stock, diablo_file, args.dst)
    return 0


if __name__ == "__main__":
    sys.exit(main())
