#!/usr/bin/env python3
"""Convert a HuggingFace/PEFT/Unsloth Qwen4 LoRA safetensors directory into a native tintero Qwen4 GGUF LoRA.

Pure Python stdlib (no numpy/torch/safetensors dependency).
Handles both full-attention (q/k/v/o) and linear_attn/DeltaNet (in_proj_qkv, in_proj_z, out_proj)
adapters, automatically block-diagonally merging in_proj_qkv + in_proj_z into blk.{L}.attn_qkv_gate.weight
when the base GGUF uses merged attn_qkv_gate tensors (standard Qwen4-35B-A3B GGUF layout).
"""
from __future__ import annotations

import argparse
import array
import json
import math
import os
import re
import struct
import sys
from pathlib import Path

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_ALIGN = 32
GGUF_TYPE_STRING = 8
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1

_LAYER_PROJ_RE = re.compile(
    r"(?:^|\.)layers\.(\d+)\.(self_attn|linear_attn|(?:mlp\.)?shared_expert|mlp)\.([a-zA-Z0-9_]+)\.lora_([AB])(?:\.default)?\.weight$"
)

_DIRECT_MAP = {
    ("self_attn", "q_proj"): "attn_q.weight",
    ("self_attn", "k_proj"): "attn_k.weight",
    ("self_attn", "v_proj"): "attn_v.weight",
    ("self_attn", "o_proj"): "attn_output.weight",
    ("linear_attn", "out_proj"): "ssm_out.weight",
    ("mlp", "gate_proj"): "ffn_gate_shexp.weight",
    ("mlp", "up_proj"): "ffn_up_shexp.weight",
    ("mlp", "down_proj"): "ffn_down_shexp.weight",
    ("shared_expert", "gate_proj"): "ffn_gate_shexp.weight",
    ("shared_expert", "up_proj"): "ffn_up_shexp.weight",
    ("shared_expert", "down_proj"): "ffn_down_shexp.weight",
}


def read_safetensors(path: Path) -> tuple[dict, bytes]:
    raw = path.read_bytes()
    hdr_len = struct.unpack_from("<Q", raw, 0)[0]
    hdr = json.loads(raw[8 : 8 + hdr_len].decode("utf-8"))
    return hdr, raw[8 + hdr_len :]


def decode_tensor_f32(entry: dict, payload: bytes) -> array.array:
    dtype = entry["dtype"]
    s0, s1 = entry["data_offsets"]
    chunk = memoryview(payload)[s0:s1]
    n = 1
    for d in entry["shape"]:
        n *= d
    out = array.array("f")
    if dtype == "F32":
        out.frombytes(chunk)
        if sys.byteorder != "little":
            out.byteswap()
    elif dtype == "F16":
        out = array.array("f", struct.unpack(f"<{n}e", chunk))
    elif dtype == "BF16":
        u16 = array.array("H")
        u16.frombytes(chunk)
        if sys.byteorder != "little":
            u16.byteswap()
        u32 = array.array("I", (v << 16 for v in u16))
        if sys.byteorder != "little":
            u32.byteswap()
        out.frombytes(u32.tobytes())
        if sys.byteorder != "little":
            out.byteswap()
    else:
        raise ValueError(f"Unsupported safetensors dtype: {dtype}")
    if len(out) != n:
        raise ValueError(f"Element count mismatch: expected {n}, got {len(out)}")
    return out


def encode_f32_bytes(vals: array.array, target_dtype: str) -> bytes:
    if target_dtype == "f32":
        if sys.byteorder != "little":
            tmp = array.array("f", vals)
            tmp.byteswap()
            return tmp.tobytes()
        return vals.tobytes()
    if target_dtype == "f16":
        return struct.pack(f"<{len(vals)}e", *vals)
    raise ValueError(f"Unsupported output dtype: {target_dtype}")


def scale_f32(vals: array.array, factor: float) -> array.array:
    if factor == 1.0:
        return vals
    return array.array("f", (v * factor for v in vals))


def block_diag_b(b1: array.array, n1: int, r1: int, b2: array.array, n2: int, r2: int) -> array.array:
    """Build [(n1 + n2), (r1 + r2)] block-diagonal matrix [[b1, 0], [0, b2]] in C-contiguous row-major order."""
    out = array.array("f", [0.0]) * ((n1 + n2) * (r1 + r2))
    r_tot = r1 + r2
    for row in range(n1):
        src0 = row * r1
        dst0 = row * r_tot
        out[dst0 : dst0 + r1] = b1[src0 : src0 + r1]
    for row in range(n2):
        src0 = row * r2
        dst0 = (n1 + row) * r_tot + r1
        out[dst0 : dst0 + r2] = b2[src0 : src0 + r2]
    return out


def gguf_base_has_merged_qkv_gate(gguf_path: Path) -> bool | None:
    if not gguf_path.is_file():
        return None
    def read_str(f):
        n = struct.unpack("<Q", f.read(8))[0]
        return f.read(n).decode("utf-8", errors="replace")
    def skip_val(f, t):
        sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        if t in sizes:
            f.read(sizes[t])
        elif t == 8:
            read_str(f)
        elif t == 9:
            et, ln = struct.unpack("<IQ", f.read(12))
            for _ in range(ln):
                skip_val(f, et)
    with gguf_path.open("rb") as f:
        magic, _ver, n_t, n_kv = struct.unpack("<4sIQQ", f.read(24))
        if magic != GGUF_MAGIC:
            return None
        for _ in range(n_kv):
            read_str(f)
            vt = struct.unpack("<I", f.read(4))[0]
            skip_val(f, vt)
        for _ in range(n_t):
            name = read_str(f)
            nd = struct.unpack("<I", f.read(4))[0]
            f.read(8 * nd + 12)
            if name.endswith(".attn_qkv_gate.weight"):
                return True
            if name.endswith(".attn_qkv.weight"):
                return False
    return None


def write_gguf(out_path: Path, meta: list[tuple[str, str]], tensors: list[tuple[str, tuple[int, ...], int, bytes]]) -> None:
    def pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    # Compute aligned tensor offsets relative to start of data section.
    offsets: list[int] = []
    cur = 0
    for _name, _dims, _ttype, data in tensors:
        rem = cur % GGUF_ALIGN
        if rem:
            cur += GGUF_ALIGN - rem
        offsets.append(cur)
        cur += len(data)

    header = bytearray()
    header += struct.pack("<4sIQQ", GGUF_MAGIC, GGUF_VERSION, len(tensors), len(meta))
    for k, v in meta:
        header += pack_str(k)
        header += struct.pack("<I", GGUF_TYPE_STRING)
        header += pack_str(v)
    for (name, dims, ttype, _data), off in zip(tensors, offsets):
        header += pack_str(name)
        header += struct.pack("<I", len(dims))
        for d in dims:
            header += struct.pack("<Q", d)
        header += struct.pack("<IQ", ttype, off)

    pad = (-len(header)) % GGUF_ALIGN
    if pad:
        header += b"\x00" * pad

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    with tmp.open("wb") as f:
        f.write(header)
        written = 0
        for (_name, _dims, _ttype, data), off in zip(tensors, offsets):
            if off > written:
                f.write(b"\x00" * (off - written))
                written = off
            f.write(data)
            written += len(data)
    os.replace(tmp, out_path)


def convert(src_dir: Path, out_path: Path, dtype: str = "f16", merge_qkv_gate: bool = True) -> None:
    cfg_path = src_dir / "adapter_config.json"
    st_path = src_dir / "adapter_model.safetensors"
    if not cfg_path.is_file() or not st_path.is_file():
        raise SystemExit(f"ERROR: expected adapter_config.json and adapter_model.safetensors in {src_dir}")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    default_r = int(cfg.get("r") or 16)
    default_alpha = float(cfg.get("lora_alpha") if cfg.get("lora_alpha") is not None else default_r)
    use_rslora = bool(cfg.get("use_rslora", False))
    alpha_pattern = cfg.get("alpha_pattern") or {}
    if cfg.get("use_dora"):
        raise SystemExit("ERROR: DoRA adapters are not supported")

    hdr, payload = read_safetensors(st_path)
    grouped: dict[tuple[int, str, str], dict[str, tuple[str, dict]]] = {}
    skipped: list[str] = []
    for k, entry in hdr.items():
        if k == "__metadata__":
            continue
        m = _LAYER_PROJ_RE.search(k)
        if not m:
            skipped.append(k)
            continue
        layer = int(m.group(1))
        block, proj, ab = m.group(2).split(".")[-1], m.group(3), m.group(4)
        grouped.setdefault((layer, block, proj), {})[ab] = (k, entry)

    if skipped:
        print(f"WARNING: skipped {len(skipped)} unmapped tensors (e.g. {skipped[:3]})", file=sys.stderr)

    ggml_type = GGML_TYPE_F16 if dtype == "f16" else GGML_TYPE_F32
    out_tensors: list[tuple[str, tuple[int, ...], int, bytes]] = []
    qkv_pending: dict[int, dict[str, tuple[array.array, array.array, int, int, int]]] = {}
    max_abs = 0.0

    def lora_scale(orig_key: str, r: int) -> float:
        alpha = default_alpha
        for pat, val in alpha_pattern.items():
            if pat in orig_key:
                alpha = float(val)
                break
        return alpha / (math.sqrt(r) if use_rslora else float(r))

    for (layer, block, proj), ab_map in sorted(grouped.items()):
        if "A" not in ab_map or "B" not in ab_map:
            raise SystemExit(f"ERROR: incomplete LoRA pair at layer {layer} {block}.{proj}")
        ka, ea = ab_map["A"]
        kb, eb = ab_map["B"]
        r_a, k_in = ea["shape"]
        n_out, r_b = eb["shape"]
        if r_a != r_b:
            raise SystemExit(f"ERROR: rank mismatch for {ka} ({ea['shape']}) vs {kb} ({eb['shape']})")
        a_vals = decode_tensor_f32(ea, payload)
        b_vals = scale_f32(decode_tensor_f32(eb, payload), lora_scale(ka, r_a))
        for arr in (a_vals, b_vals):
            if arr:
                ma = max(abs(min(arr)), abs(max(arr)))
                if ma > max_abs:
                    max_abs = ma

        if block == "linear_attn" and proj in ("in_proj_qkv", "in_proj_z") and merge_qkv_gate:
            qkv_pending.setdefault(layer, {})[proj] = (a_vals, b_vals, k_in, n_out, r_a)
            continue

        if block == "linear_attn" and proj == "in_proj_qkv":
            target = "attn_qkv.weight"
        elif block == "linear_attn" and proj == "in_proj_z":
            target = "attn_gate.weight"
        else:
            target = _DIRECT_MAP.get((block, proj))
            if not target:
                print(f"WARNING: ignoring unsupported target layer {layer} {block}.{proj}", file=sys.stderr)
                continue

        base = f"blk.{layer}.{target}"
        # GGUF dims are reversed from PyTorch: A [r, K] -> (K, r); B [N, r] -> (r, N).
        out_tensors.append((f"{base}.lora_a", (k_in, r_a), ggml_type, encode_f32_bytes(a_vals, dtype)))
        out_tensors.append((f"{base}.lora_b", (r_a, n_out), ggml_type, encode_f32_bytes(b_vals, dtype)))

    for layer, parts in sorted(qkv_pending.items()):
        if "in_proj_qkv" in parts and "in_proj_z" in parts:
            a1, b1, k1, n1, r1 = parts["in_proj_qkv"]
            a2, b2, k2, n2, r2 = parts["in_proj_z"]
            if k1 != k2:
                raise SystemExit(f"ERROR: in_features mismatch merging qkv+z at layer {layer}: {k1} vs {k2}")
            a_merged = array.array("f", a1)
            a_merged.extend(a2)  # [r1 + r2, K]
            b_merged = block_diag_b(b1, n1, r1, b2, n2, r2)  # [n1 + n2, r1 + r2]
            base = f"blk.{layer}.attn_qkv_gate.weight"
            out_tensors.append((f"{base}.lora_a", (k1, r1 + r2), ggml_type, encode_f32_bytes(a_merged, dtype)))
            out_tensors.append((f"{base}.lora_b", (r1 + r2, n1 + n2), ggml_type, encode_f32_bytes(b_merged, dtype)))
        elif "in_proj_qkv" in parts:
            a1, b1, k1, n1, r1 = parts["in_proj_qkv"]
            base = f"blk.{layer}.attn_qkv.weight"
            out_tensors.append((f"{base}.lora_a", (k1, r1), ggml_type, encode_f32_bytes(a1, dtype)))
            out_tensors.append((f"{base}.lora_b", (r1, n1), ggml_type, encode_f32_bytes(b1, dtype)))
        elif "in_proj_z" in parts:
            a2, b2, k2, n2, r2 = parts["in_proj_z"]
            base = f"blk.{layer}.attn_gate.weight"
            out_tensors.append((f"{base}.lora_a", (k2, r2), ggml_type, encode_f32_bytes(a2, dtype)))
            out_tensors.append((f"{base}.lora_b", (r2, n2), ggml_type, encode_f32_bytes(b2, dtype)))

    if not out_tensors:
        raise SystemExit("ERROR: no LoRA tensors converted")

    out_tensors.sort(key=lambda x: x[0])
    # Omit adapter.lora.alpha because per-tensor alpha/r scaling is baked exactly into lora_B;
    # tintero then applies the user's --lora path:scale (default 1.0) uniformly to rank-16 & merged rank-32 tensors.
    meta = [
        ("general.type", "adapter"),
        ("general.architecture", "qwen4exp"),
        ("adapter.type", "lora"),
        ("general.name", src_dir.name),
    ]
    write_gguf(out_path, meta, out_tensors)
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(
        f"Converted {len(grouped)} PEFT pairs -> {len(out_tensors) // 2} GGUF pairs "
        f"({len(out_tensors)} tensors, dtype={dtype}, merge_qkv_gate={merge_qkv_gate}, "
        f"max_abs={max_abs:.4f}, size={size_mb:.1f} MiB) -> {out_path}"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert PEFT Qwen4 LoRA safetensors to native tintero GGUF LoRA")
    ap.add_argument("src", type=Path, help="PEFT adapter directory containing adapter_config.json + adapter_model.safetensors")
    ap.add_argument("dst", type=Path, help="Output .gguf LoRA file path")
    ap.add_argument("--base-gguf", type=Path, default=None, help="Optional base model GGUF to auto-detect merged attn_qkv_gate")
    ap.add_argument("--dtype", choices=("f16", "f32"), default="f16", help="Output tensor dtype (default: f16)")
    ap.add_argument("--no-merge-qkv-gate", action="store_true", help="Keep attn_qkv and attn_gate separate")
    args = ap.parse_args()

    merge = not args.no_merge_qkv_gate
    if args.base_gguf is not None:
        detected = gguf_base_has_merged_qkv_gate(args.base_gguf)
        if detected is not None:
            merge = detected
    convert(args.src, args.dst, dtype=args.dtype, merge_qkv_gate=merge)


if __name__ == "__main__":
    main()
