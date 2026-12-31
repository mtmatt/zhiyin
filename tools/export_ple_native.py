#!/usr/bin/env python3
"""Export Zhiyin-2/2.1 Layer-0 PLE sidecar into the native interleaved-row mmap
binary format (`ZYPLE001`, RFC section 4.5).

Format `ZYPLE001` (little-endian):
  [0..128)   Fixed 128-byte header:
               magic[8]       = b"ZYPLE001"
               version        = u32 (1)
               flags          = u32 (0 = INT8 interleaved rows)
               buckets        = u32 (e.g. 262144, >= 2)
               h2             = u32 (2-gram hash heads, e.g. 4)
               h3             = u32 (3-gram hash heads, e.g. 4)
               head_dim       = u32 (16 for Tone-30M, 24 for Motif-0.1B)
               hidden_dim     = u32 (384 for Tone-30M, 768 for Motif-0.1B)
               gate_dim       = u32 (128)
               row_stride     = u32 (2 + head_dim, rounded up to 2-byte align)
               rms_norm_eps   = f32
               res_scale      = f32
               reserved       = u32 (0)
               proj_offset    = u64 (128, 64-byte aligned)
               tables_offset  = u64 (16384-byte page aligned)
               total_size     = u64 (exact file size in bytes)
               pad[48]        = zero bytes

  [proj_offset..) Projection and gate weights (read once into small RAM buffers):
               w_q    : f16[gate_dim, hidden_dim]  (row-major)
               w_k    : f16[gate_dim, ple_dim]     (row-major, ple_dim = (h2+h3)*head_dim)
               w_v    : f16[hidden_dim, ple_dim]   (row-major)
               pad    : 0..2 bytes to 4-byte alignment
               q_norm : f32[gate_dim]
               k_norm : f32[gate_dim]

  [tables_offset..total_size) Interleaved hash tables (mmap MADV_RANDOM, clean pages):
               For each head k in 0..(h2 + h3):
                 For each bucket b in 0..buckets:
                   scale : f16 (2 bytes, little-endian)
                   q     : i8[head_dim]
                   pad   : zero bytes to row_stride (0 bytes when head_dim is even)

Interleaving per-row f16 scale with INT8 values halves page faults per lookup
(from 16 pages to ~8 pages across 8 heads), while aligning `tables_offset` to
16 KiB lets `madvise(MADV_DONTNEED)` release hash pages cleanly on trim.

Usage:
  python3 tools/export_ple_native.py \\
      --in  path/to/model.ple_layer0.npz \\
      --out path/to/model.ple_layer0.zyple
"""

from __future__ import annotations

import argparse
import os
import struct
from pathlib import Path

import numpy as np

MAGIC = b"ZYPLE001"
VERSION = 1
HEADER_SIZE = 128
PAGE_ALIGN = 16384


def _align_up(value: int, align: int) -> int:
    return ((value + align - 1) // align) * align


def _load_ple_source(src: Path) -> dict[str, np.ndarray]:
    if src.is_file() and src.suffix == ".npz":
        z = np.load(src)
        return {k: z[k] for k in z.files}
    if src.is_dir():
        if (src / "ple_mmap" / "ple_meta.json").is_file():
            src = src / "ple_mmap"
        elif (src / "ple_layer0.npz").is_file():
            z = np.load(src / "ple_layer0.npz")
            return {k: z[k] for k in z.files}
    if src.is_dir() and (src / "ple_meta.json").is_file():
        import json

        meta = json.loads((src / "ple_meta.json").read_text(encoding="utf-8"))
        proj = np.load(src / "ple_proj.npz")
        buckets = int(meta["buckets"])
        h2 = int(meta["h2"])
        h3 = int(meta["h3"])
        head_dim = int(meta["head_dim"])
        ple_bits = int(meta.get("ple_bits", 8))
        if ple_bits != 8:
            raise ValueError(f"Only INT8 PLE export is supported in ZYPLE001 v1, got ple_bits={ple_bits}")
        out: dict[str, np.ndarray] = {
            "buckets": np.array(buckets, dtype=np.int64),
            "h2": np.array(h2, dtype=np.int32),
            "h3": np.array(h3, dtype=np.int32),
            "head_dim": np.array(head_dim, dtype=np.int32),
            "rms_norm_eps": np.array(float(meta.get("rms_norm_eps", 1e-6)), dtype=np.float32),
            "w_q": proj["w_q"],
            "w_k": proj["w_k"],
            "w_v": proj["w_v"],
            "q_norm": proj["q_norm"],
            "k_norm": proj["k_norm"],
            "res_scale": proj["res_scale"],
        }
        for k in range(h2 + h3):
            out[f"table_q_{k}"] = np.fromfile(src / f"table_q8_{k}.bin", dtype=np.int8).reshape(buckets, head_dim)
            out[f"table_s_{k}"] = np.fromfile(src / f"table_s_{k}.bin", dtype=np.float16).reshape(buckets)
        return out
    raise FileNotFoundError(f"Expected .ple_layer0.npz file or ple_mmap directory: {src}")


def export_ple_native(in_path: Path, out_path: Path) -> dict[str, int]:
    """Convert a `.ple_layer0.npz` (or `ple_mmap/` dir) into a `ZYPLE001` file."""
    data = _load_ple_source(in_path)

    buckets = int(np.asarray(data["buckets"]).item())
    h2 = int(np.asarray(data["h2"]).item())
    h3 = int(np.asarray(data["h3"]).item())
    head_dim = int(np.asarray(data["head_dim"]).item())
    rms_norm_eps = float(np.asarray(data["rms_norm_eps"]).item())
    res_scale = float(np.asarray(data["res_scale"]).item())

    n_heads = h2 + h3
    if buckets < 2 or n_heads < 1 or n_heads > 64 or head_dim < 1:
        raise ValueError(
            f"Invalid PLE dimensions: buckets={buckets}, h2={h2}, h3={h3}, head_dim={head_dim}"
        )

    ple_dim = n_heads * head_dim
    w_q = np.ascontiguousarray(data["w_q"], dtype="<f2")
    w_k = np.ascontiguousarray(data["w_k"], dtype="<f2")
    w_v = np.ascontiguousarray(data["w_v"], dtype="<f2")
    q_norm = np.ascontiguousarray(data["q_norm"], dtype="<f4")
    k_norm = np.ascontiguousarray(data["k_norm"], dtype="<f4")

    if w_q.ndim != 2 or w_k.ndim != 2 or w_v.ndim != 2:
        raise ValueError("w_q, w_k, w_v must be 2D matrices")
    gate_dim, hidden_dim = int(w_q.shape[0]), int(w_q.shape[1])
    if w_k.shape != (gate_dim, ple_dim):
        raise ValueError(f"w_k shape {w_k.shape} != ({gate_dim}, {ple_dim})")
    if w_v.shape != (hidden_dim, ple_dim):
        raise ValueError(f"w_v shape {w_v.shape} != ({hidden_dim}, {ple_dim})")
    if q_norm.shape != (gate_dim,) or k_norm.shape != (gate_dim,):
        raise ValueError(f"q_norm/k_norm shapes must be ({gate_dim},)")

    row_stride = _align_up(2 + head_dim, 2)
    proj_offset = HEADER_SIZE

    proj_buf = bytearray()
    proj_buf.extend(w_q.tobytes())
    proj_buf.extend(w_k.tobytes())
    proj_buf.extend(w_v.tobytes())
    while len(proj_buf) % 4 != 0:
        proj_buf.append(0)
    proj_buf.extend(q_norm.tobytes())
    proj_buf.extend(k_norm.tobytes())

    tables_offset = _align_up(proj_offset + len(proj_buf), PAGE_ALIGN)
    tables_bytes = n_heads * buckets * row_stride
    total_size = tables_offset + tables_bytes

    header_core = struct.pack(
        "<8s9IffI3Q",
        MAGIC,
        VERSION,
        0,  # flags = INT8 interleaved
        buckets,
        h2,
        h3,
        head_dim,
        hidden_dim,
        gate_dim,
        row_stride,
        rms_norm_eps,
        res_scale,
        0,  # reserved
        proj_offset,
        tables_offset,
        total_size,
    )
    assert len(header_core) == 80, f"Unexpected header_core size {len(header_core)}"
    header = header_core + b"\x00" * (HEADER_SIZE - len(header_core))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    try:
        with open(tmp_path, "wb") as f:
            f.write(header)
            f.write(proj_buf)
            pad_len = tables_offset - (proj_offset + len(proj_buf))
            if pad_len > 0:
                f.write(b"\x00" * pad_len)

            interleaved = np.zeros((buckets, row_stride), dtype=np.uint8)
            for k in range(n_heads):
                tq = np.ascontiguousarray(data[f"table_q_{k}"], dtype=np.int8)
                ts = np.ascontiguousarray(data[f"table_s_{k}"], dtype="<f2")
                if tq.shape != (buckets, head_dim):
                    raise ValueError(f"table_q_{k} shape {tq.shape} != ({buckets}, {head_dim})")
                if ts.shape != (buckets,):
                    raise ValueError(f"table_s_{k} shape {ts.shape} != ({buckets},)")
                interleaved[:, :2] = ts.view(np.uint8).reshape(buckets, 2)
                interleaved[:, 2 : 2 + head_dim] = tq.view(np.uint8)
                if row_stride > 2 + head_dim:
                    interleaved[:, 2 + head_dim :] = 0
                f.write(interleaved.tobytes())

            written = f.tell()
            if written != total_size:
                raise RuntimeError(f"Size mismatch: wrote {written}, expected {total_size}")
        os.replace(tmp_path, out_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    return {
        "buckets": buckets,
        "n_heads": n_heads,
        "head_dim": head_dim,
        "hidden_dim": hidden_dim,
        "gate_dim": gate_dim,
        "row_stride": row_stride,
        "tables_offset": tables_offset,
        "tables_bytes": tables_bytes,
        "total_size": total_size,
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Export Zhiyin-2/2.1 Layer-0 PLE sidecar to interleaved-row ZYPLE001 mmap format."
    )
    ap.add_argument(
        "--in",
        dest="in_path",
        type=Path,
        required=True,
        help="Input .ple_layer0.npz, ple_mmap dir, or MLX model dir",
    )
    ap.add_argument("--out", dest="out_path", type=Path, required=True, help="Output .zyple binary path")
    args = ap.parse_args()
    info = export_ple_native(args.in_path, args.out_path)
    print(
        f"[export_ple_native] Wrote {args.out_path} ({info['total_size'] / (1024 * 1024):.2f} MiB) | "
        f"heads={info['n_heads']} buckets={info['buckets']} head_dim={info['head_dim']} "
        f"row_stride={info['row_stride']}B tables_offset={info['tables_offset']}"
    )


if __name__ == "__main__":
    main()
