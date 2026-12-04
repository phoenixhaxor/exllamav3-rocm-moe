#!/usr/bin/env python3
"""
Non-destructive PLE n-gram table trans-quantizer (Track #6A).

Reads an existing exl3_ngram_trellis safetensors table (e.g. K=5) directly and
trans-quantizes it to a lower bitrate (e.g. K=3 or K=4) into a separate output
file without requiring unquantized BF16 weights or modifying the base checkpoint.

Examples:
    python tools/requant_ngram.py \\
        --src /path/to/model/ngram_embedding.safetensors \\
        --out /tmp/ngram_k3.safetensors -K 3 --dry_run

    python tools/requant_ngram.py \\
        --src /path/to/model/ngram_embedding.safetensors \\
        --out /path/to/sidecars/ngram_k3.safetensors -K 3 --resume
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
import time
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from exllamav3.conversion.ngram import (
    CS_HEURISTIC,
    NGRAM_FORMAT_VERSION,
    NgramTableReader,
    StreamingSafetensorsWriter,
    quantize_rows,
)
from exllamav3.ext import exllamav3_ext as ext
from exllamav3.modules.quant.exl3_lib.ngram_codec import ROW_DIM, ring_dim, words_per_row
from exllamav3.util.progress import ProgressBar


def inspect_ngram_layout(src_path: str) -> dict:
    """Inspect source n-gram table shard layout and parameters without touching GPUs."""
    with open(src_path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(hlen))
    meta = header.pop("__metadata__", {})
    if meta.get("format") != "exl3_ngram_trellis":
        raise ValueError(f"Unsupported format in {src_path}: {meta.get('format')!r}")
    src_k = int(meta["K"])

    shard_keys = [k for k in header if k.endswith(".trellis") and ".shard_" in k]
    if shard_keys:
        shard_keys.sort(key = lambda k: int(k.rsplit(".shard_", 1)[1].split(".")[0]))
        prefix = shard_keys[0].rsplit(".shard_", 1)[0]
        shard_rows = int(header[shard_keys[0]]["shape"][0])
        src_words = int(header[shard_keys[0]]["shape"][1])
        num_rows = sum(int(header[k]["shape"][0]) for k in shard_keys)
    else:
        single_keys = [k for k in header if k.endswith(".trellis")]
        if len(single_keys) != 1:
            raise ValueError(f"Expected 1 .trellis tensor in {src_path}, found {len(single_keys)}")
        prefix = single_keys[0].rsplit(".trellis", 1)[0]
        num_rows = int(header[single_keys[0]]["shape"][0])
        src_words = int(header[single_keys[0]]["shape"][1])
        shard_rows = int(meta.get("shard_rows", num_rows))

    row_dim = int(meta.get("row_dim") or ring_dim(src_words, src_k))

    return {
        "src_K": src_k,
        "row_dim": row_dim,
        "prefix": prefix,
        "num_rows": num_rows,
        "shard_rows": shard_rows,
        "num_shards": len(shard_keys) if shard_keys else 1,
        "src_bytes": os.path.getsize(src_path),
        "meta": meta,
    }


def read_contiguous_packed_rows(reader: NgramTableReader, lo: int, hi: int) -> torch.Tensor:
    """Read a contiguous global row slice [lo, hi) from the source table into int16 CPU tensor."""
    count = hi - lo
    nbytes = count * reader.row_bytes
    offset = reader.trellis_offset + lo * reader.row_bytes
    chunks = bytearray()
    pos = 0
    while pos < nbytes:
        got = os.pread(reader.fd, nbytes - pos, offset + pos)
        if not got:
            raise EOFError(f"Short read at row {lo}..{hi} from {reader.path}")
        chunks.extend(got)
        pos += len(got)
    return torch.frombuffer(chunks, dtype = torch.int16).view(count, reader.row_words)


def main():
    parser = argparse.ArgumentParser(description = "Non-destructive PLE n-gram table trans-quantizer")
    parser.add_argument("--src", type = str, required = True, help = "Source ngram_embedding.safetensors")
    parser.add_argument("--out", type = str, required = True, help = "Output sidecar .safetensors path")
    parser.add_argument("-K", "--bits", type = int, default = 3, help = "Target bits per weight (1..8, default: 3)")
    parser.add_argument("--device", type = int, default = 0, help = "CUDA/ROCm device index (default: 0)")
    parser.add_argument("--chunk_rows", type = int, default = 131072, help = "Rows per processing chunk")
    parser.add_argument("--limit_rows", type = int, default = None, help = "Optional row cap for quick probe")
    parser.add_argument("--cs", type = float, default = None, help = "Optional fixed codebook scale override")
    parser.add_argument("--cs_search", type = int, default = 1, help = "CS grid search width (>= 1)")
    parser.add_argument("--resume", action = "store_true", help = "Resume partial output file")
    parser.add_argument("--dry_run", action = "store_true", help = "Report sizes and projections without GPU work")
    args = parser.parse_args()

    if not 1 <= args.bits <= 8:
        parser.error("--bits / -K must be in range 1..8")
    if args.cs_search < 1:
        parser.error("--cs_search must be >= 1")
    if not os.path.isfile(args.src):
        parser.error(f"Source file not found: {args.src}")

    info = inspect_ngram_layout(args.src)
    src_k = info["src_K"]
    row_dim = info["row_dim"]
    total_rows = info["num_rows"] if args.limit_rows is None else min(args.limit_rows, info["num_rows"])
    target_wpr = words_per_row(args.bits, row_dim)
    src_wpr = words_per_row(src_k, row_dim)
    proj_bytes = total_rows * target_wpr * 2
    saved_bytes = info["src_bytes"] - proj_bytes
    cache_gain_pct = (src_wpr / target_wpr - 1.0) * 100.0

    print(f" -- PLE n-gram source: {args.src}")
    print(f"    rows={info['num_rows']:,} (process {total_rows:,}), shards={info['num_shards']} "
          f"({info['shard_rows']:,} rows/shard), prefix={info['prefix']}")
    print(f"    src K={src_k} ({src_wpr * 2} B/row, {info['src_bytes'] / 1e9:.2f} GB) -> "
          f"target K={args.bits} ({target_wpr * 2} B/row, ~{proj_bytes / 1e9:.2f} GB)")
    print(f"    projected disk savings: {saved_bytes / 1e9:+.2f} GB ({saved_bytes / info['src_bytes'] * 100:.1f}%), "
          f"RAM cache row capacity: {cache_gain_pct:+.1f}%")

    if args.dry_run:
        return

    if os.path.abspath(args.src) == os.path.abspath(args.out):
        raise ValueError("Refusing to overwrite --src in place; choose a separate --out path")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok = True)
    dev = f"cuda:{args.device}"
    print(f" -- cuda:{args.device}: {torch.cuda.get_device_name(args.device)}")

    reader = NgramTableReader(args.src)
    try:
        prefix = info["prefix"]
        shard_rows = info["shard_rows"]
        stream_tensors = []
        r0 = 0
        while r0 < total_rows:
            r1 = min(r0 + shard_rows, total_rows)
            stream_tensors.append((f"{prefix}.shard_{len(stream_tensors)}.trellis", (r1 - r0, target_wpr)))
            r0 = r1

        gamma, cs_hi = CS_HEURISTIC[args.bits]
        cs_desc = f"heuristic(gamma={gamma:.2f}, hi={cs_hi:.2f})" if args.cs is None else f"{args.cs:.6f}"
        if args.cs_search > 1:
            cs_desc += f" x{args.cs_search} search"

        writer = StreamingSafetensorsWriter(
            args.out,
            stream_tensors = stream_tensors,
            stream_dtype_str = "I16",
            small_tensors = {
                f"{prefix}.head_bias": reader.head_bias,
                f"{prefix}.head_offsets": reader.head_offsets,
                f"{prefix}.head_vocab_sizes": reader.head_vocab_sizes,
                f"{prefix}.layer_multipliers": reader.layer_multipliers,
            },
            metadata = {
                "format": "exl3_ngram_trellis",
                "version": str(NGRAM_FORMAT_VERSION),
                "K": str(args.bits),
                "source_K": str(src_k),
                "codebook": "mul1",
                "codebook_scale": cs_desc,
                "row_dim": str(row_dim),
                "rows": str(total_rows),
                "shard_rows": str(shard_rows),
                "source": os.path.basename(args.src),
            },
            resume = args.resume,
            chunk_rows = args.chunk_rows,
        )

        start_row = writer.resume_rows
        if start_row:
            print(f" -- resuming at row {start_row:,} / {total_rows:,} ({start_row / total_rows * 100:.1f}%)")

        head_bias_d = reader.head_bias.to(dev).half().contiguous()
        head_offsets_d = reader.head_offsets.to(dev)
        num_heads = int(head_offsets_d.shape[0])

        acc_err_sq = 0.0
        acc_src_sq = 0.0
        t0 = time.perf_counter()
        chunks = [(lo, min(lo + args.chunk_rows, total_rows)) for lo in range(start_row, total_rows, args.chunk_rows)]

        with ProgressBar(f"Requantizing PLE K={src_k}->{args.bits}", len(chunks)) as pb:
            for ci, (lo, hi) in enumerate(chunks):
                packed_cpu = read_contiguous_packed_rows(reader, lo, hi)
                n = hi - lo
                with torch.cuda.device(dev):
                    packed_d = packed_cpu.to(dev, non_blocking = True)
                    idx_d = torch.arange(lo, hi, dtype = torch.int64, device = dev)
                    heads_d = (torch.searchsorted(head_offsets_d, idx_d, right = True) - 1) \
                        .clamp(0, num_heads - 1).to(torch.int32)
                    rows_src = torch.empty((n, row_dim), dtype = torch.half, device = dev)
                    ext.ngram_dequant(packed_d, src_k, heads_d, head_bias_d, rows_src)
                    packed_out, deq = quantize_rows(
                        rows_src, head_bias_d[heads_d], args.bits, cs = args.cs, cs_search = args.cs_search,
                    )
                    src_f = rows_src.float()
                    acc_err_sq += (deq - src_f).square().sum().double().item()
                    acc_src_sq += src_f.square().sum().double().item()
                    out_cpu = packed_out.cpu()
                writer.write_chunk(out_cpu)
                pb.update(ci + 1)

        writer.finalize()
        elapsed = time.perf_counter() - t0
        processed = total_rows - start_row
        rfn = math.sqrt(acc_err_sq / acc_src_sq) if acc_src_sq > 0 else 0.0
        out_bytes = os.path.getsize(args.out)
        w_rate = processed * row_dim / max(elapsed, 1e-9) / 1e6
        print(f" -- done: {processed:,} rows in {elapsed:.1f}s ({w_rate:.1f}M weights/s), "
              f"rfn_vs_K{src_k}={rfn:.5f}, size={out_bytes / 1e9:.2f} GB -> {args.out}")
    finally:
        reader.close()


if __name__ == "__main__":
    main()
