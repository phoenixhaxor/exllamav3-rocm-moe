#!/usr/bin/env python3
"""GPU A/B benchmark harness for Phase 3 BasinKV verification on ROCm.

Usage examples:
  python tests/bench_basin_kv_rocm.py --model /path/to/model --mode dense --contexts 16384,65536
  python tests/bench_basin_kv_rocm.py --model /path/to/model --mode basin_vram --contexts 16384,65536
  python tests/bench_basin_kv_rocm.py --model /path/to/model --mode basin_stream --verify --contexts 16384
"""

from __future__ import annotations

import argparse
import os
import sys
import time


def parse_args():
    p = argparse.ArgumentParser(description="BasinKV ROCm Phase 3 A/B Benchmark")
    p.add_argument("--model", required=True, help="Path to EXL3 model directory")
    p.add_argument("--max-seq-len", type=int, default=131072)
    p.add_argument("--mode", choices=("dense", "basin_vram", "basin_stream"), default="basin_stream")
    p.add_argument("--contexts", default="16384,65536", help="Comma-separated target context lengths")
    p.add_argument("--budget", type=int, default=4096)
    p.add_argument("--alpha", type=float, default=0.25)
    p.add_argument("--min-tokens", type=int, default=16384)
    p.add_argument("--slots", type=int, default=8192)
    p.add_argument("--chunk-size", type=int, default=2048)
    p.add_argument("--verify", action="store_true", help="Enable EXL3_KV_STREAM_VERIFY=1")
    p.add_argument("--max-new-tokens", type=int, default=48)
    p.add_argument("--no-warmup", action="store_true")
    return p.parse_args()


def configure_env(args):
    os.environ.setdefault("HSA_USERPTR_FOR_PAGED_MEM", "0")
    if args.mode == "dense":
        os.environ["EXL3_BASIN_KV"] = "0"
    elif args.mode == "basin_vram":
        os.environ["EXL3_BASIN_KV"] = "1"
        os.environ["EXL3_BASIN_KV_STREAM"] = "0"
    elif args.mode == "basin_stream":
        os.environ["EXL3_BASIN_KV"] = "1"
        os.environ["EXL3_BASIN_KV_STREAM"] = "1"
    os.environ["EXL3_BASIN_KV_BUDGET"] = str(args.budget)
    os.environ["EXL3_BASIN_KV_ALPHA"] = str(args.alpha)
    os.environ["EXL3_BASIN_KV_MIN"] = str(args.min_tokens)
    os.environ["EXL3_BASIN_KV_SLOTS"] = str(args.slots)
    if args.verify:
        os.environ["EXL3_KV_STREAM_VERIFY"] = "1"


def build_needle_prompt(tokenizer, target_tokens: int, passkey: str):
    needle = f"\nImportant verification code: The secret passkey for sector 9 is {passkey}.\n"
    filler = "The quick brown fox jumps over the lazy dog while system telemetry logs nominal metrics. "
    question = "\nQuestion: What is the exact secret passkey for sector 9? Reply with the code only.\nAnswer:"

    prefix_ids = tokenizer.encode(filler * 64, add_bos=False).flatten().tolist()
    needle_ids = tokenizer.encode(needle, add_bos=False).flatten().tolist()
    question_ids = tokenizer.encode(question, add_bos=False).flatten().tolist()

    body_budget = max(512, target_tokens - len(question_ids) - len(needle_ids))
    half = body_budget // 2
    before = (prefix_ids * ((half // len(prefix_ids)) + 1))[:half]
    after = (prefix_ids * (((body_budget - half) // len(prefix_ids)) + 1))[: body_budget - half]
    return before + needle_ids + after + question_ids


def main():
    args = parse_args()
    configure_env(args)

    import torch
    from exllamav3 import ArgmaxSampler, Cache, CacheLayer_quant, Config, Generator, Job, Model, Tokenizer
    from exllamav3.cache.basin import CacheLayer_basin_quant
    from exllamav3.cache.kv_stream import kv_verify_totals

    torch.cuda.reset_peak_memory_stats()
    config = Config.from_directory(args.model)
    model = Model.from_config(config)
    cache = Cache(
        model,
        max_num_tokens=args.max_seq_len,
        layer_type=CacheLayer_quant,
        k_bits=8,
        v_bits=8,
        max_batch_size=1,
    )
    model.load(progressbar=False, max_batch_size=1, max_chunk_size=args.chunk_size)
    if not args.no_warmup:
        model.warmup(cache=cache, max_chunk_size=args.chunk_size, progressbar=False)
    tokenizer = Tokenizer.from_config(config)

    layers = list(cache.layers.values())
    basin_count = sum(1 for l in layers if isinstance(l, CacheLayer_basin_quant))
    stream_count = sum(1 for l in layers if getattr(l, "kv_stream", None) is not None)
    reported_kv_gb = sum(l.storage_size() for l in layers) / (1024 ** 3)
    vram_alloc_gb = torch.cuda.memory_allocated() / (1024 ** 3)
    print(
        f"[BasinKV Bench] mode={args.mode} layers={len(layers)} basin_layers={basin_count} "
        f"streamed={stream_count} reported_kv={reported_kv_gb:.2f} GiB vram_allocated={vram_alloc_gb:.2f} GiB"
    )

    gen = Generator(
        model=model,
        cache=cache,
        tokenizer=tokenizer,
        max_batch_size=1,
        max_chunk_size=args.chunk_size,
    )
    contexts = [int(x.strip()) for x in args.contexts.split(",") if x.strip()]

    for i, ctx_len in enumerate(contexts):
        if ctx_len + args.max_new_tokens > args.max_seq_len:
            print(f"Skipping ctx={ctx_len} (exceeds max_seq_len={args.max_seq_len})")
            continue
        passkey = f"ZLG-{4190 + i * 137}"
        ids = build_needle_prompt(tokenizer, ctx_len, passkey)
        input_ids = torch.tensor([ids], dtype=torch.long)

        torch.cuda.reset_peak_memory_stats()
        job = Job(
            input_ids=input_ids,
            max_new_tokens=args.max_new_tokens,
            sampler=ArgmaxSampler(),
            stop_conditions=[tokenizer.eos_token_id],
        )
        t0 = time.perf_counter()
        t_first = None
        gen_toks = 0
        text_parts = []
        gen.enqueue(job)
        while gen.num_remaining_jobs():
            for r in gen.iterate():
                tids = r.get("token_ids")
                if tids is not None and tids.numel() > 0:
                    if t_first is None:
                        t_first = time.perf_counter()
                    gen_toks += int(tids.numel())
                if r.get("text"):
                    text_parts.append(r["text"])
        t1 = time.perf_counter()

        text = "".join(text_parts)
        ttft = (t_first - t0) if t_first is not None else (t1 - t0)
        dec_elapsed = (t1 - t_first) if (t_first is not None and gen_toks > 1) else max(1e-6, t1 - t0)
        dec_toks = max(1, gen_toks - 1) if (t_first is not None and gen_toks > 1) else gen_toks
        dec_tps = dec_toks / max(1e-6, dec_elapsed)
        passed = passkey in text
        peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        print(
            f"ctx={len(ids)} | gen={gen_toks} | passkey={'PASS' if passed else 'FAIL'} ({passkey}) | "
            f"TTFT={ttft:.2f}s | decode={dec_tps:.1f} tok/s | peak_vram={peak_gb:.2f} GiB | out={text.strip()[:80]!r}"
        )

    if args.verify:
        print(f"kv_verify_totals={kv_verify_totals}")
        if kv_verify_totals["mismatch"] > 0:
            return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
