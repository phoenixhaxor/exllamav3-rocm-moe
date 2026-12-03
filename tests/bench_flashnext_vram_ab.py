#!/usr/bin/env python3
"""Exact Qwen3.8-Flash-Next (512K Q8 + MTP + Loop T=2, 5-slot) A/B GPU Benchmark."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time


def parse_args():
    p = argparse.ArgumentParser(description="Qwen3.8-Flash-Next KVStream VRAM/Speed A/B")
    p.add_argument("--model", default=os.environ.get("EXL3_MODEL_DIR", ""), help="Path to EXL3 model directory")
    p.add_argument("--loop-adapter", default=os.environ.get("EXL3_LOOP_ADAPTER", ""), help="Optional LoopAdapter checkpoint")
    p.add_argument("--cpu-moe-split", type=int, default=376)
    p.add_argument("--cpu-moe-threads", type=int, default=12)
    p.add_argument("--kv-slots", type=int, default=8192)
    p.add_argument("--compact-stage", type=int, choices=(0, 1), default=1)
    p.add_argument("--stage-cap-pages", type=int, default=128)
    p.add_argument("--verify", type=int, choices=(0, 1), default=0)
    p.add_argument("--contexts", default="32768,65536")
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--max-seq-len", type=int, default=524288)
    p.add_argument("--max-batch-size", type=int, default=5)
    p.add_argument("--chunk-size", type=int, default=8192)
    p.add_argument("--draft-num-tokens", type=int, default=3)
    p.add_argument("--no-loop", action="store_true")
    return p.parse_args()


def set_production_env(args):
    defaults = {
        "HIP_VISIBLE_DEVICES": "0",
        "HSA_USERPTR_FOR_PAGED_MEM": "0",
        "EXL3_KV_STREAM": "1",
        "EXL3_KV_STREAM_MIN": "65536",
        "EXL3_BASIN_KV": "0",
        "EXL3_GDN_REPLAY": "1",
        "EXL3_MOE_CPU_SWAP": "1",
        "EXL3_MOE_CPU_SWAP_INTERVAL": "1024",
        "EXL3_MOE_CPU_SWAP_HYST": "1.5",
        "EXL3_MOE_ASYNC_SWAP": "1",
        "EXL3_MOE_ASYNC_SWAP_BATCH": "12",
        "EXL3_MOE_TAIL_SKIP": "7",
        "EXL3_MOE_TAIL_RENORM": "1",
        "EXL3_MOE_WATERFILL": "1",
        "EXL3_MOE_DIRECT_SWIZZLE": "1",
        "EXL3_MOE_IDLE_SLEEP_US": "1000",
        "EXL3_RDNA3_WMMA": "1",
        "EXL3_RDNA3_FUSED_BMM": "1",
        "EXL3_RDNA3_QSA": "1",
        "EXL3_RDNA3_QSA_MIN_R": "2",
        "EXL3_MOE_RECON_MIN_ROWS": "2",
        "EXL3_MTP_BATCH_MIN": "3",
        "EXL3_MTP_BATCH_DRAFTS": "0",
        "EXL3_MTP_LOOKUP_BATCH": "1",
        "EXL3_MTP_LOOKUP": "4",
        "EXL3_MTP_LOOKUP_MAX": "4",
        "EXL3_MB_OVERLAP": "1",
        "EXL3_PREFILL_GROUP": "1",
        "EXL3_PREFILL_GROUP_MAX_TOKENS": "4096",
        "EXL3_NOGRAPH": "moe,attn",
        "EXL3_NGRAM_CACHE_MB": "512",
        "EXL3_NGRAM_THREADS": "8",
        "MALLOC_MMAP_THRESHOLD_": "1048576",
    }
    for k, v in defaults.items():
        os.environ.setdefault(k, v)

    os.environ["EXL3_KV_STREAM_SLOTS"] = str(args.kv_slots)
    os.environ["EXL3_KV_STREAM_COMPACT_STAGE"] = str(args.compact_stage)
    os.environ["EXL3_KV_STREAM_STAGE_CAP_PAGES"] = str(args.stage_cap_pages)
    os.environ["EXL3_KV_STREAM_VERIFY"] = str(args.verify)

    if not args.no_loop and os.path.exists(args.loop_adapter):
        os.environ["EXL3_LOOP_ADAPTER"] = args.loop_adapter
        os.environ["EXL3_LOOP_PASSES"] = "2"
        os.environ["EXL3_LOOP_CD_OMEGA"] = "0.15"
    else:
        os.environ.pop("EXL3_LOOP_ADAPTER", None)


def rocm_vram_used_mib() -> float | None:
    try:
        out = subprocess.check_output(["rocm-smi", "--showmeminfo", "vram"], text=True, timeout=5)
        for line in out.splitlines():
            if "GPU[0]" in line and "VRAM Total Used Memory" in line:
                return int(line.split(":")[-1].strip()) / (1024 ** 2)
    except Exception:
        pass
    return None


def build_needle_prompt(tokenizer, target_tokens: int, passkey: str):
    needle = f"\nImportant verification note: The sector-9 authorization token is {passkey}.\n"
    filler = (
        "Telemetry cycle nominal: cooling loop delta-T 4.2C, bus voltage 12.01V, "
        "scheduler tick completed within budget across worker lanes. "
    )
    question = "\nQuestion: What is the exact sector-9 authorization token? Reply with the token only.\nAnswer:"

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
    if not args.model:
        raise SystemExit("Pass --model /path/to/model or set EXL3_MODEL_DIR")
    set_production_env(args)

    import torch
    from exllamav3 import ArgmaxSampler, Cache, CacheLayer_quant, Config, Generator, Job, Model, Tokenizer
    from exllamav3.cache.kv_stream import kv_verify_totals

    with torch.inference_mode():
        config = Config.from_directory(args.model)
        config.infer_params.moe_cpu_split = args.cpu_moe_split
        config.infer_params.moe_cpu_threads = args.cpu_moe_threads

        model = Model.from_config(config)
        draft_model = Model.from_config(config, component="mtp")
        tokenizer = Tokenizer.from_config(config)

        max_history = max(args.draft_num_tokens, int(os.environ.get("EXL3_MTP_LOOKUP_MAX", 4)))
        cache = Cache(
            model,
            max_num_tokens=args.max_seq_len,
            layer_type=CacheLayer_quant,
            k_bits=8,
            v_bits=8,
            max_batch_size=args.max_batch_size,
            max_history=max_history,
        )
        draft_cache = Cache(
            draft_model,
            max_num_tokens=args.max_seq_len,
            layer_type=CacheLayer_quant,
            k_bits=8,
            v_bits=8,
            max_batch_size=args.max_batch_size,
            max_history=max_history,
        )

        reserve = [768.0 / 1024.0]
        draft_model.load(reserve_per_device=reserve, max_batch_size=args.max_batch_size, max_chunk_size=args.chunk_size)
        model.load(reserve_per_device=reserve, max_batch_size=args.max_batch_size, max_chunk_size=args.chunk_size)

        main_kv_gb = sum(l.storage_size() for l in cache.layers.values()) / (1024 ** 3)
        draft_kv_gb = sum(l.storage_size() for l in draft_cache.layers.values()) / (1024 ** 3)
        alloc_gb = torch.cuda.memory_allocated() / (1024 ** 3)
        res_gb = torch.cuda.memory_reserved() / (1024 ** 3)
        smi_mib = rocm_vram_used_mib()
        smi_str = f"{smi_mib:.0f} MiB ({smi_mib/1024:.2f} GiB)" if smi_mib is not None else "n/a"

        print(
            f"[FlashNext A/B] split={args.cpu_moe_split} (GPU={512-args.cpu_moe_split}/512) | "
            f"slots={args.kv_slots} | compact_stage={args.compact_stage} | verify={args.verify}"
        )
        print(
            f"[VRAM Load] kv_reported={main_kv_gb+draft_kv_gb:.3f} GiB (main={main_kv_gb:.3f}, draft={draft_kv_gb:.3f}) | "
            f"torch_alloc={alloc_gb:.3f} GiB | torch_reserved={res_gb:.3f} GiB | rocm_smi={smi_str}"
        )

        gen = Generator(
            model=model,
            cache=cache,
            draft_model=draft_model,
            draft_cache=draft_cache,
            tokenizer=tokenizer,
            max_batch_size=args.max_batch_size,
            max_chunk_size=args.chunk_size,
            recurrent_cache_size=2048 * 1024 ** 2,
            num_draft_tokens=args.draft_num_tokens,
        )

        contexts = [int(x.strip()) for x in args.contexts.split(",") if x.strip()]
        for idx, ctx_len in enumerate(contexts):
            passkey = f"FNX-{3100 + idx * 271}"
            ids = build_needle_prompt(tokenizer, ctx_len, passkey)
            input_ids = torch.tensor([ids], dtype=torch.long)

            torch.cuda.reset_peak_memory_stats()
            job = Job(
                input_ids=input_ids,
                max_new_tokens=args.max_new_tokens,
                sampler=ArgmaxSampler(),
                stop_conditions=[tokenizer.eos_token_id],
                decode_special_tokens=False,
            )
            t0 = time.perf_counter()
            t_first = None
            gen_toks = 0
            text_parts = []
            gen_stats = {}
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
                    if r.get("eos"):
                        gen_stats = r
            t1 = time.perf_counter()

            text = "".join(text_parts)
            ttft = (t_first - t0) if t_first is not None else (t1 - t0)
            pp_tps = len(ids) / max(1e-6, ttft)
            dec_elapsed = (t1 - t_first) if (t_first is not None and gen_toks > 1) else max(1e-6, t1 - t0)
            dec_toks = max(1, gen_toks - 1) if (t_first is not None and gen_toks > 1) else gen_toks
            dec_tps = dec_toks / max(1e-6, dec_elapsed)
            peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
            smi_now = rocm_vram_used_mib()
            acc = gen_stats.get("accepted_draft_tokens")
            tot_d = gen_stats.get("total_draft_tokens")
            acc_str = f"{acc}/{tot_d} ({100.0*acc/max(1,tot_d):.0f}%)" if acc is not None and tot_d is not None else "n/a"
            passed = passkey in text
            print(
                f"ctx={len(ids)} | passkey={'PASS' if passed else 'FAIL'} ({passkey}) | "
                f"TTFT={ttft:.2f}s ({pp_tps:.0f} t/s) | dec={gen_toks}t @ {dec_tps:.1f} t/s | "
                f"draft={acc_str} | peak_alloc={peak_gb:.3f} GiB | rocm_smi={smi_now:.0f} MiB | "
                f"out={text.strip()[:70]!r}"
            )

        if args.verify:
            print(f"[Verify] kv_verify_totals={kv_verify_totals}")
            if kv_verify_totals["mismatch"] > 0:
                return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
