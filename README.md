# exllamav3 on AMD RDNA3: large MoE models with CPU / RAM / SSD offload

This repository is the MoE branch of [exllamav3-rocm](https://github.com/phoenixhaxor/exllamav3-rocm) (a
ROCm/HIP port of [exllamav3](https://github.com/turboderp-org/exllamav3) for RDNA3). It adds what it takes to
run a model much larger than the GPU, **Qwen3.8-Flash-Next** (125B MoE, 512 experts, 6B active, plus a 51B
hashed n-gram embedding table), on one RX 7900 XTX (24 GB) with 60 GB of system RAM:

- the hottest experts of every layer stay in VRAM, the rest run on the CPU (AVX-512 VNNI/VBMI kernel reading
  EXL3 `mul1` weights straight from RAM), overlapped with the GPU's own experts — with optional non-destructive
  mixed-BPW cold CPU expert overlays (`EXL3_MOE_CPU_OVERLAY`, `K=3 -> K=2`, `-7.55 GB` RAM with mixed-K GPU streamed
  prefill via `BatchReconLayer`);
- the n-gram embedding table (33 GB at 3.05 bpw) stays on disk and is gathered per token from the page cache —
  with an optional non-destructive `K=3` sidecar (`EXL3_NGRAM_FILE`, `19.84 GB`, `-12.80 GB / -39.2%` disk);
- RDNA3 kernels for the MoE decode path, the gated-residual hyper-connections and the router.

Everything from the dense port (Qwen3.8-27B, DFlash2/MTP drafting, RDNA3 EXL3 matmul, decode attention) is
unchanged and documented further down.

## Qwen3.8-Flash-Next results (RX 7900 XTX, Ryzen 9 7950X3D, 60 GB DDR5, ROCm 7.2.4)

[turboderp/Qwen3.8-Flash-Next-exl3](https://huggingface.co/turboderp/Qwen3.8-Flash-Next-exl3), branch
`3.05bpw_h5_ng5`, 128K context with 8-bit KV cache, 166 of 512 experts per layer on the GPU, 12 CPU threads,
single stream:

| | decode |
|---|---|
| TabbyAPI (OpenAI endpoint, temperature 0.6), MTP drafting (2 tokens), learned placement | **83 tok/s** code, 45-50 tok/s prose (TTFT ~0.4 s) |
| TabbyAPI, MTP, 28.7K-token code prompt | prefill 505 tok/s cold (TTFT 57 s), 0.25 s TTFT on the cached prefix, decode 51-70 tok/s |
| TabbyAPI, no drafting, placement adapted | 53 tok/s code, 46 tok/s prose |
| TabbyAPI, MTP, first request after load (general-purpose placement) | 52 tok/s code, 45 tok/s prose |
| exllamav3 generator (`rocm_tests/moe_gen.py`), general-purpose placement | 46 tok/s code and prose |
| llama.cpp, same GPU, IQ4_XS GGUF, `--n-cpu-moe 36` (reference) | 17.5 tok/s |

4.05 bpw (branch `4.05bpw_h6_ng6`: 4-bit experts, 6-bit attention / GDN / shared expert, 101 GB) on the same box:
388 of 512 experts per layer on the CPU (124 on the GPU, 22.1 GB VRAM), ~53 GB of RAM for the CPU experts
(~7.5 GB left for the page cache), MTP 2 tokens, 128K Q8:

| | decode |
|---|---|
| TabbyAPI, MTP, learned placement | **68 tok/s** code, 42 tok/s prose (60 / 37 on the first request) |
| exllamav3 generator | 62 tok/s code, 45 tok/s prose |

Context, KV cache and vision (TabbyAPI, both variants, MTP, KV cache Q8 for the model and the MTP layer,
like the dense profile):

| | 3.05 bpw | 4.05 bpw |
|---|---|---|
| 192K context: GPU experts per layer / VRAM | 156 / 22.0 GB | 116 / 22.3 GB |
| decode, code / prose (after the first request) | 81 / 56 tok/s | 65 / 44 tok/s |
| 262K (native maximum) | fits with fewer GPU experts | fits at 106 GPU experts / 22.3 GB |
| vision | yes: 5-bit tower inside `model-00007-of-00007.safetensors` (`vision_bits: 5`) | yes: 6-bit tower in `vision_k6.safetensors` |

Both branches carry the vision tower (an earlier version of this README said the 3.05 branch had none; it only
lacks the separate `vision_k6` file). With `vision: true` and `vision_offload: true` the tower stays in pinned RAM
and costs no expert slots.

A Q4 cache for the MTP layer saves almost nothing (one attention layer) and did not help acceptance.

### Tracks #1–#6: 7950X3D Pool Tuning, Eager Dispatch, Adaptive Looping, Mixed-BPW Cold Experts & PLE Compression (2026-12-04)

End-to-end engineering optimizations for `Qwen3.8-Flash-Next` (`T=2` Looped 64 effective layers, `512K Q8` QSA KV cache, `split=376`, `t=12`, `max_batch_size: 5`, `305 W` power cap):

- **Track #1 — Stage-Split Stall Profiling & Loop-Weighted Water-Filling (`exllamav3/modules/block_sparse_mlp_cpu.py`, `tests/test_moe_waterfill_loop.py`):**
  - Added `EXL3_SPLIT_PROF=2` exposed GPU wait breakdown (`L0-15`, `L16-31(loop)`, `L32+`, top-8 worst layers), confirming Pass 1 warms the 7950X3D 96 MB 3D V-Cache for Pass 2 (`L0-15: 0.431–0.502 ms` vs `L16-31: 0.282–0.333 ms` vs `L32-47: 0.247–0.299 ms`).
  - Added opt-in loop-weighted water-filling (`EXL3_MOE_WATERFILL_LOOP=1`, `EXL3_MOE_WATERFILL_LOOP_RANGE`, `EXL3_MOE_WATERFILL_LOOP_WEIGHT`, `EXL3_MOE_WATERFILL_ROWS`) conserving exact `sum(alloc) == L * G` VRAM; kept opt-in (`0`) because uniform learned placement outperformed static loop-weighting (`c1` `50.25` vs `49.93`).
- **Track #2 — 7950X3D Cache-Line Pool Padding & CCD0 Small-Job Cap (`exllamav3/exllamav3_ext/cpu/moe_mul1.cpp`):**
  - Eliminated false sharing in `struct Pool` (`alignas(64)` separating dispatch, `done`, and pool state), added Linux `EXL3_MOE_CPU_CORES` ordering, and added small-job CCD0 capping (`EXL3_MOE_CPU_SMALL_WORKERS=8`, `EXL3_MOE_CPU_SMALL_NC=4`, `EXL3_MOE_CPU_PHASE_CAP=1`; 30K dispatch stress test PASS). Lifted `64K` greedy decode by `+7.5%`, `c4` `+1.6%`, `c1` `+0.9%`.
- **Track #3 — ROCm 7.2.4 HIP Graph Sweep & Opt-In Whole-Stage MTP Graph (`qwen4_exp_mtp.py`, `generator.py`):**
  - Disabling per-module C++ HIP graphs (`EXL3_NOGRAPH=mlp,gdn,moe,attn`) outperformed both `moe,attn` and `moe` (`c4` `72.69 -> 74.96` `+4.8% vs clean base`, `4K` prefill `+12.4%`, `32K` prefill `+4.8%`, short TTFT `380.8 ms`).
  - Implemented opt-in `EXL3_MTP_NO_SYNC=1` and whole-stage PyTorch HIP Graph `EXL3_MTP_GRAPH=1` (`forward_from_emb()` + 2-stage `g_pre`/`g_post` capture around dynamic QSA attention, supporting CPU-resident `embed_tokens` with `0.00e+00` bit-exact parity across `bsz=1..4`). Cut MTP draft latency by `-12.4%` (`4.10 -> 3.59 ms`) and hit `69.41 tok/s` `64K` greedy decode, kept opt-in (`0`) due to `+86 MiB` VRAM and E2E `c1`/`c4` overhead.
- **Track #4 — Fused Triton LoopCD & Cache-Safe Adaptive `T=1/2` Looping (`loop_adapter.py`, `qwen4_exp.py`, `model_ls.py`, `block_sparse_mlp.py`, `gated_delta_net.py`, `pagetable.py`, `job.py`, `generator.py`, `tests/test_loop_adapter.py`):**
  - Added single-launch `_triton_loop_cd_hidden` (`EXL3_LOOP_TRITON=1`, `-100 MiB` peak VRAM) plus opt-in trust-region gating (`EXL3_LOOP_CD_DELTA_MIN`, `EXL3_LOOP_CD_DELTA_MAX`) and thinking-only CD (`EXL3_LOOP_CD_THINK_ONLY=1`).
  - Added cache-safe adaptive looping (`EXL3_LOOP_ADAPTIVE_THINK=1`, `EXL3_LOOP_ADAPTIVE_POST_THINK=1`, `EXL3_LOOP_T1_SKIP_CODA=1`): non-thinking turns execute at `T=1` under an isolated `_T1_ROOT_HASH` prefix-cache namespace; thinking turns run full `T=2` inside `<think>` and transition safely to `T=1` after `</think>` with uncached (`random_hash()`) trailing pages and mixed `T=1/T=2` batch partitioning (`18/18` ROCm GPU unit tests PASS).
- **Track #5 — Self-Distilled `T=2` MTP Alignment Study (`exllamav3/modules/mtp_adapter.py`, `tools/distill_mtp_t2.py`, `tests/test_mtp_adapter.py`):**
  - Implemented opt-in `MTPOutputAdapter` (`EXL3_MTP_ADAPTER`) and a standalone `T=2` self-distillation pipeline (`7,203` train / `1,596` held-out val samples). Across rank-256/64/32 SwiGLU, channel affine, and 4-param scalar temperature probes, none beat Epoch 0 base MTP (`val_kl=0.6006`, `81.77%` top-1, `88.0%` step-0, `82.29%` overlap, `best_ep=0`), proving the base MTP head is already calibrated to its single-layer capacity under `T=2`. Kept opt-in/off in production (`17/17` tests PASS).

**Recommended Tracks #1–#6 Unified Production Stack (on top of `T=2` Looped + `512K Q8` `EXL3_KV_STREAM=1`, `305 W`):**

```bash
# Compact KVStream + GPU-pinned & confidence-calibrated MTP
export EXL3_KV_STREAM_COMPACT_STAGE=1
export EXL3_KV_STREAM_SLOTS=5184
export EXL3_MOE_CPU_SPLIT_SKIP_MTP=1
export EXL3_MTP_BATCH_MIN=3
export EXL3_MTP_BATCH_DRAFTS=1
export EXL3_MTP_COUPLED_CONF=1

# Track #2–#4: 7950X3D pool tuning, eager RDNA3 dispatch & cache-safe adaptive looping
export EXL3_MOE_CPU_SMALL_WORKERS=8
export EXL3_MOE_CPU_SMALL_NC=4
export EXL3_MOE_CPU_PHASE_CAP=1
export EXL3_NOGRAPH=mlp,gdn,moe,attn
export EXL3_LOOP_CD_THINK_ONLY=1
export EXL3_LOOP_ADAPTIVE_THINK=1
export EXL3_LOOP_ADAPTIVE_POST_THINK=1
export EXL3_LOOP_T1_SKIP_CODA=1

# Track #6: non-destructive sidecars (generated via tools/requant_ngram.py & tools/requant_cold_experts.py;
# unset either variable for instant lossless rollback to base weights)
export EXL3_NGRAM_FILE=/path/to/ngram_k3.safetensors
export EXL3_MOE_CPU_OVERLAY=/path/to/cold256-k2
```

**Controlled Dev `:8198` Ledger (`Qwen3.8-Flash-Next` 3.05 bpw YaRN x2, `512K Q8`, `split=376`, `t=12`, `305 W`):**

| Run | Configuration Highlights | `c1` Decode | `c4` Agg. | Prefill `4K / 32K / 64K` | `64K` Decode | Peak VRAM | Think-OFF / Think-ON Eval |
|---|---|---:|---:|---|---:|---:|---|
| `t12-r6-clean-base` | Track #0 baseline (`NOGRAPH=moe,attn`) | `50.25` | `71.53` | `565.3 / 1,087.5 / 1,182.7` | `62.61` (`3/3`) | `23.354 GiB` | — |
| `t12-r4-ccd0-only` | `+ SW=8, NC=4, PC=1` (padded pool) | `50.72` | `72.69` | `566.5 / 1,095.9 / —` | `67.32` (`3/3`) | `23.356 GiB` | — |
| `t3-r1-nograph-all` | `+ NOGRAPH=mlp,gdn,moe,attn` | `50.39` | `74.96` | `635.6 / 1,140.0 / —` | `66.99` (`3/3`) | `23.354 GiB` | — |
| `t4-r1-triton-cd` | `+ Fused Triton LoopCD` (full `T=2`) | `51.14` | `71.52` | `535.3 / 1,091.7 / 1,190.1` | `68.26` (`3/3`) | `23.254 GiB` | `5/6* (52.99)` / `5/6* (54.54)` |
| `t4-r3-adaptive-coda` | `+ ADAPTIVE + CD_THINK_ONLY` (`T=1` coda) | `66.34` | `93.22` | `654.0 / — / 1,633.0` | `90.93` (`3/3`) | `22.746 GiB` | `6/6 (69.59)` / `6/6 (55.33)` |
| **`t4-r4-adaptive-base`** | **`+ T1_SKIP_CODA=1` (Winner)** | **`68.44`** | **`102.84`** | **`656.5 / 1,453.5 / 1,640.4`** | **`100.72` (`3/3`)** | **`22.728 GiB`** | **`6/6 (71.33)` / `6/6 (57.43)`** |

*\*Note: `t4-r1` `5/6` reflected a test-script assertion typo expecting `6` instead of `8` on `[1,1,1,0,0,1,0,0]`, fixed before `t4-r2..r4`. All runs passed `3/3` 64K needle retrieval with `flags=[]` and `4/4` mixed thinking/non-thinking concurrency.*

- **Track #6 — Non-Destructive Mixed-BPW Cold CPU Experts & PLE Table Compression (`ngram_embedding.py`, `moe_cpu_host.py`, `moe_batch_recon.py`, `block_sparse_mlp_cpu.py`, `quantize.cu`, `quantize_tiles_kernel.cuh`, `tools/requant_ngram.py`, `tools/requant_cold_experts.py`, `tests/test_track6_mixed_bpw_ple.py`):**
  - **RDNA3 `K=2` LDS Fix & `gfx1100` `K>=3` Quantizer Enablement (`quantize.cu`, `quantize_tiles_kernel.cuh`):** Fixed `hipFuncSetAttribute` `invalid argument` at `K=2` on RDNA3 (`2 * 16384 * 2 + 704 = 66,240 B > 64 KiB` LDS) by spilling `K<=2` cost ping-pong buffers to global `temp_costs_ptr` under `#ifdef __HIP_PLATFORM_AMD__`, and enabled `quantize_tiles_use_optimized` for `major==11, K>=3` (`13.3 M weights/s` at `K=3`, `21.0 M weights/s` at `K=4`; **`1.87x–2.63x`** speedup).
  - **Track #6A — Opt-In Compressed PLE Table Sidecar (`EXL3_NGRAM_FILE`):** Standalone trans-quantizer (`tools/requant_ngram.py`) converts `320,001,536`-row `K=5` (`32.64 GB`) PLE tables directly to **`K=3`** (`19.84 GB`, **`-12.80 GB / -39.2%`** disk, **`+64.5%`** 512 MB RAM cache row capacity, `rfn_vs_K5=0.12942`). Runtime `EXL3_NGRAM_FILE` override loads cleanly without touching base weights. Standalone `t6-r2-ple-k3` measured **`c1=72.13 tok/s`**, **`c4=105.28 tok/s`**, **`4K/32K/64K prefill=939.1 / 1,533.9 / 1,613.8 tok/s`**, **`64K needle=3/3`**, **`think_off=5/6`**, **`think_on=6/6` (`60.35 tok/s`)**; remains a one-line toggle if higher `think_off` short-panel score (`5/6` vs `4/6`) is prioritized over host RAM headroom.
  - **Track #6B — Non-Destructive Mixed-BPW Cold CPU Expert Overlays & Mixed-K GPU Streamed Prefill (`EXL3_MOE_CPU_OVERLAY`, `moe_cpu_host.py`, `moe_batch_recon.py`):** Re-quantizes the coldest `256` experts/layer outside the top-`256` hot pool (`8.83%` avg picks, `12,288` experts) from `K=3 -> K=2` into atomic per-layer overlay safetensors (`15 GB`, `overall_rfn_vs_src=0.26086`, **`-7.55 GB`** DDR5 RAM). Initially (`t6-r3-combined`), restricting streamed prefill via `is_stream_compatible` dropped `64K` prefill to `385.7 tok/s` because `K=2` experts ran on CPU. Adding `MoeCpuHost.is_prefill_streamable`, per-K bucketing in `_submit_prefill_streamed`, and `BatchReconLayer.run_group(..., ks=...)` (`26 passed, 1 skipped` incl. GPU `K=2` swizzled parity) streams both `K=3` and `K=2` batches through `BatchReconLayer`: **`t6-r3-combined-v2`** (now active on `:8098`) recovers `64K` prefill to **`1,637.1–1,667.8 tok/s`** (**4.24x** vs v1), `32K` to **`1,594.9 tok/s`**, `4K` to **`945.1 tok/s`**, alongside **`c1=75.14 tok/s`**, **`c4=109.1 tok/s`**, **`think_on=6/6` (`65.46 tok/s`)**, **`think_off=4/6` (`97.31 tok/s`)**, **`load=130.1 s`**, **`17,657 MB` host RAM free**, `compact_stall=12,673`, `needle=3/3`, and **`21.697 GiB` VRAM**.

| Track #6 Run (Dev `:8198`) | Overlays Active | Load | Host RAM Avail | `c1` / `c4` Decode | Prefill `4K / 32K / 64K` | `64K` Decode (`needle`) | Think-OFF / Think-ON | Peak VRAM |
|---|---|---:|---:|---|---|---|---:|---:|
| `t6-r1-cold256-k2` | `cold256-k2` (`K=2`) | `220.1 s` | `17,422 MB` | `70.45` / `104.01` | `402.9 / 439.0 / 395.2` | `54.3–104.0` (`3/3`) | `4/6 (95.78)` / `6/6 (60.85)` | `21.699 GiB` |
| `t6-r2-ple-k3` | `ngram_k3` (`K=3` PLE, `-12.8 GB` disk) | `356.1 s` | `10,204 MB` | `72.13` / `105.28` | `939.1 / 1,533.9 / 1,613.8` | `57.8–99.4` (`3/3`) | **`5/6` (`83.45`)** / `6/6 (60.35)` | `21.704 GiB` |
| `t6-r3-combined` (v1) | Both (`K=2` CPU prefill fallback) | `166.0 s` | `17,650 MB` | **`76.54`** / `107.83` | `433.0 / 435.6 / 385.7` | `62.6–107.7` (`3/3`) | `4/6 (97.96)` / `6/6 (64.67)` | **`21.697 GiB`** |
| **`t6-r3-combined-v2`** | **Both + Mixed-K GPU Streamed Prefill** | **`130.1 s`** | **`17,657 MB`** | `75.14` / **`109.10`** | **`945.1 / 1,594.9 / 1,637.1–1,667.8`** | `57.9–114.9` (`3/3`) | `4/6 (97.31)` / **`6/6 (65.46)`** | **`21.697 GiB`** |

### Compact `KVStream` Staging, GPU-Pinned & Coupled-Confidence MTP, and Opt-in BasinKV (2026-12-03)

Targeted zero-precision-loss memory and speculative-decoding optimizations for `Qwen3.8-Flash-Next` (`512K Q8 KV`, `T=2` looped `64` effective layers, `max_batch_size: 5`), plus an engine-agnostic benchmark and roofline toolkit:

- **Compact On-Demand `KVStream` Staging (`exllamav3/cache/kv_stream.py`, `EXL3_KV_STREAM_COMPACT_STAGE=1`, `EXL3_KV_STREAM_SLOTS`):** Replaces the permanent `544 MiB` full-512K staging slab with an on-demand compact staging buffer (`EXL3_KV_STREAM_STAGE_CAP_PAGES=128`, `~34 MiB` retained) feeding `ext.kv_stage_runs` via contiguous slices and remapping compact block tables, alongside slot-pool tuning (`4608` for `bd=0`, `5184` for 5-slot `EXL3_MTP_BATCH_DRAFTS=1`). Frees **`~768–787 MiB`** of VRAM at 100% Q8 precision with **`0` mismatches across `754,485` rows (`max_diff=0.0`)** under `EXL3_KV_STREAM_VERIFY=1`.
- **GPU-Pinned MTP Experts (`EXL3_MOE_CPU_SPLIT_SKIP_MTP=1`, `exllamav3/modules/block_sparse_mlp_cpu.py`):** Reinvests `~0.65 GiB` of the reclaimed VRAM headroom to keep all `512` experts of `mtp.layers.0.mlp` on GPU instead of spawning a second 16-thread CPU MoE worker process (`c1` `+5.7%`, `64K` greedy decode `+10.2%`).
- **Batched GPU-MTP Drafting (`EXL3_MTP_BATCH_MIN=3`, `EXL3_MTP_BATCH_DRAFTS=1`):** With `mtp.layers.0` resident on GPU, drafting 1 token per stream in multi-user batches (`3–5` active requests) lifts `c4` aggregate throughput by **`+25.2%`** (`58.72 -> 73.50 tok/s`, `73%–93%` batch draft acceptance; paired with `EXL3_KV_STREAM_SLOTS=5184` for overflow-free 5-slot safety).
- **Lossless Gumbel-Coupled Confidence-Calibrated MTP (`EXL3_MTP_COUPLED_CONF=1`, `qwen4_exp_mtp.py`, `generator.py`):** Exports sampled-token `log_p` (`chosen - logsumexp`) alongside Gumbel-coupled sampling (`EXL3_MTP_COUPLED=1`) inside `gpu_draft_loop` and drives `DraftConfidenceCalibrator` (`EXL3_MTP_CONF_TARGET=0.45`, `EXL3_MTP_CONF_BIN=0.25`, fixing `draft_ids_gpu[:, :window]` slicing on early cut and keeping batch `> 1` unthrottled). Cuts low-confidence prose drafts early (**`+23.3%–24.4%`** on narrative prompts) while keeping high-acceptance code (`55–56 tok/s`) and `64K` greedy decode (`69.02 tok/s`) untouched — 100% mathematically lossless.
- **Opt-in BasinKV Sparse Q8 Offloading (`EXL3_BASIN_KV=1`, `exllamav3/cache/basin.py`, default `0`):** Training-free Quest-style INT8 block scoring (`alpha=0.25` shrunk-box partial-RoPE scoring) + strict 1-hop successor co-fetch for non-QSA full-attention models (`9/9` CPU unit tests in `tests/test_basin_kv.py`).
- **Hill-Climb Benchmark & CPU-MoE Roofline Toolkit (`tests/hillclimb/`):** Includes `bench_tabby.py` (read-only TabbyAPI/OpenAI harness using server `usage` token counts, fixed 6-prompt panel, cold prefill, `--long` 3-needle retrieval, and `rocm-smi` VRAM peak polling), `ceiling_cpu_moe.py` (hybrid GPU + CPU DDR5 + Looped + QSA + MTP roofline calculator), `flashnext_7900xtx_profile.json`, and `tabby_readonly_config.example.json` (adapted with MIT attribution from `sybil-solutions/inference-optimisation-skill`).

**Opt-in production tuning flags (on top of `T=2` Looped + `EXL3_KV_STREAM=1`, `305 W` power cap):**

```bash
export EXL3_KV_STREAM_COMPACT_STAGE=1
export EXL3_KV_STREAM_SLOTS=5184       # 5-slot overflow-free ceiling for bd=1 (5 * 2 * 514 = 5,140 <= 5,184)
export EXL3_MOE_CPU_SPLIT_SKIP_MTP=1
export EXL3_MTP_BATCH_MIN=3
export EXL3_MTP_BATCH_DRAFTS=1
export EXL3_MTP_COUPLED_CONF=1
```

**Isolated 8-Run Hill-Climb (`Qwen3.8-Flash-Next` 3.05 bpw YaRN x2, `T=2` Looped, `512K Q8`, `split=376`, `enable_thinking=false`, `temp=0.6`, `305 W`):**

| Run | Configuration | `c1` Decode | `c4` Agg. | Prefill `4K / 32K / 64K` | `64K` Decode + Needle | Peak VRAM | Verdict |
|---|---|---:|---:|---|---:|---:|---|
| `baseline-loop2-split376-k3` | `cpu-mtp`, `k=3`, `t=12`, `bd=0` | `48.00` | `57.07` | `501.5 / 1,076.5 / 1,177.4` | `61.03` (`3/3`) | `22.71 GiB` | Baseline |
| `exp1-skip-mtp-cpu-k3` | `+ SKIP_MTP=1` | `50.74` | `58.72` | `538.8 / 1,080.9 / 1,182.4` | `67.28` (`3/3`) | `23.36 GiB` | Keep |
| `exp2-skip-mtp-k2` | `gpu-mtp`, `k=2`, `t=12` | `48.50` | `55.40` | `507.7 / 1,079.5 / 1,180.1` | `61.21` (`3/3`) | `23.37 GiB` | Reject (`k=3` better) |
| `exp3-skip-mtp-k3-t16` | `gpu-mtp`, `k=3`, `t=16` | `50.02` | `52.34` | `596.2 / 1,119.0 / 1,178.7` | `65.92` (`3/3`) | `23.37 GiB` | Reject (`c4` `-10.9%`) |
| `exp4-skip-mtp-k4-t12` | `gpu-mtp`, `k=4`, `t=12` | `45.13` | `51.44` | `509.3 / 1,077.2 / 1,180.1` | `58.93` (`3/3`) | `23.34 GiB` | Reject (`k=4` prose drop) |
| `exp5-skip-mtp-k3-bd1` | `+ BATCH_DRAFTS=1` | `50.64` | `73.50` | **`593.4` / `1,126.5`** / `1,179.7` | `67.41` (`3/3`) | `23.32 GiB` | Keep (`c4` `+25.2%`) |
| **`exp6-coupled-conf-bd1`** | **`+ COUPLED_CONF=1` (`t=12`)** | **`52.08`** | **`74.23`** | `560.3 / 1,079.3 / 1,177.6` | **`69.02` (`3/3`)** | **`23.31 GiB`** | **Winner (`+8.5% c1`, `+30.1% c4`, `+13.1% 64K`)** |
| `exp7-coupled-conf-bd1-t8` | `COUPLED_CONF=1`, `t=8` (1 CCD) | `48.47` | **`76.66`** | **`622.7`** / `1,126.0 / 1,179.1` | `61.83` (`3/3`) | `23.31 GiB` | Trade-off (`c4` max, `c1` `-6.9%`) |

### Looped Transformer Adapter (`qwen4_exp`, `EXL3_LOOP_ADAPTER`, 2026-12-02)

Adds opt-in runtime execution of frozen-base Looped Transformer Adapters (such as [`alesha-pro/Looped-Qwen3.8-Flash-Next`](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next), MIT, `gated_workspace` 4-stream recurrence) on `Qwen3.8-Flash-Next` (`qwen4_exp`) without modifying base EXL3 weights. When `EXL3_LOOP_ADAPTER` is unset/empty or `EXL3_LOOP_PASSES=1`, the engine executes the stock 48-layer forward path with zero extra VRAM or runtime cost.

- **Architecture & runtime switches (`exllamav3/modules/loop_adapter.py`, `qwen4_exp.py`, `model.py`, `model_ls.py`):** Replays the core block `[16..32)` `T` times (`T=2` -> 64 effective layers across `[0..16) -> 2×[16..32) -> [32..48)`) with per-pass LoRA deltas and a coda `[40..48)` while isolating GDN recurrent/conv states and QSA KV/indexer cache layers per pass inside greenlet-safe stack-local `loop_state` (`prefill_ls` / `forward_ls`, safe alongside `EXL3_MB_OVERLAP=1` and `EXL3_PREFILL_GROUP=1`).
- **ROCm/CUDA fast paths & pre-merging (`linear.py`, `gated_delta_net.py`, `attn.py`, `mlp.py`, `block_sparse_mlp.py`, `block_sparse_mlp_routing.py`):**
  - **Algebraically pre-folded `HCWorkspaceEntry` & batched `HCCrossPassMixer` (`prepare_pass_mixers`):** Reuses one unit-RMS stream tensor across all 16 workspace updates and collapses all 16 cross-pass mixer projections into a single `(10240, 2048)` GEMM per pass.
  - **Fused Triton kernels (`EXL3_LOOP_TRITON=1`, native FP16/BF16/FP32 I/O, CPU fallback built in):** `_triton_stream_unit_rms`, `_triton_workspace_epilogue`, and `_triton_scale_add` read/write native `float16` activations with FP32 register accumulation, cutting Python/PyTorch elementwise launch and cast overhead on ROCm/CUDA.
  - **VRAM deduplication & FP16 mixer weights (`EXL3_LOOP_FP32_MIXER=0`, `-351.8 MiB` saved):** Removes duplicate pre-fold workspace/mixer buffers, stores folded `entry`/`mix` matrices in FP16 while keeping `gamma`/`delta_kappa`/`g_mix` scales in FP32, drops per-layer `mix_a_eff_t` once stacked into `mix_a_all`, and aliases base LoRA `A` views onto packed MGEMM tensors — shrinking adapter VRAM from `518.2 MiB` down to **`166.4 MiB`** (`123.0 MiB` pre-merge).
  - **Load-time static pre-merging:** Folds all 24 MoE router LoRAs (respecting `cpu_moe_split` `_split_perm`, keeping native C++ `ext.routing_std`) and all 18 FP16 GDN `b/a` LoRAs (1 GEMM instead of 6) at load time (`merged_routers=24, merged_ba=18`).
  - **Multi-projection LoRA packing & VRAM recovery:** Packs per-pass LoRAs alongside fused `multi_qkvz` / `multi_qkv` / `multi_gu` EXL3 MGEMMs instead of breaking fusion, and skips unused `gate_i8` / `gate_sb` allocation when `EXL3_ROUTING_DET=0` (`~120–160 MiB` VRAM saved).
  - **Served swap cadence tuning:** `EXL3_MOE_CPU_SWAP_INTERVAL=512`–`1024` and `EXL3_MOE_CPU_SWAP_HYST=1.5` curb unnecessary mid-conversation swap thrashing under agent/loop workloads.

**Opt-in mode toggle:**

```bash
# Enable Looped T=2 mode (64 effective layers, 166.4 MiB adapter VRAM)
export EXL3_LOOP_ADAPTER=/path/to/looped-adapter/ckpt_final.safetensors
export EXL3_LOOP_PASSES=2
export EXL3_LOOP_CD_OMEGA=0.15   # recommended concise-reasoning extrapolation (0.0 disables)
export EXL3_LOOP_FP32_MIXER=0    # FP16 mixer weights + FP32 epilogue (1 = FP32 weights)

# Instant rollback to stock 48-layer engine (no weight changes needed)
export EXL3_LOOP_PASSES=1   # or unset EXL3_LOOP_ADAPTER
```

**Unit & GPU parity verification (`HIP_VISIBLE_DEVICES=0`, `tests/test_loop_adapter.py`):** **11/11 passed** (total suite with `tests/test_routing_gemm_det.py`: **14 passed, 1 skipped in 2.89 s** — exact workspace/mixer pre-folding math, FP16 GPU Triton mixer parity & storage deduplication via `test_gpu_fp16_mixer_parity_and_vram_dedup`, pre-merged routers with `_split_perm`, packed MGEMM LoRAs, greenlet isolation, and 17-step real `ckpt_final.safetensors` verification via `EXL3_TEST_LOOP_CKPT`).

**Live A/B comparison on `Qwen3.8-Flash-Next` 3.05 bpw YaRN x2 (`:8098`, `max_batch_size: 5`, `temp=0.1`, alongside live traffic, `305 W` power cap):**

| Mode (5-Slot Pool) | Long Prompt Prefill | Recall & Output Reduction | Long-Ctx Decode | Single-Slot Peak / Short Tool | VRAM Idle / Post-Long-Ctx |
|---|---|---|---|---|---|
| **Stock `T=1`** (`48L`, `512K`, `mcs=362`, `MTP 2`) | `973.5 T/s` (`130.4 s`, `126.9K`) | `1,061` tok (`3/3` pass) | `57.8 T/s` (`18.4 s`, `83.5%` MTP) | `58.1 T/s` (`1.69 s`) | `~25.2 / 25.75 GB` peak |
| **Unoptimized `T=2`** (`64L`, `512K`, `mcs=382`, `MTP 2`, `518 MiB`) | `724.7 T/s` (`175.2 s`, `126.9K`) | `305` tok (**-71%**, `3/3` pass) | `22.2 T/s` (`13.7 s`, `87.4%` MTP) | `35.0 T/s` peak / `30.4 T/s` tool | `~25.5 / 25.75 GB` peak (`99%`) |
| **Optimized `T=2`** (`64L`, `262K`, `mcs=378`, `MTP 2`) | `764.9 T/s` (`165.9 s`, `126.9K`) | `301` tok (**-72%**, `3/3` pass) | `38.9 T/s` (`7.74 s`, `85.8%` MTP) | `48.4 T/s` peak / `37.7 T/s` tool | `24.35 / 25.75 GB` peak (`1.40 GB` free) |
| **Optimized `T=2` v1** (`64L`, `512K`, `mcs=378`, `MTP 2`) | `765.0 T/s` (`165.9 s`, `126.9K`) | `373` tok (**-65%**, `3/3` pass) | `29.8 T/s` (`12.5 s`, `78%` MTP, concurrent) | `49.9 T/s` peak / `25.5 T/s` tool | `23.24 GB` / `24.92 GB` (`835 MB` free) |
| **Optimized `T=2` v2 Served** (`64L`, `512K`, `mcs=376`, `MTP 3`, `omega=0.15`, `166.4 MiB`) | **`1,021.5 T/s`** (`99.2K` in `97.1 s`) | `196` tok (`3/3` pass; **`5/5` coding/tool**) | **`45.5 T/s`** (`101.4 s` wall, **`82%` MTP**) | **`52–67.5 T/s`** (`73%` MTP on `2,351`-tok req) | **`23.46 GB` idle (`2.29 GB` free)** / `25.24 GB` allocator peak (`487 MB` free) |

*Notes:* At `T=2` (`64` effective layers vs `48`), prefill pays ~`+33%` layer count per token, while decoding outputs ~`65–72%` fewer thinking/filler tokens on structured long-context tasks. Adding **`EXL3_LOOP_FP32_MIXER=0`** + storage deduplication (`518.2 -> 166.4 MiB`), **`EXL3_LOOP_CD_OMEGA=0.15`**, and **`draft_num_tokens=3`** with `mcs=376` preserved **5/5 coding/tool accuracy** and **3/3 long-context recall** while cutting reasoning length by up to **`-57%`** vs `omega=0.0` (`interval_subtract`: `1,529` vs `3,571` tok; `bugfix_log_agg`: `977` vs `1,049` tok; `strict_tool_json`: `263` vs `293` tok) and pushing live single-slot decode up to **`52–67.5 T/s`**.

### Phase 2 Optimizations: Fused EXL3-WMMA Prefill, THP Hugepages, Water-Filling, Grouped Prefill & Async Swap (2026-12-01)

Building on the RDNA3 + AVX-512 foundation below, Optimizations **#1–#6** eliminate weight reconstruction global-memory traffic, maximize 2 MB hugepage backing, rebalance GPU/CPU expert residency, fix concurrent grouped prefill isolation, and move midstream dynamic expert swaps off the decode critical path:

- **#1 Full 2 MB THP Hugepages for CPU MoE Arena (`moe_cpu_host.py`, `rocm_env_and_thermal.sh --enable-thp`):** Replaced eager `os.posix_fallocate` (which faulted 4 KB pages before `MADV_HUGEPAGE`) with `os.ftruncate` plus parent `m.madvise(mmap.MADV_HUGEPAGE)` before `hipHostRegister` (`shmem_enabled=within_size`, `defrag=defer+madvise`). Live `ShmemHugePages` jumped from `~159 MB` to **`28.5–30.0 GiB`** (85–93% of `32.1 GiB` `Shmem`).
- **#2A Rank-Aware Swap Histogram (`exllamav3_ext/routing.cu`):** Updated `moe_split_issue_kernel` so when `EXL3_MOE_TAIL_SKIP > 0`, only active non-skippable ranks (`r < tail_rank - 1`) increment `hist[raw_e]` for both GPU and CPU picks, preventing skipped tail experts from polluting dynamic placement histograms.
- **#2B Adaptive QSA Dispatch (`EXL3_RDNA3_QSA_MIN_R=2`, `qsa_triton.py`, `bc_attn.py`):** Keeps the Triton fast path for single-row `R=1` decode (`48.5–51.4 us`) while routing `R=2..64` to native RDNA3 Wave32 QSA (`54.2–297.8 us`).
- **#3 Non-Uniform Per-Layer Water-Filling Expert Budget (`EXL3_MOE_WATERFILL=1`, `block_sparse_mlp_cpu.py`):** Added `compute_waterfill_splits` / `_waterfill_split_for_layer` to allocate the exact GPU slot budget non-uniformly across homogeneous MoE layer groups from routing stats (`[107..197]` / `[117..204]` slots across 48 layers, exact `sum=7200` budget conservation, est. GPU hit `81.89% -> 82.24%`, `-1.9%` CPU picks).
- **#4 Direct Swizzled GPU Reconstruct (`EXL3_MOE_DIRECT_SWIZZLE=1`, `quant/reconstruct.cu/.cuh`, `moe_batch_recon.py`, `moe_cpu_host.py`):** Added backward-compatible `bool swizzled = false` directly into all reconstruct kernels (`0.0` bitwise diff across `K=3,4,5,6,2.5,3.5`), skipping `moe_unswizzle_trellis` and `native_slots` allocation (`64 MB` VRAM saved on ROCm).
- **#5 Native RDNA3 Fused EXL3-WMMA Batched Linear (`EXL3_RDNA3_FUSED_BMM=1`, `quant/exl3_rdna3_fused_wmma.cu/.cuh`, `quant/hadamard.cu/.cuh`, `moe_batch_recon.py`):** Added `exl3_rdna3_fused_bmm` (Wave32 WMMA, `<= 18.4 KB` ping-pong double-buffered LDS, direct zero-shuffle `dq_dispatch` into LDS, runtime `swizzled`, `fp16` & `fp32` out, `mul1` `K=1.5..8` & `mcg` `K=2..6`) paired with zero-VRAM-overhead `had_r_128_batch_ptrs`. Skips `Wu` & `scratch1` weight slabs (`~288 MB` peak VRAM saved at 512K ctx) with **`0.000e+00`** max relative diff vs `reconstruct_batch + hgemm_batched` and **1.44x–6.97x** A/B speedup (`M=16..256`).
- **#6A CPU MoE AVX-512 `MAX_M=8` (`cpu/moe_mul1.cpp`):** Doubled per-chunk batching from `MAX_M=4` to `8` using register-safe `max_band=2` (`<= 16` ZMM accumulators, `2 | 8` swizzle-aligned) across `vbmi_tiles`, `vnni_tiles`, `bw_tiles` and safe 4-row chunking in `avx2_tiles` (`8T vs 1T max_diff=0.000e+00`, `8-row = 295.6–298.4 us` vs `4-row = 437.4–511.5 us`).
- **#6B Safe Grouped Concurrent Prefill (`EXL3_PREFILL_GROUP=1`, `EXL3_PREFILL_GROUP_MAX_TOKENS=4096`, `block_sparse_mlp_routing.py`, `hyperconnections.py`, `block_sparse_mlp_cpu.py`, `prefill_group.py`, `generator.py`):** Disabled shared `g_tensor_cache` reuse across greenlet yields in `_routing_buffers`, `HyperConnection.mix` (`R <= 32`), and `GatedResidual.mix`, blocked inline swap ticks during `pf_group`, cleared cloned entry inputs eagerly, and capped grouped token sum to preserve 512K VRAM headroom.
- **#6C Async Zero-Stall Background Expert Swap (`EXL3_MOE_ASYNC_SWAP=1`, `EXL3_MOE_ASYNC_SWAP_BATCH=12`, `moe_cpu_host.py`, `block_sparse_mlp_cpu.py`, `generator.py`):** Stages H2D unswizzle + D2H swizzle bounce buffers asynchronously on a dedicated CUDA stream in 12-expert micro-batches while decode runs normally on the default stream, committing at step boundaries via HBM3 D2D + DDR5 memcpy + a single batched `install_expert_aux_multi` worker IPC across all layers (`0.0` bitwise diff, `0.46 ms` 4-layer unit commit, max inter-chunk client gap `77.8 ms` across `294` live midstream swaps).

**Full 12/12 Verification Suite (`rocm_tests/verify_and_bench_upgrade.py` & `tests/test_routing_gemm_det.py` on RX 7900 XTX + Ryzen 9 7950X3D):**

| New Verification Check | Accuracy / Parity | Measured Speedup / Latency |
|---|---|---|
| `[7/12]` Direct Swizzled Reconstruct (`K=3,4,5,6,2.5,3.5`) | `0.0` bitwise diff vs `moe_unswizzle_trellis` | `106.2 us` (`had_batch`), skips unswizzle (`9.3 us`) + `64 MB` |
| `[8/12]` Rank-Aware Swap Histogram (`tail_rank=7` vs `0`) | Exact active-rank counts & renorm | Zero ABI overhead |
| `[9/12]` Water-Filling Allocation (`compute_waterfill_splits`) | Exact budget conservation (`sum=900`) | `80.79% -> 96.27%` est. hit on test mix |
| `[10/12]` Fused EXL3-WMMA (`Up/Gate 2560->1024 fp16`, `B=16`) | `max rel_err = 0.000e+00` (`e2e = 9.12e-4`) | `M=16..256`: `94–481 us` vs `548–703 us` (**1.46x–5.90x**) |
| `[10/12]` Fused EXL3-WMMA (`Down 1024->2560 fp32`, `B=16`) | `max rel_err = 0.000e+00`, exact `had_ptrs` `0.0` | `M=16..256`: `71–512 us` vs `495–736 us` (**1.44x–6.97x**) |
| `[6/12]` CPU MoE AVX-512 Worker (`MAX_M=8`) | `8T vs 1T max_diff = 0.000e+00` (`m<=4` & `m=8`) | `8-row = 295.6–298.4 us` vs `4-row = 437.4–511.5 us` |
| `[11/12]` `PrefillGroup` Isolation (`bsz=(32,48,64)`, 2 layers) | `0.0` exact diff vs sequential, zero aliasing | 2 batched submits instead of 6 |
| `[12/12]` Async Zero-Stall Swap (4 layers) | `0.0` bitwise diff (GPU, arena, aux, map) | `PhaseA = 8.53 ms`, `PhaseB(sync) = 0.46 ms`, `1` IPC |

**Isolated Live TabbyAPI `:8098` Results (`Qwen3.8-Flash-Next` 3.05 bpw YaRN x2, 512K ctx, Profile 2, `305 W` power cap, `ShmemHugePages: 28.5–30.0 GiB`):**

| Benchmark Scenario | Phase 0 (#1–#4 Baseline) | Phase 1–2 (#1–#6 Full Stack) | Notes / Thermals |
|---|---|---|---|
| **1-slot short (`~788` tok) prefill** | `395 T/s` (`2.00 s`) | **`463.5 T/s`** (`1.70 s`) | **+17.3%** faster prefill |
| **1-slot medium (`~2.5K` / `4K` tok) prefill** | `709 T/s` (`3.55 s`) | **`749.3 T/s`** (`3.37 s`) / **`929.4 T/s`** (`4,052` tok) | **+5.7%** at 2.5K; **929 T/s** at 4K |
| **5-slot concurrent burst (`2,991` tok)** | `100.8 T/s` agg (serial prefill) | `prefill group: 4 jobs (3.36 s)` + **`112.0 T/s`** sum_slot_tps | Concurrent grouped prefill enabled, zero hangs |
| **Sustained decode + 294 live midstream swaps** | Synchronous `200–500 ms` sweep pauses | **`50.51 T/s` (`444` tok)**, gap `p50=38.9ms`, `p95=61.4ms`, **`max=77.8ms`** | `3 × 98` swaps (`commit ~157 ms / 0.56 s wall` spread cleanly) |
| **128K Cold Prefill + 3 Needles** | `1,334 T/s` (`96.6 s`, `128,884` tok), `3/3` | **`1,474–1,536.3 T/s`** (`82.58–86.04 s`, `126,864–126,867` tok), **`3/3`**, **`69.09 T/s`** decode | **+15.2% (-14 s)** faster prefill, 100% needle accuracy |
| **128K 2-Slot Grouped (`126,720` cached)** | — | `prefill group: 2 jobs`, **TTFT `4.45 s` simultaneous**, **`2/2` needles**, **`87.9 T/s`** | Zero hangs at 128K + grouped greenlets |
| **VRAM Used / Free (512K ctx, post-128K)** | `25.45 / 25.75 GB` (`~303 MB` free) | **`25.16–25.20 / 25.75 GB`** (**`~555–591 MB` free**) | **~252–288 MB** VRAM saved; `edge 69–70°C`, `junction 84–86°C`, `mem 88–91°C` |

### RDNA3 & AVX-512 Overhaul, Verification & 5-Slot Tuning (2026-11-30)

This tree includes a comprehensive ROCm/RDNA3 + Ryzen AVX-512 overhaul targeting both numerical precision and throughput without precision-degrading shortcuts (all environment knobs are documented in `doc/env_vars.md`):

- **Native RDNA3 Wave32 WMMA (`exllamav3_ext/rdna3_wmma.cu/.cuh`, wired into `hgemm.cu`):** `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32` 2D & 3D strided-batched GEMM (`<=20 KB` LDS, true IEEE FP32 accumulation & direct FP32 output, eliminating the rocBLAS non-WMMA FP32 cliff).
- **Native RDNA3 QSA sparse split/combine + direct prefill (`exllamav3_ext/rdna3_attn.cu`, `qsa_triton.py`, `bc_attn.py`):** deterministic 4-wave LDS merge and Wave32 QSA kernels (`R <= 64`, `PAGED=0/1`) plus `_qsa_sparse_direct_kernel` for single-split prefill.
- **MoE prefill batching, reconstruction & HIP-graph safety:** `quant/reconstruct.cu` (32 KB exact LDS on ROCm for 2x occupancy), `EXL3_MOE_RECON_MIN_ROWS=2` (`block_sparse_mlp.py`), `MR=T` shared expert (`quant/exl3_rdna3.cu`) + graph-safe `act_epi`, deadlock-free 2-stage `gdn_core_mk` (`gdn.cu`), and fused 2-kernel `ple.cu`.
- **N-gram & CPU AVX-512 worker overhaul:** 64-shard 4-way set-associative C++ RAM row cache (`EXL3_NGRAM_CACHE_MB=512`, `ngram.cu`), `O(seq_len)` bounded `prev_eos` scan, zero-malloc CSR expert grouping, L1-hot `transform_out_range` fused into Phase 1/3 (removing Phase 4/5 barriers on `nc==1`), AVX2+FMA `silu` & `fmadd` (`cpu/moe_mul1.cpp`), and per-row `EXL3_MOE_TAIL_RENORM=1` (`routing.cu`).
- **ROCm deterministic kernel & thermal fixes:** fixed 64-bit AMDGPU LDS pointer handling (`det_smem_t = uintptr_t` in `det_gemm.cuh`, `routing_gemm.cu`, `hc_mix_tiled.cu`), eliminated divergent wave early-return before `__shfl_xor_sync` in `quant_a_kernel`, added `HSA_USERPTR_FOR_PAGED_MEM=0` to prevent KFD eviction hangs, and added `rocm_tests/rocm_env_and_thermal.sh` (`305 W` hardware minimum power cap helper).

**Live RX 7900 XTX (`gfx1100`) + Ryzen 9 7950X3D kernel verification (`rocm_tests/verify_and_bench_upgrade.py` & `tests/test_routing_gemm_det.py`):**

| Kernel / Subsystem | Numerical Parity | Measured Performance |
|---|---|---|
| RDNA3 Wave32 WMMA (`2D [512,2560]x[2560,4096]`) | `rel_err = 9.40e-6` vs FP32 | `160.4 us` (**67.0 TFLOPS**) |
| RDNA3 Wave32 WMMA (`3D [16,48,1024]x[1024,2560]`) | `rel_err = 3.50e-6` vs FP32 | `102.8 us` (**39.2 TFLOPS**, **3.25x** vs rocBLAS FP32 `11.3 TF` in A/B) |
| Native RDNA3 QSA (`K=2048`, `R=4 / 16 / 64`) | `max_err = 1.53e-5` vs PyTorch | `60.1 / 96.4 / 293.9 us` (**1.44x–2.53x** vs Triton/SDPA; `R=1`: `85.4` vs `50.3 us`) |
| Deterministic Int8 Router (`routing_gemm_det`) | Bit-exact repeat, `R=37 vs R=2 = 0.0`, `rel_err = 3.82e-4` | `427.7 us` (`[37, 2560] -> [37, 512]`) |
| Fused 2-Kernel PLE (`ple_forward_streams`) | `delta_err = 2.44e-4`, `conv_stream_err = 9.77e-4` | `181.1 us` (`B=2, S=16, H=4, D=2560`) |
| N-Gram 64-Shard RAM Row Cache | Exact match (`0` diff) | `0.29 us` warm 8-row gather |
| CPU MoE AVX-512 Worker | `8-thread vs 1-thread max_diff = 0.000e+00`, `0` pool anomalies | `504.5 us` (4-row batch) |

**Live 512K Serving Profiles, 5-Slot Concurrency & Speed-vs-Accuracy Trade-off (TabbyAPI `:8098`, `Qwen3.8-Flash-Next` 3.05bpw YaRN x2, `max_batch_size: 5`, `EXL3_KV_STREAM=1`, `EXL3_NOGRAPH=moe,attn`):**

| Profile (`305 W` Power Cap unless noted) | Prefill (`~780` / `~2.6K` / `~8.3K` tok) | 1-Slot Decode | 5-Slot Decode (per slot / aggregate) | GPU Temps after 5-slot load |
|---|---|---|---|---|
| **Pre-upgrade baseline** (`339 W`, `TAIL_SKIP=7` no renorm) | `316–329` / `697` / — tok/s | `65.0–84.9` tok/s | — | `junction 89–90°C`, `mem 86–96°C` |
| **Profile 1 — Strict Lossless + Multi-GPU Det** (`TAIL_SKIP=0`, `ROUTING_DET=1`) | `461` / `755` / **`1,074`** tok/s | `40.9–46.2` tok/s | `11.2–12.4` / `~56–62` tok/s | `edge 72°C`, `junction 94°C`, `mem 95°C` |
| **Profile 2 — Daily / Multi-Agent Recommended** (`ROUTING_DET=0`, `TAIL_SKIP=7`, `TAIL_RENORM=1`) | **`464` / `873`** / — tok/s | **`68.7–73.0`** tok/s | **`17.8–19.6`** (`21.3` tail) / **`~90–98`** tok/s (+58%) | **`edge 67°C`, `junction 84°C` (-10°C), `mem 88°C` (`225 W` avg)** |

**Key operational findings:**
- **`EXL3_ROUTING_DET=0` is a lossless free speedup on single-GPU setups (~18–20 ms/step saved):** `routing_gemm_det` emulates int8 tensor cores in software on RDNA3 purely for cross-architecture bit-identity across multi-GPU TP ranks. On a single GPU, `EXL3_ROUTING_DET=0` uses native FP16->FP32 matrix cores with equal or higher numerical precision, raising 5-slot aggregate decode by **+58%** and dropping GPU junction temperature by **10°C** (`94°C -> 84°C`).
- **`EXL3_MOE_TAIL_SKIP=7` + `EXL3_MOE_TAIL_RENORM=1` vs strict lossless `0`:** Skipping routed CPU ranks 7–9 cuts DDR5 CPU MoE weight streaming by ~30% (10 experts -> 7), while `EXL3_MOE_TAIL_RENORM=1` rescales remaining expert weights back to sum 1.0 to eliminate the activation-norm shrinkage of unnormalized tail-skipping. Set `EXL3_MOE_TAIL_SKIP=0` (keeping `EXL3_ROUTING_DET=0`) whenever strict 10/10 expert lossless execution is needed.

### Current serving profile (2026-09-29)

3.05 bpw, 192K context, Q8 KV cache, 8192-token prefill chunks, 380 of 512 experts per layer on the CPU (132 on the
GPU), MTP 2 tokens with Gumbel-coupled drafts and prompt lookup, vision on with `vision_offload`, TabbyAPI (the box
now serves the 512K profile of the long-context section below; this table is the 192K one):

| | |
|---|---|
| VRAM / RAM after load | 25.0 GB / ~34 GB of pinned CPU experts, ~21 GB of the 60 GB still available |
| prefill, fresh 27.8K / 62.7K-token prompt (warm page cache) | **~1,120 / 1,010 tok/s** (was ~500-600 with 2048-token chunks) |
| prose, 600-word story, sampled | 45-50 tok/s once placement has adapted (36 on the first prose request after load) |
| code edit through the API (1.4K-token prompt, 1.4K tokens out) | **80-84 tok/s**, 99% of drafts accepted (prompt lookup, ~5 tokens per round) |
| agent session at 44-49K context (tool calls, thinking) | 48-71 tok/s, 55-83% of drafts accepted |
| a 30-turn session growing from 30K to 66K tokens | 3-4 s per turn; host RSS flat after the recurrent-cache budget |

**Which variant.** 3.05 bpw is the one to run on a 60-64 GB machine: 4.05 bpw pins ~48 GB of experts and leaves
~7 GB of RAM, which long agent sessions exhausted (the box thrashed until it froze, before the heap fix below and
with only 8 GB of swap). Quality is close (next section), and 3.05 is ~25% faster.

### Long context: 262K and 512K (YaRN)

The model was trained on 262,144 positions. Past that, YaRN rope scaling rescales the rotary angles; exllamav3 reads
it from the model's `config.json`, and the QSA indexer uses the same rope object as the attention, so its selection
is scaled too. A model directory for 512K is the original one (weights hard-linked) with only `config.json` changed:

```json
"max_position_embeddings": 524288,
"rope_parameters": { ..., "rope_type": "yarn", "factor": 2.0, "original_max_position_embeddings": 262144 }
```

The KV cache lives in VRAM (~13.7 KB per token at Q8, including the indexer keys), so every extra context token
moves expert weights to the CPU. Measured with `rocm_tests/long_ctx_api.py`: a haystack of real text (wikitext plus
source files) with three facts at 15%, 50% and 85% depth, asked for together, then a ~250-word answer on the same
cached prefix; 3.05 bpw heretic build, 8192-token prefill chunks, MTP with prompt lookup, TabbyAPI:

| | 192K (default) | 262K (trained maximum) | 512K (YaRN x2) |
|---|---|---|---|
| CPU experts per layer (`cpu_moe_split_experts`) | 380 | 392 | 444 (438 ran out of VRAM during the long prefill) |
| VRAM / RAM available after load | 25.0 GB / ~21 GB | 24.3 GB / 19.6 GB | 24.5 GB / 15.4 GB |
| decode, short code edit | 80-84 tok/s | 78 tok/s | 65 tok/s |
| needle test | | **3/3** at 195,736 tokens | **3/3** at 398,902 tokens |
| prefill of that prompt | | 150 s (1,300 tok/s) | 320 s (1,245 tok/s) |
| decode at that context | | 41-45 tok/s | 34-46 tok/s |
| MMLU-Pro, first 30 questions | 25/30 | (same model) | 25/30 |

YaRN changes the angles at every position, so a scaled run is a slightly different model even on short prompts
(the MMLU-Pro sample shows no loss); enable it only when you need more than 262K. With the KV cache in VRAM, 1M
tokens does not fit on 24 GB (its KV cache alone is ~14.4 GB); KV streaming (next section) moves it to RAM.

**512K in practice: what it costs.** The box has served the 512K profile to a coding agent since 2026-10-01.

| | 512K (YaRN x2) vs the 192K profile |
|---|---|
| gained | prompts up to ~520K tokens (3/3 needles at 399K); long agent sessions no longer hit the limit at 192K |
| decode | 64 more CPU experts per layer: short code edit 65 vs 80-84 tok/s (-20%); agent turns at 34K context 35-45 tok/s (48-71 observed on the 192K profile at 44-49K) |
| RAM | ~15 GB available after load instead of ~21 GB |
| VRAM margin | thin: 438 CPU experts per layer ran out of VRAM in the 400K prefill, 444 holds |
| quality | YaRN changes the angles at every position; only a 30-question MMLU-Pro sample (no loss) was checked, so small effects on short prompts are not ruled out |
| first token | a cold 400K-token prompt takes ~5.3 min of prefill (cached prefixes are fast: 5.7K new tokens on a 399K prefix in 23 s) |

Clients time out on long silences. Agent clients commonly abort a stream after 300-600 s without progress. A
cold prefill of ~380K+ tokens is longer than that, and so is a long tool call: TabbyAPI buffers tool-call text until
the call is complete and streams nothing meanwhile, so an agent writing a whole file (20-30K tokens at 120K context,
7-12 min) was cut off with "stream stalled". Raise the client's limits; for omp, per provider in `models.yml`:

```yaml
providers:
  tabby:
    compat:
      streamIdleTimeoutMs: 3600000
      streamFirstEventTimeoutMs: 1800000
```

(or the `PI_STREAM_IDLE_TIMEOUT_MS` / `PI_STREAM_FIRST_EVENT_TIMEOUT_MS` environment variables).
`rocm/tabbyapi/0003-stream-keepalive.patch` sends an empty delta every 5 s while output is buffered, which keeps
proxies and plain idle-socket timeouts from closing the connection, but clients that only count non-empty deltas as
progress (omp does) still need the higher limit.

`rocm/tabbyapi/0004-image-decode-400.patch`: an image payload PIL cannot decode (for example a PNG whose 8-byte
signature is missing) gets HTTP 400 with its size and first bytes instead of an unhandled 500.

Which to run: 262K needs no YaRN and only 12 more CPU experts per layer than 192K; take 512K only when sessions
actually pass 262K.

### KV streaming: the context's K/V in RAM (`EXL3_KV_STREAM=1`)

The QSA attention reads only ~2K selected positions per query (512 indexer blocks of 4 tokens plus the newest
tokens), so the full K/V of a long context does not have to sit in VRAM. With `EXL3_KV_STREAM=1`, every quantized QSA
cache layer of at least 64K tokens (the main model's 12 attention layers and the MTP layer) keeps its K/V and the raw
indexer keys in pinned, device-mapped host memory, in exactly the resident layout. The design follows Strata's KV
streaming (MIT):

- **Decode and verification** read a VRAM pool of slots, one slot per 4-token block (8192 slots = the 32K
  most recently selected positions, ~35 MB per layer). After the block selection, one kernel
  (`kv_stream_resolve`, one workgroup) stamps the blocks it finds, claims the missing ones, takes victims with a clock
  sweep that never evicts a block the same call reads, and rewrites the selection as slot rows; a second kernel copies
  the missing blocks from the host copy. Slots are keyed by physical cache block, and every write to the host copy
  (new tokens, page copies for prompt caching) drops the slots it touches, so a slot is never stale. Measured miss rate
  in generation: ~0.4% of lookups.
- **Prefill chunks** copy the job's pages into one VRAM image of a layer, shared by all streamed layers (DMA for runs
  of consecutive pages, a gather kernel for scattered ones; ~28 GB/s, ~15 ms per layer at 400K tokens), and read it
  with the unchanged sparse prefill kernel.
- Contexts below the sparse threshold (2051 tokens) run through the slot reader with every position selected,
  which is exactly dense attention, instead of reading the host copy over PCIe on every step.
- The pooled indexer plane, which every block selection scans, stays in VRAM (64 bytes per token per layer).

The attention reads exactly the values it would read from a resident cache: with `EXL3_KV_STREAM_VERIFY=1` every call
also runs the reader straight over the host copy and compares, and 761K query rows (prefill chunks, verification
windows, dense and sparse regimes, prompt-cache reuse) matched bit for bit (`rocm_tests/kv_stream_check.py`).

At 512K it frees ~8 GB of VRAM (K/V 6.9 GB, raw indexer keys 1.6 GB, the MTP layer's 0.7 GB, less 0.6 GB of staging
and 0.5 GB of slots), which holds 88 more experts per layer on the GPU. Measured on the same day, through TabbyAPI,
same tests as the table above:

| 512K (YaRN x2) | KV in VRAM | KV streaming |
|---|---|---|
| CPU experts per layer | 444 | **356** |
| VRAM / RAM available after load | 24.5 GB / 15.5 GB | 24.2 GB / 13.9 GB |
| decode, short code edit | 61.5-61.7 tok/s | **67.3-68.0 tok/s** |
| needle test at 398,902 tokens | 3/3 | 3/3 |
| prefill of that prompt | 754 s (529 tok/s) | 401-445 s (897-996 tok/s) |
| decode at that context | 42.0 / 35.7 tok/s | 43-44 / 40-41 tok/s |

The cold 400K prefill varies a lot between runs on this machine (the KV-in-VRAM profile did it in 320 s on
2026-10-01 and in 754 s here); read the prefill row as "not slower", not as a 1.7x gain. At the same expert split,
streaming costs ~3% of decode speed at short contexts (the resolve and copy launches); the extra GPU experts more
than repay it. The RAM side: the K/V take ~9 GB of pinned RAM at 512K, and the experts that move to the GPU free ~8 GB,
so ~1.5 GB less is available. Without the variable, nothing changes.

**Served profile since 2026-10-05:** 512K (YaRN x2), `EXL3_KV_STREAM=1`, `max_batch_size: 5` (up to five requests
decode together), `cpu_moe_split_experts: 362` with `EXL3_GDN_REPLAY=1` (380 before it: each slot beyond the first
needed ~6 more CPU experts per layer, ~2 with replay), plus the concurrency switches below (including
`EXL3_MB_OVERLAP=1`). The 400K needle run with
replay: 3/3, decode at that context 45 / 34 tok/s; at 380 without replay, prefill 350 s (1,140 tok/s) and ~9.4 GB of
RAM still available afterwards.

### Several requests at once (`max_batch_size: 2`)

Agent clients run sub-agents in parallel: over three days of one coding agent on this box, 26% of the requests
arrived while another one was running (up to five deep), and with `max_batch_size: 1` they waited 20 s at the median
and up to 9 minutes. exllamav3's generator batches jobs, and the eager QSA path handles several sequences, so two
slots need no engine change. Measured through TabbyAPI on the 512K profile, sampled 800-token answers with thinking
(`rocm_tests/conc_test.py`), each case twice:

| | 1 slot, KV in VRAM (444) | 2 slots, KV in VRAM (444) | 2 slots + KV streaming (362) |
|---|---|---|---|
| one request alone: code / prose | 41-43 / 35-43 tok/s | 41-46 / 37-41 tok/s | **50-53 / 41-51 tok/s** |
| two at once: each | ~42 (the second waits for the first) | 27-29 tok/s | 33-41 tok/s |
| two at once: total | 41-42 tok/s | 51-52 tok/s | **63-67 tok/s** |
| the second request's first token | 19.3 s | 1.6 s | 1.5 s |

A request alone runs as fast with two slots as with one. Two at once each decode slower than alone, since the
CPU experts and the attention now serve two sequences per step, but together they deliver ~50% more tokens and
neither waits for the other. Speculative drafts stay on for both (coupled drafts only apply to a single job). A
short request that arrives while a long prompt is being read is admitted between the prompt's chunks; how fast it then
decodes is the subject of the next section.

Three slots (`max_batch_size: 3`, 368 CPU experts per layer) load and work, but add no throughput: one request
alone runs the same (50-52 code / 40-45 prose tok/s), three at once decode at 22-23 tok/s each, 64 tok/s together,
the same total as two. A third slot only trades the third request's wait for a slower run of all three. Four slots (374) and five (380)
behave the same way: alone 45-50 code / 36-45 other tok/s, four at once 17-19 tok/s each and five at once 13-14 each,
60-64 tok/s in total; the box's decode throughput is the ceiling, the slots decide who waits. (Without speculative
drafts beside other jobs, below, three at once reach 74-75 and five 82-83 tok/s.)

**1M tokens with Q8 KV does not fit a 60 GB machine safely.** With a YaRN x4 directory (`factor: 4.0`,
`max_position_embeddings: 1048576`) and KV streaming, the 1M profile loads at 368 CPU experts per layer (24.1 GB of
VRAM, short code edit 66-67 tok/s), but the pinned K/V of 1M tokens (~18 GB with the MTP layer) leaves only ~3.8 GB
of RAM available after load, and starting a ~980K-token request took it under 3 GB within a minute (the test stopped
the server there, before the kernel's OOM handling could). It needs less RAM per token (a 6-bit KV cache saves ~3.6
GB at 1M) or more RAM.

### Long prompts, edited history and streaming beside other requests

Three things made several agent sessions on one box slower than the slot count suggests. All three are on by default
in the served profile; the measurements are the 512K five-slot profile through Tabby.

**Decode between prompt chunks** (`EXL3_DECODE_SHARE`, default 0.5). The generator used to run one prefill chunk
(8192 tokens, ~6 s at 126K) and then a single decode round for the other jobs, so a request decoding beside a long
prompt got one round every ~6 s. Now each prefill round that ran beside decoding jobs is followed by decode-only rounds
for half its duration (as in Strata's `STRATA_BATCH_DECODE_SHARE`); a prompt whose remainder fits one chunk is still
read at once. `rocm_tests/conc_long.py` (a code edit 15 s into a 126K-token prompt): the edit decodes at 4.1-4.2
chunks/s while the long prompt is read instead of 0.3, and the long prompt's first token comes at 115-118 s instead of
94 s.

**Generator steps off the event loop** (`EXL3_ASYNC_THREAD=1`, set in the served launcher). `AsyncGenerator` ran each
synchronous step on the server's event loop, so during a multi-second prefill step no stream was written: in the test
above the server produced the edit's first token after 15 s but the client saw it after 44-51 s, and the last token
~23 s after the server finished. The steps now run on one dedicated worker thread; loop-side changes (enqueue, cancel,
output constraints) are queued and applied by the worker between steps, so only that thread touches the generator.
The edit's first token arrives after 17.6 s and the edit completes before the long prompt's first token. Single and
two-request decode speeds are unchanged (code 41-48, prose 35-41, two at once 59-65 total); clients that disconnect
mid-stream, alone or beside another request, are cancelled cleanly.

**Recurrent checkpoints over the whole conversation** (`EXL3_STASH_LADDER`, default 1). The hybrid model can only
resume a cached prefix from a stashed GDN state at or below the first changed token. The stash holds ~18 states
(`sysmem_recurrent_cache: 2048`, 111 MB each) and was LRU, so a long conversation kept only its latest ~36K tokens of
checkpoints. Agent clients that prune or rewrite older history then re-read everything: four days of production logs
had 57 mid-conversation full re-reads of 50-340K-token prompts (71 minutes of prefill, during which the other slots
slowed down too). The stash now drops the checkpoint whose loss costs the least replay: the gap it leaves on its
conversation's page chain, a conversation's latest checkpoint counting four times (`EXL3_STASH_LADDER_TIP`), discounted
by the conversation's idle time (`EXL3_STASH_LADDER_IDLE`, 600 s). A conversation keeps a ladder of checkpoints over its
whole length. `rocm_tests/prune_api.py` (a 100K conversation built over 30 turns, then turn 3 at ~54K rewritten): LRU
reused nothing and took 71.8 s to the first token; the ladder resumed from 49,152 and took 39.6 s, the rest being the
changed text itself. Unchanged next turns are unaffected (2.8-2.9 s). `rocm_tests/stash_ladder_unit.py` checks the
policy on a mock page table (100K conversation: largest gap 8K instead of 64K).

**No speculative drafts from three jobs on** (`EXL3_MTP_BATCH_MIN=3`, `EXL3_MTP_BATCH_DRAFTS=0`, set in the served
launcher). With most experts on the CPU every verify row costs expert reads, and different conversations route to
different experts, so beside other jobs the MTP drafts cost more than they win (Strata decodes its batch slots without
drafts for the same reason). With three or more decoding jobs a round now decodes one token per job without drafts;
the MTP layer still writes its K/V for that position from each job's carry state (one batched pass), so a job left alone
drafts again at once. Through Tabby, 800-token sampled requests, five slots (`rocm_tests/conc_test.py`):

| at once | drafts always (before) | 1 draft from 2 jobs | no drafts from 2 jobs | **no drafts from 3 jobs (served)** |
|---|---|---|---|---|
| 1 | code 48-52, prose 38-45 | same | same | same |
| 2 | 59-61 tok/s total | 62-67 | 57-63 | 60-63 (drafts kept) |
| 3 | ~64 | | | **74-75** |
| 5 | 61-62 (13-15 each) | 68-72 | 79-81 | **82-83 (17-18 each)** |

`rocm_tests/mtp_rejoin_api.py` checks the hand-back: a long answer beside a short one, then alone again, decodes as fast
as the same request alone (257 vs 235 chars/s).

**Prompt lookup beside other jobs** (`EXL3_MTP_LOOKUP_BATCH=1`, served launcher). Prompt lookup (a job whose recent
tokens recur earlier in its context drafts the earlier copy's continuation, ~2x on code edits) used to apply to a job
alone only. In a batch it now replaces a job's MTP draft (or the no-draft round's single token) with the lookup
continuation. The MTP layer ran or the carry round writes position K, so the post-verify MTP update is the drafted
path's. The verify window is one width for the batch, so the other rows are padded; the lookup is used when its rows
add at least half as many draft tokens as the padding adds verify rows, and its accept rate tunes the same match
threshold as the single-job lookup. `rocm_tests/conc_edit_api.py` (each request renames a method in a different
140-line block and outputs the block, greedy):

| | lookup alone only | lookup in batches (served) |
|---|---|---|
| 2 edits at once | 66-77 tok/s total | 71-83 |
| 3 edits at once | 70 (24 each) | **100 (35-38 each)** |
| free text, 2 / 5 at once | 57-62 / 81-82 | 57-63 / 80 |

**GDN rewind by replay** (`EXL3_GDN_REPLAY=1`, served launcher). Each cache slot cost ~566 MB of VRAM, almost all of it
GDN recurrent state: fp32 [slots, max_history + 1, 48, 128, 128] per layer over 36 layers, where the four history
states (max_history 4, for prompt-lookup windows) only exist to rewind rejected draft tokens. With replay a slot keeps
two states: the current one and the state the verify pass started from. The verify pass stores each token's
recurrence inputs instead (normalized k, raw v, decay and beta, ~20 KB per token and layer), and a rewind re-runs the
accepted tokens from the snapshot in one batched launch (`batched_state_replay`) with the recurrence kernels' exact
arithmetic, so the rewound state is bit-identical to the stored one (`rocm_tests/gdn_replay_unit.py`: every accepted
count, bsz 1 register kernel and bsz 3 128-column kernel, permuted slots). The register kernel, the 128-column kernel
and the bsz-1 megakernel all take the replay buffer; graph capture is skipped for a replay pass.

That frees ~340 MB per slot, 1.7 GB at five slots, and the five-slot 512K profile now loads at 362 CPU experts per
layer instead of 380 (400K needles 3/3, no OOM):

| five slots, 512K | 380, history (before) | **362, replay (served)** |
|---|---|---|
| code alone | 45-48 tok/s | 50-52 |
| prose / other alone | 36-45 | 36-47 |
| code edit alone | 66-97 | 88-93 |
| three edits at once, each | 35-38 | 37-40 |
| five at once, total (each) | 82-83 (17-18) | 86-88 (18-19) |

**Two micro-batches per decode step** (`EXL3_MB_OVERLAP=1`, served launcher; needs the `greenlet` package). With
several rows decoding, the GPU and the CPU expert worker mostly take turns: per MoE layer the GPU runs attention, the
router and its own experts, then waits for the worker's tail experts, and the worker waits while the GPU does the
next layer's attention. Measured per step with `rocm_tests/batch_prof.py` (no drafts, mcs 362), the worker computes
~35 us per selected CPU expert (~53 GB/s, RAM bandwidth), so its time grows linearly with the rows, while it idles
13-17 ms per step:

| rows | step | worker computing | worker idle | GPU waiting on the worker |
|---|---|---|---|---|
| 1 | 19 ms | 7 ms | 13 ms | 7 ms |
| 2 | 34 ms | 18-22 ms | 14 ms | 20 ms |
| 3 | 41 ms | 25 ms | 16 ms | 21 ms |
| 5 | 59 ms | 41 ms | 17 ms | 32 ms |

With at least `EXL3_MB_OVERLAP_MIN` (3) rows, the generator splits the batch into two micro-batches and
`Model.forward_overlap` runs each forward in a greenlet on the same stream, switching at every CPU-split MoE layer
just before the collect: micro-batch A hands its experts to the worker, then B's attention and GPU experts are queued
while the worker computes A's, and so on. Stream order alone keeps the GPU work correct; the second micro-batch takes
its own static workspaces (`g_tensor_cache.tag`), since buffers such as the hyper-connection mix and the routed sum
are still owed to the first one across the switch. The dense weights are read twice per step, which is why two rows
gain nothing and the split starts at three. `rocm_tests/mb_overlap_check.py` compares the interleaved run with the
same split run one micro-batch after the other: the steps until the first argmax difference and the logit
differences before it (20 steps, 1.18) are within the run-to-run spread of the sequential mode itself (24, 1.29);
the extra VRAM is negligible.

| five slots, mcs 362 | off | **on (served)** |
|---|---|---|
| generator, no drafts: 3 / 5 rows | 66.6 / 78.3 tok/s | 74.6 / 87.7 |
| API: five requests at once, total | 82.6-84.2 | 87.0-88.0 |
| API: three code edits at once, total | 78.4-84.0 | 89.3-90.5 |
| single requests, MTP rejoin after a batch | unchanged | unchanged |

**Tail skip for CPU experts** (`EXL3_MOE_TAIL_SKIP=7`, served launcher). Strata's route tail skip on the CPU split:
in a decode job, a CPU-resident expert that every row ranks 7th or lower among its 10 picks (by routing weight) is not
computed, and its share of the routed sum is dropped (the other picks keep their weights). It skips ~45% of the CPU
picks. Teacher-forced 3-token windows (`rocm_tests/tail_skip_check.py`, 1,800 tokens of prose, code and chat): KL
0.037 against no skip with a run-to-run floor of 0.0098, top-1 94.1% (floor 97.1%), forced-text perplexity x0.995.
Task level, iqbench through the API on the same build, seeds and settings (MMLU-Pro 80, MATH-500 level 4-5 30,
HumanEval 60, thinking on): 71 / 29 / 56 correct with and without the skip, one question either way on MMLU-Pro and on
HumanEval. MTP decode, one request: code 72.9 -> 90.5 tok/s, prose 58.0 -> 64.5.

**Short prompts read together** (`EXL3_PREFILL_GROUP=1`; needs `greenlet`; off in the served launcher since 2026-10-10 while two decode hangs at 200K+ contexts that followed its deployment are investigated). A prompt chunk streams
every CPU expert that enough of its tokens route to over PCIe, so a short chunk pays a near-fixed cost: through the
Generator (`rocm_tests/prefill_short_ab.py`, mcs 362), 1K tokens take 2.3 s, 2K 2.75 s, 4K 4.1 s and 6K 5.1 s, about
1.7 s of fixed cost. An agent turn adds 1-6K tokens, so with several agents each turn pays it again. (The streaming
threshold, `EXL3_MOE_STREAM_T`, is at its best at the default 8 for every length from 1K to 6K: 4, 12, 16 and 24 were
all as fast or slower. Strata's CPU share for short chunks, `STRATA_PREFILL_CPU_SHARE`, splits the same work by
measured time; the static threshold already sits at that balance here.)

When several jobs have a prompt chunk pending in the same prefill round and their chunks fit in one chunk together
(`max_chunk_size`, so the VRAM a round needs is what the load budgeted for), each job's chunk forward runs in a
greenlet, and at every CPU-split MoE layer they meet: the CPU and streamed experts run once over all of their rows,
and each job gets its rows back (`generator/prefill_group.py`). Attention, the GDN layers and the GPU-resident
experts still run per job. The first-token logits after a grouped prefill differ from the separate ones by as much
as two separate runs differ from each other (KL 0.0005-0.08 against 0.0007-0.03 and 0.0009-0.10, same top token;
`rocm_tests/prefill_group_check.py`).

| short prompts arriving together, served profile (MTP on), until all have a first token | off | **on (served)** |
|---|---|---|
| 3 x 2K tokens | 8.6-8.8 s | 6.6-6.7 s |
| 5 x 1.5K tokens | 12.6-13.0 s | 9.9-10.1 s |

(`rocm_tests/conc_prefill_api.py`, warm n-gram rows, four rounds per run, two runs per mode. Through the Generator
without MTP: 1K + 2K + 3K together 8.0-9.7 -> 6.6-6.8 s.)

`EXL3_PREFIX_LOG=8192` (served launcher) prints one line per started prompt of at least that many tokens: how far its
pages match the cache, whether the first miss is changed content or an evicted page, the checkpoints below it and what
was reused.

### Capability: Flash-Next 3.05 bpw vs the dense 27B

Same harness for both (`rocm_tests/iqbench.py`, through the TabbyAPI endpoint, thinking on, temperature 0.6 /
top-p 0.95 / top-k 20, one fixed seed per question, a 10K-token budget per answer counted as wrong when hit):

| | Qwen3.8-Flash-Next 3.05 bpw | Qwen3.8-27B 3.5 bpw (heretic) |
|---|---|---|
| MMLU-Pro, 80 random questions (10 options) | **90.0%** | 87.5% |
| MATH-500, 30 level-4/5 problems | **93.3%** | 90.0% |
| HumanEval, first 60 problems (executed tests) | 93.3% | **95.0%** |

Paired per question: of 170, 152 are right for both, 4 only for Flash-Next and 2 only for the dense model. A tie
within noise; Flash-Next thinks ~20% longer on MMLU-Pro. Flash-Next is the faster of the two on this box with a
192K context; the dense model fits entirely in VRAM and has the shorter prefill.

Decode step, by the numbers (`rocm_tests/prof_step.py`, one token):

| stage | before | now |
|---|---|---|
| CPU expert kernel output | all zeros (bug) | correct |
| gated-residual mix (96 sites) | 154 us/site | 26 us/site |
| routed + shared experts on GPU | per-expert launches + one host sync per layer | 7 launches per layer, no sync |
| CPU share of expert activations | 68% (placement was effectively uniform) | 46% (frequency-guided), 25-28% once adapted to a coding session |
| step time | 37.5 ms | ~20 ms (general placement) |

The CPU side is bound by DRAM bandwidth: the expert kernel streams ~50 GB/s of the ~64 GB/s the platform
reads. At 46% CPU share that is ~10 ms of CPU work per token, of which the GPU hides only the part that overlaps
its own experts of the same layer (a layer's experts depend on its attention output, and the next layer on
all of them). More VRAM for experts is therefore the main lever: each extra GPU expert per layer costs ~88 MB.

## Running Flash-Next

```bash
# download (85 GB), then collect the per-layer expert statistics once (writes expert_stats.json into the model dir;
# a copy for this model is in rocm_tests/expert_stats/)
hf download turboderp/Qwen3.8-Flash-Next-exl3 --revision 3.05bpw_h5_ng5 --local-dir models/Qwen3.8-Flash-Next-3.05bpw
python rocm_tests/moe_stats.py -m models/Qwen3.8-Flash-Next-3.05bpw

# generate: 346 of 512 experts per layer on the CPU (166 on the GPU), 12 worker threads
EXL3_NOGRAPH=mlp,gdn,moe python rocm_tests/moe_gen.py -m models/Qwen3.8-Flash-Next-3.05bpw \
    --mcs 346 --mct 12 --cache 131072 --kv_bits 8
```

TabbyAPI (`config.yml`), the profile above:

```yaml
model:
  model_name: Qwen3.8-Flash-Next-exl3-3.05bpw
  max_seq_len: 196608
  cache_size: 196608
  cache_mode: Q8
  chunk_size: 8192             # prefill ~2x faster than 2048; its buffers need ~20 more CPU experts per layer
  cpu_moe_split_experts: 380   # experts per layer on the CPU; 360 with chunk_size 2048, 346 with 128K and no MTP
  cpu_moe_threads: 12
  vision: true                 # the 3.05 branch has a 5-bit tower
  vision_offload: true         # keep the tower in pinned RAM
draft_model:
  draft_mode: mtp              # the model's own MTP layer; "disabled" for plain decoding
  draft_num_tokens: 2
  draft_cache_mode: Q8
memory:
  sysmem_recurrent_cache: 2048
sampling:
  override_preset: flashnext_defaults   # see below
```

Sampling defaults matter. Many agents send no `temperature` / `top_k` / `top_p`, and TabbyAPI's own defaults then
sample temperature 1.0 over the full 248K vocabulary. Over a few thousand tokens of thinking that drifts into word
salad. Set the model's `generation_config.json` values as non-forced defaults in a sampler preset
(`sampler_overrides/flashnext_defaults.yml`):

```yaml
temperature: {override: 1.0, force: false}
top_k: {override: 20, force: false}
top_p: {override: 0.95, force: false}
```

Environment for the prompt-lookup drafts (`max_history` must cover the lookup window, see below):
`EXL3_MTP_LOOKUP=4 EXL3_MTP_LOOKUP_MAX=4`, with `rocm/tabbyapi/0002-mtp-lookup-max-history.patch` applied
(`install_tabbyapi.sh` applies all patches in `rocm/tabbyapi/`).

Run TabbyAPI with `EXL3_NOGRAPH=mlp,gdn,moe,attn` (MoE models need `moe`: the CPU-offloaded expert path cannot run
inside a HIP graph, and loading fails with `Graph update failed` in `run_single_expert` otherwise; eager `attn` costs
nothing at decode and avoided a rare graph-replay crash under agent load). Graphed decode modules used to grow VRAM
on ROCm: every argument update of an instantiated graph (the attention graphs update sequence lengths and block
tables every step) takes a fresh kernel-argument slot from 132 KiB device-memory chunks that are only released with
the graph exec, ~10 KiB per generated token, until VRAM ran out (issue #4). `Graph` now re-instantiates its exec
after 2048 argument updates (`EXL3_GRAPH_REINSTANTIATE`). `rocm/scripts/run_tabbyapi.sh` defaults to
`mlp,gdn`, which is for the dense models. Memory at this setting: 21.9 GB VRAM, ~33 GB RAM for the CPU experts, the
rest of RAM as page cache for the n-gram table.

Prefill (`rocm_tests/prof_prefill.py`, 3.05 bpw, per chunk after 8K of context):

| chunk | time | tok/s | MoE (expert streaming) | PLE (n-gram rows) | GDN | attention |
|---|---|---|---|---|---|---|
| 2048 | 3.4 s | 600 | 2.2 s | 0.51 s | 0.25 s | 0.23 s |
| 8192 | 8.7 s | 945 | 3.7 s | 1.80 s | 1.36 s | 0.89 s |

The CPU-resident experts cross PCIe once per chunk however many tokens it holds, so larger chunks amortize them
(the lever [Strata](https://github.com/Niko1221/Strata) measured on the same GPU). The n-gram rows of a chunk are
gathered from the page cache / SSD on the host (~0.22 ms per token), and the PLE layer sits at the front of the
forward pass, so the GPU used to wait for them. The generator now predicts the next prefill chunk with the same
chunking rules and the PLE layer stages its rows on the worker thread while the current chunk runs
(`EXL3_NGRAM_PREFETCH_NEXT`, default on; a wrong prediction only costs the staging work): 2048-token chunks
600 -> 680 tok/s, 8192-token chunks with it ~990 tok/s (16K prompt, `rocm_tests/prefill_bench.py`). Generation
after an 8192-chunk prefill agrees with a 2048-chunk reference at 96.4%, flat over 2K generated tokens (97.5% with
the same chunking): the rounding of the different chunking, not a drift.

A kernel-level profile of one 8192-token chunk (`rocm_tests/kprof_prefill.py`) then showed the Gated DeltaNet
layers spending more on layout copies than on their convolution: the (tokens, 10240 channels) projection was
transposed to channels-first and converted to bf16 for the conv kernel (two strided copies, ~15 ms per layer at
8192 tokens, the conv itself 0.7 ms). The long-sequence conv kernels now read the projection in place through the
transposed view and convert in the kernel (`EXL3_GDN_CONV_CL`, default on): 15.3 -> 0.7 ms per layer, ~0.5 s per
8192-token chunk. The conv state is bit-identical; outputs differ by at most one bf16 step, the input no longer being
rounded to bf16 before the convolution.

With the n-gram rows warm in the page cache (`prefill_bench.py --warm`; comparing configurations on cold rows
mostly measures the SSD), the chunk is bound by GPU work. The batched expert tier's down projection now writes fp16
(the per-expert path's precision) with the routing weights applied in fp32 before the accumulation
(`EXL3_MOE_RECON_DOWN_HALF`): rocBLAS runs its fp32-output GEMM on a SIMD kernel and the fp16-output one on the
matrix cores. 32K-token prompts, warm: 1,325 -> 1,415 tok/s.

The QSA sparse attention of a prefill chunk runs the gathered decode kernel per query row; a launch-parameter
sweep on gfx1100 (block 16/32/64/128, 2/4/8 warps, 1/2/3 stages) found single-stage software pipelining best:
701 -> 483 ms per 8192-token chunk at 16K of context (`EXL3_QSA_NS`, default 1; `EXL3_QSA_BN`, `EXL3_QSA_NW`), and
1,410 -> 1,480 tok/s on warm 32K prompts. Streaming every routed expert to the GPU instead of leaving the cold tail
to the CPU (`EXL3_MOE_STREAM_T=1`, what Strata does from 1024-token chunks) is 20-30% slower here: a 16-core CPU
computes the tail in parallel with the GPU.

Host memory: every prefill stashes recurrent checkpoints (~3 MB per GDN layer each) that are freed again on eviction.
On glibc's brk heap those freed chunks stayed resident, so the server's anonymous RSS grew by ~0.3-0.5 GB per
32K-token prompt and never came back (issue #1). The generator now serves allocations of 1 MiB and more from their own
mappings (`mallopt(M_MMAP_THRESHOLD)`, `EXL3_MMAP_THRESHOLD`, 0 disables), which returns them to the OS on free:
measured on a 30-turn agent session growing from 30K to 66K tokens, RSS rises by the recurrent-cache budget
(`sysmem_recurrent_cache`) and then stays flat.

Stall watchdog: once, a request never finished. The server spun in a device synchronize and the CPU expert worker
waited for work, while `/health` still answered. A generator iteration that runs longer than `EXL3_WATCHDOG_S`
(default 300 s; a normal one takes milliseconds to a few seconds) now dumps every thread's stack to stderr and
exits the process, so a supervisor (systemd `Restart=always`) brings it back. The request fails instead of hanging
forever, and the stack dump shows where it stopped.
The watchdog thread is Python, and a hung stream can block the generator inside a call that keeps the GIL (a
pageable host-to-device copy waits for the stream): one hang was caught after 1178 s instead of 300. A C-level
`faulthandler` timer, armed for each iteration 30 s past the limit, is the backstop; it needs no GIL, dumps the
stacks and exits with status 1.

## What the MoE work changed

Correctness (all found by comparing cached decode logits against a no-cache prefill, `rocm_tests/decode_diff.py`):

- **CPU experts returned zeros.** The activation clamp used `+inf` as "no limit"; the extension builds with
  `-Ofast`, whose finite-math assumption lets clang fold `min(x, inf)` / `clamp(u, -inf, inf)` to 0. Now
  `FLT_MAX`. The ISA-tier test compared tiers against each other, so all-zero tiers passed; it now rejects
  all-zero outputs.
- **Shared-expert gate.** `block_reduce_sum_broadcast_f` stored the result from every lane of warp 0 into one
  shared slot; after a `shfl_down` reduction only lane 0 holds the sum, and on RDNA3 another lane won.
- Kernels that cannot launch on gfx11 (64 KB LDS per workgroup) are routed around: the deterministic int8
  router GEMM (97 KB) and the fused `exl3_moe` prefill kernel (90 KB). The fused decode kernels
  (`run_bszN`, NVIDIA `mma` emulated) still give wrong results on RDNA3 and are bypassed.
- Expert placement from a stats file permutes the router rows after load, so those rows must not be
  deferred-loaded.

Speed:

- `exl3_rdna3_moe_decode` (quant/exl3_rdna3.cu): the routed experts of a decode batch (up to 16 tokens) as
  prep -> gate/up matmul -> activation -> down matmul -> fixed-order combine, one matmul entry per
  (token, slot) with device-built pointer tables. Entries whose expert lives on the CPU get a null pointer
  and the RDNA3 matmul kernel skips them. No host round trip (the generic path read expert counts back
  every layer).
- `gr_mix` on gfx11 (hc_mix.cu): the Qwen3.8-Flash-Next hyper-connection mix (4 streams, rank 320, 13 MB of
  fp16 tables per site) ran at ~90 GB/s with the NVIDIA-tuned kernels. One wave per (row, stream) for the
  projection, a one-block head kernel, one wave per (column quad, stream) for the up-gate: 154 -> 26 us.
- Router GEMV with 16-byte loads.
- Frequency-guided placement: `rocm_tests/moe_stats.py` counts router selections per layer on the model's own
  qbench conversations plus text; an `expert_stats.json` in the model directory then keeps each layer's
  hottest experts in VRAM. The default dynamic hot/cold swapping converges slowly (bounded swaps per sweep,
  each re-reading experts from disk between requests) and stayed near uniform placement in practice.
- The fp16 source copies of the hyper-connection tables are released after load on ROCm (the prefill path
  now works from the folded copies): 1.3 GB VRAM, about 14 more GPU experts per layer.
- Workload-adaptive placement. Offline, on 2000-token generations (`rocm_tests/route_trace.py`,
  `place_sim.py`), general-purpose statistics leave 38-52% of decode picks on the CPU, while placement fitted
  to the first half of the same task leaves 16-24% on the second half. The statistics now only seed the
  order and dynamic swapping adapts it between requests. Swaps no longer re-read the checkpoint: with the
  worker's expert arena shared and page-locked (now the default on Linux), the hot expert's block is DMA'd
  out of RAM and unswizzled into the GPU slot, and the cold one is swizzled back into the same arena block
  (~16 -> 1.6 ms per swap, verified bit-exact with `EXL3_MOE_CPU_SWAP_VERIFY=1`). A sweep after a request
  takes ~0.5 s. The price is a domain switch: after a run of coding requests a chat request sees more CPU
  experts than with the static order, until the next sweeps.
- The learned placement persists: each sweep folds the hit histograms into an exponential average over
  checkpoint expert ids and writes `expert_stats_learned.json` next to the model, which the next load uses as
  its starting order (`EXL3_MOE_LEARN=0` disables). After a restart the first coding request already runs at
  a CPU share of 0.15 (0.47 from the shipped statistics), chat at 0.42, and sweeps shrink to 0.1-0.4 s.
- The shared expert runs inside the MoE decode pipeline (one extra pair per token, its own bitrate):
  decode step 22.3 -> 20.0 ms.
- n-gram table opened with `POSIX_FADV_RANDOM`: every page-cache miss used to pull a full readahead window
  for a ~100-byte row (cold 16K prefill 156 -> 444 tok/s).

Prefill is the weak spot: every 2048-token chunk needs all 512 experts of every layer, so the ~32 GB of
CPU-resident experts cross PCIe once per chunk (~1.2 s), plus the n-gram rows from disk (prefetched one chunk
ahead). Measured 450-800 tok/s depending on the page cache (32K prompt: ~40-70 s). Larger chunks would amortize
the transfer but run out of VRAM beside 166 GPU experts per layer.

MTP drafting pays off since the decode path got cheaper: with 2 draft tokens, acceptance is ~0.9 on code
(46 -> 60 tok/s in the generator, 74 through TabbyAPI with adapted placement) and ~0.55 on prose (roughly
break-even). A verify step touches the union of the drafted tokens' experts, which is why 3 draft tokens and
dynamic drafting were not better. Before the kernel work MTP was a net loss.

Drafting and placement additions (4.05 bpw, measured with `rocm_tests/speed_ab.py` / `gen_check.py`; the prompt
lookup and mid-generation adaptation ideas come from [Strata](https://github.com/Niko1221/Strata)):

- **Gumbel-coupled MTP drafts** (`EXL3_MTP_COUPLED`, default on). Under temperature sampling the MTP used to draft
  its argmax, accepted with the target's probability of that token. Now, for a single job whose verification
  window is presampled, the round draws its noise seed before drafting and the MTP samples each draft position
  with the job's own sampler and the Gumbel noise the target uses at that position. The target's samples are
  unchanged (each position still gets fresh noise), so the output distribution is exact
  (`rocm_tests/dist_check.py`: coupled vs uncoupled token distributions differ no more than two uncoupled runs);
  the draft simply agrees with them more often. Prose at temperature 1.0 / top-k 20 / top-p 0.95, three seeds:
  acceptance 0.48 -> 0.58, 1.96 -> 2.16 tokens per round.
- **Prompt lookup beside MTP** (`EXL3_MTP_LOOKUP=4`, `EXL3_MTP_LOOKUP_MAX=4`). When the last 4+ tokens occurred
  earlier in the context, a round drafts the continuation of that copy (up to 4 tokens) instead of running
  the MTP layer; the MTP K/V of the accepted positions is written from the target's hidden states afterwards.
  The match threshold tunes itself (+2 when a lookup round loses more than half its draft, -1 when all of it
  is accepted), so free text rarely triggers it. Rewriting a source file with a small change: 44.9 -> 90.3
  tok/s greedy (4.97 tokens per round, 99.7% accepted), 54 -> 76 tok/s sampled; prose unchanged. A window of
  6 was slower than 4 (7-row verification). Needs a recurrent rollback history of the window
  (`max_history`, ~113 MB of GDN state per step: 4 more CPU experts per layer at 192K).
- **Placement adapts mid-generation.** Pending swap sweeps also run between two forward passes of a long
  generation (`EXL3_MOE_CPU_SWAP_MIDSTREAM_MAX`, default 96 swaps), not only when the queue drains; generation
  fidelity is unchanged (argmax agreement vs a prefill reference 0.9758, same as without swaps). Sweeps build
  their hot/cold lists without per-element tensor reads and persist the learned placement only between
  generations (0.25 -> 0.20 s per 98 swaps).

The CPU <-> GPU handoff flags now use HIP stream memory operations (the hipified lookup of the CUDA driver
symbols never resolved, so every wait and write ran as a kernel): decode step 21.3 -> 19.4 ms.

---

# Dense models (Qwen3.8-27B)

## Results (RX 7900 XTX 24 GB, ROCm 7.2.4, PyTorch 2.13.0+rocm7.2)

Decode speed, greedy, code-style prompt, 8-bit KV cache (DFlash2 draft KV 4-bit), measured with
`rocm_tests/bench_long.py` after a prompt of the given length:

| Context | DFlash2 (default) | MTP | No draft |
|---|---|---|---|
| 2K | **157 tok/s** | 108 tok/s | 38.5 tok/s |
| 32K | **147 tok/s** | 92 tok/s | 36.3 tok/s |
| 99K | **107 tok/s** | 66-68 tok/s | - |

(No-draft and MTP columns measured before the latest rounds; DFlash2 re-measured with direct tile-word loads.)

Short prompts, 512 generated tokens, greedy (`rocm_tests/bench_gen.py`):

| Workload | DFlash2 | MTP (3 draft tokens) |
|---|---|---|
| Code | 135 tok/s | 101-108 tok/s |
| Explanation | 98 tok/s | 81-82 tok/s |
| Prose / story | 72 tok/s | 70-73 tok/s |

Run-to-run variance is noticeable (occasional runs 10-20% slower); profiling shows the extra time is host
side (GPU idle between launches), not in the kernels.

Through the TabbyAPI OpenAI endpoint, greedy, generating to EOS: code ~186 tok/s, prose ~78 tok/s
(abliterated build with the runtime-ablation sidecar; earlier sampled runs at temperature 0.6 / 400 tokens:
code 94-109, prose 63-66 tok/s).

Prompt processing (prefill): ~1180-1200 tok/s at 32K, ~1090 tok/s at 64K, ~945 tok/s at 99K. Long-context
retrieval (needle in a haystack through the API): 184,656-token prompt with the DFlash2 / 192K profile
and 247,056-token prompt with the MTP / 256K profile, both answered correctly.

For reference, the same GPU with llama.cpp (Qwen3.8-27B IQ3_XXS GGUF + DFlash2 Q8 draft) decoded at
40-53 tok/s.

Speculative decoding speed depends on the text: drafts are accepted far more often on code than on free
prose. All numbers are single-stream (batch size 1).

## Models

| Role | Repository | Size | Contents |
|---|---|---|---|
| Main | [Mia-AiLab/Qwen3.8-27B-EXL3-3.5bpw](https://huggingface.co/Mia-AiLab/Qwen3.8-27B-EXL3-3.5bpw) | 15.3 GB | Qwen3.8-27B, EXL3 3.5 bpw (module-adaptive), `mul1` codebook |
| Draft | [Mia-AiLab/Qwen3.8-27B-DFlash2-EXL3-5.0bpw](https://huggingface.co/Mia-AiLab/Qwen3.8-27B-DFlash2-EXL3-5.0bpw) | 1.47 GB | DFlash2 block-diffusion drafter, EXL3 5.0 bpw |

Main model details (read from the checkpoint):

- 64 layers: 48 Gated DeltaNet (linear attention) + 16 full attention (24 q heads, 4 kv heads, head dim 256).
- Per-module bitrates: MLP 3-bit (most layers) or 4-bit, attention / DeltaNet projections 4-bit, one
  5-bit `o_proj`, `lm_head` 6-bit; embeddings bf16 (kept in system RAM by exllamav3).
- **Built-in MTP head** (4-bit), used by `draft_mode: mtp`.
- **Vision tower included** (27 blocks, bf16, 0.78 GB). The model card says "no vision tower", but the
  weights are in the checkpoint and work.

DFlash2 draft: 5 sliding-window (2048) layers conditioned on target hidden states, drafts 7 tokens per
round (verification batch of 8).

Download:

```bash
rocm/scripts/download_models.sh models
```

## Serving profiles

| Profile | File | Draft | Context | KV cache | VRAM (idle) |
|---|---|---|---|---|---|
| Default, fastest | `rocm/tabbyapi/config.dflash2-192k.yml` | DFlash2 | 196,608 | Q8 (draft Q4) | ~23.6 GB |
| Full context | `rocm/tabbyapi/config.mtp-256k.yml` | MTP | 262,144 | Q8 | ~23.5 GB |

Measured VRAM per component (8-bit KV):

| Component | 8K ctx | 128K ctx | 192K ctx |
|---|---|---|---|
| Main model + cache + recurrent state | 12.45 GB | 16.43 GB | 18.56 GB |
| DFlash2 draft + cache (Q8 / Q4) | 1.55 GB | 2.80 GB | 3.46 / 2.52 GB |
| Vision tower | 0.78 GB | 0.78 GB | offloaded to RAM |

Main KV cost is ~33.9 KB per token at Q8 (16 attention layers x 4 kv heads x 256). DFlash2 with a 256K
context does not fit in 24 GB (the draft cache is allocated for the full context although the draft only
attends to the last 2048 tokens); use the MTP profile for 256K.

The draft KV cache at Q4 gives the same acceptance as FP16 in greedy tests, so the default profile keeps
the main cache at Q8 and quantizes only the draft cache further.

## Quick start

Requirements: Linux, ROCm 7.x (tested 7.2.4) with an RDNA3 GPU, ~20 GB disk for models, 32 GB+ RAM.

```bash
git clone <this repository> exllamav3-rocm && cd exllamav3-rocm

rocm/scripts/setup_env.sh .venv-rocm          # Python 3.12 + torch 2.13.0 (ROCm 7.2 wheels) + deps
source .venv-rocm/bin/activate                 # or: conda activate ./.venv-rocm
ROCM_HOME=/opt/rocm rocm/scripts/build.sh      # builds exllamav3_ext for gfx1100 (~10 min)

rocm/scripts/download_models.sh models
rocm/scripts/install_tabbyapi.sh ../tabbyAPI models
rocm/scripts/run_tabbyapi.sh config.yml ../tabbyAPI
```

The server listens on port 8096 (OpenAI-compatible `/v1/chat/completions`, streaming, tools, images).
Authentication is enabled in the shipped configs: TabbyAPI writes the keys to `api_tokens.yml` on first
start. Set `disable_auth: true` only if the port is not reachable from untrusted machines.

Full-context profile:

```bash
cp rocm/tabbyapi/config.mtp-256k.yml ../tabbyAPI/
rocm/scripts/run_tabbyapi.sh config.mtp-256k.yml ../tabbyAPI
```

Without TabbyAPI (Python API), see `rocm_tests/bench_gen.py`: load `Model.from_config(config)` for the
main model, `Model.from_config(config, component = "mtp")` or the DFlash2 directory for the draft,
`Model.from_config(config, component = "vision")` for images, and create the main `Cache` with
`max_history` equal to the draft length (the DeltaNet layers keep one state per drafted position).

## What changed (vs. upstream exllamav3)

### EXL3 matmul for small batches: `quant/exl3_rdna3*.cu`

Used for every EXL3 linear with up to 144 rows (decode, draft verification, MTP), replacing the NVIDIA
GEMV/GEMM kernels:

- Input transform (sign flips + 128-point Hadamard) runs once per matmul in a small kernel that writes
  the activations in the main kernel's LDS layout.
- One wave per 16x16 weight tile column, k-split across blocks, split-K reduction by the last block to
  arrive (atomic counter), output Hadamard in the epilogue. A single graph-patchable launch pair.
- Trellis words stream through a register prefetch ring built on `raw_buffer_load` and pinned with
  `sched_barrier` (plain loads get folded into load-at-use by InstCombine, which serializes the stream).
- `mul1` codebook decode tuned for RDNA3 instruction rates: two 24-bit multiplies instead of the
  1/5-rate `v_mul_lo_u32`, `v_sad_u8` byte sums instead of the half-rate `v_dot4`, `v_alignbit`
  window extraction; the codebook's affine map is folded into the epilogue so weights enter
  `v_dot2_f32_f16` raw.
- Instantiated for 1-8 bit (and x.5 with `mul1`), rows per pass 1/2/3/4/5/6/8/12/16.
- Multi-matrix mode (`exl3_rdna3_mgemm`, blockIdx.z per entry): projections that share an input run as
  one input-transform launch plus one matmul launch, driven by the existing `MultiLinear` /
  `SlicedMultiLinear` pointer tables: MLP gate + up, Gated DeltaNet qkv + z (8 slices of 2048),
  attention q / k / v (14 slices of 1024). 3.3% less time per speculative round than separate matmuls
  (~320 fewer kernels per round; q/k/v alone is 26-28% faster at 5-8 rows).
- Input-transform prologues, each replacing a separate elementwise kernel: `silu(gate) * up` before
  the MLP down projection (bit-identical to `silu_mul`), the attention output gate `o * sigmoid(g)`
  before `o_proj` (bit-identical to `mul_sigmoid_`), and the Gated DeltaNet gated RMSNorm before
  `out_proj` (one head = one 128-element Hadamard block; matches `gated_rms_norm` to fp16 rounding).
- `mul1` pair packing with `v_sad_hi_u8` (the second byte sum lands in the high half directly): one
  VALU op less per weight pair, ~2-4% faster decode matmuls.
- RMSNorm feeding a projection bundle (MLP gate/up, DeltaNet qkv/z) writes that bundle's matmul input
  transform in its tail (`rms_norm_had`), so the matmul skips its input kernel (eager path; the
  hand-off is matched on input pointer, suh table and shape, and dropped by any other matmul).
- Prefetch ring depth 4 k-slices (was 8): 1-4% faster at 1-8 rows.
- Grid sizing: the k-split targets one residency wave (6 blocks per WGP = 288, LDS-limited); a partial second
  wave of blocks roughly doubles the kernel tail. 3-10% faster per matmul in isolation (`kbench`),
  neutral end-to-end.

Achieved bandwidth on 4-bit tensors: ~700-770 GB/s at 1 row, ~450-530 GB/s at 8 rows (VALU-bound).

### Decode and verification attention: `rdna3_attn.cu`

Drop-in replacements for the Triton flash-decoding split kernel on the graphed decode path (same
arguments, same partial layout, the Triton combine kernel is reused), for 8-bit and FP16 caches:

- `q_len == 1`: lane-per-token scores with `v_dot2`, online softmax, lane-per-dimension values.
- `q_len 2..8` (draft verification, 8-bit cache): `v_wmma_f32_16x16x16_f16` for both Q·K^T and P·V,
  K/V tiles staged in LDS once per kv head (V transposed so a WMMA B fragment is contiguous), register
  prefetch of the next tile.

At 32K context this took decode attention from ~10 ms to ~2.7 ms per token; at 100K the DFlash2
verification from ~45 ms to ~14 ms per round.

### Other changes

- HIP compatibility across the extension: 64-bit warp masks, `dp4a` / `lop3` / atomics / cache-hinted
  load shims, `__nanosleep`, `__grid_constant__`, driver-API graph calls, Triton `hsaco` loading.
- `hgemm`: rocBLAS on gfx11 has no WMMA solution for fp16 x fp16 -> fp32 output (~16 vs ~80 TFLOPS),
  so fp32-output products of 64+ rows run as fp16 output plus a widening copy (prefill 2.3x faster).
- Triton paged prefill: 128x64 tiles, one stage on HIP for head dim 256 (~23 -> ~57 TFLOPS).
- Triton decode split kernel: skips keys before the sliding window (the DFlash2 draft scanned the whole
  context: 13 ms -> 1.2 ms per round at 100K).
- `gdn_ba_gemv`: 16-byte loads and `v_dot2` with independent accumulators.
- Gated DeltaNet recurrence (`gdn.cu`): for 128x128 heads the state slice of each thread stays in
  registers across the drafted tokens, instead of being read from memory twice per token (the state
  is 3 MB per layer). 2.5 -> 1.7 ms per speculative round, bit-identical; it is now bound by the
  per-token history writes needed for rollback.
- Residual adds: a transformer block hands its final `x += mlp(x)` to the next block's input RMSNorm
  (`rms_norm_res_in`, already used between attention and MLP), removing ~58 elementwise kernels per
  round.

## Environment switches

| Variable | Default | Effect |
|---|---|---|
| `EXL3_RDNA3_GEMM` | 1 | 0 = fall back to the (emulated) upstream EXL3 kernels |
| `EXL3_RDNA3_ATTN` | 1 | 0 = Triton decode attention |
| `EXL3_RDNA3_ATTN_SPLIT_MULT` | 16 | kv splits per CU for the HIP attention kernels (cap 128) |
| `EXL3_RDNA3_TARGET_BLOCKS` | 6 x WGPs (288) | grid size target for the EXL3 matmul k-split |
| `EXL3_HIP_MGEMM` | 1 | 0 = run bundled projections (gate/up, qkv/z, q/k/v) as separate matmuls |
| `EXL3_FUSE_ACT` | 1 | 0 = separate `silu_mul` / `mul_sigmoid_` kernels before the MLP down projection / attention `o_proj` |
| `EXL3_FUSE_GNORM` | 1 | 0 = separate gated RMSNorm kernel before the DeltaNet `out_proj` |
| `EXL3_GDN_REG` | 1 | 0 = original DeltaNet recurrence kernel (state re-read from memory per token) |
| `EXL3_FUSE_NORM_HAD` | 1 | 0 = no matmul input transform in the RMSNorm tail |
| `EXL3_RESID_DEFER` | 1 | 0 = no residual-add folding into the next block's input norm |
| `EXL3_NOGRAPH` | - (`mlp,gdn` in `run_tabbyapi.sh`) | modules (`mlp`, `gdn`, `moe`, `attn`) that decode eagerly instead of through a HIP graph; MoE models with CPU experts need `moe` |
| `EXL3_GRAPH_REINSTANTIATE` | 2048 (ROCm) | re-instantiate a decode graph's exec after this many kernel-argument updates, releasing the per-update argument memory ROCm otherwise keeps until the exec is destroyed; 0 = never |
| `EXL3_WATCHDOG_S` | 300 | a generator iteration running longer than this dumps all stacks and exits the process (0 = off) |
| `EXL3_MTP_LOOKUP`, `EXL3_MTP_LOOKUP_MAX` | 0, 5 | prompt lookup beside MTP drafting: minimum suffix match (0 = off) and draft length |
| `EXL3_QSA_NS`, `EXL3_QSA_BN`, `EXL3_QSA_NW` | 1, 32, 4 | launch parameters of the QSA sparse attention kernel used by prefill |
| `EXL3_MOE_RECON_DOWN_HALF` | 1 | batched expert down projection in fp16 (matrix-core GEMM), accumulated in fp32 |
| `EXL3_GDN_CONV_CL` | 1 | long-sequence DeltaNet conv reads the projection in place (no transpose / bf16 copies) |
| `EXL3_NGRAM_PREFETCH_NEXT` | 1 | stage the next prefill chunk's n-gram rows while the current chunk runs |
| `EXL3_MTP_COUPLED` | 1 | Gumbel-coupled MTP drafts under sampling (0 = greedy drafts) |
| `EXL3_MOE_CPU_SWAP_MIDSTREAM_MAX` | 96 | expert swaps per sweep between forward passes of a long generation (`EXL3_MOE_CPU_SWAP_MIDSTREAM=0`: only between generations) |
| `EXL3_MMAP_THRESHOLD` | 1048576 | host allocations of at least this many bytes get their own mapping (returned to the OS on free); 0 = glibc default |
| `EXL3_MOE_IDLE_SLEEP_US` | 50 | CPU MoE standby nap after 1024 empty short naps; 1000 reduces idle wakeups. Range 50–10000 µs; invalid values fall back to 50. Initial spinning/50 µs naps remain unchanged, and new work resets the counter. Longer naps can add up to one nap interval to the first dispatch after extended idle; benchmark the intended workload. |
| `EXL3_PF_BLOCK_M`, `EXL3_PF_BLOCK_N`, `EXL3_PF_WARPS` | - | Triton prefill tile overrides |
| `EXL3_KV_STREAM` | 0 | 1 = K/V of quantized QSA cache layers in pinned RAM, decode through a VRAM slot cache, prefill through a staged layer image |
| `EXL3_KV_STREAM_MIN` | 65536 | smallest cache (tokens) that streams |
| `EXL3_KV_STREAM_SLOTS` | 8192 | VRAM slots per streamed layer (4 tokens each) |
| `EXL3_DECODE_SHARE` | 0.5 | decode-only time after each prefill round that ran beside decoding jobs, as a fraction of that round (0 = one decode round per prefill round) |
| `EXL3_ASYNC_THREAD` | 0 (1 in the served launcher) | run `AsyncGenerator` steps on a worker thread instead of the event loop |
| `EXL3_STASH_LADDER` | 1 | recurrent checkpoint eviction by replay cost instead of LRU; `_TIP` (4) weights a conversation's latest checkpoint, `_IDLE` (600 s) discounts idle conversations |
| `EXL3_PREFIX_LOG` | 0 (8192 in the served launcher) | log prefix-cache and checkpoint reuse for prompts of at least N tokens |
| `EXL3_MTP_BATCH_MIN`, `EXL3_MTP_BATCH_DRAFTS` | 0 (off), 0 (3 and 0 in the served launcher) | with at least MIN decoding jobs, MTP drafts per job (0 = none; the MTP layer still writes its K/V) |
| `EXL3_MTP_LOOKUP_BATCH` | 0 (1 in the served launcher) | prompt lookup for jobs in a batch, in place of their MTP draft, when it pays for the padding |
| `EXL3_GDN_REPLAY` | 0 (1 in the served launcher) | GDN rewind by replay: 2 recurrent states per slot instead of max_history + 1 |
| `EXL3_MOE_TAIL_SKIP`, `EXL3_MOE_TAIL_STATS` | 0 (7 in the served launcher), 0 | decode: a CPU-resident expert that every row of the job ranks this (1-based) or lower among its top-k picks is not computed (Strata's route tail skip; changes the output slightly); `_STATS=N` prints the skipped share every N jobs |
| `EXL3_PREFILL_GROUP`, `EXL3_PREFILL_GROUP_LOG` | 0, 0 | prompt chunks of several jobs that fit in one chunk run their CPU/streamed experts once over all rows (needs `greenlet`); `_LOG` prints each group |
| `EXL3_MB_OVERLAP`, `EXL3_MB_OVERLAP_MIN` | 0 (1 in the served launcher), 3 | decode batches of at least MIN rows as two micro-batches interleaved per CPU-split MoE layer (needs `greenlet`); `seq` = same split without interleaving |
| `EXL3_KV_STREAM_STATS`, `EXL3_KV_STREAM_VERIFY` | 0, 0 | print slot hit counters every N calls; check every streamed read against the host copy (debug, slow) |
| `EXL3_ROUTING_DET` | 1 (0 in the served launcher) | 1 = deterministic int8 Ozaki router GEMM; 0 = FP16->FP32 `hgemm` (skips `gate_i8`/`gate_sb` allocation, saving ~120–160 MiB VRAM) |
| `EXL3_MOE_TAIL_RENORM` | 1 | when `EXL3_MOE_TAIL_SKIP > 0`, rescale kept routing weights per row back to sum 1.0 |
| `EXL3_RDNA3_WMMA`, `EXL3_RDNA3_FUSED_BMM`, `EXL3_RDNA3_QSA`, `EXL3_RDNA3_QSA_MIN_R` | 1, 1, 1, 2 | RDNA3 Wave32 WMMA, fused EXL3-WMMA batched MoE linear (pre-fill `<= 256` rows), and native Wave32 QSA attention for `R >= 2` |
| `EXL3_MOE_WATERFILL`, `EXL3_MOE_DIRECT_SWIZZLE` | 1, 1 | water-filling per-layer GPU slot budget across MoE groups; direct swizzled reconstruct without `native_slots` |
| `EXL3_MOE_ASYNC_SWAP`, `EXL3_MOE_ASYNC_SWAP_BATCH` | 1, 12 | stage H2D/D2H dynamic expert swaps asynchronously on a side stream in 12-expert micro-batches (`0` = sync sweeps) |
| `EXL3_MOE_CPU_SWAP_INTERVAL`, `EXL3_MOE_CPU_SWAP_HYST` | 256, 1.5 (512–1024 in served launcher) | minimum token/step interval and hysteresis multiplier for workload-adaptive CPU/GPU expert swaps |
| `EXL3_NGRAM_CACHE_MB`, `EXL3_NGRAM_THREADS` | 512, min(8, ncpu//4) | 64-shard 4-way RAM row cache in front of disk-streamed n-gram `pread`s and worker thread cap |
| `EXL3_LOOP_ADAPTER` | unset | opt-in path to a Looped Transformer Adapter `.safetensors` (+ optional sibling `.json`) for `qwen4_exp` (`empty` = stock 48-layer model, zero overhead) |
| `EXL3_LOOP_PASSES` | 2 (when adapter set) | number of core loop passes `T` (`2..8`; `1` runs the stock 48-layer forward without changing weights) |
| `EXL3_LOOP_CD_OMEGA`, `EXL3_LOOP_FP32_LORA`, `EXL3_LOOP_FP32_MIXER`, `EXL3_LOOP_TRITON` | 0.0, 0, 0, 1 | optional LoopCD-Hidden extrapolation weight (`0.15` recommended served), FP32 per-pass LoRA, FP32 mixer weights (`0` = FP16 weights + FP32 epilogue, `~166 MiB`), and native-dtype Triton kernels |
| `EXL3_LOOP_ADAPTIVE_THINK`, `EXL3_LOOP_ADAPTIVE_POST_THINK`, `EXL3_LOOP_T1_SKIP_CODA` | 0 (1 in the served launcher) | cache-safe adaptive looping (`T=1` outside `<think>`, `T=2` inside `<think>`, uncached post-`</think>` pages, skip coda at `T=1`) |
| `EXL3_LOOP_CD_THINK_ONLY`, `EXL3_LOOP_CD_DELTA_MIN`, `EXL3_LOOP_CD_DELTA_MAX` | 0 (1 in served), unset, unset | restrict `LoopCD-Hidden` extrapolation to `<think>` spans; optional relative update trust-region bounds |
| `EXL3_KV_STREAM_COMPACT_STAGE`, `EXL3_KV_STREAM_STAGE_CAP_PAGES` | 1, 128 | on-demand compact staging buffer (`~34 MiB` vs `544 MiB`) + compact block-table remap for `EXL3_KV_STREAM=1` |
| `EXL3_MOE_CPU_SPLIT_SKIP_MTP` | 0 (1 in the served launcher) | keep all `mtp.layers.0` experts GPU-resident instead of CPU-splitting the draft layer |
| `EXL3_MTP_COUPLED_CONF`, `EXL3_MTP_CONF_TARGET`, `EXL3_MTP_CONF_BIN` | 0 (1 in served), 0.45, 0.25 | Gumbel-coupled confidence-calibrated speculative draft window cutoff for bs=1 decode |
| `EXL3_MTP_NO_SYNC`, `EXL3_MTP_GRAPH`, `EXL3_MTP_ADAPTER` | 0, 0, unset | opt-in MTP wait/graph capture (`EXL3_MTP_GRAPH=1` captures `g_pre`/`g_post`) and optional `MTPOutputAdapter` checkpoint |
| `EXL3_MOE_WATERFILL_LOOP`, `_LOOP_RANGE`, `_LOOP_WEIGHT`, `_ROWS` | 0, unset, unset, unset | opt-in loop-block weight multipliers (`compute_waterfill_splits`) conserving exact total GPU slot budget |
| `EXL3_MOE_CPU_CORES`, `EXL3_MOE_CPU_SMALL_WORKERS`, `_SMALL_NC`, `_PHASE_CAP` | unset, 0 (8, 4, 1 in served) | pin CPU MoE worker core order and cap small decode batches to a single CCD (7950X3D V-Cache affinity) |
| `EXL3_NGRAM_FILE` | unset | opt-in path to a trans-quantized PLE embedding `.safetensors` sidecar (e.g. `K=3` `19.84 GB` vs base `K=5` `32.64 GB`) |
| `EXL3_MOE_CPU_OVERLAY` | unset | comma-separated paths/dirs of mixed-BPW cold CPU expert overlay `.safetensors` (with mixed-K GPU streamed prefill) |
| `EXL3_BASIN_KV`, `EXL3_BASIN_KV_ALPHA`, `EXL3_BASIN_KV_BUDGET` | 0, 0.25, 4096 | opt-in BasinKV sparse Q8 INT8-block attention scoring + 1-hop co-fetch for non-QSA full-attention models |

## Tests and benchmarks (`rocm_tests/`, `tests/`, `tools/`)

| Script | Purpose |
|---|---|
| `test_rdna3_gemm.py <model_dir> [tensor ...]` | EXL3 matmul vs. reconstructed weights (m = 1..144, fp16/fp32 out) and an independent numpy trellis decoder |
| `test_rdna3_mgemm.py <model_dir>` | multi-matrix matmul (gate/up, sliced qkv/z and q/k/v) and the fused prologues (silu, output gate, gated norm) vs. the unfused kernels |
| `bench_ab.py -m <model> -dm <draft> [--variants ...]` | in-process A/B of decode-loop options at fixed greedy acceptance: median ms per speculative round (the reliable speed metric) |
| `micro/*.cc` | standalone HIP microbenchmarks: peak read bandwidth (`peakbw`), EXL3-like strided access (`stridebw`), kernel boundary vs grid barrier (`gridbar`), idle after large kernels (`tailgap`), device memory per graph argument update (`graph_update_mem`) |
| `bw.py -m <model> [-dm <draft>] [--rows]` | practical peak bandwidth vs every EXL3 matmul at 1 / 8 rows, per projection kind; `--rows`: whole-pass scaling 1-16 rows |
| `timeline.py -m <model> -dm <draft> [--stack] [--ops]` | GPU ops and large gaps inside individual rounds, with the CPU frames running during each gap |
| `test_gdn_mk.py`, `test_presample.py`, `test_abl_fuse.py`, `test_abl_noise.py` | bit-identity / numerics checks for the megakernel, batched sampling and runtime ablation |
| `gaps.py -m <model> [-dm <draft>] [--stack]` | GPU busy/idle per speculative round, gap histogram, kernel counts and times; `--stack`: CPU activity inside large GPU gaps |
| `bench_gen.py -m <model> [-dm <draft> \| --mtp]` | short-prompt generation speed, draft acceptance, `--image` for vision |
| `bench_long.py 2000,32000,99000 [-dm <draft> \| --mtp]` | decode speed after long prompts (greedy, prints output with `--show`) |
| `prof_gen.py`, `prof_long.py`, `prof_prefill.py` | kernel-time breakdowns (torch.profiler) |
| `kbench.cc` | standalone EXL3 matmul timing harness (`hipcc -x hip`; warms the clocks first; `-DKB_TRACE` prints a per-block timeline) |
| `attn_pf_bench.py` | prefill attention microbenchmark with a torch reference |
| `api_test.py <url> <image>`, `needle_api.py <n> <depth>` | OpenAI API smoke test, long-context retrieval |
| `vram.py <ctx> <kv_bits> <draft_kv_bits>` | VRAM per component |
| `gen_check.py -m <model> [--mtp] [--task edit] [--temp T]`, `gen_check_mt.py` | generation fidelity at long context: generated tokens vs the argmax of a chunked-prefill reference, per window (flat ~0.975 greedy when healthy); `_mt`: multi-turn with recurrent-state restore |
| `speed_ab.py -m <model> [--task edit] [--seeds 1,2,3]` | paired decode-speed A/B of Gumbel coupling and prompt lookup in one process |
| `long_ctx_api.py --tokens N [--url U]` | long-context check through the API: three needles at 15/50/85% depth in real text, then a ~250-word answer on the cached prefix |
| `kprof_prefill.py -m <model> [--chunk N]` | kernel and aten-op profile (with shapes) of one prefill chunk |
| `prefill_bench.py -m <model> [--chunk N] [--mtp] [--warm]` | prefill tok/s through the Generator on fresh prompts, with n-gram prefetch hit counts |
| `dist_check.py -m <model>` | token-distribution check of coupled vs uncoupled speculative sampling |
| `gdn_replay_unit.py` | GDN replay rewind vs stored history, bit-exact, at the kernel level |
| `batch_prof.py -m <model> [--bsz 1,2,3,5]` | batched decode step breakdown: wall, host enqueue, GPU-stream time per module (the CPU collect is the wait on the worker); `EXL3_MOE_HANDOFF_PROF=1` adds the worker's compute / idle per job |
| `graph_mem_check.py -m <model>` | VRAM growth (per-process DRM memory) per generated token with the decode graphs on; run with `EXL3_GRAPH_REINSTANTIATE=0` to see the ROCm argument-update growth |
| `prefill_short_ab.py -m <model> [--lens ...] [--ts ...]` | short-prompt prefill time per streaming threshold (`stream_t`), interleaved in one load |
| `prefill_group_check.py -m <model>` | grouped prefill vs separate: time until three short prompts have their first token, greedy tokens and first-token logits against the run-to-run spread |
| `conc_prefill_api.py <url> <tag> <n> <tokens>` | n short prompts sent together through the API (n-gram rows warmed, prompt cache missed), first-token times |
| `tail_skip_check.py -m <model> [--ranks 7,8,9]` | tail skip: teacher-forced decode-window KL, top-1 agreement and perplexity against no skip (and the run-to-run floor), skipped share, MTP decode speed |
| `mb_overlap_check.py -m <model>` | micro-batch overlap vs the same split run sequentially (greedy, five jobs), against the sequential run-to-run spread; speed and extra VRAM per mode |
| `kv_stream_unit.py` | KV streaming kernels vs a torch reference: multi-step selections, eviction pressure, invalidating writes, page copies |
| `kv_stream_check.py -m <model> --stream 0\|1 [--out F] [--ref F]` | greedy jobs (long prompt, shared prefix, recycled pages) with streaming off / on; with `EXL3_KV_STREAM_VERIFY=1` the bit-exact read check |
| `kv_stage_bench.py` | staging bandwidth: DMA runs vs the page-gather kernel |
| `conc_test.py <url> <tag>`, `conc_long.py <url> <tag>` | concurrency through the API: two sampled requests alone and at once (first token, per-request and total tok/s); a short edit arriving during a long prefill and its decode rate while the long prompt is read (needs `max_tokens` honoured) |
| `cancel_api.py <url>` | client disconnects mid-stream, alone and beside a running request; a later request must complete |
| `conc_edit_api.py <url> <tag> <n>` | n code edits (rename a method, output the block) alone and at once: per-request and total decode rate (prompt lookup in batches) |
| `mtp_rejoin_api.py <url> <tag>` | a long answer alone, then beside a short request and alone again: its decode rate after the short one ends (MTP cache consistency after batched rounds) |
| `prune_api.py <url> <tag>` | a ~100K conversation built over 30 turns, then an early turn rewritten: first-token time of the re-read (checkpoint reuse) |
| `stash_ladder_unit.py` | recurrent checkpoint retention (ladder vs LRU) on a mock page table, CPU only |
| `iqbench_data.py`, `iqbench.py <url> <name>` | capability benchmark through an OpenAI endpoint: MMLU-Pro, MATH-500 level 4-5, HumanEval (executed), thinking on, resumable |
| `tests/test_loop_adapter.py` | Looped Transformer Adapter (`qwen4_exp`) unit & GPU Triton parity suite (pre-merged routers/GDN `ba`, packed LoRAs, greenlet isolation, optional real checkpoint check via `EXL3_TEST_LOOP_CKPT`) |
| `tests/test_routing_gemm_det.py` | deterministic int8 Ozaki router GEMM invariance across batch sizes and repeated runs (run with `HIP_VISIBLE_DEVICES=0` on multi-GPU systems with iGPU) |
| `tests/test_moe_waterfill_loop.py` | loop-weighted MoE water-filling budget conservation and concave row-scaling tests |
| `tests/test_mtp_adapter.py` | `MTPOutputAdapter` opt-in off, zero-init identity, and safetensors round-trip tests |
| `tests/test_basin_kv.py` | BasinKV sparse Q8 INT8 shrunk-box scoring and 1-hop successor co-fetch unit tests |
| `tests/test_track6_mixed_bpw_ple.py` | `EXL3_NGRAM_FILE` override, mixed-K CPU kernel parity, host stream/swap guards, and GPU `BatchReconLayer(..., ks=(2,2,2))` parity tests |
| `tests/hillclimb/bench_tabby.py`, `tests/hillclimb/ceiling_cpu_moe.py` | read-only TabbyAPI OpenAI benchmark harness (server `usage` counts + `rocm-smi` VRAM polling) and hybrid GPU/DDR5 roofline calculator |
| `tools/requant_ngram.py`, `tools/requant_cold_experts.py`, `tools/distill_mtp_t2.py` | standalone Track #6 PLE (`K=5 -> K=3`) and cold MoE (`K=3 -> K=2`) sidecar trans-quantizers and `T=2` MTP self-distillation harness |

Model paths default to `models/...` or `EXL3_MODEL_DIR` / `EXL3_DRAFT_DIR`. Greedy speculative decoding
produces the same text as plain decoding for the DFlash2 path in these tests.

## Limitations

- Tested on gfx1100 only. The kernels assume wave32 (RDNA3); RDNA2 lacks the dot/WMMA instructions used,
  CDNA (wave64) is not supported.
- Tested models use the `mul1` codebook with integer bitrates; the half-integer (x.5 bpw) and
  `mcg` / 3INST codebook paths compile but are not validated.
- MoE / block-sparse models: the fused expert kernels are not ported (graph parameter patching for
  per-expert weights is not supported by the RDNA3 matmul).
- HIP attention kernels cover causal full attention without softcap or sinks, head dim 128/256,
  q_len up to 16 (WMMA verification up to 8, 8-bit cache); other shapes use the Triton kernels.
- Quantization (conversion) kernels compile but are untested on ROCm.

## Performance analysis and open ideas

### Where the time goes

One DFlash2 speculative round (draft forward + 8-token verification) takes ~34.7 ms on the 7900 XTX
after the rounds below (it was ~39 ms before the megakernel / host-side round; profile with
`rocm_tests/gaps.py`, wall-clock A/B with `rocm_tests/bench_ab.py`):

| Part | Time per round | Notes |
|---|---|---|
| EXL3 matmuls | ~25 ms | verification (8 rows) + draft + two lm_head passes; decode-VALU-bound at 8 rows (see below) |
| Gated DeltaNet core (`gdn_core_mk`) | ~2.3 ms | 48 layers; recurrence latency-bound, plus per-token history writes for rollback |
| Attention, norms, other kernels | ~4 ms | |
| GPU idle | ~3.4 ms (~10%) | ~690 dispatch gaps of ~3-4.5 us between dependent kernels (~718 kernels per round) |

The 8-row matmul costs ~1.4x a 1-row matmul. The `mul1` codebook decode (a hash plus byte sum per
weight, ~5 VALU ops) and the 8-row FMA (`v_dot2`, dual-issued) share one issue port, and the loop is
also latency-bound (~54% VALU utilization). Decoding costs the same per weight at any bitrate, so a
3.0 bpw model is not faster than 3.5 bpw. A 4-row matmul is ~20% cheaper than an 8-row one, but
shortening the verified block (dynamic draft length) lost more in accepted tokens than it saved.

HIP graphs save little on ROCm: `hipGraphLaunch` spends CPU time per node like eager launches, and
each graph launch adds ~8 us of GPU idle. Replacing the per-module graphs with eager launches
(`EXL3_NOGRAPH=mlp,gdn`) is ~0.5% faster. Runtime knobs (`HIP_FORCE_DEV_KERNARG`,
`HSA_ENABLE_INTERRUPT`, `GPU_MAX_HW_QUEUES`) do not change the ~3.3 us per-kernel dispatch cost.

### Tried and dropped (measured, no gain)

| Idea | Result |
|---|---|
| WMMA for the matmul FMA | half of the 16 rows wasted at 8 rows; slower than dual-issued `v_dot2` |
| Hadamard input transform inside the matmul | redundant per block, ~13% more VALU work at 8 rows |
| Persistent / work-queue matmul scheduling | no gain once clocks are warm; block-time spread is contention, not imbalance |
| Smaller or larger x chunks in LDS (more waves) | no gain or slower |
| 2 tiles per wave, split accumulators | slower / no gain |
| Merging attention + MLP graphs per layer | at most ~0.5 ms per round; eager MLP/DeltaNet gets the same |
| Prefetching the DeltaNet inputs into registers | slower (loads were already overlapped) |
| DeltaNet rollback by replay instead of per-token history | the replay kernel cost more than the saved writes (the recurrence is latency-bound); also needs per-layer copies of the inputs, which share scratch buffers across layers |
| GPU-side embedding gather from pinned host memory | the CPU lookup is only ~0.1 ms per round |
| 3.0 bpw main model | not faster (decode cost is per weight) and lower quality |
| Dynamic draft length, hot-token (vocabulary-pruned) draft head | slower end-to-end |
| Cooperative launch (`grid.sync`) for the DeltaNet megakernel | +10-20 us per launch on ROCm, ate the gain; replaced by a normal launch with an atomic epoch barrier |
| "Host turnaround" after the verification sync | mostly a profiler artifact (long kernels are under-reported); batched sampling and non-blocking readbacks recovered only ~0.3 ms |
| ROCm 10.0 | same speed as 7.2.4 (see below) |
| mul1 product as `v_mad_u32_u24((x << 8), 0x830000, lo)` (shift pairable with `dot2` in VOPD) | the shift never paired, `dot2` pairing got worse; 8 rows +9%, 1 row +27% |
| mul1 / byte-sum constants in SGPRs instead of 32-bit literals (smaller instructions) | no gain (front-end is not the limit), 4-bit 1 row +6% |
| Four accumulators per tile (`KB_NACC=4`, better `dot2` pairing, 70 instead of 78 issue slots) | 3-bit -1.7%, 4-bit +1.4%, 5 / 6-bit equal; not bit-identical |
| Deeper weight prefetch (`KB_PF` 8-16), smaller x chunk (more waves), other grid targets | equal or slower |
| Adaptive verification window (per-position acceptance EMA, window maximizing tokens / round time) | prose +4-5%, code -3%; kept off (`EXL3_ADAPT_WINDOW=1`) |
| Continuous weight ring across x chunks + double-buffered x staging (one barrier per half chunk) | 3-bit +6%, 5-bit +4%, 4-bit +1% at 8 rows (more barriers, more VGPRs) |
| CU mode (`-mcumode`), `amdgpu_waves_per_eu` 8-16 | CU mode +6%; waves-per-EU no effect |
| Loader wave (warp specialization): a ninth wave per block streams the group's tiles into an LDS ring (and x into an LDS double buffer), compute waves read words from LDS and sync on progress counters | 4-bit 8 rows 85 -> 117 us, 1 row 57 -> 79 us at best. Release fences on the progress flags wait for all of the loader's loads (vmcnt(0)); with relaxed LDS flags, wide loads and cached polling one wave still streams slower than eight (68 us vs 61 us with no compute at all), and a deeper ring costs occupancy (LDS) |
| Hardware counters (rocprofv3 from the ROCm 10 wheel) | the profiler aborts on gfx1100; component costs measured with the kbench switches instead |

### Memory bandwidth utilization

Measured with `rocm_tests/bw.py` (event timing, each EXL3 matmul of the model run in isolation) and the
microbenchmarks in `rocm_tests/micro/` (build with `hipcc -O3 --offload-arch=gfx1100 -x hip <file>.cc`):

| | Bandwidth | Share of peak |
|---|---|---|
| Peak read, `micro/peakbw.cc` (16-byte non-temporal loads, 1536 blocks x 256 threads, 4 in flight) | 952 GB/s | 99% of the 960 GB/s spec |
| EXL3-like pattern, `micro/stridebw.cc` (1 KB per block per k-slice, 139 KB stride, 272 blocks) | 856 GB/s | 90% |
| `torch.sum` / device copy (what `bw.py` reports as "practical peak") | 750 / 701 GB/s | 79% / 74% |
| All target matmuls, 1 row (plain decode) | 663 GB/s | 70% |
| All target matmuls, 8 rows (speculative verification) | 446-460 GB/s | ~48% |
| Whole round: ~13.6 GB of weights (target 11.6, draft 1.1, draft-side lm_head 0.95) per ~34.7 ms | ~390 GB/s | ~41% |

A full pass over the 401 target matmuls, by rows:

| Rows | Pass | Per row | Effective bandwidth |
|---|---|---|---|
| 1 | 17.5 ms | 17.5 ms | 663 GB/s |
| 2 | 18.5 ms | 9.2 ms | 628 GB/s |
| 4 | 21.1 ms | 5.3 ms | 551 GB/s |
| 8 | 26.0 ms | 3.3 ms | 446 GB/s |
| 16 | 38.8 ms | 2.4 ms | 299 GB/s |

Up to two rows the matmul streams at close to what its access pattern allows; beyond that it is VALU-bound.
Isolating the parts of the 8-row 4-bit kernel with the `kbench` experiment switches (gate/up shape,
k 5120, n 17408):

| Variant | Time |
|---|---|
| Full kernel | 85.3 us |
| x from registers instead of LDS | 78.6 us (LDS reads ~7 us) |
| No LDS, no decode | 62.5 us (memory floor for this kernel) |
| No LDS, MAC over one row only | 62.6 us |
| Single-row kernel | 56.6 us |

The decode alone and the 8-row MACs alone each fit under the memory time; together they need ~60 VALU
issue cycles per 16x16 tile slice per wave (41 decode, ~19.5 for 32 `v_dot2` of which 26 dual-issue) and
the SIMDs reach only ~57% VALU utilization, so the kernel ends ~35% above its memory floor. A purely
bandwidth-bound round would take ~16 ms (13.6 GB at ~856 GB/s) against ~34.7 ms now: ~8 ms is the 8-row
decode compute, ~3.4 ms dispatch gaps, ~6 ms non-matmul kernels.

#### Why the 8-row kernel is not faster

Measured on the gate/up shape (4-bit, k 5120, n 17408, 8 rows) with `rocm_tests/kbench.cc` (numbers include
the ~6 us input-transform launch and gap of the bench loop). The shader clock under this load is ~2.5 GHz
(`rocm-smi` during a 60k-iteration run), so the 61 VALU issue cycles per tile slice amount to 44 us of pure
VALU over the 192 SIMDs:

| Variant | Time | Meaning |
|---|---|---|
| Full kernel | 84.9 us | |
| No weight loads (words perturbed per slice), x from LDS | 71.3 us | the memory stream costs ~13.5 us on top of compute |
| No weight loads, x from registers | 61.9 us | compute only: ~56 us kernel for 44 us of VALU |
| Weights streamed, no decode, MAC over one row (x from registers) | 62.5 us | memory only: ~54 us kernel = ~830 GB/s |
| 3-bit instead of 4-bit (25% fewer bytes) | 81.5 us | only 4% faster: not bandwidth-bound |

Marginal cost of 16 extra independent instructions per slice: `v_xor`, `v_mul_u32_u24`, `v_sad_u8`,
`v_sad_hi_u8`, `v_bfe_u32`, `v_lshl_add_u32`, `v_add_nc_u32`, `v_mov_b16` each +9.1-10.5 us (~0.9 cycles),
two-source ops +13.7-14.2 us; 8 extra SALU ops ~+2 us (co-issued); each extra LDS read ~+1.7 us. So no
instruction in the decode is unexpectedly slow, the SIMDs are close to issue-saturated inside the loop, and
the kernel's 79 us (without the bench overhead) sits between the ~56 us each of compute-only and memory-only
and the 110 us of running them back to back: memory and compute are both near their limits and only
partly overlap. Staging bubbles are small (skipping x re-staging after the first chunk: -2 us).

#### Direct tile-word loads (5 / 6-bit)

Each lane decodes eight 16-bit windows of a 16x16 tile and needs only 2 (up to 4 bits) or 4 (5 / 6 bits)
of the tile's words, at lane-constant indices. The kernel used to load one word per lane and gather the
needed ones with `ds_bpermute`; tiles over 32 words (5 / 6 bits) need two gathers plus a select per word:
8 `ds_bpermute`, 4 `v_cndmask` and extra `s_waitcnt` per k-slice. Now each lane loads its words directly
(the wave still reads the same tile bytes, coalesced; the word indices come from `windows8` itself), which
is bit-identical (`test_rdna3_gemm.py`: 0 failures; greedy output and logits identical to the old build):

| Kernel, 8 rows | Gather | Direct |
|---|---|---|
| 5-bit 5120 x 17408 | 113.9 us | 87.3 us (-23%) |
| 5-bit 5120 x 12288 | 81.3 us | 59.6 us (-27%) |
| 6-bit lm_head 5120 x 248320 | 1599 us (596 GB/s) | 1390 us (686 GB/s, -13%) |
| 3-bit 5120 x 17408 | 83.4 us | 81.3 us (-2.5%) |
| 4-bit 5120 x 17408 | 85.4 us | 84.9 us |

4-bit single-row matmuls keep the gather path (direct was ~2% slower there); `EXL3_RDNA3_NO_DIRECT`
(compile-time) restores the old path. Round time 35.9 -> 34.7 ms (-3.5%), draft layers 455 -> 561 GB/s.

### Megakernel and host-side round

Measured in-process with `rocm_tests/bench_ab.py` (greedy, variants interleaved per prompt, median
ms per speculative round): **38.0 -> 35.9 ms per round (-5.5%) with the abliterated (runtime-ablation)
model, 36.7 -> 35.9 ms (-2%) with the plain model**, which never ran the ablation kernel. All kernel changes are bit-identical to the
kernels they replace (`rocm_tests/test_gdn_mk.py`, `test_presample.py`).

| Change | Effect | Switch |
|---|---|---|
| Runtime ablation sidecar: float4 kernel, ablation folded into the residual RMSNorm | ~-1.4 ms (heretic models only) | `EXL3_ABL_FUSE=0` |
| Batched verification sampling (one launch and one sync for the whole window), stream-ordered draft readback, memoized recurrent rewind jobs | ~-0.3 ms | `EXL3_PRESAMPLE=0`, `EXL3_DRAFT_NB=0`, `EXL3_REWIND_CACHE=0` |
| `gdn_core_mk`: b/a GEMV + conv update, grid barrier, recurrence in one launch (was four kernels per DeltaNet layer); the last of each head's four blocks also writes o_proj's gated-norm input transform | ~-0.45 ms | `EXL3_GDN_MK=0` |
| Gated MLP: the gate/up matmul's second block per column group writes the down projection's input transform of silu(gate) * up | ~-0.15 ms | `EXL3_ACT_EPI=0` |

Kernels per round went from ~1085 to ~718. Notes from this round:

- torch.profiler under-reports long kernels on ROCm: the ~270 us "gap" after every lm_head matmul is
  the lm_head itself (~1.55 ms, event-timed). Most of the apparent host turnaround was this artifact;
  judge changes with wall-clock A/B, not the profiler's idle time.
- A grid barrier inside a persistent kernel costs ~0.4-2.5 us against ~3-6 us for a kernel boundary,
  but `hipLaunchCooperativeKernel` adds 10-20 us per launch; the megakernel uses a normal launch with
  an atomic epoch barrier (its grid is far below one residency wave).
- Epilogues that need no barrier use a per-tile counter: the last block to finish a unit does the
  dependent work (no deadlock risk, no co-residency assumption).

### ROCm 10

ROCm 10.0 (TheRock packaging, `stable.repo.amd.com`, torch `2.13.0+rocm10.0.0` wheels) builds and runs
this port with two fixes: the Triton-kernel launcher now takes the already-loaded HIP runtime
(`dlopen` of the bare `libamdhip64.so` picked the system ROCm next to the pip SDK and crashed), and
`OMP_NUM_THREADS` must be set (the wheel defaults to one OpenMP thread per logical CPU, which made
the small CPU ops around each forward take ~17 ms). With those, a round takes the same time as on
7.2.4 (35.9 vs 36.0 ms) and the per-kernel dispatch cost is unchanged (2.94 us).

### Open ideas (not done)

Estimated gains are per speculative round (~36 ms); each is small, which is why they were left out.

| Idea | Estimated gain | Notes |
|---|---|---|
| Residual RMSNorm + input transform as a prologue of the next matmul | ~0.3-0.5 ms (-128 kernels) | GEMM blocks may only wait on lower block ids; needs a pending-norm hand-off with a flush for non-RDNA3 consumers of the norm output |
| Lower-bit copy of lm_head for the draft only | up to ~0.8 ms | the draft needs only the top-k per row over the full vocabulary; a 3-bit head (~0.45 GB instead of 0.95 GB) keeps the ordering mostly; verification stays exact, the cost is some acceptance. Needs requantizing the head (ROCm quantization kernels untested) |
| Better memory / compute overlap in the 8-row matmul | up to ~20% of the verification matmuls (~5 ms) at perfect overlap | compute-only and memory-only are each ~56 us for the gate/up shape against 79 us combined (see "Why the 8-row kernel is not faster"); a loader-wave design lost (see the tried list). What remains is compute reduction: every VALU op per tile slice is worth ~0.7 us per 4-bit gate/up matmul |
| 4-bit single-row path at ~790 GB/s | ~0.5 ms for plain decode only | the access pattern allows ~856 GB/s (`micro/stridebw.cc`) |
| Per-layer megakernel including the EXL3 matmuls | up to ~1.5 ms | `exl3_rdna3_unit` is already a device function; needs its LDS in one union and 256- vs 128-thread stages reconciled, at the risk of slowing the matmuls |
| Parallelize the RMSNorm input-transform tail | ~0.3 ms | `rms_norm_had` runs one block per row (8 blocks at 8 rows) and got ~2 us slower per call |
| Attention: fuse RoPE + paged KV update + q/g deinterleave | ~0.1-0.15 ms (-32..48 kernels) | 16 attention layers |
| RMSNorm input-transform hand-off for the attention qkv bundle | ~0.05 ms | the attention graph is still captured; the graph would need a variant without its input kernel |
| Cheaper draft lm_head | up to ~1.3 ms | DFlash2 runs the full 6-bit lm_head (950 MB) over all 8 block rows every round; a pruned head lost acceptance, a dedicated small head would need training |
| DeltaNet history in 16-bit | ~0.4 ms | halves the rollback-history writes; risks accuracy of the carried state |
| MoE models: routed multi-matrix matmul on RDNA3 | functionality | expert routing (indices / weights) is not ported; MoE models fall back to the upstream path |

## Notes on published RTX 3090 / Arc B70 numbers

The ~144 tok/s Qwen3.8-27B figure on an RTX 3090 comes from SGLang with the `sglang-exl3` plugin and
NEXTN (MTP) drafting on the 3.0 bpw quant (prose ~99, code ~143 tok/s), not from exllamav3 + DFlash2;
TabbyAPI/exllamav3 runs in the same registry reach 58-69 tok/s on a 3090. The Arc B70 figure of 60 tok/s
is single-stream at 4 bpw (330 tok/s is the 16-stream aggregate).

## License and credits

- exllamav3 by turboderp and contributors, MIT License (see [LICENSE](LICENSE)); this fork keeps it.
- TabbyAPI (AGPL-3.0) is not included; `rocm/tabbyapi/` only contains patches and config files.
- Models by the Qwen team, EXL3 quants and DFlash2 draft by Mia-AiLab (see their model cards for licenses).
- Looped Transformer Adapter architecture & checkpoint (`alesha-pro/Looped-Qwen3.8-Flash-Next`), MIT License.
- The KV streaming design (host-authoritative K/V, block slots with a clock sweep, staged prefill) follows Strata by
  Niko1221 and contributors (MIT); the implementation here is written for exllamav3's paged cache and Triton readers.
