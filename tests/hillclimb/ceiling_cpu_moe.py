#!/usr/bin/env python3
"""Theoretical roofline calculator for hybrid GPU + CPU-MoE + Looped + QSA + MTP serving.

Adapted with MIT attribution from sybil-solutions/inference-optimisation-skill/scripts/ceiling.py
and extended for EXL3 hybrid CPU-offloaded MoE, Looped Transformers, Sparse QSA KV, and MTP drafting.

Usage:
  python3 ceiling_cpu_moe.py profile.json [--compare-pruned-head] [--layer-scale FLOAT]
"""
from __future__ import annotations

import argparse
import json
import sys


def compute_round_breakdown(
    m: dict,
    drafts: int,
    accept: float,
    ctx: int = 0,
    n: int = 1,
    draft_head_gb: float | None = None,
    layer_scale: float | None = None,
) -> dict:
    """Compute per-verify-round data volumes, serial/overlapped round times, and tok/s ceilings."""
    scale = float(layer_scale if layer_scale is not None else m.get("effective_layer_scale", 1.0))
    n_exp = m.get("n_experts", 0)
    top_k = m.get("top_k", 0)
    cpu_exp = m.get("cpu_experts", 0)

    if "gpu_expert_hit_rate" in m:
        hit_rate = float(m["gpu_expert_hit_rate"])
    elif n_exp > 0:
        hit_rate = max(0.0, min(1.0, (n_exp - cpu_exp) / n_exp))
    else:
        hit_rate = 1.0

    rows = (drafts + 1) * n
    union_verify = 1.0 - (1.0 - top_k / n_exp) ** rows if (n_exp and m.get("trunk_routed_experts_gb")) else 0.0
    union_draft = 1.0 - (1.0 - top_k / n_exp) ** n if (n_exp and m.get("mtp_routed_experts_gb")) else 0.0

    trunk_dense_gb = m.get("trunk_dense_gb", 0.0) * scale + m.get("lm_head_gb", 0.0)
    trunk_exp_total_gb = m.get("trunk_routed_experts_gb", 0.0) * scale * union_verify
    gpu_trunk_experts_gb = trunk_exp_total_gb * hit_rate
    cpu_trunk_experts_gb = trunk_exp_total_gb * (1.0 - hit_rate)

    qsa_budget = m.get("qsa_budget")
    active_ctx = min(ctx, qsa_budget) if qsa_budget else ctx
    kv_mult = (drafts + 1) if m.get("kv_per_verify_row") else 1
    kv_active_gb = (
        n
        * (
            m.get("kv_bytes_per_token_active", 0) * active_ctx
            + m.get("indexer_bytes_per_token", 0) * ctx
        )
        / 1e9
        * kv_mult
    )
    state_gb = n * m.get("recurrent_state_rw_gb", 0.0)

    d_head_gb = float(draft_head_gb if draft_head_gb is not None else m.get("draft_head_gb", m.get("lm_head_gb", 0.0)))
    mtp_hit = float(m.get("mtp_gpu_hit_rate", 1.0))
    draft_step_gpu_gb = (
        m.get("mtp_dense_gb", 0.0)
        + m.get("mtp_routed_experts_gb", 0.0) * union_draft * mtp_hit
        + d_head_gb
    )
    draft_step_cpu_gb = m.get("mtp_routed_experts_gb", 0.0) * union_draft * (1.0 - mtp_hit)
    gpu_draft_gb = drafts * draft_step_gpu_gb
    cpu_draft_gb = drafts * draft_step_cpu_gb

    gpu_bw = float(m["gpu_bandwidth_gbs"])
    cpu_bw = float(m.get("cpu_bandwidth_gbs", gpu_bw))

    gpu_trunk_gb = trunk_dense_gb + gpu_trunk_experts_gb + kv_active_gb + state_gb
    t_gpu_trunk_ms = (gpu_trunk_gb / gpu_bw) * 1000.0
    t_gpu_draft_ms = (gpu_draft_gb / gpu_bw) * 1000.0
    t_gpu_ms = t_gpu_trunk_ms + t_gpu_draft_ms

    cpu_total_gb = cpu_trunk_experts_gb + cpu_draft_gb
    t_cpu_ms = (cpu_total_gb / cpu_bw) * 1000.0

    t_serial_s = (t_gpu_ms + t_cpu_ms) / 1000.0
    t_overlap_s = max(t_gpu_ms, t_cpu_ms) / 1000.0
    emitted = accept * n

    return {
        "drafts": drafts,
        "accept": accept,
        "union_verify": union_verify,
        "gpu_trunk_gb": gpu_trunk_gb,
        "gpu_draft_gb": gpu_draft_gb,
        "cpu_moe_gb": cpu_total_gb,
        "t_gpu_trunk_ms": t_gpu_trunk_ms,
        "t_gpu_draft_ms": t_gpu_draft_ms,
        "t_cpu_moe_ms": t_cpu_ms,
        "draft_head_share_pct": (100.0 * d_head_gb / draft_step_gpu_gb) if draft_step_gpu_gb > 0 else 0.0,
        "serial_toks": emitted / t_serial_s if t_serial_s > 0 else 0.0,
        "overlap_toks": emitted / t_overlap_s if t_overlap_s > 0 else 0.0,
    }


def prefill_ceiling(m: dict, ctx: int, layer_scale: float | None = None) -> float:
    """Practical compute-bound prefill tok/s ceiling."""
    scale = float(layer_scale if layer_scale is not None else m.get("effective_layer_scale", 1.0))
    linear = 2.0 * m["active_params_b"] * 1e9 * scale
    attn_layers = m.get("attn_layers", 0) * scale
    attn = 4.0 * attn_layers * m.get("attn_heads", 0) * m.get("head_dim", 0) * (ctx / 2.0)
    flops = linear + attn + m.get("extra_flops_per_token", 0.0) * scale
    return m.get("mfu", 0.5) * m["peak_tflops"] * 1e12 / flops


def _print_decode_tables(m: dict, title: str, draft_head_gb: float | None, layer_scale: float | None):
    ctxs = m.get("contexts", [4096, 32768, 65536, 262144, 524288])
    specs = m.get("spec", [{"drafts": 0, "accept": 1.0}])
    print(f"\n=== {title} ===")
    for n in m.get("concurrency", [1]):
        print(f"\nConcurrency c{n} aggregate tok/s (serial+cpu | overlapped):")
        hdr = "  k  accept  union  draftHead%" + "".join(f"{(c // 1024):>5}K(ser/ovl)" for c in ctxs)
        print(hdr)
        for s in specs:
            first = compute_round_breakdown(m, s["drafts"], s["accept"], ctxs[0], n, draft_head_gb, layer_scale)
            cells = []
            for c in ctxs:
                bd = compute_round_breakdown(m, s["drafts"], s["accept"], c, n, draft_head_gb, layer_scale)
                cells.append(f"{bd['serial_toks']:6.1f}/{bd['overlap_toks']:5.1f}".rjust(14))
            print(
                f"  {s['drafts']:1d}  {s['accept']:6.2f}  {first['union_verify']:5.3f}  "
                f"{first['draft_head_share_pct']:9.1f}%" + "".join(cells)
            )


def main(argv: list[str]):
    p = argparse.ArgumentParser(description="Roofline calculator for hybrid GPU + CPU-MoE + MTP serving.")
    p.add_argument("profile", help="Path to hardware+model profile JSON.")
    p.add_argument("--compare-pruned-head", action="store_true", help="Compare full vs pruned MTP draft lm_head.")
    p.add_argument("--layer-scale", type=float, help="Override effective_layer_scale (e.g. 1.0 vs 1.3333).")
    args = p.parse_args(argv)

    with open(args.profile, "r", encoding="utf-8") as f:
        m = json.load(f)

    scale = float(args.layer_scale if args.layer_scale is not None else m.get("effective_layer_scale", 1.0))
    print(f"Model: {m.get('model_name', 'unknown')} | layer_scale={scale:.4f}")
    print(
        f"Hardware: GPU BW={m['gpu_bandwidth_gbs']} GB/s, CPU DDR5 BW={m.get('cpu_bandwidth_gbs', m['gpu_bandwidth_gbs'])} GB/s, "
        f"Peak={m['peak_tflops']} TFLOPS (MFU={m.get('mfu', 0.5)})"
    )
    print(
        f"MoE split: {m.get('cpu_experts', 0)}/{m.get('n_experts', 0)} CPU experts, "
        f"top_k={m.get('top_k', 0)}, GPU cache hit={m.get('gpu_expert_hit_rate', 1.0)*100:.2f}%"
    )

    _print_decode_tables(m, "Decode Roofline (Current Full Draft lm_head)", None, args.layer_scale)

    ctx_ref = 32768 if 32768 in m.get("contexts", []) else m.get("contexts", [4096])[0]
    print(f"\nRound time breakdown at c1, ctx={ctx_ref // 1024}K (full draft lm_head):")
    print("  k  gpu_trunk(ms)  gpu_draft(ms)  cpu_moe(ms)  cpu_GB  serial(t/s)  overlap(t/s)")
    for s in m.get("spec", [{"drafts": 0, "accept": 1.0}]):
        bd = compute_round_breakdown(m, s["drafts"], s["accept"], ctx_ref, 1, None, args.layer_scale)
        print(
            f"  {s['drafts']:1d}  {bd['t_gpu_trunk_ms']:13.2f}  {bd['t_gpu_draft_ms']:13.2f}  "
            f"{bd['t_cpu_moe_ms']:11.2f}  {bd['cpu_moe_gb']:6.2f}  {bd['serial_toks']:11.1f}  {bd['overlap_toks']:12.1f}"
        )

    if args.compare_pruned_head and m.get("pruned_draft_head_gb"):
        pruned_gb = float(m["pruned_draft_head_gb"])
        _print_decode_tables(m, f"Decode Roofline (Pruned Draft lm_head = {pruned_gb*1e3:.1f} MB)", pruned_gb, args.layer_scale)
        print(f"\nDelta from draft lm_head pruning at c1, ctx={ctx_ref // 1024}K:")
        for s in m.get("spec", []):
            if s["drafts"] == 0:
                continue
            base = compute_round_breakdown(m, s["drafts"], s["accept"], ctx_ref, 1, None, args.layer_scale)
            pruned = compute_round_breakdown(m, s["drafts"], s["accept"], ctx_ref, 1, pruned_gb, args.layer_scale)
            pct_ser = (pruned["serial_toks"] / base["serial_toks"] - 1.0) * 100.0
            pct_ovl = (pruned["overlap_toks"] / base["overlap_toks"] - 1.0) * 100.0
            print(
                f"  k={s['drafts']}: serial {base['serial_toks']:.1f} -> {pruned['serial_toks']:.1f} ({pct_ser:+.2f}%) | "
                f"overlap {base['overlap_toks']:.1f} -> {pruned['overlap_toks']:.1f} ({pct_ovl:+.2f}%)"
            )

    print("\nPrefill compute ceiling (practical, 50% peak FP16):")
    for c in m.get("contexts", [4096, 32768]):
        print(f"  {c // 1024:>4}K: {prefill_ceiling(m, c, args.layer_scale):7.0f} tok/s")

    kv_stor = m.get("kv_bytes_per_token_storage", 0)
    if kv_stor:
        print(f"\nKV storage (Q8, all KV layers): {kv_stor} B/tok -> {kv_stor * 524288 / 2**30:.2f} GiB per 512K stream")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
