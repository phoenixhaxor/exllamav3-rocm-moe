#!/usr/bin/env python3
"""
Non-destructive cold CPU expert overlay trans-quantizer (Track #6B).

Reads an existing EXL3 checkpoint (read-only) + routing frequency stats
(`expert_stats_learned.json` or `expert_stats.json`), reconstructs only the
coldest `--cold_n` experts per layer outside the top `--protect_top` hot pool,
and trans-quantizes them to `--bits` (default K=2, mul1 codebook) into standalone
per-layer overlay `.safetensors` files (`layer_XX.safetensors` + `manifest.json`).

Load overlays at runtime via:
    EXL3_MOE_CPU_OVERLAY=/path/to/cold_k2_overlay

Examples:
    python tools/requant_cold_experts.py \\
        --model_dir /path/to/model \\
        --out_dir /tmp/dry_cold_k2 --cold_n 256 --protect_top 256 -K 2 --dry_run
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
import torch
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from exllamav3.ext import exllamav3_ext as ext
from exllamav3.loader.safetensors import SafetensorsCollection
from exllamav3.modules.quant.exl3_lib.quantize import (
    codebook_mul1_mult,
    g_scale_search_batch,
    pack_trellis,
    quantize_tiles,
    sample_scale_tiles,
    tensor_core_perm,
    tensor_core_perm_i,
)
from exllamav3.util.progress import ProgressBar


def _layer_num(layer_key: str) -> int:
    m = re.search(r"\.layers\.(\d+)\.", layer_key)
    return int(m.group(1)) if m else -1


def select_cold_experts(
    stats: dict[str, list],
    cold_n: int,
    protect_top: int,
    layer_range: tuple[int, int] | None = None,
) -> list[tuple[str, int, list[int], float]]:
    """
    Pick `cold_n` coldest experts per MoE layer strictly outside top `protect_top` hot experts.
    Returns [(layer_key, layer_num, cold_expert_ids, cold_pick_share), ...] sorted by layer_num.
    """
    candidates = []
    for key, counts in stats.items():
        if not isinstance(counts, list) or len(counts) < 2 or "mtp." in key:
            continue
        li = _layer_num(key)
        if li < 0:
            continue
        if layer_range is not None and not (layer_range[0] <= li < layer_range[1]):
            continue
        E = len(counts)
        if protect_top + cold_n > E:
            raise ValueError(
                f"Layer {key}: protect_top ({protect_top}) + cold_n ({cold_n}) > num_experts ({E})"
            )
        ranked_desc = sorted(range(E), key = lambda e: -counts[e])
        eligible_cold = ranked_desc[protect_top:]
        chosen = sorted(eligible_cold[-cold_n:]) if cold_n > 0 else []
        tot = float(sum(counts)) or 1.0
        share = sum(counts[e] for e in chosen) / tot
        candidates.append((key, li, chosen, share))
    candidates.sort(key = lambda x: x[1])
    return candidates


def detect_expert_projections(
    stc: SafetensorsCollection,
    layer_key: str,
    sample_e: int = 0,
) -> tuple[bool, list[str], callable]:
    """Detect gatedness, projection names, and key builder `(proj, e) -> tensor_prefix`."""
    candidates = [
        ("gate_proj", ["up_proj", "down_proj"], lambda p, e: f"{layer_key}.experts.{e}.{p}"),
        ("w1", ["w3", "w2"], lambda p, e: f"{layer_key}.experts.{e}.{p}"),
        ("gates", ["ups", "downs"], lambda p, e: f"{layer_key}.{p}.{e}"),
    ]
    for g_name, req_names, key_fn in candidates:
        if all(stc.has_tensor(key_fn(r, sample_e) + ".trellis") for r in req_names):
            gated = stc.has_tensor(key_fn(g_name, sample_e) + ".trellis")
            projs = ([g_name] if gated else []) + list(req_names)
            return gated, projs, key_fn
    raise ValueError(f"Could not detect MoE expert tensor keys under {layer_key} (expert {sample_e})")


def tiles_from_matrix(mat: torch.Tensor, perm: torch.Tensor) -> tuple[torch.Tensor, int, int]:
    """Pack (k, n) float matrix into ((k/16)*(n/16), 256) tensor-core permuted tiles."""
    k, n = mat.shape
    tk, tn = k // 16, n // 16
    tiles = mat.reshape(tk, 16, tn, 16).permute(0, 2, 1, 3).reshape(tk * tn, 256)
    return tiles[:, perm].contiguous(), tk, tn


def matrix_from_tiles(
    quant_w: torch.Tensor,
    quant_i: torch.Tensor,
    tk: int,
    tn: int,
    perm_i: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Inverse of tiles_from_matrix: returns ((k, n) float, (tk, tn, 256) int16)."""
    qw = quant_w[:, perm_i].reshape(tk, tn, 16, 16).permute(0, 2, 1, 3).reshape(tk * 16, tn * 16)
    enc = quant_i.reshape(tk, tn, 256).contiguous()
    return qw, enc


def requant_rotated_batch(
    w_rots: list[torch.Tensor],
    suhs: list[torch.Tensor],
    svhs: list[torch.Tensor],
    target_k: int,
    device: str,
    fixed_g_scale: float | None = None,
) -> tuple[list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, float]], list[float]]:
    """
    Re-quantize a batch of rotated-basis matrices to `target_k` (mul1 codebook) cleanly, preserving
    the source Hadamard basis + output channel structure (`svh`) and tuning `g_scale` + closed-form
    scalar `alpha` per matrix.

    Returns ([(packed_trellis, suh_new, svh_new, err_sq, src_sq), ...], g_scales).
    """
    quant_args = {"K": target_k, "mul1": True, "devices": [torch.device(device).index or 0]}
    if fixed_g_scale is not None:
        g_scales = [float(fixed_g_scale)] * len(w_rots)
    else:
        samples = [sample_scale_tiles(w, width = 3) for w in w_rots]
        g_scales = [float(s) for s, _ in g_scale_search_batch(samples, quant_args)]

    perm = tensor_core_perm(device)
    perm_i = tensor_core_perm_i(device)

    all_tiles = []
    meta = []
    for w_rot, gs in zip(w_rots, g_scales):
        tiles, tk, tn = tiles_from_matrix(w_rot * gs, perm)
        all_tiles.append(tiles)
        meta.append((tk, tn, tiles.shape[0], gs))

    cat_tiles = torch.cat(all_tiles, dim = 0)
    max_chunk = 65536
    qw_parts, qi_parts = [], []
    for i0 in range(0, cat_tiles.shape[0], max_chunk):
        qw, qi = quantize_tiles(cat_tiles[i0 : i0 + max_chunk], quant_args)
        qw_parts.append(qw)
        qi_parts.append(qi)
    cat_qw = torch.cat(qw_parts, dim = 0)
    cat_qi = torch.cat(qi_parts, dim = 0)

    out = []
    pos = 0
    for idx, (tk, tn, cnt, _gs) in enumerate(meta):
        qw_mat, encoded = matrix_from_tiles(cat_qw[pos : pos + cnt], cat_qi[pos : pos + cnt], tk, tn, perm_i)
        pos += cnt
        w_rot = w_rots[idx]
        # Closed-form Frobenius LS scale so (alpha * qw_mat) best matches w_rot in rotated space
        denom = (qw_mat * qw_mat).sum().clamp(min = 1e-12)
        alpha = ((w_rot * qw_mat).sum() / denom).item()
        err_sq = (w_rot - qw_mat * alpha).square().sum().double().item()
        src_sq = w_rot.square().sum().double().item()

        suh_new = (suhs[idx].float() * alpha).to(torch.half).contiguous()
        svh_new = svhs[idx].half().contiguous()
        trellis = pack_trellis(encoded.to(torch.int16), quant_args)
        out.append((trellis, suh_new, svh_new, err_sq, src_sq))
    return out, g_scales


def main():
    parser = argparse.ArgumentParser(description = "Non-destructive cold CPU expert overlay trans-quantizer")
    parser.add_argument("--model_dir", type = str, required = True, help = "Source EXL3 model directory")
    parser.add_argument("--stats", type = str, default = None, help = "Expert routing stats JSON")
    parser.add_argument("--out_dir", type = str, required = True, help = "Output overlay directory")
    parser.add_argument("--cold_n", type = int, default = 256, help = "Coldest experts per layer to trans-quantize")
    parser.add_argument("--protect_top", type = int, default = 256, help = "Hottest experts per layer to protect")
    parser.add_argument("-K", "--bits", type = int, default = 2, help = "Target bits per weight (default: 2)")
    parser.add_argument("--batch_experts", type = int, default = 8, help = "Experts per GPU requant batch")
    parser.add_argument("--layers", type = str, default = None, help = "Optional layer slice start:end")
    parser.add_argument("--device", type = int, default = 0, help = "CUDA/ROCm device index (default: 0)")
    parser.add_argument("--fixed_g_scale", type = float, default = None,
                        help = "Skip g_scale_search_batch and use this fixed multiplier instead")
    parser.add_argument("--no_resume", action = "store_true", help = "Overwrite existing layer_XX.safetensors")
    parser.add_argument("--dry_run", action = "store_true", help = "Report plan and projections without GPU work")
    args = parser.parse_args()

    if not 1 <= args.bits <= 8:
        parser.error("--bits / -K must be in range 1..8")

    stats_path = args.stats
    if stats_path is None:
        for cand in ("expert_stats_learned.json", "expert_stats.json"):
            p = os.path.join(args.model_dir, cand)
            if os.path.exists(p):
                stats_path = p
                break
    if not stats_path or not os.path.isfile(stats_path):
        parser.error(f"Stats JSON not found (tried --stats and expert_stats[_learned].json in {args.model_dir})")

    layer_range = None
    if args.layers:
        a, b = args.layers.split(":", 1)
        layer_range = (int(a), int(b))

    with open(stats_path) as f:
        stats = json.load(f)
    plan = select_cold_experts(stats, args.cold_n, args.protect_top, layer_range = layer_range)
    if not plan:
        raise ValueError("No matching MoE layers found in stats JSON")

    stc = SafetensorsCollection(args.model_dir)
    try:
        key0, li0, cold0, _ = plan[0]
        e0 = cold0[0] if cold0 else 0
        _, projs, key_fn0 = detect_expert_projections(stc, key0, e0)
        src_exp_bytes = 0
        tgt_exp_bytes = 0
        src_ks = set()
        proj_shapes = {}
        for p in projs:
            tkey = key_fn0(p, e0)
            if stc.get_tensor(tkey + ".mul1", torch.device("cpu"), optional = True) is None:
                raise ValueError(f"Non-mul1 expert detected at {tkey}; Track #6B requires mul1")
            shp = stc.get_tensor_meta(tkey + ".trellis")[tkey + ".trellis"]["shape"]
            src_k = shp[2] // 16
            src_ks.add(src_k)
            proj_shapes[p] = (shp[0] * 16, shp[1] * 16, src_k)
            src_exp_bytes += shp[0] * shp[1] * 16 * src_k * 2
            tgt_exp_bytes += shp[0] * shp[1] * 16 * args.bits * 2

        total_selected = sum(len(c) for _, _, c, _ in plan)
        avg_share = sum(s for _, _, _, s in plan) / len(plan) * 100.0
        max_share = max(s for _, _, _, s in plan) * 100.0
        ram_saved = total_selected * (src_exp_bytes - tgt_exp_bytes)
        overlay_bytes = total_selected * tgt_exp_bytes

        print(f" -- Cold expert overlay plan: {len(plan)} layers x {args.cold_n} experts "
              f"(protect_top={args.protect_top}, total={total_selected:,} experts)")
        print(f"    source K={sorted(src_ks)} -> target K={args.bits}, projections={proj_shapes}")
        print(f"    routing pick share of selected cold experts: avg={avg_share:.2f}%, max_layer={max_share:.2f}%")
        print(f"    projected DDR5 RAM saved: -{ram_saved / 1e9:.2f} GB, "
              f"overlay size on disk: ~{overlay_bytes / 1e9:.2f} GB")

        if args.dry_run:
            return

        if os.path.abspath(args.out_dir) == os.path.abspath(args.model_dir):
            raise ValueError("Refusing to write overlays into --model_dir")
        os.makedirs(args.out_dir, exist_ok = True)

        dev = f"cuda:{args.device}"
        print(f" -- cuda:{args.device}: {torch.cuda.get_device_name(args.device)}")
        mul1_val = torch.tensor(codebook_mul1_mult, dtype = torch.uint32).view(torch.int32).cpu()

        manifest_layers = []
        tot_err_sq = 0.0
        tot_src_sq = 0.0
        t0 = time.perf_counter()

        with ProgressBar(f"Requantizing cold experts to K={args.bits}", len(plan)) as pb:
            for pi, (layer_key, li, cold_ids, share) in enumerate(plan):
                out_file = os.path.join(args.out_dir, f"layer_{li:02d}.safetensors")
                if not args.no_resume and os.path.isfile(out_file):
                    manifest_layers.append({
                        "layer": li,
                        "key": layer_key,
                        "file": os.path.basename(out_file),
                        "cold_experts": cold_ids,
                        "pick_share": share,
                        "resumed": True,
                    })
                    pb.update(pi + 1)
                    continue

                _, layer_projs, layer_key_fn = detect_expert_projections(stc, layer_key, cold_ids[0])
                tensors_out = {}
                layer_err_sq = 0.0
                layer_src_sq = 0.0
                layer_gs = []

                for i0 in range(0, len(cold_ids), args.batch_experts):
                    ebatch = cold_ids[i0 : i0 + args.batch_experts]
                    w_rots, suhs, svhs, keys_meta = [], [], [], []
                    with torch.cuda.device(dev):
                        for e in ebatch:
                            for p in layer_projs:
                                tkey = layer_key_fn(p, e)
                                trellis_src = stc.get_tensor(tkey + ".trellis", dev)
                                suh = stc.get_tensor(tkey + ".suh", dev, float2half = True)
                                svh = stc.get_tensor(tkey + ".svh", dev, float2half = True)
                                bias = stc.get_tensor(tkey + ".bias", "cpu", optional = True, float2half = True)
                                k_in = trellis_src.shape[0] * 16
                                n_out = trellis_src.shape[1] * 16
                                src_k = trellis_src.shape[2] // 16
                                w_rot = torch.empty((k_in, n_out), dtype = torch.half, device = dev)
                                ext.reconstruct(w_rot, trellis_src, src_k, False, True)
                                w_rots.append(w_rot.float())
                                suhs.append(suh)
                                svhs.append(svh)
                                keys_meta.append((tkey, bias))

                        res, gs_batch = requant_rotated_batch(
                            w_rots, suhs, svhs, args.bits, dev, fixed_g_scale = args.fixed_g_scale
                        )
                        layer_gs.extend(gs_batch)
                        for (tkey, bias), (tr_new, suh_new, svh_new, esq, ssq) in zip(keys_meta, res):
                            tensors_out[tkey + ".trellis"] = tr_new.cpu()
                            tensors_out[tkey + ".suh"] = suh_new.cpu()
                            tensors_out[tkey + ".svh"] = svh_new.cpu()
                            tensors_out[tkey + ".mul1"] = mul1_val.clone()
                            if bias is not None:
                                tensors_out[tkey + ".bias"] = bias.contiguous()
                            layer_err_sq += esq
                            layer_src_sq += ssq

                tmp_file = out_file + ".tmp"
                save_file(tensors_out, tmp_file, metadata = {
                    "format": "exl3_moe_cpu_overlay",
                    "layer": str(li),
                    "K": str(args.bits),
                    "cold_n": str(len(cold_ids)),
                })
                os.replace(tmp_file, out_file)
                layer_rfn = math.sqrt(layer_err_sq / layer_src_sq) if layer_src_sq > 0 else 0.0
                gs_mean = sum(layer_gs) / len(layer_gs)
                gs_std = math.sqrt(sum((g - gs_mean) ** 2 for g in layer_gs) / len(layer_gs))
                gs_min, gs_max = min(layer_gs), max(layer_gs)
                if len(plan) <= 4 or li == 0 or (pi + 1) % 8 == 0 or (pi + 1) == len(plan):
                    print(
                        f" -- L{li:02d}: rfn={layer_rfn:.5f}, g_scale mean={gs_mean:.4f} std={gs_std:.4f} [{gs_min:.3f}..{gs_max:.3f}]",
                        flush = True,
                    )
                tot_err_sq += layer_err_sq
                tot_src_sq += layer_src_sq
                manifest_layers.append({
                    "layer": li,
                    "key": layer_key,
                    "file": os.path.basename(out_file),
                    "cold_experts": cold_ids,
                    "pick_share": share,
                    "rfn": layer_rfn,
                    "g_scale_mean": gs_mean,
                    "g_scale_std": gs_std,
                })
                pb.update(pi + 1)

        elapsed = time.perf_counter() - t0
        overall_rfn = math.sqrt(tot_err_sq / tot_src_sq) if tot_src_sq > 0 else 0.0
        manifest = {
            "target_K": args.bits,
            "cold_n": args.cold_n,
            "protect_top": args.protect_top,
            "stats_file": os.path.basename(stats_path),
            "overall_rfn": overall_rfn,
            "ram_saved_bytes": ram_saved,
            "layers": manifest_layers,
        }
        with open(os.path.join(args.out_dir, "manifest.json"), "w") as f:
            json.dump(manifest, f, indent = 2)
        print(f" -- done: {len(plan)} layers in {elapsed:.1f}s, overall_rfn_vs_src={overall_rfn:.5f}, "
              f"RAM saved=-{ram_saved / 1e9:.2f} GB -> {args.out_dir}")
    finally:
        stc.close()


if __name__ == "__main__":
    main()
