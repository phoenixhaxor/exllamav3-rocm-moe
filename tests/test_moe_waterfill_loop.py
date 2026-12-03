"""Unit tests for loop-aware MoE water-filling and placement weighting."""
from __future__ import annotations

import ast
import json
import os
import re
import tempfile
from pathlib import Path

SRC_PATH = (
    Path(__file__).resolve().parents[1]
    / "exllamav3"
    / "modules"
    / "block_sparse_mlp_cpu.py"
)


def _load_helpers():
    try:
        from exllamav3.modules.block_sparse_mlp_cpu import (
            _parse_layer_index,
            _resolve_waterfill_loop_weights,
            compute_waterfill_splits,
        )
        return _parse_layer_index, _resolve_waterfill_loop_weights, compute_waterfill_splits
    except ModuleNotFoundError:
        src = SRC_PATH.read_text(encoding = "utf-8")
        tree = ast.parse(src, filename = str(SRC_PATH))
        wanted = {"_parse_layer_index", "_resolve_waterfill_loop_weights", "compute_waterfill_splits"}
        nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted]
        mod = ast.Module(body = nodes, type_ignores = [])
        ns = {"os": os, "re": re}
        exec(compile(mod, str(SRC_PATH), "exec"), ns)
        return ns["_parse_layer_index"], ns["_resolve_waterfill_loop_weights"], ns["compute_waterfill_splits"]


_parse_layer_index, _resolve_waterfill_loop_weights, compute_waterfill_splits = _load_helpers()


def _synthetic_stats(num_layers: int = 48, num_experts: int = 512) -> dict[str, list[float]]:
    stats: dict[str, list[float]] = {}
    for li in range(num_layers):
        # Slightly varied Zipf-like slopes across layers
        slope = 0.85 + 0.3 * ((li % 7) / 6.0)
        counts = [int(1e6 / ((r + 2) ** slope)) for r in range(num_experts)]
        stats[f"model.language_model.layers.{li}.mlp"] = counts
    return stats


def test_uniform_waterfill_exact_budget():
    stats = _synthetic_stats(48, 512)
    base_split = 376
    smap, info = compute_waterfill_splits(stats, base_split, 512, 0.5, 1.5)
    total_gpu = sum(512 - s for s in smap.values())
    assert total_gpu == 48 * (512 - base_split)
    assert info["layers"] == 48
    assert info["weighted"] is False
    assert info["wf_hit"] >= info["unif_hit"]

    # Explicit None + batch_rows=1.0 must match bit-for-bit
    smap2, info2 = compute_waterfill_splits(stats, base_split, 512, 0.5, 1.5, layer_weights = None, batch_rows = 1.0)
    assert smap == smap2
    assert info == info2


def test_loop_weighted_waterfill_shifts_slots_and_keeps_vram_budget():
    stats = _synthetic_stats(48, 512)
    base_split = 376
    smap_unif, _ = compute_waterfill_splits(stats, base_split, 512, 0.5, 1.5)

    weights = {
        k: (2.0 if 16 <= (_parse_layer_index(k) or -1) < 32 else 1.0)
        for k in stats
    }
    smap_loop, info_loop = compute_waterfill_splits(
        stats, base_split, 512, 0.35, 2.0, layer_weights = weights, batch_rows = 1.0
    )

    total_gpu = sum(512 - s for s in smap_loop.values())
    assert total_gpu == 48 * (512 - base_split), "Total GPU expert slots must stay constant"
    assert info_loop["weighted"] is True
    assert info_loop["wf_hit"] > info_loop["unif_hit"]

    loop_gpu_new = sum(512 - smap_loop[f"model.language_model.layers.{i}.mlp"] for i in range(16, 32))
    loop_gpu_old = sum(512 - smap_unif[f"model.language_model.layers.{i}.mlp"] for i in range(16, 32))
    assert loop_gpu_new > loop_gpu_old, "Loop block should receive strictly more GPU expert slots"
    assert info_loop["loop_avg_g"] > info_loop["other_avg_g"]


def test_batch_rows_concave_objective_conserves_budget():
    stats = _synthetic_stats(48, 512)
    base_split = 376
    weights = {
        k: (2.0 if 16 <= (_parse_layer_index(k) or -1) < 32 else 1.0)
        for k in stats
    }
    smap_r4, info_r4 = compute_waterfill_splits(
        stats, base_split, 512, 0.35, 2.0, layer_weights = weights, batch_rows = 4.0
    )
    assert sum(512 - s for s in smap_r4.values()) == 48 * (512 - base_split)
    assert info_r4["g_min"] >= round((512 - base_split) * 0.35)
    assert info_r4["g_max"] <= round((512 - base_split) * 2.0)


def test_resolve_waterfill_loop_weights_modes():
    keys = [f"model.language_model.layers.{i}.mlp" for i in range(48)]
    saved = {k: os.environ.get(k) for k in (
        "EXL3_MOE_WATERFILL_LOOP",
        "EXL3_MOE_WATERFILL_LOOP_RANGE",
        "EXL3_MOE_WATERFILL_LOOP_WEIGHT",
        "EXL3_LOOP_ADAPTER",
        "EXL3_LOOP_PASSES",
    )}
    try:
        for k in saved:
            os.environ.pop(k, None)

        w, tag = _resolve_waterfill_loop_weights(keys)
        assert w is None and tag == ""

        os.environ["EXL3_MOE_WATERFILL_LOOP"] = "1"
        os.environ["EXL3_MOE_WATERFILL_LOOP_RANGE"] = "16:32"
        os.environ["EXL3_LOOP_PASSES"] = "2"
        w, tag = _resolve_waterfill_loop_weights(keys)
        assert w is not None and tag == "loop=[16..32)x2"
        assert w["model.language_model.layers.15.mlp"] == 1.0
        assert w["model.language_model.layers.16.mlp"] == 2.0
        assert w["model.language_model.layers.31.mlp"] == 2.0
        assert w["model.language_model.layers.32.mlp"] == 1.0

        os.environ.pop("EXL3_MOE_WATERFILL_LOOP_RANGE", None)
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "ckpt_final.safetensors"
            ckpt.write_bytes(b"")
            meta = Path(td) / "ckpt_final.json"
            meta.write_text(json.dumps({"loop_config": {"core_start": 10, "core_end": 22}}), encoding = "utf-8")
            os.environ["EXL3_LOOP_ADAPTER"] = str(ckpt)
            os.environ["EXL3_MOE_WATERFILL_LOOP_WEIGHT"] = "2.5"
            w, tag = _resolve_waterfill_loop_weights(keys)
            assert w is not None and tag == "loop=[10..22)x2.5"
            assert w["model.language_model.layers.9.mlp"] == 1.0
            assert w["model.language_model.layers.10.mlp"] == 2.5
            assert w["model.language_model.layers.21.mlp"] == 2.5
            assert w["model.language_model.layers.22.mlp"] == 1.0
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


if __name__ == "__main__":
    test_uniform_waterfill_exact_budget()
    test_loop_weighted_waterfill_shifts_slots_and_keeps_vram_budget()
    test_batch_rows_concave_objective_conserves_budget()
    test_resolve_waterfill_loop_weights_modes()
    print("PASS")
