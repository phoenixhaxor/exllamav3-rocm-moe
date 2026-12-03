from __future__ import annotations
from typing_extensions import override
import os
import re
import torch
from ..ext import exllamav3_ext as ext

# Kernel-fused issue/collect for decode-size split jobs (EXL3_MOE_SPLIT_FUSED=0 restores the
# cudaMemcpyAsync path for A/B testing)
_split_fused = os.environ.get("EXL3_MOE_SPLIT_FUSED", "1") != "0"
_async_swap_enable = os.environ.get("EXL3_MOE_ASYNC_SWAP", "1") != "0"
_async_swap_batch = max(1, int(os.environ.get("EXL3_MOE_ASYNC_SWAP_BATCH", 12)))

# EXL3_SPLIT_PROF=1: CUDA-event brackets around the fused issue enqueue and the collect
# wait+readback, reported as stream-time percentiles every ~2048 brackets. The collect
# bracket is the true exposed stall: it runs after the GPU's own expert work, so any time
# there is worker lateness the GPU could not hide.
def _parse_split_prof_level() -> int:
    raw = os.environ.get("EXL3_SPLIT_PROF", "").strip().lower()
    if not raw or raw in ("0", "false", "no", "off"):
        return 0
    try:
        return max(0, int(raw))
    except ValueError:
        return 1

_split_prof = _parse_split_prof_level()
_sprof = {"issue": [], "wait": []}

def _sprof_bucket_summary(per_layer: dict[int, list]) -> str:
    if not per_layer:
        return ""
    cs, ce = 16, 32
    rng_raw = os.environ.get("EXL3_MOE_WATERFILL_LOOP_RANGE", "").strip()
    if ":" in rng_raw:
        parts = rng_raw.split(":", 1)
        try:
            cs, ce = int(parts[0]), int(parts[1])
        except ValueError:
            pass
    buckets = [(f"L0-{cs - 1}", 0, cs), (f"L{cs}-{ce - 1}(loop)", cs, ce), (f"L{ce}+", ce, 1 << 30)]
    out = []
    for label, lo, hi in buckets:
        tot_s, tot_n = 0.0, 0
        for l, (s, n) in per_layer.items():
            if lo <= l < hi:
                tot_s += s
                tot_n += n
        if tot_n:
            out.append(f"{label}:{tot_s / tot_n:.3f}")
    return " ".join(out)

def _sprof_wrap(kind, layer, fn):
    ev0 = torch.cuda.Event(enable_timing = True)
    ev1 = torch.cuda.Event(enable_timing = True)
    ev0.record()
    r = fn()
    ev1.record()
    recs = _sprof[kind]
    recs.append((layer, ev0, ev1))
    if kind == "wait" and len(recs) >= 2048:
        top_n = 8 if _split_prof >= 2 else 4
        for k, rs in _sprof.items():
            ts = [(l, a.elapsed_time(b)) for l, a, b in rs if b.query()]
            if not ts:
                continue
            vals = sorted(t for _, t in ts)
            per_layer = {}
            for l, t in ts:
                s = per_layer.setdefault(l, [0.0, 0])
                s[0] += t; s[1] += 1
            worst = sorted(per_layer.items(), key = lambda kv: -kv[1][0] / kv[1][1])[:top_n]
            extra = ""
            if _split_prof >= 2 and k == "wait":
                bsum = _sprof_bucket_summary(per_layer)
                if bsum:
                    extra = f" | buckets {bsum}"
            print(f" -- split prof [{k}] ({len(vals)} brackets, stream ms): "
                  f"med {vals[len(vals) // 2]:.3f} p90 {vals[int(len(vals) * 0.9)]:.3f} "
                  f"max {vals[-1]:.3f}{extra} | worst layers "
                  + " ".join(f"L{l}:{s / n:.3f}" for l, (s, n) in worst), flush = True)
            _sprof[k] = []
    return r

"""
Forward-path hooks are cpu_split_submit / cpu_offload_forward / cpu_split_combine, the
load-path hooks cpu_maybe_offload_load / cpu_maybe_split_load / cpu_post_load, plus
cpu_unload. The worker process itself lives in model/moe_cpu_host.py.
"""


def _plain_cpu_copy(t: torch.Tensor) -> torch.Tensor:
    out = torch.empty(t.shape, dtype = t.dtype)
    out.copy_(t)
    return out


def _get_cpu_overlay_stc(config):
    """Cached SafetensorsCollection for EXL3_MOE_CPU_OVERLAY (files/dirs overriding cold CPU
    experts' weights/aux without modifying the base checkpoint)."""
    from ..model.moe_cpu_host import parse_moe_cpu_overlay_paths
    paths = parse_moe_cpu_overlay_paths()
    if not paths:
        return None
    ip = config.infer_params
    ov = getattr(ip, "_moe_cpu_overlay_stc", None)
    if ov is None:
        from ..loader.safetensors import SafetensorsCollection
        ov = SafetensorsCollection(paths[0])
        for p in paths[1:]:
            ov.add_tensor_files(p, warn_if_override = False)
        ip._moe_cpu_overlay_stc = ov
    return ov


def _arena_fast_path_eligible(m) -> bool:
    host = getattr(m, "cpu_host", None)
    li = getattr(m, "cpu_layer_idx", None)
    if host is None or not getattr(host, "pinned", False) or li is None:
        return False
    if li >= len(host.layer_blocks) or host.layer_blocks[li] is None:
        return False
    aux = host.aux.get(li)
    if not aux or any(aux.get(n) is None for n in ("suh_u", "svh_u", "suh_d", "svh_d")):
        return False
    if getattr(m, "gated", False) and (aux.get("suh_g") is None or aux.get("svh_g") is None):
        return False
    if any(getattr(l.inner, "bias", None) is not None for l in m.ups + m.downs):
        return False
    return True


def _plan_swap_candidates(reg, budget: int):
    """Batch map/hist D2H copies across all split layers (1 sync per device instead of 96 serial syncs)
    and compute non-conflicting (r_cold, r_hot, slot, local) swap candidates."""
    per_layer = max(1, -(-budget // len(reg)))
    devs = sorted({m.device.index for m in reg if m.device is not None})
    # Staged pinned copies in stream order, then one synchronize per device
    host_bufs = []
    for m in reg:
        pin = m.device is not None
        mp_h = torch.empty(m._split_map.shape, dtype = torch.long, pin_memory = pin)
        hist_h = torch.empty(m._split_hist.shape, dtype = torch.float, pin_memory = pin)
        mp_h.copy_(m._split_map, non_blocking = pin)
        hist_h.copy_(m._split_hist, non_blocking = pin)
        m._split_hist.mul_(0.5)
        host_bufs.append((m, mp_h, hist_h))
    for d in devs:
        torch.cuda.synchronize(d)

    mps = {}
    pairs = []
    for m, mp_h, hist_h in host_bufs:
        mps[id(m)] = (m, mp_h)
        first = m.cpu_split_first
        fast = getattr(m.cpu_host, "pinned", False)
        hyst = float(os.environ.get("EXL3_MOE_CPU_SWAP_HYST", 1.25 if fast else 2.0))
        floor = float(os.environ.get("EXL3_MOE_CPU_SWAP_FLOOR", 2.0 if fast else 8.0)) \
            * float(hist_h.sum()) / m.num_experts
        mp_l = mp_h.tolist()
        hist_l = hist_h.tolist()
        head = [(hist_l[r], r) for r in range(m.num_experts) if mp_l[r] < first]
        tail = [(hist_l[r], r) for r in range(m.num_experts) if mp_l[r] >= first]
        head.sort()
        tail.sort(reverse = True)

        spec = m.cpu_host.specs[m.cpu_layer_idx]
        exp_b = spec["expert_bytes"]
        gpu = ([m.gates] if m.gated else []) + [m.ups, m.downs]
        nswaps = 0
        for (c_cold, r_cold), (c_hot, r_hot) in zip(head, tail):
            if nswaps >= per_layer or c_hot < max(hyst * max(c_cold, 1.0), floor):
                break
            slot = int(mp_l[r_cold])
            local = int(mp_l[r_hot]) - first
            dst = [lst[slot].inner for lst in gpu]
            if not m.cpu_host.is_stream_compatible(m.cpu_layer_idx, local) \
                    or sum(d.trellis.numel() * 2 for d in dst) != exp_b:
                continue
            pairs.append((m, r_cold, r_hot, slot, local))
            nswaps += 1
    return mps, pairs


def _enqueue_async_microbatch(st, pairs, wait_default: bool = False):
    """Stage up to _async_swap_batch swaps on a dedicated background CUDA copy stream without
    mutating live weight slots, _split_map, or the worker arena."""
    swz = _moe_arena_swizzle()
    by_dev = {}
    for item in pairs:
        m = item[0]
        dev_idx = m.device.index if m.device is not None else m.ups[0].inner.trellis.device.index
        by_dev.setdefault(dev_idx, []).append(item)

    st["staged"] = []
    st["events"] = {}
    for dev_idx, dev_pairs in by_dev.items():
        swap_stream = st["streams"].get(dev_idx)
        if swap_stream is None:
            swap_stream = torch.cuda.Stream(device = dev_idx)
            st["streams"][dev_idx] = swap_stream
        if wait_default:
            default_ev = torch.cuda.Event()
            default_ev.record(torch.cuda.current_stream(dev_idx))
            swap_stream.wait_event(default_ev)

        with torch.cuda.device(dev_idx), torch.cuda.stream(swap_stream):
            max_half = max(m.cpu_host.specs[m.cpu_layer_idx]["expert_bytes"] // 2 for m, *_ in dev_pairs)
            cold_blk = torch.empty(max_half, dtype = torch.int16, device = dev_idx)
            for m, r_cold, r_hot, slot, local in dev_pairs:
                host = m.cpu_host
                li = m.cpu_layer_idx
                exp_b = host.specs[li]["expert_bytes"]
                ci, off = host.layer_blocks[li][local]
                arena_view = host.arena_views[ci][off // 2 : (off + exp_b) // 2]
                names = (["g"] if m.gated else []) + ["u", "d"]
                gpu = ([m.gates] if m.gated else []) + [m.ups, m.downs]
                dst = [lst[slot].inner for lst in gpu]
                aux = host.aux[li]

                hot_swz = arena_view.to(dev_idx, non_blocking = True)
                hot_unswz = []
                cold_aux_pin = []
                cb_view = cold_blk[:exp_b // 2]
                pos = 0
                for n, d in zip(names, dst):
                    t = d.trellis
                    tk, tn, ps = t.shape
                    nel = t.numel()
                    sw = swz and ps // 16 != 8
                    ht = torch.empty_like(t)
                    cb = cb_view[pos : pos + nel]
                    if sw:
                        cb.view(tn // 8, tk, 8, ps).copy_(t.view(tk, tn // 8, 8, ps).permute(1, 0, 2, 3))
                        ht.view(tk, tn // 8, 8, ps).copy_(hot_swz[pos : pos + nel].view(tn // 8, tk, 8, ps).permute(1, 0, 2, 3))
                    else:
                        cb.copy_(t.view(-1))
                        ht.view(-1).copy_(hot_swz[pos : pos + nel])
                    hot_unswz.append(ht)
                    psuh = torch.empty(d.suh.shape, dtype = d.suh.dtype, pin_memory = True)
                    psvh = torch.empty(d.svh.shape, dtype = d.svh.dtype, pin_memory = True)
                    psuh.copy_(d.suh, non_blocking = True)
                    psvh.copy_(d.svh, non_blocking = True)
                    cold_aux_pin.append((psuh, psvh))
                    pos += nel
                del hot_swz
                host_cold_bounce = torch.empty(exp_b // 2, dtype = torch.int16, pin_memory = True)
                host_cold_bounce.copy_(cb_view, non_blocking = True)
                st["staged"].append((
                    m, r_cold, r_hot, slot, local, hot_unswz, host_cold_bounce,
                    cold_aux_pin, arena_view, dst, aux, names,
                ))
            ev = torch.cuda.Event()
            ev.record(swap_stream)
            st["events"][dev_idx] = ev


def _commit_async_microbatch(st, reg, verify: bool = False) -> int:
    """Commit already-transferred staged experts at a step boundary after a single quiesce."""
    staged = st["staged"]
    if not staged:
        return 0
    for ev in st["events"].values():
        ev.synchronize()
    st["events"] = {}
    for d in sorted({m.device.index for m in reg if m.device is not None}):
        torch.cuda.synchronize(d)
    if os.environ.get("EXL3_MOE_CPU_SWAP_VERIFY"):
        for h in {id(m.cpu_host): m.cpu_host for m in reg}.values():
            assert int(h.v_jobs_head[0]) == int(h.v_jobs_tail[0]), \
                "async swap commit: job ring not drained after all-device sync"

    host_batches = {}
    touched = []
    touched_mods = {}
    mps = st["mps"]
    for (
        m, r_cold, r_hot, slot, local, hot_unswz, host_cold_bounce,
        cold_aux_pin, arena_view, dst, aux, names,
    ) in staged:
        for n, d, ht in zip(names, dst, hot_unswz):
            d.trellis.copy_(ht)
            a_suh, a_svh = aux["suh_" + n][local], aux["svh_" + n][local]
            tmp_suh = d.suh.clone()
            tmp_svh = d.svh.clone()
            d.suh.copy_(a_suh)
            d.svh.copy_(a_svh)
            a_suh.copy_(tmp_suh)
            a_svh.copy_(tmp_svh)
        arena_view.copy_(host_cold_bounce)

        host_batches.setdefault(id(m.cpu_host), (m.cpu_host, {}))[1].setdefault(m.cpu_layer_idx, []).append(
            (local, [(_plain_cpu_copy(a), _plain_cpu_copy(b)) for a, b in cold_aux_pin])
        )
        _, mp = mps[id(m)]
        mp[r_cold], mp[r_hot] = int(mp[r_hot]), slot
        touched.append((m, r_cold, r_hot, tuple(dst), arena_view))
        touched_mods[id(m)] = m

    for host, by_layer in host_batches.values():
        host.install_expert_aux_multi(list(by_layer.items()))

    for mid, m in touched_mods.items():
        _, mp = mps[mid]
        if verify:
            assert mp.sort().values.equal(torch.arange(m.num_experts)), \
                f"{m.key}: placement map is not a permutation after async swap"
        m._split_map.copy_(mp.to(m._split_map.device))

    if verify:
        swz = _moe_arena_swizzle()
        for m, r_cold, r_hot, dst, arena_view in touched:
            stc = m.config.stc
            full = m._split_full
            fl = ([full[0]] if m.gated else []) + [full[1], full[2]]
            pos = 0
            for lst, d in zip(fl, dst):
                k_hot, k_cold = lst[r_hot].key, lst[r_cold].key
                for tn_, live in (("trellis", d.trellis), ("suh", d.suh), ("svh", d.svh)):
                    fresh = stc.get_tensor(k_hot + "." + tn_, live.device, float2half = tn_ != "trellis")
                    assert torch.equal(fresh, live), f"async swap verify failed (GPU): {k_hot}.{tn_}"
                ref = stc.get_tensor(k_cold + ".trellis", torch.device("cpu"))
                tk, tn, ps = ref.shape
                if swz and ps // 16 != 8:
                    ref = ref.view(tk, tn // 8, 8, ps).permute(1, 0, 2, 3).contiguous()
                nel = ref.numel()
                assert torch.equal(ref.view(-1), arena_view[pos : pos + nel]), \
                    f"async swap verify failed (arena): {k_cold}"
                pos += nel

    st["staged"] = []
    st["committed_total"] += len(staged)
    return len(staged)


@torch.inference_mode()
def step_async_swap_sweep(infer_params, budget = None, learn: bool = False, sync: bool = False) -> int:
    """Advance or initiate a zero-stall asynchronous expert swap sweep:
    - Phase A (pending, no active state): plan across all layers and launch H2D/D2H transfers
      for the first <= _async_swap_batch experts on a background CUDA stream (0 ms stall).
    - Phase B (active state): if transfers are still in flight (and sync=False), return 0 with
      0 ms stall; once ready, quiesce once across all devices, apply fast D2D/RAM commits +
      1 batched install_expert_aux_multi IPC, and immediately stage the next micro-batch."""
    if not _async_swap_enable:
        if getattr(infer_params, "moe_cpu_swap_pending", False):
            run_pending_swap_sweeps(infer_params, budget = budget, learn = learn)
        return 0

    reg = getattr(infer_params, "moe_cpu_swap_modules", None)
    if not reg:
        infer_params.moe_cpu_swap_pending = False
        infer_params._moe_async_swap = None
        return 0

    import time
    verify = bool(os.environ.get("EXL3_MOE_CPU_SWAP_VERIFY"))
    debug = bool(os.environ.get("EXL3_MOE_CPU_SWAP_DEBUG"))
    st = getattr(infer_params, "_moe_async_swap", None)

    if st is None:
        if not getattr(infer_params, "moe_cpu_swap_pending", False):
            return 0
        if not all(_arena_fast_path_eligible(m) for m in reg):
            run_pending_swap_sweeps(infer_params, budget = budget, learn = learn)
            return 0
        infer_params.moe_cpu_swap_pending = False
        reg[0]._split_sweep_layer_reset()
        for d in sorted({m.device.index for m in reg if m.device is not None}):
            torch.cuda.synchronize(d)
        if learn:
            _learn_placement(reg)
        if budget is None:
            budget = int(os.environ.get("EXL3_MOE_CPU_SWAP_MAX", 384))
        t0 = time.perf_counter()
        mps, pairs = _plan_swap_candidates(reg, budget)
        if not pairs:
            return 0
        streams = getattr(infer_params, "_moe_swap_streams", None)
        if streams is None:
            streams = {}
            infer_params._moe_swap_streams = streams
        batch = pairs[:_async_swap_batch]
        rem = pairs[_async_swap_batch:]
        st = {
            "streams": streams,
            "staged": [],
            "events": {},
            "remaining": rem,
            "mps": mps,
            "committed_total": 0,
            "commit_time": 0.0,
            "t0": t0,
        }
        infer_params._moe_async_swap = st
        _enqueue_async_microbatch(st, batch, wait_default = False)
        if not sync:
            return 0

    committed_now = 0
    while st is not None:
        if not sync and any(not ev.query() for ev in st["events"].values()):
            return committed_now
        tc0 = time.perf_counter()
        committed_now += _commit_async_microbatch(st, reg, verify = verify)
        st["commit_time"] += time.perf_counter() - tc0
        if st["remaining"]:
            nxt = st["remaining"][:_async_swap_batch]
            del st["remaining"][:_async_swap_batch]
            _enqueue_async_microbatch(st, nxt, wait_default = not sync)
            if not sync:
                return committed_now
        else:
            total = st["committed_total"]
            dt_wall = time.perf_counter() - st["t0"]
            dt_commit = st["commit_time"]
            infer_params._moe_async_swap = None
            st = None
            if total and debug:
                print(
                    f" -- async expert swap sweep: {total} swaps, "
                    f"commit {dt_commit * 1000:.1f} ms across {dt_wall:.2f} s wall",
                    flush = True,
                )
    return committed_now


@torch.inference_mode()
def run_pending_swap_sweeps(infer_params, budget = None, learn = True):
    """Run any pending dynamic-placement sweep (see BlockSparseMLP._split_swap_tick). Called
    by the generator when its job queue drains (full budget, placement persisted) and between
    two forward passes of a long generation (small budget, learn = False); safe no-op otherwise. The sweep updates the placement map, the hit
    histogram and the arena slots in place, and those are inference tensors (allocated under
    inference mode at load), so it must itself run under inference mode: the generator's
    cancel() and clear_queue() paths reach here outside any forward (issue #329)."""
    if getattr(infer_params, "_moe_async_swap", None) is not None:
        step_async_swap_sweep(infer_params, sync = True)
    if not getattr(infer_params, "moe_cpu_swap_pending", False):
        return
    reg = getattr(infer_params, "moe_cpu_swap_modules", None)
    if not reg:
        infer_params.moe_cpu_swap_pending = False
        return
    if _async_swap_enable and all(_arena_fast_path_eligible(m) for m in reg):
        step_async_swap_sweep(infer_params, budget = budget, learn = learn, sync = True)
        return
    infer_params.moe_cpu_swap_pending = False
    reg[0]._split_sweep_layer_reset()
    # Quiesce every device holding a split layer, not just the current one: with a
    # multi-GPU layer split, worker jobs are issued from each device's stream, and their
    # completion is only guaranteed by the collect memop waits on those streams. A
    # single-device synchronize leaves other devices' jobs in flight while the sweep
    # rewrites arena slots. After the sync, every issued job's collect has completed, so
    # the ring is drained and the worker idle by construction.
    for d in sorted({m.device.index for m in reg if m.device is not None}):
        torch.cuda.synchronize(d)
    if os.environ.get("EXL3_MOE_CPU_SWAP_VERIFY"):
        for h in {m.cpu_host for m in reg}:
            assert int(h.v_jobs_head[0]) == int(h.v_jobs_tail[0]), \
                "swap sweep: job ring not drained after all-device sync"
    # Mid-stream sweeps (learn = False) leave the persisted placement to the next between-generations sweep
    if learn:
        _learn_placement(reg)
    # Budget per sweep, spread evenly over the layers (first-come let the early layers take it all)
    import time
    t0 = time.perf_counter()
    if budget is None:
        budget = int(os.environ.get("EXL3_MOE_CPU_SWAP_MAX", 384))
    per_layer = max(1, -(-budget // len(reg)))
    total = 0
    for m in reg:
        total += m._split_sweep_layer(per_layer)
    if total and os.environ.get("EXL3_MOE_CPU_SWAP_DEBUG"):
        print(f" -- expert swap sweep: {total} swaps in {time.perf_counter() - t0:.2f} s", flush = True)


def _moe_arena_swizzle():
    """Whether the worker stores trellis tensors band-swizzled (mirrors the child's choice)"""
    from ..model.moe_cpu_host import TUNING
    from ..ext import exllamav3_ext as ext
    return TUNING.swizzle and ext.exl3_moe_cpu_has_avx512_bw()


_learned = {}

def _learn_placement(reg):
    """Fold each split layer's decode hit histogram (router order) into an exponential average
    over checkpoint expert ids, seeded from the stats file the placement started from, and write
    it to <model dir>/expert_stats_learned.json. The next load seeds its placement from that file,
    so a restarted server starts out adapted to its recent workload (EXL3_MOE_LEARN=0 disables)"""
    if os.environ.get("EXL3_MOE_LEARN", "1") == "0" or not reg:
        return
    import json
    alpha = float(os.environ.get("EXL3_MOE_LEARN_RATE", 0.25))
    for m in reg:
        hist = m._split_hist.float().cpu()
        tot = float(hist.sum())
        if tot <= 0:
            continue
        perm = m._split_perm
        cur = torch.zeros(m.num_experts)
        if perm is not None:
            cur[torch.tensor(perm)] = hist / tot
        else:
            cur = hist / tot
        prev = _learned.get(m.key)
        if prev is None:
            prev = getattr(m, "_split_seed", None)
            prev = prev / prev.sum() if prev is not None and prev.sum() > 0 else cur
        _learned[m.key] = (1.0 - alpha) * prev + alpha * cur
    try:
        path = os.path.join(reg[0].config.directory, "expert_stats_learned.json")
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump({k: (v * 1e8).round().long().tolist() for k, v in _learned.items()}, f)
        os.replace(tmp, path)
    except OSError:
        pass


def _parse_layer_index(key: str) -> int | None:
    m = re.search(r"\.layers\.(\d+)\.", key)
    if m:
        return int(m.group(1))
    ms = re.findall(r"\.(\d+)\.", key)
    return int(ms[-1]) if ms else None


def _resolve_waterfill_loop_weights(valid_keys: list[str]) -> tuple[dict[str, float] | None, str]:
    """Opt-in loop-block priority weights for MoE water-filling (EXL3_MOE_WATERFILL_LOOP=1)."""
    flag = os.environ.get("EXL3_MOE_WATERFILL_LOOP", "0").strip().lower()
    if flag in ("", "0", "false", "no", "off"):
        return None, ""

    core_start: int | None = None
    core_end: int | None = None

    rng_raw = os.environ.get("EXL3_MOE_WATERFILL_LOOP_RANGE", "").strip()
    if ":" in rng_raw:
        s_part, e_part = rng_raw.split(":", 1)
        try:
            core_start, core_end = int(s_part), int(e_part)
        except ValueError:
            core_start = core_end = None

    if core_start is None or core_end is None:
        ckpt = os.environ.get("EXL3_LOOP_ADAPTER", "").strip()
        if ckpt:
            meta_path = os.path.splitext(ckpt)[0] + ".json"
            if os.path.exists(meta_path):
                import json
                try:
                    with open(meta_path, "r", encoding = "utf-8") as f:
                        lc = json.load(f).get("loop_config", {})
                    if "core_start" in lc and "core_end" in lc:
                        core_start = int(lc["core_start"])
                        core_end = int(lc["core_end"])
                except (OSError, ValueError, TypeError):
                    core_start = core_end = None

    if core_start is None or core_end is None or core_end <= core_start:
        return None, ""

    w_raw = os.environ.get("EXL3_MOE_WATERFILL_LOOP_WEIGHT", "").strip()
    if not w_raw:
        w_raw = os.environ.get("EXL3_LOOP_PASSES", "2").strip() or "2"
    try:
        loop_weight = float(w_raw)
    except ValueError:
        return None, ""
    if loop_weight <= 1.0:
        return None, ""

    weights: dict[str, float] = {}
    has_loop = False
    for k in valid_keys:
        idx = _parse_layer_index(k)
        in_loop = idx is not None and core_start <= idx < core_end
        weights[k] = loop_weight if in_loop else 1.0
        has_loop = has_loop or in_loop

    if not has_loop:
        return None, ""
    return weights, f"loop=[{core_start}..{core_end})x{loop_weight:g}"


def compute_waterfill_splits(
    group_stats: dict[str, list],
    base_split_k: int,
    num_experts: int,
    min_frac: float = 0.5,
    max_frac: float = 1.5,
    layer_weights: dict[str, float] | None = None,
    batch_rows: float = 1.0,
) -> tuple[dict[str, int], dict]:
    """
    Globally optimal non-uniform GPU/CPU expert split allocation across a layer group
    for fixed total VRAM budget L * (num_experts - base_split_k).
    Optionally weights layers (e.g. T=2 looped blocks) and models multi-row batch union
    benefit (batch_rows > 1.0). Returns (per_layer_cpu_split, summary_info).
    """
    valid_keys = [k for k, v in sorted(group_stats.items()) if isinstance(v, list) and len(v) == num_experts and sum(v) > 0]
    L = len(valid_keys)
    if L < 2 or base_split_k <= 0 or base_split_k >= num_experts:
        return {k: base_split_k for k in valid_keys}, {}

    G = num_experts - base_split_k
    total_G = L * G
    g_min = min(G, max(16, int(round(G * min_frac))))
    g_max = max(G, min(num_experts - 16, int(round(G * max_frac))))

    weights = [
        max(1e-6, float(layer_weights.get(k, 1.0))) if layer_weights else 1.0
        for k in valid_keys
    ]
    tot_w = sum(weights)
    rows_exp = max(1.0, float(batch_rows))

    probs = []
    unif_hit = 0.0
    for li, k in enumerate(valid_keys):
        v = sorted(group_stats[k], reverse = True)
        s = float(sum(v))
        p = [float(x) / s for x in v]
        probs.append(p)
        unif_hit += weights[li] * sum(p[:G])

    alloc = [g_min] * L
    rem = total_G - L * g_min
    cands = []
    for li, p in enumerate(probs):
        w = weights[li]
        for r in range(g_min, g_max):
            marginal = p[r] if rows_exp <= 1.0 else (1.0 - (1.0 - p[r]) ** rows_exp)
            cands.append((w * marginal, li))
    cands.sort(reverse = True)
    for _, li in cands[:rem]:
        alloc[li] += 1
    assert sum(alloc) == total_G

    wf_hit = sum(weights[li] * sum(probs[li][:alloc[li]]) for li in range(L))
    split_map = {k: num_experts - alloc[li] for li, k in enumerate(valid_keys)}
    weighted = any(abs(w - 1.0) > 1e-6 for w in weights)
    info = {
        "layers": L,
        "total_g": total_G,
        "g_min": min(alloc),
        "g_max": max(alloc),
        "unif_hit": unif_hit / tot_w,
        "wf_hit": wf_hit / tot_w,
        "weighted": weighted,
    }
    if weighted:
        hi_slots = [alloc[li] for li in range(L) if weights[li] > 1.0 + 1e-6]
        lo_slots = [alloc[li] for li in range(L) if weights[li] <= 1.0 + 1e-6]
        if hi_slots:
            info["loop_avg_g"] = sum(hi_slots) / len(hi_slots)
        if lo_slots:
            info["other_avg_g"] = sum(lo_slots) / len(lo_slots)
    return split_map, info


class BlockSparseMLP_CPU:

    def _cpu_init_state(self):
        self.cpu_offload = False
        self.cpu_split_first = None   # split offload: first CPU-resident (tail) expert index
        self._split_map = None        # dynamic placement: router id -> physical slot

    def cpu_maybe_offload_load(self, device, **kwargs) -> bool:
        """Whole-layer offload claim: when the budget allows and the layer is eligible,
        register the routed experts with the CPU worker instead of loading them; the caller
        skips its GPU load entirely on True."""
        ip = self.config.infer_params
        comp = getattr(ip, "moe_cpu_component", "text")
        budget = getattr(ip, "moe_cpu_offload", 0) if comp == "text" \
            else getattr(ip, "draft_moe_cpu_offload", 0)
        if budget:
            assert not getattr(ip, "moe_cpu_split", 0), \
                "moe_cpu_split and moe_cpu_offload are mutually exclusive: the split offloads " \
                "a slice of every eligible layer's experts, whole-layer offload takes entire " \
                "layers — pick one"
        if (
            budget > 0 and
            ip.moe_cpu_offload_assigned.get(comp, 0) < budget and
            device is not None and torch.device(device).type == "cuda" and
            (self.num_local_experts is None or self.num_local_experts == self.num_experts) and
            (self.activation_fn in ("silu", "gelu", "swiglu_oai") if self.gated else self.activation_fn == "relu2")
        ):
            if self.load_cpu_offload(device, **kwargs):
                ip.moe_cpu_offload_assigned[comp] = ip.moe_cpu_offload_assigned.get(comp, 0) + 1
                return True

        return False

    def cpu_maybe_split_load(self, device, **kwargs):
        """Per-layer expert split registration (EXL3_MOE_CPU_SPLIT = tail experts per layer
        on the CPU worker): shrinks the module to its GPU slice; the caller's normal load
        then loads that slice."""
        ip = self.config.infer_params
        # Registration shrinks the module to its GPU slice, then the normal load below loads
        # that slice. infer_params.moe_cpu_split is authoritative (the EXL3_MOE_CPU_SPLIT env
        # is its construction-time default)
        split_k = int(getattr(ip, "moe_cpu_split", 0))
        if split_k and os.environ.get("EXL3_MOE_CPU_SPLIT_SKIP_MTP", "0") != "0" and self.key.startswith("mtp."):
            split_k = 0
        if split_k:
            assert not getattr(ip, "moe_cpu_offload", 0) and not getattr(ip, "draft_moe_cpu_offload", 0), \
                "moe_cpu_split and moe_cpu_offload are mutually exclusive: the split offloads " \
                "a slice of every eligible layer's experts, whole-layer offload takes entire " \
                "layers — pick one"
        split_layers = int(os.environ.get("EXL3_MOE_CPU_SPLIT_LAYERS", 0))
        if split_layers and getattr(ip, "moe_cpu_split_assigned", 0) >= split_layers:
            split_k = 0
        # The split keeps at least one expert on the GPU (the module's GPU slice cannot be
        # empty); a larger request is capped rather than silently turning the split off
        if split_k >= self.num_experts > 1:
            if not getattr(ip, "moe_cpu_split_capped", False):
                ip.moe_cpu_split_capped = True
                print(f" !! --moe_cpu_split {split_k} exceeds the {self.num_experts} routed experts per layer, "
                      f"capped to {self.num_experts - 1} (use --moe_cpu_offload to move whole layers)")
            split_k = self.num_experts - 1
        if (
            0 < split_k < self.num_experts and
            self.cpu_split_first is None and
            device is not None and torch.device(device).type == "cuda" and
            self.num_local_experts == self.num_experts and self.routing_first is None and
            (self.activation_fn in ("silu", "gelu", "swiglu_oai") if self.gated else self.activation_fn == "relu2")
        ):
            if not split_layers:
                split_k = self._waterfill_split_for_layer(split_k)
            if self.load_cpu_split(device, split_k, **kwargs):
                ip.moe_cpu_split_assigned = getattr(ip, "moe_cpu_split_assigned", 0) + 1

    def _waterfill_split_for_layer(self, base_split_k: int) -> int:
        if os.environ.get("EXL3_MOE_WATERFILL", "1") == "0":
            return base_split_k
        if base_split_k <= 0 or base_split_k >= self.num_experts or self.num_experts <= 1:
            return base_split_k
        stats_path = self._split_placement_source()[0]
        if stats_path is None:
            return base_split_k
        group_pat = re.sub(r"\.\d+\.", ".*.", self.key)
        ip = self.config.infer_params
        cache = getattr(ip, "_moe_waterfill_cache", None)
        if cache is None:
            cache = {}
            ip._moe_waterfill_cache = cache
        group_stats_keys_hint = os.environ.get("EXL3_MOE_WATERFILL_LOOP", "0")
        batch_rows = float(os.environ.get("EXL3_MOE_WATERFILL_ROWS", "1.0"))
        ckey = (stats_path, base_split_k, self.num_experts, group_pat, group_stats_keys_hint, batch_rows)
        split_map = cache.get(ckey)
        if split_map is None:
            import json
            try:
                all_stats = json.load(open(stats_path))
            except OSError:
                cache[ckey] = {}
                return base_split_k
            if self.key not in all_stats:
                cache[ckey] = {}
                return base_split_k
            group_stats = {
                k: v for k, v in all_stats.items()
                if re.sub(r"\.\d+\.", ".*.", k) == group_pat
            }
            layer_weights, loop_tag = _resolve_waterfill_loop_weights(list(group_stats.keys()))
            default_min = 0.35 if layer_weights is not None else 0.5
            default_max = 2.0 if layer_weights is not None else 1.5
            min_frac = float(os.environ.get("EXL3_MOE_WATERFILL_MIN_FRAC", default_min))
            max_frac = float(os.environ.get("EXL3_MOE_WATERFILL_MAX_FRAC", default_max))
            split_map, info = compute_waterfill_splits(
                group_stats, base_split_k, self.num_experts, min_frac, max_frac,
                layer_weights = layer_weights, batch_rows = batch_rows,
            )
            cache[ckey] = split_map
            if info:
                unif_miss = 1.0 - info["unif_hit"]
                wf_miss = 1.0 - info["wf_hit"]
                red = (1.0 - wf_miss / unif_miss) * 100.0 if unif_miss > 1e-9 else 0.0
                extra = ""
                if loop_tag:
                    extra += f" [{loop_tag}"
                    if "loop_avg_g" in info and "other_avg_g" in info:
                        extra += f", avg {info['loop_avg_g']:.1f} vs {info['other_avg_g']:.1f}"
                    extra += "]"
                if batch_rows > 1.0:
                    extra += f" [rows={batch_rows:g}]"
                print(
                    f" -- MoE water-filling ({group_pat}){extra}: {info['layers']} layers, "
                    f"GPU slots [{info['g_min']}..{info['g_max']}] (sum={info['total_g']}), "
                    f"est. GPU hit {info['unif_hit']*100:.2f}% -> {info['wf_hit']*100:.2f}% "
                    f"(-{red:.1f}% CPU picks)"
                )
        return split_map.get(self.key, base_split_k)

    def cpu_post_load(self):
        """After the module's tensors load on a CUDA device: apply the split placement
        permutation to the router-side tensors, and set up dynamic placement state."""
        # Split placement permutation: move the router (and per-expert routing tensors)
        # into the same hot-to-cold expert order the weight lists were rearranged into.
        # gate_tensor is (hidden, E), logits = y @ W: permute columns
        if self.cpu_split_first is not None and self._split_perm is not None:
            perm_t = torch.tensor(self._split_perm, device = self.routing_gate.inner.weight.device)
            ig = self.routing_gate.inner
            ig.weight = ig.weight[:, perm_t].contiguous()
            if getattr(ig, "bias", None) is not None:
                ig.bias = ig.bias[perm_t].contiguous()
            if self.e_score_correction_bias is not None:
                self.e_score_correction_bias = self.e_score_correction_bias[
                    perm_t.to(self.e_score_correction_bias.device)].contiguous()
            if self.per_expert_scale is not None:
                self.per_expert_scale = self.per_expert_scale[
                    perm_t.to(self.per_expert_scale.device)].contiguous()
        # Dynamic placement state: router->physical-slot map (identity start), decayed
        # selection counts, and the shared module registry the sweep walks. The first
        # registered module owns the step counter
        if self.cpu_split_first is not None and getattr(self, "_split_dynamic", False):
            dev = torch.device(self.device)
            self._split_map = torch.arange(self.num_experts, dtype = torch.long, device = dev)
            self._split_hist = torch.zeros(self.num_experts, dtype = torch.float, device = dev)
            self._split_selcpu_t = None
            self._swap_tick_count = 0
            ip2 = self.config.infer_params
            reg = getattr(ip2, "moe_cpu_swap_modules", None)
            if reg is None:
                reg = []
                ip2.moe_cpu_swap_modules = reg
            reg.append(self)

    def cpu_unload(self):
        ip = getattr(self.config, "infer_params", None)
        st = getattr(ip, "_moe_async_swap", None) if ip is not None else None
        if st is not None:
            for ev in st.get("events", {}).values():
                ev.synchronize()
            ip._moe_async_swap = None
        if self.cpu_split_first is not None:
            host = getattr(self, "cpu_host", None)
            if host is not None:
                host.unregister()
            (self.gates, self.ups, self.downs, self.modules,
             self.num_local_experts, self.routing_first, self.routing_last) = self._split_saved
            self._split_saved = None
            self.cpu_split_first = None
            if self._split_map is not None:
                reg = getattr(self.config.infer_params, "moe_cpu_swap_modules", None)
                if reg is not None and self in reg:
                    reg.remove(self)
                self._split_map = None
                self._split_hist = None
        if self.cpu_offload:
            host = getattr(self, "cpu_host", None)
            if host is not None:
                host.unregister()
            # Release this layer's slot in the component's offload budget so a reload of the
            # same config can claim it again
            asn = self.config.infer_params.moe_cpu_offload_assigned
            comp = getattr(self, "cpu_component", "text")
            if isinstance(asn, dict) and asn.get(comp, 0) > 0:
                asn[comp] -= 1
        self.cpu_offload = False

    def cpu_split_submit(self, y, bsz, selected_experts, routing_weights, params = None):
        """Hand the tail experts' share of the routed sum to the worker. Returns
        (cpu_partial, cpu_pending): decode-size batches use the two-phase issue/collect so
        the flag waits land AFTER the caller's GPU expert work (cpu_split_combine collects);
        big prefill batches take the single-phase streamed path, which overlaps internally.
        Expert ids ship in the worker's local range with -1 sentinels for GPU-resident
        picks."""
        if self._split_map is not None:
            self._split_swap_tick(params)
        if bsz < self.cpu_host.stream_min_rows:
            # Fused fast path: one kernel does the map translate + staging writes straight
            # into the pinned slot, skipping the whole activation payload (and, downstream,
            # the worker compute and the readback) when no CPU expert was selected. Replaces
            # three cudaMemcpyAsync launches, the int32 cast and the pad per layer per step
            if _split_fused:
                call = lambda: self.cpu_host.submit_issue_fused(
                    self.cpu_layer_idx, y, selected_experts, routing_weights,
                    self._split_map,
                    self._split_hist if self._split_map is not None else None,
                    self.cpu_split_first)
                pending = _sprof_wrap("issue", self.cpu_layer_idx, call) \
                    if _split_prof else call()
                if pending is not None:
                    return None, ("fused", pending)
            sel_cpu = self._split_translate(selected_experts)
            return None, self.cpu_host.submit_issue(
                self.cpu_layer_idx, y, sel_cpu, routing_weights)
        sel_cpu = self._split_translate(selected_experts)
        # Prompt chunks of several jobs read together (generator/prefill_group.py): the group runs this layer's
        # CPU/streamed experts once over all of their rows
        group = params.get("pf_group") if params is not None else None
        if group is not None:
            return group.submit(self.cpu_host, self.cpu_layer_idx, y, sel_cpu, routing_weights), None
        return self.cpu_host.submit_prefill(
            self.cpu_layer_idx, y, sel_cpu, routing_weights), None

    def _split_translate(self, selected_experts):
        """Copy-path selection translate: dynamic placement runs the map kernel (hit counts,
        in-place physical-slot translate -- the bsz-1 routing statics are read by captured
        graphs at baked addresses -- and the worker-side selection with -1 sentinels for
        GPU-resident picks); the static split is a tail offset."""
        if self._split_map is None:
            return (selected_experts - self.cpu_split_first).clamp_min(-1)
        n = selected_experts.numel()
        buf = self._split_selcpu_t
        if buf is None or buf.numel() < n:
            buf = self._split_selcpu_t = torch.empty(
                max(n, 64), dtype = torch.long, device = selected_experts.device)
        sel_cpu = buf[:n].view(selected_experts.shape)
        ext.moe_split_map(
            selected_experts.view(-1), self._split_map, self._split_hist,
            buf[:n], self.cpu_split_first)
        return sel_cpu

    def cpu_offload_forward(self, shape, y, selected_experts, routing_weights, params):
        """Whole-layer offload: the routed sum (of the given shape) comes entirely from the
        worker. The autosplit measuring forward only observes VRAM allocation, which the CPU
        compute cannot affect, so it skips the (slow, full-chunk) host pass and just allocates
        the output."""
        if params.get("autosplit_measure"):
            return torch.zeros_like(y, dtype = torch.float).reshape(shape)
        return self.cpu_host.submit_prefill(
            self.cpu_layer_idx, y, selected_experts, routing_weights
        ).reshape(shape)

    def cpu_split_combine(self, final_hidden_states, cpu_partial, cpu_pending, shape):
        """Fold the CPU tail partial into the routed sum (stream-ordered: the collect
        enqueues a flag wait ahead of the readback, so the add consumes the worker's output
        exactly when it is ready). Fused handles add in place straight from the pinned slot
        (or skip the readback entirely for a job with no CPU-resident picks)."""
        if cpu_pending is not None:
            if isinstance(cpu_pending, tuple) and cpu_pending[0] == "fused":
                f2 = final_hidden_states.view(-1, final_hidden_states.shape[-1])
                if _split_prof:
                    _sprof_wrap("wait", self.cpu_layer_idx,
                                lambda: self.cpu_host.submit_collect_fused(cpu_pending[1], f2))
                else:
                    self.cpu_host.submit_collect_fused(cpu_pending[1], f2)
                return final_hidden_states
            cpu_partial = self.cpu_host.submit_collect(cpu_pending)
        if cpu_partial is not None:
            final_hidden_states = final_hidden_states + cpu_partial.view(shape)
        return final_hidden_states

    def _split_placement_source(self):
        """(stats file or None, dynamic placement). A stats file (expert_stats.json in the model
        directory, written by rocm_tests/moe_stats.py, or EXL3_MOE_CPU_SPLIT_STATS) seeds the
        placement hot-to-cold; dynamic swapping (default on, EXL3_MOE_CPU_SWAP=0 disables) then
        adapts it to the workload between requests. Measured on 2000-token generations: static
        general-purpose stats leave 38-52% of decode picks on the CPU at 166 GPU slots, placement
        adapted to the first half of the same task 16-24% on the second half."""
        stats_path = os.environ.get("EXL3_MOE_CPU_SPLIT_STATS")
        swap_env = os.environ.get("EXL3_MOE_CPU_SWAP")
        if stats_path is None and self.config is not None:
            for name in ("expert_stats_learned.json", "expert_stats.json"):
                auto = os.path.join(self.config.directory, name)
                if os.path.exists(auto):
                    stats_path = auto
                    break
        return stats_path, (swap_env or "1") != "0"

    @override
    def can_defer_load(self):
        # The frequency-permuted expert split reads the router tensors right after load (to
        # permute them); deferred fills would land after that read and be lost.
        # infer_params.moe_cpu_split is the authoritative split source (-mcs sets it; the
        # EXL3_MOE_CPU_SPLIT env is only its construction-time default), same as
        # cpu_maybe_split_load. Reading the env here left the guard off on the CLI path.
        if (
            int(getattr(self.config.infer_params, "moe_cpu_split", 0)) > 0 and
            self._split_placement_source()[0] is not None
        ):
            return False
        return super().can_defer_load()

    def load_cpu_offload(self, device: torch.Device, **kwargs) -> bool:
        """
        Experimental CPU expert offload: register the layer with the persistent CPU MoE worker
        (which loads the expert weights itself, concurrently with GPU loading) and load
        everything else (router, norms, shared experts) on the GPU as usual. Eligibility here
        uses header metadata only; the parent never fetches expert data. Returns False without
        side effects when the layer is ineligible (non-mul1 codebook, K > 8, or mixed per-expert
        biases), in which case the caller falls back to the normal path.
        """
        stc = self.config.stc
        ov_stc = _get_cpu_overlay_stc(self.config)
        def stc_for(key: str):
            if ov_stc is not None and ov_stc.has_tensor(key + ".trellis"):
                return ov_stc
            return stc
        cpu = torch.device("cpu")
        experts = self.gates + self.ups + self.downs

        # Eligibility probe on the first expert of each projection before fetching bulk data
        probe = ([self.gates[0]] if self.gated else []) + [self.ups[0], self.downs[0]]
        for l in probe:
            l_stc = stc_for(l.key)
            if l_stc.get_tensor(l.key + ".mul1", cpu, optional = True) is None:
                print(f" !! {self.key}: experts are not mul1, CPU offload skipped")
                return False

        def hdr_shape(l):
            l_stc = stc_for(l.key)
            return l_stc.list_tensors(l.key)[l.key + ".trellis"]["shape"]
        for l in probe:
            if hdr_shape(l)[-1] // 16 > 8:
                print(f" !! {self.key}: K > 8, CPU offload skipped")
                return False
        def bias_keys(ls):
            has = [(l.key + ".bias") in stc_for(l.key).tensor_file_map for l in ls]
            if any(has) and not all(has):
                print(f" !! {self.key}: mixed expert biases, CPU offload skipped")
                return None
            return all(has)
        checks = [bias_keys(ls) for ls in ([self.gates] if self.gated else []) + [self.ups, self.downs]]
        if any(c is None for c in checks):
            return False

        self.device = torch.device(device)
        expert_set = set(experts)
        for module in self.modules:
            if module not in expert_set:
                module.load(device, **kwargs)
        if self.e_score_correction_bias_key:
            for k in [self.e_score_correction_bias_key, "gate.e_score_correction_bias"]:
                # Loaded in its checkpoint precision: GLM-5.2's bias sits near 34.0 where
                # fp16 resolution (0.03) would swamp the inter-expert sigmoid score gaps. The
                # kernels get a centered fp16 copy (see RoutingCFG.e_score_bias_h)
                # no_defer: the fp32 working copy below is derived at load time, which a
                # deferred (unfilled) tensor would corrupt
                esb = self.config.stc.get_tensor(
                    f"{self.key}.{k}", self.device, optional = True, allow_bf16 = True,
                    no_defer = True)
                if esb is not None:
                    self.e_score_correction_bias = esb if esb.dtype == torch.half else esb.float()
                    break
        if self.per_expert_scale_key:
            self.per_expert_scale = self.config.stc.get_tensor(
                f"{self.key}.{self.per_expert_scale_key}", self.device, optional = True, allow_bf16 = True)
        if self.tid2eid_key:
            self.tid2eid = self.config.stc.get_tensor(
                f"{self.key}.{self.tid2eid_key}", self.device, no_defer = True)
        self.load_routing(**kwargs)

        from ..model.moe_cpu_host import MoeCpuHost
        # One worker per component: an MTP head shares the config but loads after the main
        # model's worker has started, so it gets its own child (which loads only its own
        # layers from the same checkpoint)
        comp = getattr(self.config.infer_params, "moe_cpu_component", "text")
        hosts = getattr(self.config, "moe_cpu_hosts", None)
        if hosts is None:
            hosts = {}
            self.config.moe_cpu_hosts = hosts
        host = hosts.get(comp)
        if host is None:
            host = MoeCpuHost(self.config)
            hosts[comp] = host
        self.cpu_host = host
        self.cpu_component = comp
        def dims_of(l):
            l_stc = stc_for(l.key)
            s = l_stc.list_tensors(l.key)[l.key + ".trellis"]["shape"]
            return (s[0] * 16, s[1] * 16, s[2] // 16)
        base_idx = 0
        if ov_stc is not None:
            for ei in range(len(self.ups)):
                if not ov_stc.has_tensor(self.ups[ei].key + ".trellis"):
                    base_idx = ei
                    break
        gd = dims_of(self.gates[base_idx]) if self.gated else None
        ud = dims_of(self.ups[base_idx])
        dd = dims_of(self.downs[base_idx])
        hi, ho = ud[0], dd[1]

        # Small per-expert tensors resident on the GPU for the streamed-prefill dequant path
        # (lists, not stacks: the fetches may be deferred and fill in place)
        def fetch_aux(ls, suffix, optional = False):
            out = [stc_for(l.key).get_tensor(l.key + suffix, self.device, optional = optional,
                                             float2half = True) for l in ls]
            return out if not optional or out[0] is not None else None
        aux = dict(
            suh_u = fetch_aux(self.ups, ".suh"), svh_u = fetch_aux(self.ups, ".svh"),
            suh_d = fetch_aux(self.downs, ".suh"), svh_d = fetch_aux(self.downs, ".svh"),
            bias_u = fetch_aux(self.ups, ".bias", True),
            bias_d = fetch_aux(self.downs, ".bias", True),
        )
        if self.gated:
            aux["suh_g"] = fetch_aux(self.gates, ".suh")
            aux["svh_g"] = fetch_aux(self.gates, ".svh")
            aux["bias_g"] = fetch_aux(self.gates, ".bias", True)

        self.cpu_layer_idx = host.register_layer(
            self.key,
            [l.key for l in self.gates] if self.gated else [],
            [l.key for l in self.ups],
            [l.key for l in self.downs],
            {"silu": 0, "gelu": 1, "relu2": 2, "swiglu_oai": 3}[self.activation_fn],
            float(self.act_limit or 0.0),
            hi, ho, self.num_experts_per_tok,
            proj_dims = dict(g = gd, u = ud, d = dd),
            aux = aux,
        )
        self.cpu_offload = True
        print(f" -- CPU-offloaded experts (worker): {self.key}")
        return True


    def load_cpu_split(self, device: torch.Device, split_k: int, **kwargs) -> bool:
        """
        Experimental per-layer expert split: register the TAIL split_k experts with the CPU MoE
        worker and shrink this module to a GPU-resident [0, E - split_k) slice (the existing
        expert-interval machinery masks the tail out of every GPU path, exactly like a TP
        expert shard). forward() then submits the tail partial to the worker right after
        routing and adds it to the GPU partial, so the CPU GEMMs overlap the layer's own GPU
        expert compute instead of serializing a whole layer. Registration only. The caller
        proceeds with the normal load, which now loads just the GPU slice.
        """
        stc = self.config.stc
        ov_stc = _get_cpu_overlay_stc(self.config)
        def stc_for(key: str):
            if ov_stc is not None and ov_stc.has_tensor(key + ".trellis"):
                return ov_stc
            return stc
        cpu = torch.device("cpu")
        first = self.num_experts - split_k

        # Same eligibility probes as the whole-layer path, on the tail experts
        probe = ([self.gates[first]] if self.gated else []) + [self.ups[first], self.downs[first]]
        for l in probe:
            l_stc = stc_for(l.key)
            if l_stc.get_tensor(l.key + ".mul1", cpu, optional = True) is None:
                print(f" !! {self.key}: experts are not mul1, CPU split skipped")
                return False
        def hdr_shape(l):
            l_stc = stc_for(l.key)
            return l_stc.list_tensors(l.key)[l.key + ".trellis"]["shape"]
        for l in probe:
            if hdr_shape(l)[-1] // 16 > 8:
                print(f" !! {self.key}: K > 8, CPU split skipped")
                return False
        def bias_keys(ls):
            has = [(l.key + ".bias") in stc_for(l.key).tensor_file_map for l in ls[first:]]
            if any(has) and not all(has):
                print(f" !! {self.key}: mixed expert biases, CPU split skipped")
                return None
            return all(has)
        checks = [bias_keys(ls) for ls in ([self.gates] if self.gated else []) + [self.ups, self.downs]]
        if any(c is None for c in checks):
            return False

        # Optional frequency-guided placement (EXL3_MOE_CPU_SPLIT_STATS = json of per-layer
        # selection counts, e.g. from a probe run): permute the expert order hot-to-cold so
        # the offloaded tail holds the least-selected experts. The router weight rows (and
        # per-expert routing tensors) are permuted to match after they load, so selection
        # indices, GPU pointer tables and the worker's key list all live in the same permuted
        # space. Measured on lfm2.5: the coldest 12/32 experts draw ~8% of selections vs
        # 37.5% uniform, cutting the CPU share per layer ~4.5x
        self._split_perm = None
        self._split_saved_lists = (self.gates, self.ups, self.downs)
        # Dynamic placement (default; EXL3_MOE_CPU_SWAP=0 disables): both the GPU's E - k
        # slots and the worker's k slots hold a CHANGING set of experts; a per-layer
        # router->slot map applied right after routing decides placement. A swap re-reads
        # both experts from the checkpoint: the promoted one into the GPU slot tensors in
        # place (all baked pointers stay valid), the demoted one into the worker's arena
        # via the install message (the child re-reads it from its own checkpoint handle)
        stats_path, dynamic = self._split_placement_source()
        self._split_dynamic = dynamic and not self.tid2eid_key
        if stats_path and self.tid2eid_key:
            print(f" !! {self.key}: tid2eid remap present, tail placement unpermuted")
            stats_path = None
        if stats_path:
            import json
            counts = json.load(open(stats_path)).get(self.key)
            if counts is not None and len(counts) == self.num_experts:
                self._split_seed = torch.tensor(counts, dtype = torch.float)
                perm = sorted(range(self.num_experts), key = lambda e: -counts[e])
                self._split_perm = perm
                if self.gated:
                    self.gates = [self.gates[e] for e in perm]
                self.ups = [self.ups[e] for e in perm]
                self.downs = [self.downs[e] for e in perm]
            else:
                print(f" !! {self.key}: no routing stats for layer, tail placement unpermuted")

        self.device = torch.device(device)

        from ..model.moe_cpu_host import MoeCpuHost
        comp = getattr(self.config.infer_params, "moe_cpu_component", "text")
        hosts = getattr(self.config, "moe_cpu_hosts", None)
        if hosts is None:
            hosts = {}
            self.config.moe_cpu_hosts = hosts
        host = hosts.get(comp)
        if host is None:
            host = MoeCpuHost(self.config)
            hosts[comp] = host
        self.cpu_host = host
        self.cpu_component = comp

        def dims_of(l):
            l_stc = stc_for(l.key)
            s = l_stc.list_tensors(l.key)[l.key + ".trellis"]["shape"]
            return (s[0] * 16, s[1] * 16, s[2] // 16)
        base_idx = first
        if ov_stc is not None:
            for ei in range(first, len(self.ups)):
                if not ov_stc.has_tensor(self.ups[ei].key + ".trellis"):
                    base_idx = ei
                    break
        gd = dims_of(self.gates[base_idx]) if self.gated else None
        ud = dims_of(self.ups[base_idx])
        dd = dims_of(self.downs[base_idx])
        hi, ho = ud[0], dd[1]

        def fetch_aux(ls, suffix, optional = False):
            out = [stc_for(l.key).get_tensor(l.key + suffix, self.device, optional = optional,
                                             float2half = True) for l in ls[first:]]
            return out if not optional or out[0] is not None else None
        aux = dict(
            suh_u = fetch_aux(self.ups, ".suh"), svh_u = fetch_aux(self.ups, ".svh"),
            suh_d = fetch_aux(self.downs, ".suh"), svh_d = fetch_aux(self.downs, ".svh"),
            bias_u = fetch_aux(self.ups, ".bias", True),
            bias_d = fetch_aux(self.downs, ".bias", True),
        )
        if self.gated:
            aux["suh_g"] = fetch_aux(self.gates, ".suh")
            aux["svh_g"] = fetch_aux(self.gates, ".svh")
            aux["bias_g"] = fetch_aux(self.gates, ".bias", True)

        self.cpu_layer_idx = host.register_layer(
            self.key,
            [l.key for l in self.gates[first:]] if self.gated else [],
            [l.key for l in self.ups[first:]],
            [l.key for l in self.downs[first:]],
            {"silu": 0, "gelu": 1, "relu2": 2, "swiglu_oai": 3}[self.activation_fn],
            float(self.act_limit or 0.0),
            hi, ho, self.num_experts_per_tok,
            proj_dims = dict(g = gd, u = ud, d = dd),
            aux = aux,
        )

        # Shrink to the GPU slice. The tail Linears leave the module tree entirely (never
        # loaded); unload() restores them so a reload can redo the split cleanly
        tail = set((self.gates[first:] if self.gated else []) + self.ups[first:] + self.downs[first:])
        # Full expert lists in router order (permuted when a stats file seeded the placement):
        # the swap sweep reads promoted / demoted experts through these
        self._split_full = (self.gates, self.ups, self.downs)
        self._split_saved = (*self._split_saved_lists, self.modules,
                            self.num_local_experts, self.routing_first, self.routing_last)
        del self._split_saved_lists
        self.gates = self.gates[:first] if self.gated else self.gates
        self.ups = self.ups[:first]
        self.downs = self.downs[:first]
        self.modules = [m for m in self.modules if m not in tail]
        self.num_local_experts = first
        self.routing_first = 0
        self.routing_last = first
        self.cpu_split_first = first
        mode = "dynamic" if self._split_dynamic else "static"
        print(f" -- CPU split experts (worker, {mode}): {self.key} "
              f"[{first}..{self.num_experts}) of {self.num_experts}")
        return True


    def _split_swap_tick(self, params = None):
        """Dynamic placement sweep trigger: the first registered module counts decode
        steps; every EXL3_MOE_CPU_SWAP_INTERVAL steps, quiesce (one full synchronize,
        every issued worker job's collect is already enqueued, so after the sync the ring is
        drained and the child idle) and let each split layer promote its hottest CPU experts
        into the slots of its coldest GPU experts."""
        ip = self.config.infer_params
        reg = ip.moe_cpu_swap_modules
        if reg[0] is not self:
            return
        self._swap_tick_count += 1
        interval = int(os.environ.get("EXL3_MOE_CPU_SWAP_INTERVAL", 128))
        if self._swap_tick_count < interval:
            return
        # A placement change is a small numeric step for every touched expert (the same
        # weights compute slightly differently on the two devices), so sweeping mid-stream
        # visibly derails a generation in progress. Mark the sweep pending and let the
        # generator run it from its queue-drained hook; fall back to sweeping inline only
        # when badly overdue (raw model.forward drivers with no generator, e.g. perf.py).
        # Never sweep inline while grouped-prefill greenlets are active mid-layer.
        ip.moe_cpu_swap_pending = True
        if params is not None and params.get("pf_group") is not None:
            return
        if self._swap_tick_count < 4 * interval:
            return
        run_pending_swap_sweeps(ip)

    def _split_sweep_layer_reset(self):
        self._swap_tick_count = 0

    def _split_sweep_layer(self, budget):
        """One placement sweep for this layer: repeatedly swap the hottest CPU-resident
        expert with the coldest GPU-resident one while the hit-count ratio clears the
        hysteresis threshold. The promoted expert's tensors are re-read from the checkpoint
        into the demoted expert's slot IN PLACE, so every baked pointer (multilinear tables,
        captured graphs, fused stacks) stays valid; the demoted expert becomes CPU-resident
        by map update alone, since the worker holds every expert. Skips shape-mismatched
        pairs (per-expert quant width differences). Decays the counts afterwards so the
        stats track recent routing."""
        first = self.cpu_split_first
        fast = getattr(self.cpu_host, "pinned", False)
        hyst = float(os.environ.get("EXL3_MOE_CPU_SWAP_HYST", 1.25 if fast else 2.0))
        mp = self._split_map.cpu()
        hist = self._split_hist.cpu()
        # Absolute mass floor on top of the ratio test: with short accumulation windows the
        # per-expert counts are only a few hits, and a tail expert with 3 vs a head expert
        # with 1 clears any pure ratio -- the sweep then churns on noise forever (each churn
        # a checkpoint read). Requiring several multiples of the uniform expectation makes
        # the settled state a fixed point: post-settling tail experts sit far below the
        # floor, so sweeps become no-ops
        floor = float(os.environ.get("EXL3_MOE_CPU_SWAP_FLOOR", 2.0 if fast else 8.0)) \
            * float(hist.sum()) / self.num_experts
        mp_l = mp.tolist()
        hist_l = hist.tolist()
        head = [(hist_l[r], r) for r in range(self.num_experts) if mp_l[r] < first]
        tail = [(hist_l[r], r) for r in range(self.num_experts) if mp_l[r] >= first]
        head.sort()
        tail.sort(reverse = True)
        nswaps = 0
        for (c_cold, r_cold), (c_hot, r_hot) in zip(head, tail):
            if nswaps >= budget or c_hot < max(hyst * max(c_cold, 1.0), floor):
                break
            if self._split_swap_experts(r_cold, r_hot, mp):
                nswaps += 1
        self._split_sweep_flush()
        if nswaps:
            if os.environ.get("EXL3_MOE_CPU_SWAP_VERIFY"):
                assert mp.sort().values.equal(torch.arange(self.num_experts)), \
                    f"{self.key}: placement map is not a permutation after sweep"
            self._split_map.copy_(mp.to(self._split_map.device))
        self._split_hist.mul_(0.5)
        return nswaps

    def _split_swap_experts_arena(self, r_cold, r_hot, mp):
        """Pinned-arena swap without checkpoint reads: the hot expert's trellis block is DMA'd
        out of the worker's shared arena (band-swizzled for the AVX-512 kernels) and unswizzled
        into the cold expert's GPU slot, whose own trellis goes the other way into the same arena
        block; suh / svh come from the device-side aux copies of the streamed-prefill path.
        Returns None when the fast path does not apply (caller falls back to checkpoint reads)."""
        host = self.cpu_host
        li = self.cpu_layer_idx
        if not host.pinned or li >= len(host.layer_blocks) or host.layer_blocks[li] is None:
            return None
        aux = host.aux.get(li)
        if not aux or any(aux.get(n) is None for n in ("suh_u", "svh_u", "suh_d", "svh_d")):
            return None
        if any(getattr(l.inner, "bias", None) is not None for l in self.ups + self.downs):
            return None
        first = self.cpu_split_first
        slot = int(mp[r_cold])
        local = int(mp[r_hot]) - first
        names = (["g"] if self.gated else []) + ["u", "d"]
        gpu = ([self.gates] if self.gated else []) + [self.ups, self.downs]
        dst = [lst[slot].inner for lst in gpu]
        spec = host.specs[li]
        exp_b = spec["expert_bytes"]
        if not host.is_stream_compatible(li, local) \
                or sum(d.trellis.numel() * 2 for d in dst) != exp_b:
            return False
        from ..ext import exllamav3_ext as ext
        swz = _moe_arena_swizzle()
        ci, off = host.layer_blocks[li][local]
        arena = host.arena_views[ci][off // 2 : (off + exp_b) // 2]
        dev = dst[0].trellis.device
        hot = arena.to(dev, non_blocking = True)              # H2D from the registered arena, stream-ordered
        cold_blk = torch.empty(exp_b // 2, dtype = torch.int16, device = dev)
        cold_aux = []
        pos = 0
        for n, d in zip(names, dst):
            t = d.trellis
            tk, tn, ps = t.shape
            nel = t.numel()
            sw = swz and ps // 16 != 8
            cb = cold_blk[pos : pos + nel]
            if sw:
                cb.view(tn // 8, tk, 8, ps).copy_(t.view(tk, tn // 8, 8, ps).permute(1, 0, 2, 3))
                t.view(tk, tn // 8, 8, ps).copy_(hot[pos : pos + nel].view(tn // 8, tk, 8, ps).permute(1, 0, 2, 3))
            else:
                cb.copy_(t.view(-1))
                t.view(-1).copy_(hot[pos : pos + nel])
            a_suh, a_svh = aux["suh_" + n][local], aux["svh_" + n][local]
            cold_aux.append((d.suh.clone(), d.svh.clone()))
            d.suh.copy_(a_suh)
            d.svh.copy_(a_svh)
            a_suh.copy_(cold_aux[-1][0])
            a_svh.copy_(cold_aux[-1][1])
            pos += nel
        # D2H into the shared arena, synchronized once per layer sweep (_split_sweep_flush); the
        # worker's private suh / svh views are updated by one batched message at the same point
        arena.copy_(cold_blk, non_blocking = True)
        pend = self.__dict__.setdefault("_swap_pending", [])
        pend.append((local, [(a, b) for a, b in cold_aux], cold_blk))
        if os.environ.get("EXL3_MOE_CPU_SWAP_VERIFY"):
            self._split_sweep_flush()
            # GPU slot == checkpoint of the promoted expert, arena block == (swizzled) checkpoint
            # of the demoted one
            stc = self.config.stc
            full = self._split_full
            fl = ([full[0]] if self.gated else []) + [full[1], full[2]]
            pos = 0
            for lst, d in zip(fl, dst):
                k_hot, k_cold = lst[r_hot].key, lst[r_cold].key
                for tn_, live in (("trellis", d.trellis), ("suh", d.suh), ("svh", d.svh)):
                    fresh = stc.get_tensor(k_hot + "." + tn_, live.device, float2half = tn_ != "trellis")
                    assert torch.equal(fresh, live), f"arena swap verify failed (GPU): {k_hot}.{tn_}"
                ref = stc.get_tensor(k_cold + ".trellis", torch.device("cpu"))
                tk, tn, ps = ref.shape
                if swz and ps // 16 != 8:
                    ref = ref.view(tk, tn // 8, 8, ps).permute(1, 0, 2, 3).contiguous()
                nel = ref.numel()
                assert torch.equal(ref.view(-1), arena[pos : pos + nel]), f"arena swap verify failed (arena): {k_cold}"
                pos += nel
        mp[r_cold], mp[r_hot] = int(mp[r_hot]), slot
        return True

    def _split_sweep_flush(self):
        """Complete the arena swaps of this layer: wait for the D2H block copies, then hand the
        demoted experts' suh / svh to the worker in one message"""
        pend = self.__dict__.get("_swap_pending")
        if not pend:
            return
        torch.cuda.synchronize(self.device)
        self.cpu_host.install_expert_aux_batch(
            self.cpu_layer_idx, [(local, [(a.cpu(), b.cpu()) for a, b in aux]) for local, aux, _ in pend])
        self._swap_pending = []

    def _split_swap_experts(self, r_cold, r_hot, mp):
        """Promote router expert r_hot into the GPU slot of r_cold (checkpoint read +
        in-place tensor copy), demote r_cold by map update. mp is the host-side map, updated
        on success."""
        fast = self._split_swap_experts_arena(r_cold, r_hot, mp)
        if fast is not None:
            return fast
        stc = self.config.stc
        ov_stc = _get_cpu_overlay_stc(self.config)
        def stc_for(key: str):
            if ov_stc is not None and ov_stc.has_tensor(key + ".trellis"):
                return ov_stc
            return stc
        slot = int(mp[r_cold])
        full_g, full_u, full_d = self._split_saved_lists_ref()
        proj = ([(full_g, self.gates)] if self.gated else []) \
            + [(full_u, self.ups), (full_d, self.downs)]
        pairs = []
        for full, cur in proj:
            src_key = full[r_hot].key
            dst = cur[slot].inner
            shp = stc_for(src_key).list_tensors(src_key)[src_key + ".trellis"]["shape"]
            if list(shp) != list(dst.trellis.shape):
                return False
            pairs.append((src_key, dst))
        # The demoted expert also must match the worker slot's tenant (= the promoted
        # expert's shapes, since they exchange homes) for the in-place arena copy
        for full, _ in proj:
            k_cold = full[r_cold].key
            k_hot = full[r_hot].key
            sc = stc.list_tensors(k_cold)[k_cold + ".trellis"]["shape"]
            sh = stc_for(k_hot).list_tensors(k_hot)[k_hot + ".trellis"]["shape"]
            if list(sc) != list(sh):
                return False

        for src_key, dst in pairs:
            src_stc = stc_for(src_key)
            dst.trellis.copy_(src_stc.get_tensor(src_key + ".trellis", dst.trellis.device))
            dst.suh.copy_(src_stc.get_tensor(src_key + ".suh", dst.suh.device, float2half = True))
            dst.svh.copy_(src_stc.get_tensor(src_key + ".svh", dst.svh.device, float2half = True))
            if getattr(dst, "bias", None) is not None:
                b = src_stc.get_tensor(src_key + ".bias", dst.bias.device, optional = True,
                                       float2half = True)
                if b is not None:
                    dst.bias.copy_(b)

        # Demote r_cold into the worker slot r_hot vacated: the child re-reads the weights
        # from its own checkpoint handle into the arena in place (we are quiesced), and the
        # streamed-prefill aux copies for that slot update to match
        cpu_local = int(mp[r_hot]) - self.cpu_split_first
        keys = ([full_g[r_cold].key] if self.gated else []) \
            + [full_u[r_cold].key, full_d[r_cold].key]
        self.cpu_host.install_expert(self.cpu_layer_idx, cpu_local, keys)
        aux = self.cpu_host.aux.get(self.cpu_layer_idx)
        if aux:
            names = ([("suh_g", full_g), ("svh_g", full_g), ("bias_g", full_g)] if self.gated else []) \
                + [("suh_u", full_u), ("svh_u", full_u), ("bias_u", full_u),
                   ("suh_d", full_d), ("svh_d", full_d), ("bias_d", full_d)]
            for name, full in names:
                lst = aux.get(name)
                if lst is None or lst[cpu_local] is None:
                    continue
                suffix = "." + name.split("_")[0]
                t = stc.get_tensor(full[r_cold].key + suffix, lst[cpu_local].device,
                                   optional = name.startswith("bias"), float2half = True)
                if t is not None:
                    lst[cpu_local].copy_(t)

        if os.environ.get("EXL3_MOE_CPU_SWAP_VERIFY"):
            # Read back the promoted slot and compare against the checkpoint (catches any
            # copy/stream/layout unfaithfulness in the real sweep context)
            torch.cuda.synchronize()
            for src_key, dst in pairs:
                for tname, live in (("trellis", dst.trellis), ("suh", dst.suh), ("svh", dst.svh)):
                    fresh = stc.get_tensor(src_key + "." + tname, live.device,
                                           float2half = tname != "trellis")
                    assert torch.equal(fresh, live), \
                        f"swap verify failed: {src_key}.{tname}"
        mp[r_cold], mp[r_hot] = int(mp[r_hot]), slot
        return True

    def _split_saved_lists_ref(self):
        g, u, d = self._split_full
        return g, u, d
