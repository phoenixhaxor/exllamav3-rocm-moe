from __future__ import annotations
from typing import Callable
import os
import torch

_resid_defer_enable = os.environ.get("EXL3_RESID_DEFER", "1") != "0"
_seg_graph_enable = os.environ.get("EXL3_SEG_GRAPH", "0") != "0"
_seg_graph_max_bsz = int(os.environ.get("EXL3_SEG_GRAPH_MAX_BSZ", "4"))
_seg_graph_max_seq = int(os.environ.get("EXL3_SEG_GRAPH_MAX_SEQ", "4"))
_seg_graph_max_r = int(os.environ.get("EXL3_SEG_GRAPH_MAX_R", "8"))
_seg_graph_verify = os.environ.get("EXL3_SEG_GRAPH_VERIFY", "0") != "0"

from ..modules.attn import prepare_for_attn
from ..cache.recurrent_util import prepare_for_recurrence, _get_slot_tensor
from ..util.tensor import get_for_device, g_tensor_cache
from ..util.memory import (
    set_memory_fraction_reserve,
    set_memory_fraction_use,
    unset_memory_fraction,
    free_mem,
)
from ..util.progress import ProgressBar
from .config import Config
from abc import ABC, abstractmethod


class Model_LSMixin(ABC):

    def __init__(self):
        pass


    @abstractmethod
    def get_layer_instances(self, layer_idx) -> tuple:
        ...


    def _load_single(
        self,
        progressbar: bool,
        device: torch.device,
        config: Config,
        modules: list,
        verbose: bool
    ):
        pin = config.infer_params.vision_pinned and getattr(self, "component", "text") == "vision"
        with ProgressBar(f"Loading" if progressbar else None, len(modules)) as progress:
            for idx, module in enumerate(modules):
                defer = module.can_defer_load()
                if defer:
                    # Pinned modules leave the arena alone: their slab slices would keep whole
                    # blocks resident after the weights move to host memory
                    config.stc.begin_deferred_load(arena = not pin)
                module.load(torch.device("cpu") if module.caps.get("prefer_cpu") else device)
                if defer:
                    config.stc.end_deferred_load()
                if pin:
                    # After the deferred fills have landed: linear weights move to pinned host
                    # memory (zero-copy aliases), everything else stays put
                    module.pin_linears()
                for h in getattr(config, "moe_cpu_hosts", {}).values():
                    h.commit_module(module.key)
                progress.update(idx + 1)


    def default_load_shape_dtype(self, chunk_size):
        return (1, chunk_size), torch.long


    def default_load_params(self, chunk_size):
        return {"input_ids": torch.zeros((1, chunk_size), dtype = torch.long)}


    def _load_autosplit(
        self,
        progressbar: bool,
        reserve_per_device: list[int] | None,
        use_per_device: list[int] | None,
        active_devices: list[int],
        max_chunk_size: int,
        max_output_size: int,
        max_output_factor: int,
        callback_sync: Callable[[int, int], None],
        generator: bool,
        config: Config,
        modules: list,
        verbose: bool,
        max_batch_size: int,
        cache_weakrefs: dict,
        autosplit_no_forward: bool,
    ):
        current_device_i = 0
        backup_shape, backup_dtype = self.default_load_shape_dtype(max_chunk_size)
        dummy_state = None
        prev_load_device = None
        touched_devices = []
        params = self.default_load_params(max_chunk_size)
        # The measuring forwards below exist to observe VRAM allocation; modules with CPU-side
        # compute (CPU-offloaded experts) can skip the host work when they see this flag
        params["autosplit_measure"] = True

        # Simulate cached/recurrent path while loading with cache
        cl = [m for m in self if m.caps.get("kv_cache")]
        if cl:
            c0 = cl[0].cache_layers[0] if len(cl[0].cache_layers) else None
            if c0:
                cache = cache_weakrefs[c0.cache_id]()
                params.update({
                    "attn_mode": "flash_attn",
                    "cache": cache,
                    "past_len": 0,
                    "batch_shape": (1, max_chunk_size),
                })
                prepare_for_attn(torch.zeros((1, max_chunk_size), dtype = torch.long), params)
                rl = [m for m in self if m.caps.get("recurrent_cache")]
                if rl:
                    prepare_for_recurrence(None, params, self)

        recurrent_states = params.get("recurrent_states")

        # Per device: the budget the memory fraction enforces, and the largest transient any
        # measuring forward has needed there. A module's forward only proves that ITS transient
        # still fits; every module already on the device needs its own at runtime, so a device
        # is closed when its remaining headroom no longer covers the largest one seen
        device_budget = {}
        max_transient = {}
        # Physical margin on top of the largest measured transient: the measure is per module,
        # while a real forward also carries what the caller keeps live around it (recurrent
        # test states, gathered embeddings, allocator slack), so a device packed to exactly one
        # transient of headroom fails on the first real chunk
        autosplit_margin = int(os.environ.get("EXL3_AUTOSPLIT_MARGIN_MB", 256)) << 20

        with ProgressBar(f"Loading (LS)" if progressbar else None, len(modules)) as progress:

            for idx, module in enumerate(modules):

                if callback_sync: callback_sync(idx, len(modules))
                if generator: yield idx, len(modules)

                # Narrow state to max_output_size for logit output layer. When a live dummy state
                # exists, refresh the backup from it: backup_shape still holds the state that
                # ENTERED the previous module, which can have a different rank (e.g. a
                # hyper-connection stream stack ahead of a final mixer)
                is_logits_layer = module.caps.get("logits_output")
                if is_logits_layer and not autosplit_no_forward:
                    if dummy_state is not None:
                        dummy_state = dummy_state[:, :max_output_size]
                        backup_shape = dummy_state.shape
                        backup_dtype = dummy_state.dtype
                    else:
                        b, c, *rest = backup_shape
                        backup_shape = (b, min(max_output_size, c), *rest)

                while True:
                    try:
                        # Select device
                        load_device = torch.device("cpu") if module.caps.get("prefer_cpu") else \
                            torch.device(active_devices[current_device_i])
                        x_device = torch.device("cpu") if module.caps.get("prefer_cpu") or module.caps.get("x_cpu") else \
                            torch.device(active_devices[current_device_i])

                        # Set VRAM limit if new device
                        if load_device != torch.device("cpu") and load_device != prev_load_device:
                            prev_load_device = load_device
                            i = active_devices[current_device_i]
                            touched_devices.append(i)
                            i = active_devices[current_device_i]
                            if reserve_per_device is not None:
                                device_budget[i] = set_memory_fraction_reserve(reserve_per_device[i], i)
                            elif use_per_device is not None:
                                device_budget[i] = set_memory_fraction_use(use_per_device[i], i)
                            else:
                                raise RuntimeError("Logic error")

                        # (Re)create or backup hidden state (metadata)
                        if dummy_state is None:
                            dummy_state = torch.zeros(backup_shape, dtype = backup_dtype, device = x_device)
                        else:
                            backup_shape = dummy_state.shape
                            backup_dtype = dummy_state.dtype

                        # Load module
                        defer = module.can_defer_load()
                        pin = config.infer_params.vision_pinned and \
                            getattr(self, "component", "text") == "vision"
                        if defer:
                            # Pinned modules leave the arena alone (see _load_single)
                            config.stc.begin_deferred_load(arena = not pin)
                        module.load(load_device, max_chunk_size = max_chunk_size)
                        if defer:
                            config.stc.end_deferred_load()
                        if pin:
                            # Before the measuring forward, so the VRAM accounting reflects the
                            # pinned (host-resident) weights
                            module.pin_linears()

                        # Forward dummy state through module. The forward runs the real cached
                        # attention path, so any dequant temporaries a quantized cache layer
                        # still needs are allocated (and accounted) here
                        if self.caps.get("autosplit_load_fwd", True) and not autosplit_no_forward:
                            measure = load_device.type == "cuda"
                            if measure:
                                torch.cuda.reset_peak_memory_stats(load_device)
                                alloc_before = torch.cuda.memory_allocated(load_device)
                            dummy_state = module.prepare_for_device(dummy_state, params)
                            dummy_state = module.forward(dummy_state, params)
                            for sm in module:
                                sm.autosplit_extra_measure(params)
                            if measure:
                                i = load_device.index
                                transient = max(0, torch.cuda.max_memory_allocated(load_device) - alloc_before)
                                # print(f"{module.key}: {transient,:}")

                                max_transient[i] = max(max_transient.get(i, 0), transient)
                                # Models with mixed layer type and dramatically different transient memory requirements
                                # per layer break the assumption that if layer n fits and subsequently layer n+1 also
                                # fits, then layer n will continue to work even with the weights of layer n+1 loaded
                                if torch.cuda.memory_allocated(load_device) + max_transient[i] > device_budget[i]:
                                    raise torch.cuda.OutOfMemoryError(
                                        f"autosplit: cuda:{i} has no headroom left for the largest "
                                        f"transient measured on it ({max_transient[i] >> 20} MiB)"
                                    )
                                # The same check against the device itself: a split budget at or
                                # above the card's size plans against VRAM the CUDA context, the
                                # loaded kernels and other processes hold (several hundred MiB),
                                # and a load that passes the budget check then fails on the first
                                # real forward. What the largest transient can still draw on is the
                                # free device memory plus the allocator's reserved-but-unallocated
                                # pool
                                free_now, _ = torch.cuda.mem_get_info(load_device)
                                reusable = free_now + torch.cuda.memory_reserved(load_device) - \
                                    torch.cuda.memory_allocated(load_device)
                                if reusable < max_transient[i] + autosplit_margin:
                                    raise torch.cuda.OutOfMemoryError(
                                        f"autosplit: cuda:{i} has {reusable >> 20} MiB of physical headroom "
                                        f"left, below the largest transient measured on it "
                                        f"({max_transient[i] >> 20} MiB) plus the {autosplit_margin >> 20} MiB "
                                        f"margin (EXL3_AUTOSPLIT_MARGIN_MB)"
                                    )

                        # Account for max_output_factor after last layer
                        extra_dummy_out_states = None
                        if is_logits_layer:
                            extra_dummy_out_states = [
                                torch.empty_like(dummy_state)
                                for _ in range(max_output_factor - 1)
                            ]

                        # Dereference extra dummy tensors
                        extra_dummy_out_states = None

                        # We're good. For CPU-offloaded MoE layers, wait for the worker process
                        # to finish loading this module's expert weights before advancing, so
                        # load progress stays honest and rollbacks can't outrun the child
                        for h in getattr(config, "moe_cpu_hosts", {}).values():
                            h.commit_module(module.key)
                        fail = False
                        progress.update(idx + 1)

                    # We're not good
                    except Exception as e:
                        config.stc.abort_deferred_load()
                        if e.__class__.__name__ == "OutOfMemoryError" or \
                            "CUDA out of memory" in str(e) or \
                            "HIP out of memory" in str(e):
                            # Exception object will hold references to tensors so we can't free them here
                            if os.environ.get("EXL3_AUTOSPLIT_DEBUG"):
                                print(f" !! autosplit OOM at {getattr(module, 'key', module)}: {str(e)[:300]}", flush = True)
                            fail = True
                        else:
                            raise

                    # Module failed to load with an OoM error, so advance to the next device if possible
                    if fail:
                        module.unload()
                        dummy_state = None
                        if "recurrent_states" in params:
                            for rs in params["recurrent_states"]:
                                rs.reset()

                        free_mem()
                        current_device_i += 1
                        if current_device_i >= len(active_devices):
                            raise RuntimeError("Insufficient VRAM in split for model and cache")
                        continue

                    # On to next module
                    if os.environ.get("EXL3_AUTOSPLIT_DEBUG"):
                        print(f" -- loaded {getattr(module, 'key', module)}: allocated "
                              f"{torch.cuda.memory_allocated() / 1024**3:.2f} GiB", flush = True)
                        if str(getattr(module, 'key', '')).endswith(os.environ.get("EXL3_AUTOSPLIT_DUMP", "@none")):
                            import gc
                            big = {}
                            for o in gc.get_objects():
                                try:
                                    if isinstance(o, torch.Tensor) and o.is_cuda and o.numel() * o.element_size() > 20 * 2**20:
                                        big[o.untyped_storage().data_ptr()] = (o.untyped_storage().nbytes(), tuple(o.shape), o.dtype)
                                except Exception:
                                    pass
                            for ptr, (nb, sh, dt) in sorted(big.items(), key = lambda kv: -kv[1][0])[:25]:
                                print(f"    {nb / 2**20:8.1f} MiB {sh} {dt}", flush = True)
                    break

            if callback_sync: callback_sync(len(modules), len(modules))
            if generator: yield len(modules), len(modules)

            dummy_state = None
            unset_memory_fraction(touched_devices)

        if recurrent_states is not None:
            for rs in recurrent_states:
                rs.free()

        config.stc.close()
        self.active_devices = active_devices

        # Python will not run anything in an async function without at least one yield statement
        if 'yield' in locals():
            yield


    @staticmethod
    def _flush_resid_pending(x: torch.Tensor, params: dict) -> torch.Tensor:
        pending = params.pop("resid_pending", None)
        pending_abl = params.pop("resid_pending_abl", None)
        if pending is not None:
            if pending_abl is not None:
                from ..modules.transformer import apply_ablation
                apply_ablation(pending, pending_abl)
            x += pending
        return x

    @staticmethod
    def _build_loop_sub_params(
        params: dict,
        loop_rows: list[int],
        row_think: tuple[bool, ...] | None,
        adapter,
    ) -> dict:
        """Build an isolated sub-batch params dict for forked loop passes (instance >= 1)."""
        idx_cpu = torch.tensor(loop_rows, dtype = torch.long)
        sp = dict(params)
        for k in (
            "dev_cache",
            "_kv_stage_compact_plan",
            "_qsa_dense_indices",
            "_mla_host_seqlens",
            "_as_dsa_indices",
            "pinned_staging",
            "batch_shape",
            "export_state_layers",
            "export_state_norm_keys",
            "export_states",
            "indexed_embeddings",
            "loop_row_passes",
            "loop_row_think",
            "resid_pending",
            "resid_pending_abl",
        ):
            sp.pop(k, None)
        for k in list(sp.keys()):
            if isinstance(k, tuple) and len(k) > 0 and k[0] == "_vl_rows":
                sp.pop(k, None)

        for key in ("block_table", "cache_seqlens", "positions", "position_ids", "input_ids"):
            t = params.get(key)
            if isinstance(t, torch.Tensor):
                idx = idx_cpu if t.device.type == "cpu" else idx_cpu.to(t.device)
                sp[key] = t.index_select(0, idx).contiguous()

        rs = params.get("recurrent_states")
        if rs is not None:
            sub_rs = [rs[r] for r in loop_rows]
            sp["recurrent_states"] = sub_rs
            sp["recurrent_slots"] = _get_slot_tensor(tuple(r.slot for r in sub_rs))
            if params.get("recurrent_history"):
                sp["replay_slots"] = _get_slot_tensor(
                    tuple(getattr(r, "replay_slot", orig_i) for orig_i, r in zip(loop_rows, sub_rs))
                )
            else:
                sp.pop("replay_slots", None)

        if adapter is not None and adapter.cfg.loop_cd_think_only and row_think is not None:
            sub_think = [row_think[r] for r in loop_rows]
            if not any(sub_think):
                sp["loop_cd_active"] = False
                sp.pop("loop_cd_row_scale", None)
            elif all(sub_think):
                sp["loop_cd_active"] = True
                sp.pop("loop_cd_row_scale", None)
            else:
                sp["loop_cd_active"] = True
                dev_cd = adapter.device if adapter.device is not None else torch.device("cpu")
                sp["loop_cd_row_scale"] = torch.tensor(
                    [1.0 if t else 0.0 for t in sub_think],
                    dtype = torch.float32,
                    device = dev_cd,
                )
        return sp

    def _loop_pre_module(
        self,
        adapter,
        module,
        instance: int,
        x: torch.Tensor,
        params: dict,
        state: dict,
        loop_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        lid = getattr(module, "layer_idx", None)
        if params.get("loop_passes") == 1:
            if adapter.cfg.t1_skip_coda:
                params["loop_loras"] = None
                params["loop_skip_coda"] = True
            else:
                params["loop_loras"] = adapter.get_layer_loras(lid, 0) if (lid is not None and lid >= 0) else None
            return x
        cs, ce = adapter.cfg.core_start, adapter.cfg.core_end
        if lid is not None and lid >= 0:
            if lid == cs and instance == 0 and state["anchor"] is None:
                if loop_idx is not None:
                    state["anchor"] = x.index_select(0, loop_idx if x.device.type == "cpu" else loop_idx.to(x.device))
                else:
                    state["anchor"] = x.clone()
            if lid == cs and instance >= 1:
                state["m_penult"] = state["m_prev"]
                if hasattr(adapter, "apply_workspace_entry_with_unit"):
                    x, s_unit = adapter.apply_workspace_entry_with_unit(instance, state["anchor"], state["m_prev"])
                    state["h_all"] = adapter.prepare_pass_mixers(instance, s_unit)
                else:
                    x = adapter.apply_workspace_entry(instance, state["anchor"], state["m_prev"])
                    state["h_all"] = None
                if instance == adapter.cfg.num_passes - 1:
                    state["anchor"] = None
            if cs <= lid < ce and instance >= 1:
                h_all = state.get("h_all")
                if h_all is not None:
                    x = adapter.apply_cross_pass_mixer_prepared(instance, lid - cs, x, h_all)
                else:
                    x = adapter.apply_cross_pass_mixer(instance, lid - cs, x, state["m_prev"])
            params["loop_loras"] = adapter.get_layer_loras(lid, instance)
        else:
            params["loop_loras"] = None
        return x

    def _loop_post_module(
        self,
        adapter,
        module,
        instance: int,
        x: torch.Tensor,
        state: dict,
        params: dict | None = None,
        loop_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if params is not None and params.get("loop_passes") == 1:
            return x
        lid = getattr(module, "layer_idx", None)
        cs, ce, T = adapter.cfg.core_start, adapter.cfg.core_end, adapter.cfg.num_passes
        if lid is not None and lid >= 0:
            if lid == cs - 1 and instance == 0:
                if loop_idx is not None:
                    state["anchor"] = x.index_select(0, loop_idx if x.device.type == "cpu" else loop_idx.to(x.device))
                else:
                    state["anchor"] = x.clone()
            if lid == ce - 1:
                if instance == 0:
                    if loop_idx is None:
                        state["m0"] = x
                        state["m_prev"] = x
                        state["m_penult"] = x
                else:
                    state["m_prev"] = x
                    state["h_all"] = None
                    if instance == T - 1 and adapter.cfg.loop_cd_omega != 0.0:
                        if params is None or params.get("loop_cd_active", True):
                            m_ref = state["m0"] if adapter.cfg.loop_cd_ref == "first" else state["m_penult"]
                            row_scale = params.get("loop_cd_row_scale") if params is not None else None
                            x = adapter.apply_loop_cd(x, m_ref, row_omega_scale = row_scale)
        return x

    def prefill_ls(
        self,
        x: torch.Tensor,
        params: dict,
    ):
        for h in getattr(self.config, "moe_cpu_hosts", {}).values():
            h.begin_pass()
        adapter = getattr(self, "loop_adapter", None)
        active_passes = params.get("loop_passes") if adapter is not None else None
        mods = self.fwd_modules_t1 if (adapter is not None and active_passes == 1 and hasattr(self, "fwd_modules_t1")) else self.fwd_modules
        loop_state = {"anchor": None, "m0": None, "m_prev": None, "m_penult": None, "h_all": None} if adapter is not None else None
        try:
            for module, instance, idx in mods:
                params["layer_instance"] = instance
                pf = (idx, instance) == self.last_kv_module_idx_instance
                params["prefill"] = pf
                if adapter is not None:
                    x = self._loop_pre_module(adapter, module, instance, x, params, loop_state)
                x = module.prepare_for_device(x, params)
                x = module.forward(x, params)
                if adapter is not None:
                    x = self._loop_post_module(adapter, module, instance, x, loop_state, params)
                if pf:
                    break
        finally:
            if adapter is not None:
                params.pop("loop_loras", None)
                params.pop("loop_skip_coda", None)
            params.pop("prefill", None)
        return None


    def _seg_graph_clear(self):
        self._seg_graphs = {}
        self._seg_graph_plans = {}
        self._seg_graph_pool = None
        self._seg_cap_streams = {}
        self._seg_graph_failed = False
        self._seg_graph_verified = set()

    def _get_gdn_segments(self, mods: list, adapter) -> dict[int, tuple[int, int]]:
        plans = getattr(self, "_seg_graph_plans", None)
        if plans is None:
            plans = self._seg_graph_plans = {}
        key = (id(mods), len(mods), adapter is not None)
        cached = plans.get(key)
        if cached is not None:
            return cached
        from ..modules.transformer import TransformerBlock
        cs = adapter.cfg.core_start if adapter is not None else -1
        ce = adapter.cfg.core_end if adapter is not None else -1
        seg_map: dict[int, tuple[int, int]] = {}
        seg_id = 0
        i = 0
        n = len(mods)
        while i < n:
            m, inst, _ = mods[i]
            if (
                type(m) is TransformerBlock and
                getattr(m, "attn", None) is not None and
                type(m.attn).__name__ == "GatedDeltaNet" and
                getattr(m, "mlp", None) is not None and
                m.device is not None and m.device.type == "cuda" and
                not getattr(m.mlp, "cpu_offload", False) and
                getattr(m.mlp, "cpu_split_first", None) is None and
                not getattr(m.attn, "tp_reduce", False) and
                not getattr(m.mlp, "tp_reduce", False)
            ):
                dev = m.device
                start_lid = getattr(m, "layer_idx", None)
                j = i
                while j < n:
                    mj, instj, _ = mods[j]
                    if not (
                        type(mj) is TransformerBlock and
                        getattr(mj, "attn", None) is not None and
                        type(mj.attn).__name__ == "GatedDeltaNet" and
                        getattr(mj, "mlp", None) is not None and
                        mj.device == dev and
                        not getattr(mj.mlp, "cpu_offload", False) and
                        getattr(mj.mlp, "cpu_split_first", None) is None and
                        not getattr(mj.attn, "tp_reduce", False) and
                        not getattr(mj.mlp, "tp_reduce", False)
                    ):
                        break
                    lid = getattr(mj, "layer_idx", None)
                    # Do not let a captured segment cross LoopAdapter anchor/exit boundaries
                    # or absorb a mid-segment core workspace entry
                    if adapter is not None and lid is not None and lid >= 0:
                        if lid == cs - 1 or lid == ce - 1:
                            break
                        if j > i and lid == cs and instj >= 1:
                            break
                    j += 1
                if j - i >= 2:
                    seg_map[i] = (j, seg_id)
                    seg_id += 1
                    i = j
                    continue
            i += 1
        plans[key] = seg_map
        return seg_map

    def _run_gdn_segment_body(
        self,
        mods: list,
        start_i: int,
        end_i: int,
        x: torch.Tensor,
        params: dict,
        adapter,
        active_passes: int | None,
        h_all: torch.Tensor | None,
    ) -> torch.Tensor:
        from ..modules.transformer import TransformerBlock
        use_loop_t2 = adapter is not None and active_passes != 1
        cs = adapter.cfg.core_start if adapter is not None else -1
        ce = adapter.cfg.core_end if adapter is not None else -1
        for k in range(start_i, end_i):
            module, instance, _ = mods[k]
            params["layer_instance"] = instance
            if adapter is not None:
                lid = getattr(module, "layer_idx", None)
                if active_passes == 1:
                    if adapter.cfg.t1_skip_coda:
                        params["loop_loras"] = None
                        params["loop_skip_coda"] = True
                    else:
                        params["loop_loras"] = adapter.get_layer_loras(lid, 0) if (lid is not None and lid >= 0) else None
                else:
                    if use_loop_t2 and lid is not None and cs <= lid < ce and instance >= 1:
                        if h_all is not None:
                            x = adapter.apply_cross_pass_mixer_prepared(instance, lid - cs, x, h_all)
                    params["loop_loras"] = adapter.get_layer_loras(lid, instance) if (lid is not None and lid >= 0) else None
            nxt = mods[k + 1][0] if k + 1 < end_i else None
            params["resid_defer"] = (
                _resid_defer_enable and type(module) is TransformerBlock and type(nxt) is TransformerBlock and
                nxt.device == module.device
            )
            x = module.forward(x, params)
        return x

    def forward_ls(
        self,
        x: torch.Tensor,
        params: dict,
    ):
        for h in getattr(self.config, "moe_cpu_hosts", {}).values():
            h.begin_pass()
        from ..modules.transformer import TransformerBlock
        adapter = getattr(self, "loop_adapter", None)
        active_passes = params.get("loop_passes") if adapter is not None else None
        row_passes = params.get("loop_row_passes") if adapter is not None else None
        row_think = params.get("loop_row_think") if adapter is not None else None
        loop_rows: list[int] | None = None
        loop_idx_cpu: torch.Tensor | None = None
        if (
            adapter is not None and
            row_passes is not None and
            not adapter.cfg.t1_skip_coda and
            len(row_passes) == x.shape[0] and
            set(row_passes) == {1, adapter.cfg.num_passes}
        ):
            loop_rows = [r for r, pv in enumerate(row_passes) if pv == adapter.cfg.num_passes]
            loop_idx_cpu = torch.tensor(loop_rows, dtype = torch.long)
            active_passes = adapter.cfg.num_passes

        mods = self.fwd_modules_t1 if (adapter is not None and active_passes == 1 and hasattr(self, "fwd_modules_t1")) else self.fwd_modules
        loop_state = {"anchor": None, "m0": None, "m_prev": None, "m_penult": None, "h_all": None} if adapter is not None else None
        cur_params = params
        x_full_saved: torch.Tensor | None = None
        in_loop_fork = False
        seg_map = (
            self._get_gdn_segments(mods, adapter)
            if (_seg_graph_enable and not getattr(self, "_seg_graph_failed", False))
            else None
        )
        can_seg_base = (
            seg_map is not None and
            bool(seg_map) and
            bool(params.get("recurrent_states")) and
            not params.get("export_state_layers") and
            not params.get("prefill") and
            not params.get("pf_group") and
            not params.get("quant_preserve") and
            not params.get("capture") and
            not params.get("autosplit_measure") and
            not params.get("tp_warmup") and
            not g_tensor_cache.tag
        )
        try:
            i = 0
            n_mods = len(mods)
            while i < n_mods:
                module, instance, idx = mods[i]
                seg_entry = (
                    seg_map.get(i)
                    if (
                        can_seg_base and
                        cur_params.get("resid_pending") is None and
                        x.is_cuda and
                        x.dim() == 4 and
                        1 <= x.shape[0] <= _seg_graph_max_bsz and
                        1 <= x.shape[1] <= _seg_graph_max_seq and
                        x.shape[0] * x.shape[1] <= _seg_graph_max_r
                    )
                    else None
                )
                if seg_entry is not None:
                    end_i, seg_id = seg_entry
                    dev = module.device
                    recurrent_slots = get_for_device(cur_params, "recurrent_slots", dev, None)
                    cs_v = adapter.cfg.core_start if adapter is not None else -1
                    ce_v = adapter.cfg.core_end if adapter is not None else -1
                    start_lid = getattr(module, "layer_idx", -1)
                    need_mix = (
                        adapter is not None and active_passes != 1 and
                        start_lid is not None and cs_v <= start_lid < ce_v and instance >= 1
                    )
                    can_mix = (
                        not need_mix or
                        (start_lid == cs_v and hasattr(adapter, "apply_workspace_entry_with_unit")) or
                        (start_lid > cs_v and loop_state is not None and loop_state.get("h_all") is not None)
                    )
                    if recurrent_slots is not None and can_mix:
                        if adapter is not None and active_passes != 1:
                            lid = getattr(module, "layer_idx", None)
                            if lid is not None and lid == cs_v:
                                if instance == 0 and loop_state["anchor"] is None:
                                    if loop_idx_cpu is not None:
                                        idx_a = loop_idx_cpu if x.device.type == "cpu" else loop_idx_cpu.to(x.device)
                                        loop_state["anchor"] = x.index_select(0, idx_a)
                                    else:
                                        loop_state["anchor"] = x.clone()
                                elif instance >= 1:
                                    loop_state["m_penult"] = loop_state["m_prev"]
                                    if hasattr(adapter, "apply_workspace_entry_with_unit"):
                                        x, s_unit = adapter.apply_workspace_entry_with_unit(instance, loop_state["anchor"], loop_state["m_prev"])
                                        loop_state["h_all"] = adapter.prepare_pass_mixers(instance, s_unit)
                                    else:
                                        x = adapter.apply_workspace_entry(instance, loop_state["anchor"], loop_state["m_prev"])
                                        loop_state["h_all"] = None
                                    if instance == adapter.cfg.num_passes - 1:
                                        loop_state["anchor"] = None

                        bsz, seqlen = int(x.shape[0]), int(x.shape[1])
                        save_history = bool(cur_params.get("recurrent_history", False))
                        replay_slots = get_for_device(cur_params, "replay_slots", dev, None) if save_history else None
                        cache_obj = cur_params["recurrent_states"][0].cache
                        h_all = loop_state.get("h_all") if loop_state is not None else None
                        use_h_all = (
                            adapter is not None and active_passes != 1 and h_all is not None and
                            cs_v <= start_lid < ce_v and instance >= 1
                        )
                        skip_coda = bool(adapter is not None and active_passes == 1 and adapter.cfg.t1_skip_coda)

                        graphs = getattr(self, "_seg_graphs", None)
                        if graphs is None:
                            graphs = self._seg_graphs = {}
                        gkey = (
                            seg_id,
                            id(mods),
                            dev.index if dev.index is not None else 0,
                            bsz,
                            seqlen,
                            save_history,
                            replay_slots is not None,
                            active_passes,
                            skip_coda,
                            use_h_all,
                            id(cache_obj),
                        )
                        slot = graphs.get(gkey)
                        if slot is None:
                            slot = {"warmup": 0, "ready": False}
                            graphs[gkey] = slot

                        if slot["ready"]:
                            slot["s_x"].copy_(x)
                            slot["s_slots"].copy_(recurrent_slots)
                            if slot["s_replay_slots"] is not None:
                                slot["s_replay_slots"].copy_(replay_slots)
                            if slot["s_h_all"] is not None:
                                slot["s_h_all"].copy_(h_all)
                            slot["graph"].replay()
                            x = slot["s_out"]
                            i = end_i
                            continue

                        if slot["warmup"] < 2:
                            slot["warmup"] += 1
                            x = self._run_gdn_segment_body(
                                mods, i, end_i, x, cur_params, adapter, active_passes,
                                h_all if use_h_all else None,
                            )
                            i = end_i
                            continue

                        try:
                            if getattr(self, "_seg_graph_pool", None) is None:
                                self._seg_graph_pool = torch.cuda.graph_pool_handle()
                            cap_streams = getattr(self, "_seg_cap_streams", None)
                            if cap_streams is None:
                                cap_streams = self._seg_cap_streams = {}
                            cap_stream = cap_streams.get(dev)
                            if cap_stream is None:
                                cap_stream = cap_streams[dev] = torch.cuda.Stream(device = dev)

                            s_x = x.clone()
                            s_slots = recurrent_slots.clone()
                            s_replay_slots = replay_slots.clone() if replay_slots is not None else None
                            s_h_all = h_all.clone() if use_h_all else None
                            cap_params = dict(cur_params)
                            cap_params.pop("dev_cache", None)
                            cap_params["recurrent_slots"] = s_slots
                            if s_replay_slots is not None:
                                cap_params["replay_slots"] = s_replay_slots

                            cur_stream = torch.cuda.current_stream(dev)
                            cur_stream.synchronize()
                            g = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(g, pool = self._seg_graph_pool, stream = cap_stream):
                                s_out = self._run_gdn_segment_body(
                                    mods, i, end_i, s_x, cap_params, adapter, active_passes, s_h_all
                                )
                            cap_stream.synchronize()
                            g.replay()

                            slot.update({
                                "ready": True,
                                "graph": g,
                                "s_x": s_x,
                                "s_slots": s_slots,
                                "s_replay_slots": s_replay_slots,
                                "s_h_all": s_h_all,
                                "s_out": s_out,
                            })
                            if _seg_graph_verify:
                                verified = getattr(self, "_seg_graph_verified", None)
                                if verified is None:
                                    verified = self._seg_graph_verified = set()
                                vkey = (id(mods), seg_id, bsz, seqlen, save_history)
                                if vkey not in verified:
                                    verified.add(vkey)
                                    print(f" -- Segment HIP graph captured (seg={seg_id}, layers=[{i}..{end_i}), bsz={bsz}, seq={seqlen}, hist={int(save_history)})", flush = True)
                            x = s_out
                            i = end_i
                            continue
                        except Exception as e:
                            print(f" !! Segment HIP graph capture disabled (seg={seg_id}, bsz={bsz}, seq={seqlen}): {e}", flush = True)
                            self._seg_graph_failed = True
                            self._seg_graphs.clear()
                            x = self._run_gdn_segment_body(
                                mods, i, end_i, x, cur_params, adapter, active_passes,
                                h_all if use_h_all else None,
                            )
                            i = end_i
                            continue

                cur_params["layer_instance"] = instance
                if module.caps.get("logits_output") and (num := cur_params.get("last_tokens_only")):
                    x = x[..., -num:, :].contiguous()
                fork_idx = None if in_loop_fork else loop_idx_cpu
                if adapter is not None:
                    x = self._loop_pre_module(adapter, module, instance, x, cur_params, loop_state, loop_idx = fork_idx)
                x = module.prepare_for_device(x, cur_params)
                # Let a block hand its final residual add to the next block's input norm (same device),
                # except across LoopAdapter anchor/fork/join boundaries where x itself is sliced or joined
                nxt = mods[i + 1][0] if i + 1 < n_mods else None
                lid = getattr(module, "layer_idx", None)
                loop_boundary = (
                    adapter is not None and active_passes != 1 and
                    lid is not None and lid in (adapter.cfg.core_start - 1, adapter.cfg.core_end - 1)
                )
                cur_params["resid_defer"] = (
                    _resid_defer_enable and not loop_boundary and
                    type(module) is TransformerBlock and type(nxt) is TransformerBlock and
                    nxt.device == module.device
                )
                x = module.forward(x, cur_params)
                if adapter is not None:
                    x = self._loop_post_module(adapter, module, instance, x, loop_state, cur_params, loop_idx = fork_idx)
                    if loop_rows is not None and lid == adapter.cfg.core_end - 1:
                        if not in_loop_fork and instance == 0:
                            x = self._flush_resid_pending(x, cur_params)
                            x_full_saved = x
                            idx_f = loop_idx_cpu if x_full_saved.device.type == "cpu" else loop_idx_cpu.to(x_full_saved.device)
                            x = x_full_saved.index_select(0, idx_f)
                            loop_state["m0"] = x
                            loop_state["m_prev"] = x
                            loop_state["m_penult"] = x
                            cur_params = self._build_loop_sub_params(params, loop_rows, row_think, adapter)
                            in_loop_fork = True
                        elif in_loop_fork and instance == adapter.cfg.num_passes - 1:
                            x = self._flush_resid_pending(x, cur_params)
                            idx_j = loop_idx_cpu if x_full_saved.device.type == "cpu" else loop_idx_cpu.to(x_full_saved.device)
                            x_full_saved.index_copy_(0, idx_j, x.to(device = x_full_saved.device, dtype = x_full_saved.dtype))
                            x = x_full_saved
                            x_full_saved = None
                            cur_params = params
                            in_loop_fork = False
                            loop_state["m0"] = None
                            loop_state["m_prev"] = None
                            loop_state["m_penult"] = None
                            loop_state["h_all"] = None
                i += 1
        finally:
            cleanup_dicts = (params,) if cur_params is params else (params, cur_params)
            for p_clean in cleanup_dicts:
                if adapter is not None:
                    p_clean.pop("loop_loras", None)
                    p_clean.pop("loop_skip_coda", None)
                p_clean.pop("resid_defer", None)
        x = self._flush_resid_pending(x, params)
        return x

