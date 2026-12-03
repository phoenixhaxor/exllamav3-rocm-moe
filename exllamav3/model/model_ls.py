from __future__ import annotations
from typing import Callable
import os
import torch

_resid_defer_enable = os.environ.get("EXL3_RESID_DEFER", "1") != "0"

from ..modules.attn import prepare_for_attn
from ..cache.recurrent_util import prepare_for_recurrence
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


    def _loop_pre_module(self, adapter, module, instance: int, x: torch.Tensor, params: dict, state: dict) -> torch.Tensor:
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
                state["anchor"] = x
            if lid == cs and instance >= 1:
                state["m_penult"] = state["m_prev"]
                if hasattr(adapter, "apply_workspace_entry_with_unit"):
                    x, s_unit = adapter.apply_workspace_entry_with_unit(instance, state["anchor"], state["m_prev"])
                    state["h_all"] = adapter.prepare_pass_mixers(instance, s_unit)
                else:
                    x = adapter.apply_workspace_entry(instance, state["anchor"], state["m_prev"])
                    state["h_all"] = None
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
    ) -> torch.Tensor:
        if params is not None and params.get("loop_passes") == 1:
            return x
        lid = getattr(module, "layer_idx", None)
        cs, ce, T = adapter.cfg.core_start, adapter.cfg.core_end, adapter.cfg.num_passes
        if lid is not None and lid >= 0:
            if lid == cs - 1 and instance == 0:
                state["anchor"] = x
            if lid == ce - 1:
                if instance == 0:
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
        mods = self.fwd_modules_t1 if (adapter is not None and active_passes == 1 and hasattr(self, "fwd_modules_t1")) else self.fwd_modules
        loop_state = {"anchor": None, "m0": None, "m_prev": None, "m_penult": None, "h_all": None} if adapter is not None else None
        try:
            for i, (module, instance, idx) in enumerate(mods):
                params["layer_instance"] = instance
                if module.caps.get("logits_output") and (num := params.get("last_tokens_only")):
                    x = x[..., -num:, :].contiguous()
                if adapter is not None:
                    x = self._loop_pre_module(adapter, module, instance, x, params, loop_state)
                x = module.prepare_for_device(x, params)
                # Let a block hand its final residual add to the next block's input norm (same device)
                nxt = mods[i + 1][0] if i + 1 < len(mods) else None
                params["resid_defer"] = (
                    _resid_defer_enable and type(module) is TransformerBlock and type(nxt) is TransformerBlock and
                    nxt.device == module.device
                )
                x = module.forward(x, params)
                if adapter is not None:
                    x = self._loop_post_module(adapter, module, instance, x, loop_state, params)
        finally:
            if adapter is not None:
                params.pop("loop_loras", None)
                params.pop("loop_skip_coda", None)
            params.pop("resid_defer", None)
        pending = params.pop("resid_pending", None)
        pending_abl = params.pop("resid_pending_abl", None)
        if pending is not None:
            if pending_abl is not None:
                from ..modules.transformer import apply_ablation
                apply_ablation(pending, pending_abl)
            x += pending
        return x

