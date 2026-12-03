from __future__ import annotations
from typing_extensions import override
import os
import torch
from ..util.device_copy import to_device
import weakref

from ..model.config import Config
from ..model.model import Model
from ..modules import Embedding, Linear, GatedResidual
from ..modules.module import Module
from ..modules.arch_specific.qwen4_exp_mtp import Qwen4ExpMTPInputLayer
from ..modules.attn import prepare_for_attn

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from .qwen4_exp import Qwen4ExpConfig

"""
MTP (multi-token prediction) draft head for Qwen3.8-Flash-Next: input combine over the trunk's
PRE-collapse hyper-connection stream stack (exported by the trunk's final mixer) plus the next
token's embedding, one full qwen4_exp decoder block (QSA attention, MoE, gated-residual sites),
and its own combine-less mixer. Shares the trunk's embedding and lm_head.

No reference implementation exists for this head; the input-combine stream handling
(Qwen4ExpMTPInputLayer.stream_tap) is a semantic guess that must be confirmed by acceptance
rate on the full model.
"""


class Qwen4ExpMTPStackOut(Module):
    """
    Terminal module of the MTP draft chain: passes the decoder block's stream stack through
    FLATTENED (bsz, seq, hc_mult * hidden) instead of collapsing it, so the model's forward
    output can feed the next drafting step's target_hidden (symmetric with the trunk's pre-mixer
    stack export). The mixer is owned here as a submodule (so it loads with the model) and is
    applied by sample_from_state() before the shared lm_head.
    """

    def __init__(self, config, key: str, mixer: GatedResidual):
        super().__init__(config, key, None)
        self.mixer = mixer
        self.register_submodule(mixer)

    def optimizer_targets(self):
        return []

    # The compile step collects a top-level module's output tensors by ITS key prefix; this
    # module's own key ("mtp_stack_out") names no tensors, so it must hand the collection to
    # the owned mixer (prefix "mtp.hyper_connection_mixer."), or the mixer's tensors stay in
    # the qtensors files and never reach the compiled shards
    def get_compile_sizes(self, stc):
        return self.mixer.get_compile_sizes(stc)

    def get_compile_tensors(self, stc):
        return self.mixer.get_compile_tensors(stc)

    def forward(self, x, params, out_dtype = None):
        return x.flatten(-2).clamp(-65504.0, 65504.0).half()


class Qwen4ExpMTPModel(Model):

    def __init__(
        self,
        config: Qwen4ExpConfig,
        **kwargs
    ):
        super().__init__(config, **kwargs)
        from .qwen4_exp import build_qwen4_block

        self.input_layer = Qwen4ExpMTPInputLayer(
            config = config,
            key = "mtp",
            hidden_size = config.hidden_size,
            hc_mult = config.hc_mult,
            rms_norm_eps = config.rms_norm_eps,
            out_dtype = torch.float,
            qbits_key = "mtp_bits",
        )
        self.modules = [self.input_layer]
        self.first_block_idx = len(self.modules)

        for idx in range(config.mtp_num_hidden_layers):
            self.modules.append(
                build_qwen4_block(
                    config,
                    f"mtp.layers.{idx}",
                    idx,
                    "full_attention",
                    qbits_key = "mtp_bits",
                )
            )

        self.last_kv_module_idx = len(self.modules) - 1

        # The draft chain's output is the flattened PRE-mixer stream stack (it feeds the next
        # drafting step's target_hidden); sample_from_state applies the mixer + shared lm_head
        self.stack_out = Qwen4ExpMTPStackOut(
            config,
            "mtp_stack_out",
            GatedResidual(
                config = config,
                key = "mtp.hyper_connection_mixer",
                hc_mult = config.hc_mult,
                hidden_size = config.hidden_size,
                rms_norm_eps = config.rms_norm_eps,
                use_combine = False,
                out_dtype = torch.half,
            ),
        )
        self.modules.append(self.stack_out)

        self.caps.update({
            "supports_tp": False,
            "attach_target": True,
            "mtp_draft": True,
            "default_draft_size": 4,
            "autosplit_load_fwd": False,
        })

        # Cross-references populated by attach_to()
        self.target_embed = None
        self.target_lm_head = None
        self.attached_model = None
        self._mtp_graphs: dict[int, dict] = {}
        self._mtp_graph_failed: bool = False

        from ..modules.mtp_adapter import MTPOutputAdapter
        self.mtp_adapter = MTPOutputAdapter.from_env()

    @override
    def unload(self):
        self._mtp_graphs.clear()
        self._mtp_graph_failed = False
        if self.mtp_adapter is not None:
            self.mtp_adapter.to("cpu")
        super().unload()

    @override
    def prepare_inputs(self, input_ids: torch.Tensor, params: dict) -> torch.Tensor:
        return prepare_for_attn(input_ids, params)

    @override
    def default_chat_prompt(self, prompt: str, system_prompt: str = None) -> str:
        raise NotImplementedError("MTP draft model does not have its own chat template")

    def attach_to(self, target):
        """
        Bind to target model: borrow embed_tokens / lm_head and have the trunk's final mixer
        export the pre-collapse stream stack as the draft input state.
        """
        self.input_layer.attached_model = weakref.ref(target)
        self.attached_model = weakref.ref(target)

        target_embed = None
        for m in target.modules:
            if isinstance(m, Embedding):
                target_embed = m
                break
        assert target_embed is not None, "Could not locate target's Embedding module"
        self.target_embed = weakref.ref(target_embed)

        assert isinstance(target.modules[-1], Linear), "Expected Linear lm_head as last target module"
        self.target_lm_head = weakref.ref(target.modules[-1])

        target_mixer = target.modules[target.logit_layer_idx - 1]
        assert isinstance(target_mixer, GatedResidual) and not target_mixer.use_combine, \
            "Expected the trunk's combine-less mixer immediately before lm_head"
        self.draft_verifier_params.update({
            "export_state_norm_keys": {target_mixer.key},
        })
        if self.mtp_adapter is not None:
            mixer_dev = getattr(self.stack_out.mixer, "device", None)
            if mixer_dev is not None:
                self.mtp_adapter.to(mixer_dev)
            mb = self.mtp_adapter.vram_bytes() / (1024.0 * 1024.0)
            cfg_ad = self.mtp_adapter.cfg
            print(
                f" -- MTPOutputAdapter loaded on {mixer_dev or 'cpu'}: rank={cfg_ad.rank}, "
                f"steps={cfg_ad.max_steps}, t2_only={int(cfg_ad.t2_only)}, scale={cfg_ad.scale:.2f}, {mb:.1f} MiB",
                flush = True,
            )

    def default_load_shape_dtype(self, chunk_size):
        return (1, 1), torch.long

    def default_load_params(self, max_chunk_size):
        return {}

    def sample_from_logits(
        self,
        logits: torch.Tensor,
        params: dict
    ) -> torch.Tensor:
        draft_sample = params.get("draft_sample")
        if draft_sample is not None:
            ids = draft_sample(logits)
            if params.get("export_draft_conf"):
                logits_v = logits[..., :self.attached_model().config.vocab_size]
                chosen = logits_v.gather(-1, ids.unsqueeze(-1)).squeeze(-1).float()
                params["draft_conf"] = chosen - torch.logsumexp(logits_v.float(), dim = -1)
            return ids
        if params.get("export_draft_conf"):
            logits = logits[..., :self.attached_model().config.vocab_size]
            conf, ids = torch.max(logits, dim = -1)
            params["draft_conf"] = conf
            return ids
        return torch.argmax(logits, dim = -1)

    def sample_from_state(
        self,
        state: torch.Tensor,
        params: dict
    ) -> torch.Tensor:
        # state is the flattened pre-mixer stream stack; collapse it before the shared head
        mixer = self.stack_out.mixer
        bsz, seq, _ = state.shape
        stack = to_device(state, mixer.device).view(bsz, seq, mixer.hc_mult, mixer.hidden_size)
        state = mixer.forward(stack, params)
        if self.mtp_adapter is not None and params.get("mtp_adapter_active", True):
            if self.mtp_adapter.w_gate_up.device != state.device:
                self.mtp_adapter.to(state.device)
            state = self.mtp_adapter(
                stack,
                state,
                step_idx = int(params.get("mtp_step_idx", 0)),
                row_scale = params.get("mtp_adapter_row_scale"),
            )
        if self.attached_model().loaded_tp:
            # The target's lm_head lives in the TP workers (sharded): argmax over the shards
            state = self.attached_model().tp_producer.send(state)
            return self.attached_model().tp_dispatch_lm_head_argmax((state, {}))
        ll = self.attached_model().logit_layer_idx
        lm = self.attached_model().modules[ll]
        logits = lm.prepare_for_device(state, params)
        logits = lm.forward(logits, params)
        return self.sample_from_logits(logits, params)

    def step_graphed(
        self,
        input_ids: torch.Tensor,
        params: dict,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """
        Execute one GPU-pinned MTP draft step using captured HIP/CUDA graphs for the
        pre-attention (input_layer + hc_mix + norm) and post-attention (hc_apply + MoE +
        mixer + lm_head) stages around block.attn.forward(). Returns (state, new_ids),
        or None if ineligible or capture fails (caller falls back cleanly).
        """
        def _decline(reason: str):
            if os.environ.get("EXL3_MTP_GRAPH_VERIFY", "0") != "0" and not getattr(self, "_mtp_graph_diag_printed", False):
                self._mtp_graph_diag_printed = True
                print(f" -- MTP HIP graph declined: {reason}", flush = True)
            return None

        if self._mtp_graph_failed:
            return None
        if self.mtp_adapter is not None:
            return _decline("mtp_adapter active")
        if input_ids.dim() != 2 or input_ids.shape[1] != 1:
            return _decline(f"input_ids shape {tuple(input_ids.shape)}")
        target_hidden = params.get("target_hidden")
        if target_hidden is None or not target_hidden.is_cuda or target_hidden.shape[:2] != input_ids.shape:
            return _decline("target_hidden ineligible")
        if params.get("indexed_embeddings"):
            return _decline("indexed_embeddings active")
        target = self.attached_model()
        if target is None or target.loaded_tp or len(self.modules) != 3:
            return _decline(f"target/modules invalid (tp={getattr(target, 'loaded_tp', None)}, n={len(self.modules)})")

        block = self.modules[1]
        if (
            block.attn is None or block.mlp is None or
            block.attn_hc is None or block.mlp_hc is None or
            block.abl_attn is not None or block.abl_mlp is not None or
            block.attn_resid_scalar is not None or block.mlp_resid_scalar is not None or
            block.layer_scalar_f is not None or
            block.mlp.cpu_split_first is not None or block.mlp.cpu_offload
        ):
            return _decline(
                f"block ineligible (split={block.mlp.cpu_split_first if block.mlp else None}, "
                f"offload={block.mlp.cpu_offload if block.mlp else None})"
            )

        def _cuda_idx(d):
            if d is None:
                return None
            td = d if isinstance(d, torch.device) else torch.device(d)
            if td.type != "cuda":
                return None
            return 0 if td.index is None else td.index

        dev_idx = _cuda_idx(block.device)
        embed = target.modules[0]
        lm_head = target.modules[target.logit_layer_idx]
        if (
            dev_idx is None or
            _cuda_idx(target_hidden.device) != dev_idx or
            _cuda_idx(self.input_layer.device) != dev_idx or
            _cuda_idx(self.stack_out.mixer.device) != dev_idx or
            _cuda_idx(getattr(lm_head, "device", None)) != dev_idx
        ):
            return _decline(
                f"device mismatch (block={block.device}, hid={target_hidden.device}, "
                f"in={self.input_layer.device}, mix={self.stack_out.mixer.device}, "
                f"head={getattr(lm_head, 'device', None)})"
            )
        dev = torch.device("cuda", dev_idx)

        def _lookup_emb(ids_t: torch.Tensor) -> torch.Tensor:
            e_dev = getattr(embed, "device", None)
            ids_arg = to_device(ids_t, e_dev) if e_dev is not None else ids_t
            return embed.forward(ids_arg, {"pinned_staging": True}, out_dtype = torch.half)

        def _run_pre(emb_t: torch.Tensor, hid_t: torch.Tensor):
            x = self.input_layer.forward_from_emb(emb_t, hid_t, {})
            hc_post, hc_comb, y = block.attn_hc.mix(x, {})
            y = y.half()
            if block.attn_norm:
                y = block.attn_norm.forward(y, {}, out_dtype = torch.half)
            return x, hc_post, hc_comb, y

        def _run_post(
            x_in: torch.Tensor,
            y_attn_in: torch.Tensor,
            hc_post_in: torch.Tensor,
            hc_comb_in: torch.Tensor,
        ):
            x_work = x_in.clone()
            x_work = block.attn_hc.apply_(x_work, y_attn_in, hc_post_in, hc_comb_in, {})
            mlp_post, mlp_comb, y_m = block.mlp_hc.mix(x_work, {})
            y_m = y_m.half()
            if block.mlp_norm:
                y_m = block.mlp_norm.forward(y_m, {}, out_dtype = torch.half)
            y_m = block.mlp.forward(y_m, {})
            x_work = block.mlp_hc.apply_(x_work, y_m, mlp_post, mlp_comb, {})
            next_state = self.stack_out.forward(x_work, {})
            mixer = self.stack_out.mixer
            bsz_ = next_state.shape[0]
            collapsed = mixer.forward(
                next_state.view(bsz_, 1, mixer.hc_mult, mixer.hidden_size),
                {},
            )
            collapsed = lm_head.prepare_for_device(collapsed, {})
            logits = lm_head.forward(collapsed, {})
            return next_state, logits

        bsz = int(input_ids.shape[0])
        slot = self._mtp_graphs.get(bsz)
        if slot is None:
            slot = {"warmup": 0, "ready": False}
            self._mtp_graphs[bsz] = slot

        emb = _lookup_emb(input_ids)

        if not slot["ready"]:
            if slot["warmup"] < 2:
                slot["warmup"] += 1
                emb_gpu = emb if emb.device == dev else emb.to(dev, non_blocking = emb.device.type == "cpu" and emb.is_pinned())
                x, hc_post, hc_comb, y = _run_pre(emb_gpu, target_hidden)
                y_attn = block.attn.forward(y, params)
                next_state, logits = _run_post(x, y_attn, hc_post, hc_comb)
                return next_state, self.sample_from_logits(logits, params)

            try:
                cur_stream = torch.cuda.current_stream(dev)
                cap_stream = torch.cuda.Stream(device = dev)
                pool = torch.cuda.graph_pool_handle()

                s_emb = torch.empty((bsz, 1, self.input_layer.hidden_size), dtype = torch.half, device = dev)
                s_emb.copy_(emb, non_blocking = emb.device.type == "cpu" and emb.is_pinned())
                s_hidden = target_hidden.clone()

                g_pre = torch.cuda.CUDAGraph()
                cur_stream.synchronize()
                with torch.cuda.graph(g_pre, pool = pool, stream = cap_stream):
                    s_x, s_hc_post, s_hc_comb, s_attn_in = _run_pre(s_emb, s_hidden)
                cap_stream.synchronize()

                g_pre.replay()
                y_attn = block.attn.forward(s_attn_in, params)
                s_attn_out = y_attn.clone()

                g_post = torch.cuda.CUDAGraph()
                cur_stream.synchronize()
                with torch.cuda.graph(g_post, pool = pool, stream = cap_stream):
                    s_next_state, s_logits = _run_post(s_x, s_attn_out, s_hc_post, s_hc_comb)
                cap_stream.synchronize()

                g_post.replay()

                if os.environ.get("EXL3_MTP_GRAPH_VERIFY", "0") != "0":
                    ref_x, ref_post, ref_comb, ref_in = _run_pre(s_emb, target_hidden)
                    ref_state, ref_logits = _run_post(ref_x, y_attn, ref_post, ref_comb)
                    attn_diff = (ref_in.float() - s_attn_in.float()).abs().max().item()
                    state_diff = (ref_state.float() - s_next_state.float()).abs().max().item()
                    logits_diff = (ref_logits.float() - s_logits.float()).abs().max().item()
                    print(
                        f" -- MTP HIP graph captured (bsz={bsz}): "
                        f"attn_in_diff={attn_diff:.2e} state_diff={state_diff:.2e} logits_diff={logits_diff:.2e}",
                        flush = True,
                    )

                slot.update({
                    "ready": True,
                    "pool": pool,
                    "g_pre": g_pre,
                    "g_post": g_post,
                    "s_emb": s_emb,
                    "s_hidden": s_hidden,
                    "s_x": s_x,
                    "s_hc_post": s_hc_post,
                    "s_hc_comb": s_hc_comb,
                    "s_attn_in": s_attn_in,
                    "s_attn_out": s_attn_out,
                    "s_next_state": s_next_state,
                    "s_logits": s_logits,
                })
                return s_next_state, self.sample_from_logits(s_logits, params)
            except Exception as e:
                print(f" !! MTP HIP graph capture disabled (bsz={bsz}): {e}", flush = True)
                self._mtp_graph_failed = True
                self._mtp_graphs.clear()
                return None

        slot["s_emb"].copy_(emb, non_blocking = emb.device.type == "cpu" and emb.is_pinned())
        slot["s_hidden"].copy_(target_hidden)
        slot["g_pre"].replay()
        y_attn = block.attn.forward(slot["s_attn_in"], params)
        slot["s_attn_out"].copy_(y_attn)
        slot["g_post"].replay()
        return slot["s_next_state"], self.sample_from_logits(slot["s_logits"], params)
