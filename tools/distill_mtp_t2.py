#!/usr/bin/env python3
"""
Self-distillation pipeline for training an opt-in MTPOutputAdapter aligned to T=2 Looped Transformer states.

Modes:
  --mode collect : Generate verified T=2 MTP rollouts on a benchmark-disjoint prompt corpus and record
                   aligned (mtp_stack, mtp_collapsed, step_idx, top64_ids, top64_logits, target_lse).
  --mode train   : Standalone trainer loading only target lm_head weight matrix to distill MTPOutputAdapter
                   with full-vocab logsumexp forward KL + top-1 agreement and held-out validation gating.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import random
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# 32 prompts strictly disjoint from tests/hillclimb/bench_tabby.py and eval_t4_quality.py.
# Tuple format: (thinking_enabled: bool, prompt_text: str)
TRAIN_PROMPTS: list[tuple[bool, str]] = [
    (True, "Find all integer solutions (x, y) to x^2 - y^2 = 45 with x > 0 and y >= 0."),
    (True, "A fair six-sided die is rolled until two consecutive rolls are even. What is the expected number of rolls?"),
    (True, "Implement a thread-safe bounded ring buffer in Python using threading.Condition and explain each invariant."),
    (True, "Given a directed acyclic graph with edge weights (possibly negative), write Kahn's topological shortest-path algorithm in Python."),
    (True, "Why does lock-free Treiber stack pop require ABA mitigation in C++ without garbage collection? Give a concise tagged-pointer sketch."),
    (True, "A binary tree has inorder [4,2,5,1,6,3,7] and preorder [1,2,4,5,3,6,7]. Compute its postorder traversal and verify node sums."),
    (True, "Write a SQL query using window functions to find the 3-day rolling average revenue per region, handling missing dates cleanly."),
    (True, "Derive the closed form for sum_{k=1}^n k * 2^k by perturbation method and verify n=1..5."),
    (True, "Explain why false sharing degrades multi-core scaling on modern x86 L1 cache lines (64B) and how padding fixes it."),
    (True, "Four runners finish a race: Ada finishes before Ben; Cora is not last; Dan beats Ada if and only if Ben beats Cora. List all valid rankings."),
    (True, "Write a Python generator that streams prime factors of huge integers via Pollard's rho + Miller-Rabin."),
    (True, "Compare copy-on-write B-trees and shadow paging for crash recovery without a write-ahead log."),
    (True, "A capacitor C=4.7uF charges through R=10kOhm from 5V. Compute voltage at t=47ms and energy dissipated in the resistor up to infinity."),
    (True, "Given n=8 identical balls and k=4 distinct urns where urn 1 has at least 2 balls and urn 4 has at most 2, count distributions."),
    (True, "Debug this C snippet conceptually: why does `for (size_t i = n - 1; i >= 0; --i)` loop forever, and what are two clean fixes?"),
    (True, "Explain how RoPE (Rotary Position Embedding) encodes relative distance q_m^T k_n as a function of (m - n)."),
    (True, "Find the eigenvalues and eigenvectors of [[4, 1], [2, 3]] and compute A^5 v for v=[1, 0]^T."),
    (True, "Write an iterative postorder traversal for a binary tree in Python without modifying tree nodes."),
    (True, "In Raft consensus, why can't a leader immediately commit log entries from a previous term purely by counting replicas?"),
    (True, "Solve the recurrence a_n = 5 a_{n-1} - 6 a_{n-2} with a_0 = 2, a_1 = 5."),
    (False, "Summarize five practical ways to reduce tail latency in HTTP/2 reverse proxies, with one concrete metric per point."),
    (False, "Write a short technical guide explaining how ext4 journaling modes (journal, ordered, writeback) differ in durability and throughput."),
    (False, "Draft an incident postmortem template for an engineering team covering timeline, root cause, impact, and action items."),
    (False, "Write a clear Python helper class `TokenBucket` for rate limiting async requests without external dependencies."),
    (False, "Compare gRPC protobuf streams and Server-Sent Events (SSE) for low-latency token streaming in LLM APIs."),
    (False, "Explain how Linux page cache read-ahead helps sequential file reads and when MADV_RANDOM improves mmap workloads."),
]

VAL_PROMPTS: list[tuple[bool, str]] = [
    (True, "How many 5-digit numbers have strictly increasing digits from left to right? Derive and double check."),
    (True, "Write a Python function to detect the start node of a cycle in a singly linked list using O(1) extra memory and explain the math."),
    (True, "A water tank fills via pipe A in 12 min, pipe B in 18 min, and drains via C in 36 min. If A runs alone for 3 min then A+B+C open together, total time to fill?"),
    (True, "Explain why KV cache quantization at Q8 preserves long-context retrieval accuracy much better than naive per-tensor Q4."),
    (False, "Explain the role of memory barriers (acquire/release) in single-producer single-consumer lock-free queues."),
    (False, "Write a concise Python decorator `@retry_backoff` with jitter and configurable exception types."),
]


def _format_prompt(prompt: str, *, thinking: bool) -> str:
    if thinking:
        return f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n"
    return f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def run_collect(args: argparse.Namespace) -> None:
    from exllamav3 import ArgmaxSampler, Cache, CacheLayer_quant, ComboSampler, Config, Generator, Job, Model, Tokenizer
    from exllamav3.util.device_copy import to_device

    config = Config.from_directory(args.model_dir)
    config.infer_params.moe_cpu_split = args.cpu_moe_split
    config.infer_params.moe_cpu_threads = args.cpu_moe_threads

    model = Model.from_config(config)
    draft_model = Model.from_config(config, component = "mtp")
    tokenizer = Tokenizer.from_config(config)
    vocab_size = int(config.vocab_size)

    cache = Cache(
        model,
        max_num_tokens = args.max_seq_len,
        layer_type = CacheLayer_quant,
        k_bits = 8,
        v_bits = 8,
        max_batch_size = 1,
        max_history = max(args.num_draft_tokens, 4),
    )
    draft_cache = Cache(
        draft_model,
        max_num_tokens = args.max_seq_len,
        layer_type = CacheLayer_quant,
        k_bits = 8,
        v_bits = 8,
        max_batch_size = 1,
        max_history = max(args.num_draft_tokens, 4),
    )

    reserve = [args.reserve_mb / 1024.0]
    draft_model.load(reserve_per_device = reserve, max_batch_size = 1, max_chunk_size = args.chunk_size)
    model.load(reserve_per_device = reserve, max_batch_size = 1, max_chunk_size = args.chunk_size)

    gen = Generator(
        model = model,
        cache = cache,
        draft_model = draft_model,
        draft_cache = draft_cache,
        tokenizer = tokenizer,
        max_batch_size = 1,
        max_chunk_size = args.chunk_size,
        recurrent_cache_size = 512 * 1024 * 1024,
        num_draft_tokens = args.num_draft_tokens,
    )

    # Capture buffers per generation round
    cap_state: dict = {"active": False, "steps": [], "records": None}
    orig_draft_gen = gen.iterate_draftmodel_mtp_gen
    orig_sample_from_state = draft_model.sample_from_state
    orig_model_forward = model.forward

    def _wrapped_draft_gen(results: list):
        cap_state["steps"].clear()
        return orig_draft_gen(results)

    def _wrapped_sample_from_state(state: torch.Tensor, params: dict) -> torch.Tensor:
        mixer = draft_model.stack_out.mixer
        bsz, seq, _ = state.shape
        stack = to_device(state, mixer.device).view(bsz, seq, mixer.hc_mult, mixer.hidden_size)
        collapsed = mixer.forward(stack, params)

        if cap_state["active"] and bsz == 1 and seq == 1:
            step_idx = int(params.get("mtp_step_idx", len(cap_state["steps"])))
            if not draft_model.attached_model().loaded_tp:
                ll = draft_model.attached_model().logit_layer_idx
                lm = draft_model.attached_model().modules[ll]
                logits = lm.forward(lm.prepare_for_device(collapsed, params), params)
                mtp_top1 = int(torch.argmax(logits[0, 0, :vocab_size]).item())
                ids = draft_model.sample_from_logits(logits, params)
            else:
                mtp_top1 = -1
                ids = orig_sample_from_state(state, params)
            cap_state["steps"].append((
                step_idx,
                stack[0, 0].detach().to(dtype = torch.float16, device = "cpu"),
                collapsed[0, 0].detach().to(dtype = torch.float16, device = "cpu"),
                mtp_top1,
            ))
            return ids

        return orig_sample_from_state(state, params)

    def _wrapped_model_forward(input_ids: torch.Tensor, params: dict | None = None):
        out_logits = orig_model_forward(input_ids, params)
        if cap_state["active"] and cap_state["steps"]:
            n_steps = len(cap_state["steps"])
            if out_logits.dim() == 3 and out_logits.shape[0] == 1 and out_logits.shape[1] >= n_steps:
                rec = cap_state["records"]
                for step_i, stk_cpu, col_cpu, mtp_top1 in cap_state["steps"]:
                    if step_i >= out_logits.shape[1]:
                        continue
                    tl = out_logits[0, step_i, :vocab_size].float()
                    lse = torch.logsumexp(tl, dim = -1)
                    topv, topi = torch.topk(tl, k = args.topk, dim = -1)
                    rec["stack"].append(stk_cpu)
                    rec["collapsed"].append(col_cpu)
                    rec["step_idx"].append(step_i)
                    rec["top_ids"].append(topi.to(dtype = torch.int32, device = "cpu"))
                    rec["top_logits"].append(topv.to(dtype = torch.float16, device = "cpu"))
                    rec["target_lse"].append(float(lse.item()))
                    rec["mtp_top1"].append(mtp_top1)
                    rec["tgt_top1"].append(int(topi[0].item()))
            cap_state["steps"].clear()
        return out_logits

    gen.iterate_draftmodel_mtp_gen = _wrapped_draft_gen
    draft_model.sample_from_state = _wrapped_sample_from_state
    model.forward = _wrapped_model_forward

    def _new_rec() -> dict[str, list]:
        return {k: [] for k in ("stack", "collapsed", "step_idx", "top_ids", "top_logits", "target_lse", "mtp_top1", "tgt_top1")}

    def _pack_split(raw: dict[str, list], name: str) -> dict[str, torch.Tensor]:
        n = len(raw["step_idx"])
        packed = {
            "stack": torch.stack(raw["stack"], dim = 0).contiguous(),
            "collapsed": torch.stack(raw["collapsed"], dim = 0).contiguous(),
            "step_idx": torch.tensor(raw["step_idx"], dtype = torch.uint8),
            "top_ids": torch.stack(raw["top_ids"], dim = 0).contiguous(),
            "top_logits": torch.stack(raw["top_logits"], dim = 0).contiguous(),
            "target_lse": torch.tensor(raw["target_lse"], dtype = torch.float32),
            "mtp_top1": torch.tensor(raw["mtp_top1"], dtype = torch.int32),
            "tgt_top1": torch.tensor(raw["tgt_top1"], dtype = torch.int32),
        }
        print(f"\n[{name}] Collected {n} aligned MTP samples:", flush = True)
        for s in range(args.num_draft_tokens):
            m = packed["step_idx"] == s
            cnt = int(m.sum().item())
            if cnt > 0:
                valid = m & (packed["mtp_top1"] >= 0)
                acc = float((packed["mtp_top1"][valid] == packed["tgt_top1"][valid]).float().mean().item()) * 100.0
                print(f"  step {s}: n={cnt}, base_top1_acc={acc:.2f}%", flush = True)
        return packed

    t0 = time.perf_counter()
    splits_out = {}
    greedy_sampler = ArgmaxSampler()
    topp_sampler = ComboSampler(top_p = 0.95, top_k = 20, temperature = 0.6)

    for split_name, prompt_list in (("train", TRAIN_PROMPTS), ("val", VAL_PROMPTS)):
        rec = _new_rec()
        cap_state["records"] = rec
        for idx_p, (thk, ptxt) in enumerate(prompt_list):
            formatted = _format_prompt(ptxt, thinking = thk)
            ids = tokenizer.encode(formatted, encode_special_tokens = True)
            sampler = greedy_sampler if (idx_p % 2 == 0) else topp_sampler
            job = Job(
                input_ids = ids,
                max_new_tokens = args.max_new_tokens,
                sampler = sampler,
                stop_conditions = [tokenizer.eos_token_id],
            )
            cap_state["active"] = True
            gen.enqueue(job)
            while gen.num_remaining_jobs():
                gen.iterate()
            cap_state["active"] = False
            cap_state["steps"].clear()
            print(
                f"  [{split_name} {idx_p + 1}/{len(prompt_list)}] thk={int(thk)} "
                f"{'greedy' if idx_p % 2 == 0 else 't=0.6 '} total_samples={len(rec['step_idx'])}",
                flush = True,
            )
        splits_out[split_name] = _pack_split(rec, split_name)

    payload = {
        "meta": {
            "vocab_size": vocab_size,
            "hidden_size": int(config.hidden_size),
            "hc_mult": int(config.hc_mult),
            "rms_norm_eps": float(config.rms_norm_eps),
            "num_draft_tokens": int(args.num_draft_tokens),
            "topk": int(args.topk),
        },
        "train": splits_out["train"],
        "val": splits_out["val"],
    }
    out_p = Path(args.data)
    out_p.parent.mkdir(parents = True, exist_ok = True)
    torch.save(payload, str(out_p))
    print(f"Saved dataset to {out_p} in {time.perf_counter() - t0:.1f}s", flush = True)


def _eval_split(
    adapter,
    split: dict[str, torch.Tensor],
    w_lm: torch.Tensor,
    *,
    batch_size: int = 64,
    num_steps: int = 3,
    device: torch.device = torch.device("cuda:0"),
) -> dict[str, Any]:
    adapter.eval()
    n = split["step_idx"].shape[0]
    kl_sum = 0.0
    step_cnt = [0] * num_steps
    step_top1 = [0] * num_steps
    step_ov = [0.0] * num_steps

    with torch.inference_mode():
        for a in range(0, n, batch_size):
            b = min(n, a + batch_size)
            stk = split["stack"][a:b].to(device)
            col = split["collapsed"][a:b].to(device).unsqueeze(1)
            s_idx = split["step_idx"][a:b].to(device = device, dtype = torch.long)
            t_ids = split["top_ids"][a:b].to(device = device, dtype = torch.long)
            t_lgt = split["top_logits"][a:b].to(device = device, dtype = torch.float32)
            t_lse = split["target_lse"][a:b].to(device = device, dtype = torch.float32)

            h = adapter(stk.unsqueeze(1), col, step_idx = s_idx).squeeze(1)
            logits_s = (h.to(w_lm.dtype) @ w_lm).float()
            lse_s = torch.logsumexp(logits_s, dim = -1, keepdim = True)
            log_ps_top = logits_s.gather(-1, t_ids) - lse_s
            log_pt_top = t_lgt - t_lse.unsqueeze(-1)
            pt_raw = torch.exp(log_pt_top)
            pt_norm = pt_raw / pt_raw.sum(dim = -1, keepdim = True).clamp_min(1e-8)

            kl_row = torch.sum(pt_norm * (torch.log(pt_norm.clamp_min(1e-8)) - log_ps_top), dim = -1)
            kl_sum += float(kl_row.sum().item())

            ps_top = torch.exp(log_ps_top)
            ov_row = torch.sum(torch.minimum(pt_raw, ps_top), dim = -1)
            s_top1 = torch.argmax(logits_s, dim = -1)
            top1_hit = (s_top1 == t_ids[:, 0]).float()

            for st in range(num_steps):
                m = s_idx == st
                c = int(m.sum().item())
                if c > 0:
                    step_cnt[st] += c
                    step_top1[st] += int(top1_hit[m].sum().item())
                    step_ov[st] += float(ov_row[m].sum().item())

    tot_cnt = max(1, sum(step_cnt))
    top1_rates = [step_top1[s] / max(1, step_cnt[s]) for s in range(num_steps)]
    ov_rates = [step_ov[s] / max(1, step_cnt[s]) for s in range(num_steps)]
    exp_len = 0.0
    prod = 1.0
    for r in top1_rates:
        prod *= r
        exp_len += prod
    ov_len = 0.0
    prod_ov = 1.0
    for r in ov_rates:
        prod_ov *= r
        ov_len += prod_ov

    return {
        "kl": kl_sum / tot_cnt,
        "top1_overall": sum(step_top1) / tot_cnt,
        "ov_overall": sum(step_ov) / tot_cnt,
        "step_top1": top1_rates,
        "step_ov": ov_rates,
        "exp_greedy_draft": exp_len,
        "exp_ov_draft": ov_len,
    }


def run_train(args: argparse.Namespace) -> None:
    from exllamav3 import Config
    from exllamav3.modules import Linear
    from exllamav3.modules.mtp_adapter import MTPAdapterConfig, MTPOutputAdapter

    dev = torch.device("cuda:0")
    payload = torch.load(args.data, map_location = "cpu", weights_only = True)
    meta = payload["meta"]
    train_split = payload["train"]
    val_split = payload["val"]
    vocab_size = int(meta["vocab_size"])
    hidden_size = int(meta["hidden_size"])
    num_steps = int(meta.get("num_draft_tokens", 3))

    cfg_m = Config.from_directory(args.model_dir)
    lm_head = Linear(
        config = cfg_m,
        key = "lm_head",
        qbits_key = "head_bits",
        in_features = hidden_size,
        out_features = vocab_size,
        qmap = "block",
        caps = {"logits_output": True},
    )
    lm_head.load(dev)
    W_lm = lm_head.inner.get_weight_tensor()[:, :vocab_size].to(torch.float16).contiguous()
    assert W_lm.shape == (hidden_size, vocab_size), f"Unexpected lm_head shape: {tuple(W_lm.shape)}"
    cfg_m.stc.close()
    del lm_head
    torch.cuda.empty_cache()
    print(f"Loaded lm_head W_lm {tuple(W_lm.shape)} ({W_lm.nbytes / (1024**2):.1f} MiB)", flush = True)

    ad_cfg = MTPAdapterConfig(
        ckpt_path = args.out,
        hidden_size = hidden_size,
        hc_mult = int(meta["hc_mult"]),
        rank = args.rank,
        max_steps = max(4, num_steps),
        rms_norm_eps = float(meta["rms_norm_eps"]),
    )
    adapter = MTPOutputAdapter(ad_cfg, weight_dtype = torch.float32, trainable = True).to(dev)

    m0 = _eval_split(adapter, val_split, W_lm, batch_size = args.batch_size, num_steps = num_steps, device = dev)
    print(
        f"[Epoch  0 / Base] val_kl={m0['kl']:.4f} | top1={m0['top1_overall']*100:.2f}% "
        f"({[round(x*100,1) for x in m0['step_top1']]}) | overlap={m0['ov_overall']*100:.2f}% "
        f"| E[draft_acc]={m0['exp_greedy_draft']:.3f} / ov={m0['exp_ov_draft']:.3f}",
        flush = True,
    )

    n_train = train_split["step_idx"].shape[0]
    steps_per_ep = max(1, (n_train + args.batch_size - 1) // args.batch_size)
    total_opt_steps = args.epochs * steps_per_ep
    opt = torch.optim.AdamW(adapter.parameters(), lr = args.lr, weight_decay = args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max = total_opt_steps, eta_min = args.lr * 0.05)

    best_score = m0["top1_overall"] + m0["ov_overall"]
    best_state = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}
    best_metrics = m0
    best_epoch = 0
    bad_epochs = 0

    rng = random.Random(42)
    for ep in range(1, args.epochs + 1):
        adapter.train()
        order = list(range(n_train))
        rng.shuffle(order)
        ep_loss = 0.0
        nb = 0
        for a in range(0, n_train, args.batch_size):
            idx = torch.tensor(order[a : a + args.batch_size], dtype = torch.long)
            stk = train_split["stack"][idx].to(dev)
            col = train_split["collapsed"][idx].to(dev).unsqueeze(1)
            s_idx = train_split["step_idx"][idx].to(device = dev, dtype = torch.long)
            t_ids = train_split["top_ids"][idx].to(device = dev, dtype = torch.long)
            t_lgt = train_split["top_logits"][idx].to(device = dev, dtype = torch.float32)
            t_lse = train_split["target_lse"][idx].to(device = dev, dtype = torch.float32)

            h = adapter(stk.unsqueeze(1), col, step_idx = s_idx, dropout_p = args.dropout).squeeze(1)
            logits_s = (h.to(W_lm.dtype) @ W_lm).float()
            lse_s = torch.logsumexp(logits_s, dim = -1, keepdim = True)
            log_ps_top = logits_s.gather(-1, t_ids) - lse_s
            log_pt_top = t_lgt - t_lse.unsqueeze(-1)
            pt_raw = torch.exp(log_pt_top)
            pt_norm = pt_raw / pt_raw.sum(dim = -1, keepdim = True).clamp_min(1e-8)

            loss_kl = torch.sum(pt_norm * (torch.log(pt_norm.clamp_min(1e-8)) - log_ps_top), dim = -1).mean()
            loss_ce = -log_ps_top[:, 0].mean()
            loss = loss_kl + args.ce_weight * loss_ce

            opt.zero_grad(set_to_none = True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
            opt.step()
            sched.step()
            ep_loss += float(loss.item())
            nb += 1

        mv = _eval_split(adapter, val_split, W_lm, batch_size = args.batch_size, num_steps = num_steps, device = dev)
        score = mv["top1_overall"] + mv["ov_overall"]
        mark = ""
        if score > best_score:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}
            best_metrics = mv
            best_epoch = ep
            bad_epochs = 0
            mark = " *BEST*"
        else:
            bad_epochs += 1

        print(
            f"[Epoch {ep:2d} / lr={sched.get_last_lr()[0]:.1e}] tr_loss={ep_loss/max(1,nb):.4f} | "
            f"val_kl={mv['kl']:.4f} | top1={mv['top1_overall']*100:.2f}% "
            f"({[round(x*100,1) for x in mv['step_top1']]}) | overlap={mv['ov_overall']*100:.2f}% "
            f"| E[draft_acc]={mv['exp_greedy_draft']:.3f} / ov={mv['exp_ov_draft']:.3f}{mark}",
            flush = True,
        )
        if bad_epochs >= 4:
            print(f"Early stopping at epoch {ep} (no val improvement for 4 epochs).", flush = True)
            break

    adapter.load_state_dict(best_state)
    adapter.save_safetensors(
        args.out,
        {
            "best_epoch": best_epoch,
            "base_val": m0,
            "best_val": best_metrics,
        },
    )
    print(
        f"\nSaved best adapter (epoch {best_epoch}) -> {args.out} "
        f"| Δtop1={100*(best_metrics['top1_overall']-m0['top1_overall']):+.2f}% "
        f"| Δoverlap={100*(best_metrics['ov_overall']-m0['ov_overall']):+.2f}%",
        flush = True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices = ["collect", "train"], required = True)
    ap.add_argument("--model-dir", required = True)
    ap.add_argument("--data", default = "/tmp/mtp_distill_data.pt")
    ap.add_argument("--out", default = "/tmp/mtp_adapter_t2.safetensors")
    ap.add_argument("--cpu-moe-split", type = int, default = 376)
    ap.add_argument("--cpu-moe-threads", type = int, default = 12)
    ap.add_argument("--max-seq-len", type = int, default = 16384)
    ap.add_argument("--chunk-size", type = int, default = 4096)
    ap.add_argument("--reserve-mb", type = float, default = 768.0)
    ap.add_argument("--num-draft-tokens", type = int, default = 3)
    ap.add_argument("--max-new-tokens", type = int, default = 280)
    ap.add_argument("--topk", type = int, default = 64)
    ap.add_argument("--rank", type = int, default = 256)
    ap.add_argument("--epochs", type = int, default = 12)
    ap.add_argument("--batch-size", type = int, default = 64)
    ap.add_argument("--lr", type = float, default = 3e-4)
    ap.add_argument("--weight-decay", type = float, default = 0.05)
    ap.add_argument("--dropout", type = float, default = 0.10)
    ap.add_argument("--ce-weight", type = float, default = 0.20)
    args = ap.parse_args()

    if args.mode == "collect":
        run_collect(args)
    else:
        run_train(args)


if __name__ == "__main__":
    main()
