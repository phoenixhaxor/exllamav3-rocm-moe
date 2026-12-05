#pragma once

#include <memory>
#include <ATen/Tensor.h>
#include <c10/util/Optional.h>
struct TritonKernel;

// HIP flash-decoding split kernel (drop-in for the Triton decode split kernel on RDNA3), or
// nullptr when the configuration is not covered
std::shared_ptr<TritonKernel> rdna3_attn_split_kernel(int qc, int head_dim, int q_len, int n_kv_heads, int group);

// HIP QSA sparse-gather split kernel (drop-in for _qsa_sparse_split_kernel in BC_Attention)
std::shared_ptr<TritonKernel> rdna3_qsa_sparse_split_kernel(int qc, int head_dim, int n_kv_heads, int group);

// Direct C++/HIP QSA sparse attention (split + combine) for decode/verify/batch (PAGED=0 or 1)
bool rdna3_qsa_sparse_attend
(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& indices,
    const c10::optional<at::Tensor>& block_table,
    int page_size,
    int qc_bits,
    const c10::optional<at::Tensor>& k_scales,
    const c10::optional<at::Tensor>& v_scales,
    int n_kv_heads,
    double sm_scale,
    at::Tensor& partial_o,
    at::Tensor& partial_ml,
    at::Tensor& out
);

// Fused C++/HIP QSA indexer plane update: stage + RMSNorm + partial NEOX RoPE + raw append + pool update
bool rdna3_qsa_update_planes
(
    const at::Tensor& qk,
    const at::Tensor& q_norm_w,
    const at::Tensor& k_norm_w,
    const at::Tensor& inv_freq,
    const at::Tensor& block_table,
    const at::Tensor& cache_seqlens,
    at::Tensor& q_out,
    at::Tensor& raw_plane,
    at::Tensor& pool_plane,
    int bsz,
    int seqlen,
    int compress_ratio,
    int page_size,
    double attn_factor,
    double q_eps,
    double k_eps
);
