#include <cuda_fp16.h>
#include <ATen/ATen.h>
#include "ple.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <pybind11/pybind11.h>
#include "util.h"
#include "util.cuh"
#include "graph.cuh"
#include "norm.cuh"

namespace py = pybind11;

#define NUM_THREADS 256

// PLE stream gate (Qwen3.8-Flash-Next): out = sigmoid(signed_sqrt(gate * gate_scale)) * value,
// the shared value row broadcast over the hyper-connection streams:
//
//     out[b, s, h, :] = sigmoid(ss(gate[b, s, h] * gate_scale)) * value[b, s, :]
//     ss(g) = sign(g) * sqrt(max(|g|, 1e-6)), with sign(0) = 0 (matching torch.sign)
//
// gate (B, S, H) fp32 raw dot products, value (B, S, D) fp16, out (B, S, H, D) fp32.

__global__ __launch_bounds__(NUM_THREADS)
void ple_gate_kernel
(
    const float* __restrict__ gate,
    const half* __restrict__ value,
    float* __restrict__ out,
    const size_t numel,          // B * S * H * D
    const int h_streams,
    const int dim,
    const float gate_scale
)
{
    size_t idx = ((size_t) blockIdx.x * NUM_THREADS + threadIdx.x);
    if (idx >= numel / 4) return;
    size_t e = idx * 4;
    size_t rh = e / dim;
    size_t d = e - rh * dim;
    size_t r = rh / h_streams;

    float g = gate[rh] * gate_scale;
    float a = sqrtf(fmaxf(fabsf(g), 1e-6f));
    float ss = g > 0.0f ? a : (g < 0.0f ? -a : 0.0f);
    float s = __fdividef(1.0f, 1.0f + __expf(-ss));

    half4 v4 = *(const half4*) (value + r * dim + d);
    float4 o4;
    o4.x = s * LOW_TO_FLOAT(v4.x);
    o4.y = s * HIGH_TO_FLOAT(v4.x);
    o4.z = s * LOW_TO_FLOAT(v4.y);
    o4.w = s * HIGH_TO_FLOAT(v4.y);
    *(float4*) (out + e) = o4;
}

void ple_gate_gr
(
    const at::Tensor& gate,
    const at::Tensor& value,
    at::Tensor& out,
    float gate_scale,
    Graph* graph
)
{
    const at::cuda::OptionalCUDAGuard device_guard(out.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(gate, kFloat);
    TORCH_CHECK_DTYPE(value, kHalf);
    TORCH_CHECK_DTYPE(out, kFloat);
    TORCH_CHECK(out.dim() == 4, "out must be [B, S, H, D]");
    TORCH_CHECK(gate.dim() == 3, "gate must be [B, S, H]");
    TORCH_CHECK(value.dim() == 3, "value must be [B, S, D]");
    TORCH_CHECK(out.size(0) == gate.size(0) && out.size(1) == gate.size(1) &&
                out.size(2) == gate.size(2), "out and gate have incompatible shapes");
    TORCH_CHECK(out.size(0) == value.size(0) && out.size(1) == value.size(1) &&
                out.size(3) == value.size(2), "out and value have incompatible shapes");
    TORCH_CHECK(gate.is_contiguous() && value.is_contiguous() && out.is_contiguous(),
                "ple_gate: tensors must be contiguous");
    TORCH_CHECK(out.size(3) % 4 == 0, "out.size(3) must be a multiple of 4");

    size_t numel = out.numel();
    size_t blocks = CEIL_DIVIDE(numel, 4 * NUM_THREADS);
    ple_gate_kernel<<<blocks, NUM_THREADS, 0, stream>>>
    (
        (const float*) gate.data_ptr(),
        (const half*) value.data_ptr(),
        (float*) out.data_ptr(),
        numel,
        (int) out.size(2),
        (int) out.size(3),
        gate_scale
    );

    cuda_check(cudaPeekAtLastError());
}

void ple_gate
(
    const at::Tensor& gate,
    const at::Tensor& value,
    at::Tensor& out,
    float gate_scale
)
{
    ple_gate_gr(gate, value, out, gate_scale, nullptr);
}

// Whole PLE forward_streams as one C++ call: the layer sits at the very front of the forward
// pass and its many tiny ops made it host-bound (~250us/token mostly GPU idle) when issued
// from python. No graph capture -- just the same op sequence (ATen + the ext kernels) without
// the python/C++ transitions. Mirrors PLELayer.forward_streams (the retained python
// reference) exactly:
//
//   key    = norm_key(emb @ key_w.T)          grouped RMS (streams of D), fp32 out
//   query  = norm_query(streams)              fp32 out
//   gate   = per-stream key . query dots      batched (1, D) x (D, 1) bmm
//   gated  = sigmoid(ss(gate * scale)) * (emb @ value_w.T)     (ple_gate kernel)
//   normed = norm_conv(gated)                 half out
//   conv_stream = [conv_state | normed^T]; out = silu(depthwise dilated conv1d)
//   delta  = gated + out^T

namespace {

enum PleWeightDtype { PLE_W_HALF = 0, PLE_W_BF16 = 1, PLE_W_FLOAT = 2 };

__device__ __forceinline__ float ple_load_w(const void* ptr, int dt, size_t idx)
{
    if (dt == PLE_W_HALF)  return __half2float(((const half*) ptr)[idx]);
    if (dt == PLE_W_BF16)
    {
        uint32_t u = ((const uint16_t*) ptr)[idx];
        return __uint_as_float(u << 16);
    }
    return ((const float*) ptr)[idx];
}

__device__ __forceinline__ float ple_block_sum(float v, float* s_red)
{
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(EXL3_FULL_MASK, v, o);
    if (lane == 0) s_red[warp] = v;
    __syncthreads();
    float tot = 0.0f;
    if (warp == 0)
    {
        tot = lane < (NUM_THREADS / 32) ? s_red[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) tot += __shfl_xor_sync(EXL3_FULL_MASK, tot, o);
        if (lane == 0) s_red[0] = tot;
    }
    __syncthreads();
    return s_red[0];
}

// Fused Kernel 1 (one 256-thread block per (r, h) stream row in 0 .. R * H - 1):
//   key_n   = rms_norm(key, norm_key_w + 1)
//   query_n = rms_norm(streams, norm_query_w + 1)
//   gate    = dot(query_n, key_n)
//   gated   = sigmoid(signed_sqrt(gate * gate_scale)) * value  -> written to delta[r, h, :]
//   normed  = rms_norm(gated, norm_conv_w + 1)                 -> written transposed to conv_stream[b, h*D + d, state_len + s]
__global__ __launch_bounds__(NUM_THREADS)
void ple_fused_gate_norm_kernel
(
    const float* __restrict__ streams,      // (R * H, D) fp32
    const half* __restrict__ key,           // (R * H, D) fp16
    const half* __restrict__ value,         // (R, D) fp16
    const void* __restrict__ norm_key_w,    // (H * D)
    const void* __restrict__ norm_query_w,  // (H * D)
    const void* __restrict__ norm_conv_w,   // (H * D)
    int nk_dt,
    int nq_dt,
    int nc_dt,
    float* __restrict__ delta,              // (R * H, D) fp32 (holds `gated` on exit)
    half* __restrict__ conv_stream,         // (bsz, H * D, state_len + seq) fp16
    int seq,
    int H,
    int D,
    int state_len,
    float eps,
    float gate_scale
)
{
    __shared__ float s_red0[NUM_THREADS / 32];
    __shared__ float s_red1[NUM_THREADS / 32];

    const size_t rh = blockIdx.x;
    const size_t r = rh / (size_t) H;
    const int h = (int) (rh - r * (size_t) H);
    const size_t b = r / (size_t) seq;
    const size_t s = r - b * (size_t) seq;
    const size_t hc = (size_t) H * (size_t) D;
    const size_t seq_stride = (size_t) state_len + (size_t) seq;
    const float inv_D = 1.0f / (float) D;

    const float* q_row = streams + rh * (size_t) D;
    const half* k_row = key + rh * (size_t) D;
    const half* v_row = value + r * (size_t) D;
    float* d_row = delta + rh * (size_t) D;
    const size_t w_base = (size_t) h * (size_t) D;

    // Pass 1: RMS sums of squares for key and query
    float ss_k = 0.0f, ss_q = 0.0f;
    for (int d = threadIdx.x; d < D; d += NUM_THREADS)
    {
        const float kv = __half2float(k_row[d]);
        const float qv = q_row[d];
        ss_k = fmaf(kv, kv, ss_k);
        ss_q = fmaf(qv, qv, ss_q);
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1)
    {
        ss_k += __shfl_xor_sync(EXL3_FULL_MASK, ss_k, o);
        ss_q += __shfl_xor_sync(EXL3_FULL_MASK, ss_q, o);
    }
    if (lane == 0) { s_red0[warp] = ss_k; s_red1[warp] = ss_q; }
    __syncthreads();
    if (warp == 0)
    {
        float tk = lane < (NUM_THREADS / 32) ? s_red0[lane] : 0.0f;
        float tq = lane < (NUM_THREADS / 32) ? s_red1[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1)
        {
            tk += __shfl_xor_sync(EXL3_FULL_MASK, tk, o);
            tq += __shfl_xor_sync(EXL3_FULL_MASK, tq, o);
        }
        if (lane == 0)
        {
            s_red0[0] = rsqrtf(tk * inv_D + eps);
            s_red1[0] = rsqrtf(tq * inv_D + eps);
        }
    }
    __syncthreads();
    const float rstd_k = s_red0[0];
    const float rstd_q = s_red1[0];

    // Pass 2: exact normed dot product query_n . key_n
    float dot = 0.0f;
    for (int d = threadIdx.x; d < D; d += NUM_THREADS)
    {
        const float kn = __half2float(k_row[d]) * rstd_k * (ple_load_w(norm_key_w, nk_dt, w_base + d) + 1.0f);
        const float qn = q_row[d] * rstd_q * (ple_load_w(norm_query_w, nq_dt, w_base + d) + 1.0f);
        dot = fmaf(qn, kn, dot);
    }
    const float gate_val = ple_block_sum(dot, s_red0);
    const float g = gate_val * gate_scale;
    const float a = sqrtf(fmaxf(fabsf(g), 1e-6f));
    const float ss = g > 0.0f ? a : (g < 0.0f ? -a : 0.0f);
    const float sg = __fdividef(1.0f, 1.0f + __expf(-ss));

    // Pass 3: gated = sg * value -> delta, plus RMS sum of squares of gated
    float ss_g = 0.0f;
    for (int d = threadIdx.x; d < D; d += NUM_THREADS)
    {
        const float gv = sg * __half2float(v_row[d]);
        d_row[d] = gv;
        ss_g = fmaf(gv, gv, ss_g);
    }
    const float sum_g = ple_block_sum(ss_g, s_red0);
    const float rstd_g = rsqrtf(sum_g * inv_D + eps);

    // Pass 4: norm_conv(gated) written directly in transposed [bsz, H*D, state_len + seq] layout
    for (int d = threadIdx.x; d < D; d += NUM_THREADS)
    {
        const float gv = sg * __half2float(v_row[d]);
        const half nh = __float2half_rn(gv * rstd_g * (ple_load_w(norm_conv_w, nc_dt, w_base + d) + 1.0f));
        conv_stream[(b * hc + w_base + (size_t) d) * seq_stride + (size_t) state_len + s] = nh;
    }
}

// Fused Kernel 2: depthwise dilated causal conv1d + silu + residual add into delta (replaces MIOpen conv1d(groups=hc))
__global__ __launch_bounds__(NUM_THREADS)
void ple_depthwise_conv_silu_add_kernel
(
    const half* __restrict__ conv_stream,   // (bsz, hc, state_len + seq)
    const half* __restrict__ conv_w,        // (hc, 1, ksize)
    float* __restrict__ delta,              // (bsz, seq, hc) containing `gated`
    size_t total,                           // bsz * seq * hc
    int seq,
    int hc,
    int state_len,
    int ksize,
    int dilation
)
{
    const size_t idx = (size_t) blockIdx.x * NUM_THREADS + threadIdx.x;
    if (idx >= total) return;

    const int ch = (int) (idx % (size_t) hc);
    const size_t r = idx / (size_t) hc;
    const size_t b = r / (size_t) seq;
    const size_t s = r - b * (size_t) seq;
    const size_t seq_stride = (size_t) state_len + (size_t) seq;

    const half* cs = conv_stream + (b * (size_t) hc + (size_t) ch) * seq_stride + s;
    const half* cw = conv_w + (size_t) ch * (size_t) ksize;

    float acc = 0.0f;
    for (int k = 0; k < ksize; ++k)
        acc = fmaf(__half2float(cs[(size_t) k * (size_t) dilation]), __half2float(cw[k]), acc);

    // Match fp16 conv1d output -> fp16 silu -> fp32 residual add
    const float yh = __half2float(__float2half_rn(acc));
    const float co = __half2float(__float2half_rn(yh * __fdividef(1.0f, 1.0f + __expf(-yh))));
    delta[idx] += co;
}

static int ple_w_dtype(const at::Tensor& t)
{
    if (t.dtype() == at::kHalf)     return PLE_W_HALF;
    if (t.dtype() == at::kBFloat16) return PLE_W_BF16;
    TORCH_CHECK(t.dtype() == at::kFloat, "ple_forward_streams: norm weight must be half, bf16 or float");
    return PLE_W_FLOAT;
}

}  // namespace

void ple_forward_streams
(
    const at::Tensor& streams,       // (bsz, seq, H, D) fp32 contiguous
    const at::Tensor& emb,           // (bsz, seq, ple_dim) half
    const at::Tensor& key_w,         // (ple_dim, H * D) half (the fp16 Linear's matmul layout)
    const at::Tensor& value_w,       // (ple_dim, D) half
    const at::Tensor& norm_key_w,    // (H * D) half/bf16 raw weight (+1 constant bias)
    const at::Tensor& norm_query_w,
    const at::Tensor& norm_conv_w,
    const at::Tensor& conv_w,        // (H * D, 1, ksize) half
    const c10::optional<at::Tensor>& conv_state,   // (bsz, H * D, state_len) half, or none
    double rms_eps,
    double gate_scale,
    int64_t conv_dilation,
    at::Tensor delta,                // (bsz, seq, H, D) fp32 out
    at::Tensor conv_stream           // (bsz, H * D, state_len + seq) half out
)
{
    py::gil_scoped_release release;
    const at::cuda::OptionalCUDAGuard device_guard(streams.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    int64_t bsz = streams.size(0);
    int64_t seq = streams.size(1);
    int64_t H = streams.size(2);
    int64_t D = streams.size(3);
    int64_t R = bsz * seq;
    int64_t hc = H * D;
    int64_t state_len = conv_stream.size(2) - seq;
    int64_t ksize = conv_w.size(2);
    float eps = (float) rms_eps;
    TORCH_CHECK(streams.is_contiguous() && emb.is_contiguous(), "ple_forward_streams: contiguous inputs");
    TORCH_CHECK(delta.is_contiguous() && conv_stream.is_contiguous(), "ple_forward_streams: contiguous outputs");
    TORCH_CHECK(norm_key_w.is_contiguous() && norm_query_w.is_contiguous() && norm_conv_w.is_contiguous() &&
                conv_w.is_contiguous(), "ple_forward_streams: contiguous weights required");
    if (!R) return;

    at::Tensor emb2 = emb.view({R, emb.size(2)});
    at::Tensor key = at::matmul(emb2, key_w).contiguous();                   // (R, hc) half
    at::Tensor value = at::matmul(emb2, value_w).contiguous();               // (R, D) half

    if (state_len > 0)
    {
        if (conv_state)
            conv_stream.narrow(2, 0, state_len).copy_(conv_state.value());
        else
            conv_stream.narrow(2, 0, state_len).zero_();
    }

    const int nk_dt = ple_w_dtype(norm_key_w);
    const int nq_dt = ple_w_dtype(norm_query_w);
    const int nc_dt = ple_w_dtype(norm_conv_w);

    ple_fused_gate_norm_kernel<<<(unsigned int) (R * H), NUM_THREADS, 0, stream>>>
    (
        (const float*) streams.data_ptr(),
        (const half*) key.data_ptr(),
        (const half*) value.data_ptr(),
        norm_key_w.data_ptr(),
        norm_query_w.data_ptr(),
        norm_conv_w.data_ptr(),
        nk_dt, nq_dt, nc_dt,
        (float*) delta.data_ptr(),
        (half*) conv_stream.data_ptr(),
        (int) seq, (int) H, (int) D, (int) state_len,
        eps, (float) gate_scale
    );

    const size_t total = (size_t) R * (size_t) hc;
    if (state_len == (ksize - 1) * conv_dilation)
    {
        ple_depthwise_conv_silu_add_kernel<<<(unsigned int) CEIL_DIVIDE(total, NUM_THREADS), NUM_THREADS, 0, stream>>>
        (
            (const half*) conv_stream.data_ptr(),
            (const half*) conv_w.data_ptr(),
            (float*) delta.data_ptr(),
            total,
            (int) seq, (int) hc, (int) state_len, (int) ksize, (int) conv_dilation
        );
    }
    else
    {
        at::Tensor y = at::conv1d(conv_stream, conv_w, c10::nullopt,
                                  at::IntArrayRef {1}, at::IntArrayRef {0},
                                  at::IntArrayRef {conv_dilation}, hc);
        at::Tensor conv_out = at::silu(y).transpose(1, 2);
        at::Tensor d2 = delta.view({bsz, seq, hc});
        at::add_out(d2, d2, conv_out);
    }
    cuda_check(cudaPeekAtLastError());
}
