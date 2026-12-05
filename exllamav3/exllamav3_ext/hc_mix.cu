#include <cstdlib>
#include <cuda_fp16.h>
#include "hc_mix.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include "util.h"
#include "util.cuh"
#include "graph.cuh"

/*

Fused mHC HyperConnection mix() kernel

mix(streams (R, H, D) fp32) -> post (R, H), comb (R, H, H), collapsed (R, D):

  flat = rmsnorm_unweighted(streams.flatten)          (row of H * D values)
  mixv = flat @ fn.T                                  (M = 2H + H^2 outputs)
  pre  = sigmoid(mixv[0:H]  * s0 + base[0:H]) + eps
  post = 2 sigmoid(mixv[H:2H] * s1 + base[H:2H])
  comb = sinkhorn(softmax(mixv[2H:] * s2 + base[2H:]))   (iters alternating row/col norms)
  collapsed = sum_h pre[h] * streams[h]

Two launches, no grid-wide sync, deterministic (fixed reduction order, no atomics):
  K1 partials: grid (chunksA, R); each block reduces its column chunk to M + 1 partials.
  K2 finalize: grid (chunksC, R); EVERY block re-reduces the tiny partial matrix and
    derives rmr + pre redundantly (removes the cross-block dependency), then streams its
    chunk of collapsed; the chunk-0 block also runs the sinkhorn on H^2 lanes of warp 0
    (row sums: shfl_xor 1|2, col sums: shfl_xor 4|8 for H = 4) and writes post/comb.

*/

// Partials blocks are small: at R = 1 the grid is the only parallelism, so favor many
// blocks (row_len / (4 * 64) chunks) over wide ones; the M + 1 block reduce also shrinks
#define NUM_THREADS 256
#define NUM_THREADS_A 64

__device__ __forceinline__ float sigmoidf_(float x)
{
    return 1.0f / (1.0f + __expf(-x));
}

template <int H, int M_, typename FN_T>
__global__ __launch_bounds__(NUM_THREADS_A)
void hc_mix_partials_kernel
(
    const float* __restrict__ streams,   // (R, H * D)
    const FN_T* __restrict__ fn,         // (M, H * D) float, or half (opt-in, halves traffic)
    float* __restrict__ partials,        // (R, chunksA, M + 1)
    const int row_len,
    const int chunk_cols                 // multiple of 4 * NUM_THREADS_A
)
{
    constexpr int M = M_;
    const int r = blockIdx.y;
    const int c0 = blockIdx.x * chunk_cols;
    const int c1 = min(c0 + chunk_cols, row_len);

    const float4* s4 = (const float4*) (streams + (size_t) r * row_len);
    const int row_len4 = row_len / 4;

    float acc[M + 1];
    #pragma unroll
    for (int k = 0; k <= M; ++k) acc[k] = 0.0f;

    for (int c = c0 / 4 + threadIdx.x; c < c1 / 4; c += NUM_THREADS_A)
    {
        float4 s = s4[c];
        acc[M] = fmaf(s.x, s.x, acc[M]);
        acc[M] = fmaf(s.y, s.y, acc[M]);
        acc[M] = fmaf(s.z, s.z, acc[M]);
        acc[M] = fmaf(s.w, s.w, acc[M]);
        #pragma unroll
        for (int j = 0; j < M; ++j)
        {
            float4 w;
            if constexpr (std::is_same_v<FN_T, half>)
            {
                // Single vectorized 8-byte load (two half2 loads would double the LDGs)
                int2 pk = ((const int2*) fn)[(size_t) j * row_len4 + c];
                float2 lo = __half22float2(*(const half2*) &pk.x);
                float2 hi = __half22float2(*(const half2*) &pk.y);
                w = make_float4(lo.x, lo.y, hi.x, hi.y);
            }
            else
                w = ((const float4*) fn)[(size_t) j * row_len4 + c];
            float d = fmaf(s.x, w.x, fmaf(s.y, w.y, fmaf(s.z, w.z, s.w * w.w)));
            acc[j] += d;
        }
    }

    // Block reduce M + 1 lanes' accumulators
    __shared__ float red[NUM_THREADS_A / 32][M + 1];
    int lane = threadIdx.x % 32;
    int warp = threadIdx.x / 32;
    #pragma unroll
    for (int k = 0; k <= M; ++k)
    {
        float v = acc[k];
        for (int offset = 16; offset > 0; offset >>= 1)
            v += __shfl_down_sync(EXL3_FULL_MASK, v, offset);
        if (lane == 0) red[warp][k] = v;
    }
    __syncthreads();

    if (warp == 0)
    {
        float* out = partials + ((size_t) r * gridDim.x + blockIdx.x) * (M + 1);
        for (int k = lane; k <= M; k += 32)
        {
            float v = 0.0f;
            #pragma unroll
            for (int w = 0; w < NUM_THREADS_A / 32; ++w)
                v += red[w][k];
            out[k] = v;
        }
    }
}

template <int H, int M_, bool HEAD, bool HALF_OUT>
__global__ __launch_bounds__(NUM_THREADS)
void hc_mix_finalize_kernel
(
    const float* __restrict__ streams,   // (R, H * D)
    const float* __restrict__ partials,  // (R, chunksA, M + 1)
    const float* __restrict__ base,      // (M)
    const float* __restrict__ scale,     // (3)
    float* __restrict__ post,            // (R, H)
    float* __restrict__ comb,            // (R, H, H)
    void* __restrict__ collapsed,        // (R, D) float or half
    const int D,
    const int chunksA,
    const int chunk_cols_c,              // multiple of 4
    const float rms_eps,
    const float hc_eps,
    const int sinkhorn_iters
)
{
    constexpr int M = M_;
    const int r = blockIdx.y;
    const int row_len = H * D;

    // Re-reduce this row's partials (tiny, L2-resident). Every block does this to avoid
    // cross-block dependencies. Warp-split over the chunk axis: the serial loop sits
    // at the head of the kernel's critical path, so with many partials chunks (small
    // NUM_THREADS_A blocks) a single-thread-per-quantity loop is too long
    __shared__ float mix_s[M + 1];
    __shared__ float pre_s[H];
    __shared__ float red_s[NUM_THREADS / 32][M + 1];
    {
        const int lane = threadIdx.x % 32;
        const int warp = threadIdx.x / 32;
        if (lane <= M)
        {
            const float* p = partials + (size_t) r * chunksA * (M + 1) + lane;
            float v = 0.0f;
            for (int i = warp; i < chunksA; i += NUM_THREADS / 32)
                v += p[(size_t) i * (M + 1)];
            red_s[warp][lane] = v;
        }
    }
    __syncthreads();
    if (threadIdx.x <= M)
    {
        float v = 0.0f;
        #pragma unroll
        for (int w = 0; w < NUM_THREADS / 32; ++w)
            v += red_s[w][threadIdx.x];
        mix_s[threadIdx.x] = v;
    }
    __syncthreads();
    float rmr = rsqrtf(mix_s[M] / (float) row_len + rms_eps);
    if (threadIdx.x < H)
        pre_s[threadIdx.x] = sigmoidf_(fmaf(mix_s[threadIdx.x] * rmr, scale[0], base[threadIdx.x])) + hc_eps;
    __syncthreads();

    // Sinkhorn + post/comb writes: chunk-0 block only, one lane per comb element. Runs in
    // a dedicated warp, concurrent with the other warps' phase C: the ~20-iteration
    // normalization is a serial shfl/div latency chain that only needs the M + 1 reduced
    // scalars, so at small R it sets the kernel's critical path; don't stack phase C
    // work in front of it.
    //
    // Lane l = i * H + j; row sums reduce over j (xor 1..H/2), col sums over i (xor H..).
    const bool sink_warp = !HEAD && blockIdx.x == 0 && threadIdx.x < 32;
    if (sink_warp)
    {
        if (threadIdx.x < H)
            post[(size_t) r * H + threadIdx.x] =
                2.0f * sigmoidf_(fmaf(mix_s[H + threadIdx.x] * rmr, scale[1], base[H + threadIdx.x]));

        if (threadIdx.x < H * H)
        {
            const unsigned long long mask = (H * H == 32) ? 0xffffffffull : ((1ull << (H * H)) - 1u);
            float v = fmaf(mix_s[2 * H + threadIdx.x] * rmr, scale[2], base[2 * H + threadIdx.x]);

            // softmax over rows
            float m = v;
            #pragma unroll
            for (int o = 1; o < H; o <<= 1) m = fmaxf(m, __shfl_xor_sync(mask, m, o));
            v = __expf(v - m);
            float s = v;
            #pragma unroll
            for (int o = 1; o < H; o <<= 1) s += __shfl_xor_sync(mask, s, o);
            v = __fdividef(v, s) + hc_eps;

            // column normalize, then (iters - 1) x (row, column)
            float cs = v;
            #pragma unroll
            for (int o = H; o < H * H; o <<= 1) cs += __shfl_xor_sync(mask, cs, o);
            v = __fdividef(v, cs + hc_eps);
            for (int it = 0; it < sinkhorn_iters - 1; ++it)
            {
                float rs = v;
                #pragma unroll
                for (int o = 1; o < H; o <<= 1) rs += __shfl_xor_sync(mask, rs, o);
                v = __fdividef(v, rs + hc_eps);
                cs = v;
                #pragma unroll
                for (int o = H; o < H * H; o <<= 1) cs += __shfl_xor_sync(mask, cs, o);
                v = __fdividef(v, cs + hc_eps);
            }
            comb[(size_t) r * H * H + threadIdx.x] = v;
        }
        return;
    }

    // Phase C: collapsed chunk, weighted sum over the H stream rows. In the sinkhorn
    // block the first warp is excluded, so the remaining threads re-cover its lanes
    float pre_r[H];
    #pragma unroll
    for (int h = 0; h < H; ++h) pre_r[h] = pre_s[h];

    const bool shrunk = !HEAD && blockIdx.x == 0;
    const int tid = shrunk ? threadIdx.x - 32 : threadIdx.x;
    const int nth = shrunk ? NUM_THREADS - 32 : NUM_THREADS;
    const int c0 = blockIdx.x * chunk_cols_c;
    const int c1 = min(c0 + chunk_cols_c, D);
    const float4* s4 = (const float4*) (streams + (size_t) r * row_len);
    const int D4 = D / 4;
    for (int c = c0 / 4 + tid; c < c1 / 4; c += nth)
    {
        float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int h = 0; h < H; ++h)
        {
            float4 s = s4[(size_t) h * D4 + c];
            o.x = fmaf(pre_r[h], s.x, o.x);
            o.y = fmaf(pre_r[h], s.y, o.y);
            o.z = fmaf(pre_r[h], s.z, o.z);
            o.w = fmaf(pre_r[h], s.w, o.w);
        }
        if (HALF_OUT)
        {
            half2* out2 = (half2*) ((half*) collapsed + (size_t) r * D);
            out2[c * 2] = __floats2half2_rn(o.x, o.y);
            out2[c * 2 + 1] = __floats2half2_rn(o.z, o.w);
        }
        else
            ((float4*) ((float*) collapsed + (size_t) r * D))[c] = o;
    }
}


/*

GatedResidual (Qwen4Exp, the low-rank elementwise cousin of mHC) fused mix, decode form:

  mix(streams (R, H, D) fp32) -> post (R, H), mixed (R, D):
    normed[h] = rmsnorm(streams[h]) * w[h]           (per-STREAM norm, weighted, w incl +1)
    dots      = cat(down, inject) @ normed.flatten   (M = LR + H outputs, LR = low rank ~320)
    t         = silu(dots[:LR] / H)
    post      = 2 sigmoid(dots[LR:] / H)
    g[h, d]   = sigmoid(up[h * D + d, :] @ t)        (per-CHANNEL gate through the low rank)
    mixed[d]  = mean_h g[h, d] * normed[h, d]

  Same two-launch, no-grid-sync, deterministic shape as hc_mix, restructured for the wide low
  rank (LR >> mHC's M = 24, so per-thread accumulator arrays don't fit):
    K1 gr_dots: one block per (fn row | sum-of-squares), computing per-STREAM partial dots
      against the RAW streams -- by linearity the per-stream rms scale applies in K2, and the
      norm WEIGHT is folded into the fn rows at load time.
    K2 gr_finalize: every block re-derives rmr / t redundantly from the K1 output (the mHC
      finalize pattern), then streams its chunk of mixed, evaluating the per-channel up-gate
      inline -- upT is laid out (LR, H * D) so the serial rank loop reads coalesced and stays
      L2-resident at decode R. NOT for large R (the untiled up/down reads defeat the L2);
      the python side runs a plain half-GEMM path for prefill.

  apply_ is hc_apply with no comb: x[h] += post[h] * y.

*/

#define GR_THREADS_A 128

template <int H>
__global__ __launch_bounds__(GR_THREADS_A)
void gr_dots_kernel
(
    const float* __restrict__ streams,   // (R, H, D)
    const half* __restrict__ fn,         // (M, H * D) half, norm weight folded in
    float* __restrict__ dots,            // (R, M + 1, H): per-stream dots, row M = sum sq
    const int M,
    const int D
)
{
    const int r = blockIdx.y;
    const int j = blockIdx.x;            // fn row, or M for the sum-of-squares row
    const int D4 = D / 4;
    const float4* s4 = (const float4*) (streams + (size_t) r * H * D);

    __shared__ float red[H][GR_THREADS_A / 32];
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;

    #pragma unroll
    for (int h = 0; h < H; ++h)
    {
        float a = 0.0f;
        if (j < M)
        {
            // 16-byte fn loads (8 halves) against two 16-byte stream quads
            const int4* f8 = (const int4*) (fn + ((size_t) j * H + h) * D);
            for (int c = threadIdx.x; c < D4 / 2; c += GR_THREADS_A)
            {
                float4 s0 = s4[(size_t) h * D4 + 2 * c];
                float4 s1 = s4[(size_t) h * D4 + 2 * c + 1];
                int4 pk = f8[c];
                half4 w0 = *(half4*) &pk.x;
                half4 w1 = *(half4*) &pk.z;
                a = fmaf(s0.x, LOW_TO_FLOAT(w0.x), a);
                a = fmaf(s0.y, HIGH_TO_FLOAT(w0.x), a);
                a = fmaf(s0.z, LOW_TO_FLOAT(w0.y), a);
                a = fmaf(s0.w, HIGH_TO_FLOAT(w0.y), a);
                a = fmaf(s1.x, LOW_TO_FLOAT(w1.x), a);
                a = fmaf(s1.y, HIGH_TO_FLOAT(w1.x), a);
                a = fmaf(s1.z, LOW_TO_FLOAT(w1.y), a);
                a = fmaf(s1.w, HIGH_TO_FLOAT(w1.y), a);
            }
        }
        else
        {
            for (int c = threadIdx.x; c < D4; c += GR_THREADS_A)
            {
                float4 s = s4[(size_t) h * D4 + c];
                a = fmaf(s.x, s.x, fmaf(s.y, s.y, fmaf(s.z, s.z, fmaf(s.w, s.w, a))));
            }
        }
        for (int offset = 16; offset > 0; offset >>= 1)
            a += __shfl_down_sync(EXL3_FULL_MASK, a, offset);
        if (lane == 0) red[h][warp] = a;
    }
    __syncthreads();
    if (threadIdx.x < H)
    {
        float v = 0.0f;
        #pragma unroll
        for (int w = 0; w < GR_THREADS_A / 32; ++w)
            v += red[threadIdx.x][w];
        dots[((size_t) r * (M + 1) + j) * H + threadIdx.x] = v;
    }
}

template <int H, bool HALF_OUT>
__global__ __launch_bounds__(NUM_THREADS)
void gr_finalize_kernel
(
    const float* __restrict__ streams,   // (R, H, D)
    const float* __restrict__ dots,      // (R, M + 1, H) from gr_dots
    const half* __restrict__ upt,        // (H, D / 4, LR, 4) half: up repacked lane-contiguous
    const half* __restrict__ w,          // (H * D) half norm weight (incl +1)
    float* __restrict__ post,            // (R, H) or nullptr (final-mixer form)
    void* __restrict__ mixed,            // (R, D) half or float
    const int D,
    const int LR,                        // low rank; M = LR + (post ? H : 0)
    const int chunk_cols,                // multiple of 4
    const float rms_eps
)
{
    const int r = blockIdx.y;
    const int M = LR + (post ? H : 0);
    const float* dr = dots + (size_t) r * (M + 1) * H;

    // Redundant per-block head derivation (no cross-block dependency): rmr from the sumsq
    // row, then the silu'd low-rank activations into shared memory
    __shared__ float rmr_s[H];
    extern __shared__ float t_s[];
    if (threadIdx.x < H)
        rmr_s[threadIdx.x] = rsqrtf(dr[(size_t) M * H + threadIdx.x] / (float) D + rms_eps);
    __syncthreads();
    const float inv_h = 1.0f / (float) H;
    for (int i = threadIdx.x; i < LR; i += NUM_THREADS)
    {
        float v = 0.0f;
        #pragma unroll
        for (int h = 0; h < H; ++h)
            v = fmaf(rmr_s[h], dr[(size_t) i * H + h], v);
        v *= inv_h;
        t_s[i] = v * sigmoidf_(v);
    }
    if (post && blockIdx.x == 0 && threadIdx.x < H)
    {
        float v = 0.0f;
        #pragma unroll
        for (int h = 0; h < H; ++h)
            v = fmaf(rmr_s[h], dr[(size_t) (LR + threadIdx.x) * H + h], v);
        post[(size_t) r * H + threadIdx.x] = 2.0f * sigmoidf_(v * inv_h);
    }
    __syncthreads();

    // Streamed mixed chunk: one WARP per column quad, the LR-long up-gate dots split across
    // the lanes (lane l covers ranks l, l+32, ...) and shfl-reduced -- at decode R the total
    // column count is small (R * D / 4), so per-thread columns would leave the GPU nearly
    // idle with each thread serializing the rank loop
    const int c0 = blockIdx.x * chunk_cols;
    const int c1 = min(c0 + chunk_cols, D);
    const int D4 = D / 4;
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const float4* s4 = (const float4*) (streams + (size_t) r * H * D);
    for (int c = c0 / 4 + warp; c < c1 / 4; c += NUM_THREADS / 32)
    {
        float4 g[H];
        #pragma unroll
        for (int h = 0; h < H; ++h) g[h] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int i = lane; i < LR; i += 32)
        {
            float ti = t_s[i];
            #pragma unroll
            for (int h = 0; h < H; ++h)
            {
                // upx layout (H, D / 4, LR, 4): consecutive lanes (consecutive i) read
                // consecutive 8-byte quads, so the rank loop is fully coalesced
                half4 u = *(const half4*) (upt + ((((size_t) h * (D / 4) + c) * LR + i) * 4));
                g[h].x = fmaf(ti, LOW_TO_FLOAT(u.x), g[h].x);
                g[h].y = fmaf(ti, HIGH_TO_FLOAT(u.x), g[h].y);
                g[h].z = fmaf(ti, LOW_TO_FLOAT(u.y), g[h].z);
                g[h].w = fmaf(ti, HIGH_TO_FLOAT(u.y), g[h].w);
            }
        }
        #pragma unroll
        for (int h = 0; h < H; ++h)
            for (int offset = 16; offset > 0; offset >>= 1)
            {
                g[h].x += __shfl_xor_sync(EXL3_FULL_MASK, g[h].x, offset);
                g[h].y += __shfl_xor_sync(EXL3_FULL_MASK, g[h].y, offset);
                g[h].z += __shfl_xor_sync(EXL3_FULL_MASK, g[h].z, offset);
                g[h].w += __shfl_xor_sync(EXL3_FULL_MASK, g[h].w, offset);
            }
        if (lane != 0) continue;
        float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int h = 0; h < H; ++h)
        {
            float4 s = s4[(size_t) h * D4 + c];
            half4 wq = *(const half4*) (w + (size_t) h * D + 4 * c);
            float coef = rmr_s[h] * inv_h;
            o.x = fmaf(sigmoidf_(g[h].x) * coef * LOW_TO_FLOAT(wq.x),  s.x, o.x);
            o.y = fmaf(sigmoidf_(g[h].y) * coef * HIGH_TO_FLOAT(wq.x), s.y, o.y);
            o.z = fmaf(sigmoidf_(g[h].z) * coef * LOW_TO_FLOAT(wq.y),  s.z, o.z);
            o.w = fmaf(sigmoidf_(g[h].w) * coef * HIGH_TO_FLOAT(wq.y), s.w, o.w);
        }
        if (HALF_OUT)
        {
            half2* out2 = (half2*) ((half*) mixed + (size_t) r * D);
            out2[c * 2] = __floats2half2_rn(o.x, o.y);
            out2[c * 2 + 1] = __floats2half2_rn(o.z, o.w);
        }
        else
            ((float4*) ((float*) mixed + (size_t) r * D))[c] = o;
    }
}




// ---------------------------------------------------------------------------------------------
// RDNA3 decode mix (R <= GR3_MAX_R): the NVIDIA-tuned kernels above run at ~90 GB/s on gfx1100
// (few waves, each serializing a long register-resident chunk loop). Here phase A is one wave per
// (fn row, stream) with its 8 x NCH halves in flight and the rows looped against the L2-resident
// streams, and phase B derives rmr / the silu'd latent / post per block from the dots and is one
// wave per (column quad, stream) with the per-stream gates combined through LDS. 154 -> 26 us per
// site at one row (Qwen3.8-Flash-Next, 13 MB of fp16 tables per site).
#ifdef __HIP_PLATFORM_AMD__
#define GR3_MAX_R_CAP 32
namespace gr3 {

__device__ __forceinline__ float dot4_s8_f4(int32_t w, float4 s, float a)
{
    uint32_t uw = (uint32_t) w;
    a = fmaf(s.x, (float)(int8_t)(uw),       a);
    a = fmaf(s.y, (float)(int8_t)(uw >> 8),  a);
    a = fmaf(s.z, (float)(int8_t)(uw >> 16), a);
    a = fmaf(s.w, (float)(int8_t)(uw >> 24), a);
    return a;
}

__device__ __forceinline__ float4 accum_s8x4_f(int32_t w, float t, float4 g)
{
    uint32_t uw = (uint32_t) w;
    g.x = fmaf(t, (float)(int8_t)(uw),       g.x);
    g.y = fmaf(t, (float)(int8_t)(uw >> 8),  g.y);
    g.z = fmaf(t, (float)(int8_t)(uw >> 16), g.z);
    g.w = fmaf(t, (float)(int8_t)(uw >> 24), g.w);
    return g;
}

template <int NCH>
__global__ __launch_bounds__(256)
void dots_kernel(const float* __restrict__ streams, const half* __restrict__ fn, float* __restrict__ dots,
                 const int M, const int D, const int R)
{
    constexpr int H = 4;
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int h = w & 3;
    const int nb = (M + 1) / 2;
    if ((int) blockIdx.x >= nb)
    {
        // Sums of squares, one wave per (row, stream)
        for (int r = w >> 2; r < R; r += 2)
        {
            const float4* s4 = (const float4*) (streams + ((size_t) r * H + h) * D);
            float a = 0.0f;
            for (int c = lane; c < D / 4; c += 32)
            {
                const float4 s = s4[c];
                a = fmaf(s.x, s.x, fmaf(s.y, s.y, fmaf(s.z, s.z, fmaf(s.w, s.w, a))));
            }
            for (int o = 16; o > 0; o >>= 1) a += __shfl_xor(a, o);
            if (lane == 0) dots[((size_t) r * (M + 1) + M) * H + h] = a;
        }
        return;
    }
    const int j = blockIdx.x * 2 + (w >> 2);
    if (j >= M) return;
    const int4* f8 = (const int4*) (fn + ((size_t) j * H + h) * D);
    int4 f[NCH];
    #pragma unroll
    for (int k = 0; k < NCH; ++k) f[k] = f8[lane + 32 * k];
    for (int r = 0; r < R; ++r)
    {
        const float4* s4 = (const float4*) (streams + ((size_t) r * H + h) * D);
        float a = 0.0f;
        #pragma unroll
        for (int k = 0; k < NCH; ++k)
        {
            const int c = lane + 32 * k;
            const float4 s0 = s4[2 * c], s1 = s4[2 * c + 1];
            const half2* w2 = (const half2*) &f[k];
            const float2 w0 = __half22float2(w2[0]), w1 = __half22float2(w2[1]);
            const float2 w2f = __half22float2(w2[2]), w3 = __half22float2(w2[3]);
            a = fmaf(s0.x, w0.x, a); a = fmaf(s0.y, w0.y, a); a = fmaf(s0.z, w1.x, a); a = fmaf(s0.w, w1.y, a);
            a = fmaf(s1.x, w2f.x, a); a = fmaf(s1.y, w2f.y, a); a = fmaf(s1.z, w3.x, a); a = fmaf(s1.w, w3.y, a);
        }
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor(a, o);
        if (lane == 0) dots[((size_t) r * (M + 1) + j) * H + h] = a;
    }
}

// Two column quads per block, one wave per (quad, stream): the (stream, quad) up slab is LR x 4
// contiguous halves, lane l holding ranks 64 it + 2 l, +1
// The head (rmr, silu'd latent, inject gates) is derived per block from the dots in L2 (the
// separate head launch cost more than the redundant reads)
template <int NIT, bool HALF_OUT>
__global__ __launch_bounds__(256)
void finalize_kernel(const float* __restrict__ streams, const float* __restrict__ dots, float* __restrict__ post,
                     const half* __restrict__ upt, const half* __restrict__ w, void* __restrict__ mixed,
                     const int M, const int D, const int R, const float rms_eps)
{
    constexpr int H = 4, QPB = 2, LR = NIT * 64;
    extern __shared__ float ts[];
    __shared__ float rmr[GR3_MAX_R_CAP * H];
    __shared__ float4 gs[QPB][H];
    for (int i = threadIdx.x; i < R * H; i += 256)
    {
        const int r = i / H, h = i % H;
        rmr[i] = rsqrtf(dots[((size_t) r * (M + 1) + M) * H + h] / (float) D + rms_eps);
    }
    __syncthreads();
    {
        const float inv_h = 1.0f / (float) H;
        for (int idx = threadIdx.x; idx < R * LR; idx += 256)
        {
            const int r = idx / LR, i = idx % LR;
            const float4 d = *(const float4*) (dots + ((size_t) r * (M + 1) + i) * H);
            float v = rmr[r * H] * d.x + rmr[r * H + 1] * d.y + rmr[r * H + 2] * d.z + rmr[r * H + 3] * d.w;
            v *= inv_h;
            ts[idx] = v * sigmoidf_(v);
        }
        if (post && blockIdx.x == 0)
            for (int i = threadIdx.x; i < R * H; i += 256)
            {
                const int r = i / H, h = i % H;
                const float4 d = *(const float4*) (dots + ((size_t) r * (M + 1) + LR + h) * H);
                const float v = rmr[r * H] * d.x + rmr[r * H + 1] * d.y + rmr[r * H + 2] * d.z + rmr[r * H + 3] * d.w;
                post[i] = 2.0f * sigmoidf_(v * inv_h);
            }
    }
    __syncthreads();
    const int wv = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int q = wv >> 2, h = wv & 3;
    const int c = blockIdx.x * QPB + q;
    const int D4 = D / 4;
    int4 u[NIT];
    #pragma unroll
    for (int it = 0; it < NIT; ++it)
        u[it] = *(const int4*) (upt + (((size_t) h * D4 + c) * LR + it * 64 + lane * 2) * 4);
    const float inv_h = 1.0f / (float) H;
    for (int r = 0; r < R; ++r)
    {
        float4 g = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int it = 0; it < NIT; ++it)
        {
            const int i0 = it * 64 + lane * 2;
            const float t0 = ts[r * LR + i0], t1 = ts[r * LR + i0 + 1];
            const half2* u2 = (const half2*) &u[it];
            const float2 a0 = __half22float2(u2[0]), a1 = __half22float2(u2[1]);
            const float2 b0 = __half22float2(u2[2]), b1 = __half22float2(u2[3]);
            g.x = fmaf(t0, a0.x, fmaf(t1, b0.x, g.x));
            g.y = fmaf(t0, a0.y, fmaf(t1, b0.y, g.y));
            g.z = fmaf(t0, a1.x, fmaf(t1, b1.x, g.z));
            g.w = fmaf(t0, a1.y, fmaf(t1, b1.y, g.w));
        }
        for (int o = 16; o > 0; o >>= 1)
        {
            g.x += __shfl_xor(g.x, o); g.y += __shfl_xor(g.y, o);
            g.z += __shfl_xor(g.z, o); g.w += __shfl_xor(g.w, o);
        }
        if (lane == 0)
        {
            const float4 sv = ((const float4*) (streams + ((size_t) r * H + h) * D))[c];
            const half2* wq = (const half2*) (w + (size_t) h * D + 4 * c);
            const float2 w0 = __half22float2(wq[0]), w1 = __half22float2(wq[1]);
            const float coef = rmr[r * H + h] * inv_h;
            gs[q][h] = make_float4(sigmoidf_(g.x) * coef * w0.x * sv.x, sigmoidf_(g.y) * coef * w0.y * sv.y,
                                   sigmoidf_(g.z) * coef * w1.x * sv.z, sigmoidf_(g.w) * coef * w1.y * sv.w);
        }
        __syncthreads();
        if (h == 0 && lane == 0)
        {
            float4 o = gs[q][0];
            #pragma unroll
            for (int hh = 1; hh < H; ++hh) { const float4 v = gs[q][hh]; o.x += v.x; o.y += v.y; o.z += v.z; o.w += v.w; }
            if (HALF_OUT)
            {
                half2* out2 = (half2*) ((half*) mixed + (size_t) r * D);
                out2[c * 2] = __floats2half2_rn(o.x, o.y);
                out2[c * 2 + 1] = __floats2half2_rn(o.z, o.w);
            }
            else
                ((float4*) ((float*) mixed + (size_t) r * D))[c] = o;
        }
        __syncthreads();
    }
}

// Returns false if the shape is not covered
bool launch(const float* s_p, const half* fn_p, const half* up_p, const half* w_p, float* dots_p, float* post_p,
            void* mixed_p, bool hout, int R, int M, int D, int LR, float rms_eps, cudaStream_t stream)
{
    static const bool enabled = !(std::getenv("EXL3_GR3") && std::getenv("EXL3_GR3")[0] == '0');
    const int max_r = std::min(GR3_MAX_R_CAP, 8192 / LR);
    if (!enabled || R > max_r || LR % 64 || LR > 1024 || D % 256) return false;
    const int nch = D / 256, nit = LR / 64;
    if (!(nch == 8 || nch == 10 || nch == 16 || nch == 20) || !(nit == 4 || nit == 5 || nit == 8 || nit == 16)) return false;
    const int grid_a = (M + 1) / 2 + 1;
    switch (nch)
    {
        case 8:  dots_kernel<8><<<grid_a, 256, 0, stream>>>(s_p, fn_p, dots_p, M, D, R); break;
        case 10: dots_kernel<10><<<grid_a, 256, 0, stream>>>(s_p, fn_p, dots_p, M, D, R); break;
        case 16: dots_kernel<16><<<grid_a, 256, 0, stream>>>(s_p, fn_p, dots_p, M, D, R); break;
        case 20: dots_kernel<20><<<grid_a, 256, 0, stream>>>(s_p, fn_p, dots_p, M, D, R); break;
    }
    const int grid_c = D / 4 / 2;
    const size_t smem = (size_t) R * LR * sizeof(float);
    #define GR3_FIN(NIT) \
        if (hout) finalize_kernel<NIT, true><<<grid_c, 256, smem, stream>>>(s_p, dots_p, post_p, up_p, w_p, mixed_p, M, D, R, rms_eps); \
        else      finalize_kernel<NIT, false><<<grid_c, 256, smem, stream>>>(s_p, dots_p, post_p, up_p, w_p, mixed_p, M, D, R, rms_eps);
    switch (nit)
    {
        case 4:  GR3_FIN(4) break;
        case 5:  GR3_FIN(5) break;
        case 8:  GR3_FIN(8) break;
        case 16: GR3_FIN(16) break;
    }
    #undef GR3_FIN
    cuda_check(cudaPeekAtLastError());
    return true;
}

template <int NCH>
__global__ __launch_bounds__(256)
void dots_i8_kernel(const float* __restrict__ streams, const int8_t* __restrict__ fn, const float* __restrict__ fn_scale,
                    float* __restrict__ dots, const int M, const int D, const int R)
{
    constexpr int H = 4;
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int h = w & 3;
    const int nb = (M + 1) / 2;
    if ((int) blockIdx.x >= nb)
    {
        for (int r = w >> 2; r < R; r += 2)
        {
            const float4* s4 = (const float4*) (streams + ((size_t) r * H + h) * D);
            float a = 0.0f;
            for (int c = lane; c < D / 4; c += 32)
            {
                const float4 s = s4[c];
                a = fmaf(s.x, s.x, fmaf(s.y, s.y, fmaf(s.z, s.z, fmaf(s.w, s.w, a))));
            }
            for (int o = 16; o > 0; o >>= 1) a += __shfl_xor(a, o);
            if (lane == 0) dots[((size_t) r * (M + 1) + M) * H + h] = a;
        }
        return;
    }
    const int j = blockIdx.x * 2 + (w >> 2);
    if (j >= M) return;
    const int4* f16 = (const int4*) (fn + ((size_t) j * H + h) * D);
    const float fsc = fn_scale[(size_t) j * H + h];
    int4 f[NCH / 2];
    #pragma unroll
    for (int k = 0; k < NCH / 2; ++k) f[k] = f16[lane + 32 * k];
    for (int r = 0; r < R; ++r)
    {
        const float4* s4 = (const float4*) (streams + ((size_t) r * H + h) * D);
        float a = 0.0f;
        #pragma unroll
        for (int k = 0; k < NCH / 2; ++k)
        {
            const int c16 = lane + 32 * k;
            a = dot4_s8_f4(f[k].x, s4[4 * c16 + 0], a);
            a = dot4_s8_f4(f[k].y, s4[4 * c16 + 1], a);
            a = dot4_s8_f4(f[k].z, s4[4 * c16 + 2], a);
            a = dot4_s8_f4(f[k].w, s4[4 * c16 + 3], a);
        }
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor(a, o);
        if (lane == 0) dots[((size_t) r * (M + 1) + j) * H + h] = a * fsc;
    }
}

template <int NIT, bool HALF_OUT>
__global__ __launch_bounds__(256)
void finalize_i8_kernel(const float* __restrict__ streams, const float* __restrict__ dots, float* __restrict__ post,
                        const int8_t* __restrict__ upt, const float* __restrict__ up_scale, const half* __restrict__ w,
                        void* __restrict__ mixed, const int M, const int D, const int R, const float rms_eps)
{
    constexpr int H = 4, QPB = 2, LR = NIT * 64;
    extern __shared__ float ts[];
    __shared__ float rmr[GR3_MAX_R_CAP * H];
    __shared__ float4 gs[QPB][H];
    for (int i = threadIdx.x; i < R * H; i += 256)
    {
        const int r = i / H, h = i % H;
        rmr[i] = rsqrtf(dots[((size_t) r * (M + 1) + M) * H + h] / (float) D + rms_eps);
    }
    __syncthreads();
    {
        const float inv_h = 1.0f / (float) H;
        for (int idx = threadIdx.x; idx < R * LR; idx += 256)
        {
            const int r = idx / LR, i = idx % LR;
            const float4 d = *(const float4*) (dots + ((size_t) r * (M + 1) + i) * H);
            float v = rmr[r * H] * d.x + rmr[r * H + 1] * d.y + rmr[r * H + 2] * d.z + rmr[r * H + 3] * d.w;
            v *= inv_h;
            ts[idx] = v * sigmoidf_(v);
        }
        if (post && blockIdx.x == 0)
            for (int i = threadIdx.x; i < R * H; i += 256)
            {
                const int r = i / H, h = i % H;
                const float4 d = *(const float4*) (dots + ((size_t) r * (M + 1) + LR + h) * H);
                const float v = rmr[r * H] * d.x + rmr[r * H + 1] * d.y + rmr[r * H + 2] * d.z + rmr[r * H + 3] * d.w;
                post[i] = 2.0f * sigmoidf_(v * inv_h);
            }
    }
    __syncthreads();
    const int wv = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int q = wv >> 2, h = wv & 3;
    const int c = blockIdx.x * QPB + q;
    const int D4 = D / 4;
    int2 u[NIT];
    #pragma unroll
    for (int it = 0; it < NIT; ++it)
        u[it] = *(const int2*) (upt + (((size_t) h * D4 + c) * LR + it * 64 + lane * 2) * 4);
    const float4 usc = ((const float4*) (up_scale + (size_t) h * D))[c];
    const float inv_h = 1.0f / (float) H;
    for (int r = 0; r < R; ++r)
    {
        float4 g = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int it = 0; it < NIT; ++it)
        {
            const int i0 = it * 64 + lane * 2;
            const float t0 = ts[r * LR + i0], t1 = ts[r * LR + i0 + 1];
            g = accum_s8x4_f(u[it].x, t0, g);
            g = accum_s8x4_f(u[it].y, t1, g);
        }
        for (int o = 16; o > 0; o >>= 1)
        {
            g.x += __shfl_xor(g.x, o); g.y += __shfl_xor(g.y, o);
            g.z += __shfl_xor(g.z, o); g.w += __shfl_xor(g.w, o);
        }
        if (lane == 0)
        {
            g.x *= usc.x; g.y *= usc.y; g.z *= usc.z; g.w *= usc.w;
            const float4 sv = ((const float4*) (streams + ((size_t) r * H + h) * D))[c];
            const half2* wq = (const half2*) (w + (size_t) h * D + 4 * c);
            const float2 w0 = __half22float2(wq[0]), w1 = __half22float2(wq[1]);
            const float coef = rmr[r * H + h] * inv_h;
            gs[q][h] = make_float4(sigmoidf_(g.x) * coef * w0.x * sv.x, sigmoidf_(g.y) * coef * w0.y * sv.y,
                                   sigmoidf_(g.z) * coef * w1.x * sv.z, sigmoidf_(g.w) * coef * w1.y * sv.w);
        }
        __syncthreads();
        if (h == 0 && lane == 0)
        {
            float4 o = gs[q][0];
            #pragma unroll
            for (int hh = 1; hh < H; ++hh) { const float4 v = gs[q][hh]; o.x += v.x; o.y += v.y; o.z += v.z; o.w += v.w; }
            if (HALF_OUT)
            {
                half2* out2 = (half2*) ((half*) mixed + (size_t) r * D);
                out2[c * 2] = __floats2half2_rn(o.x, o.y);
                out2[c * 2 + 1] = __floats2half2_rn(o.z, o.w);
            }
            else
                ((float4*) ((float*) mixed + (size_t) r * D))[c] = o;
        }
        __syncthreads();
    }
}

bool launch_i8(const float* s_p, const int8_t* fn_p, const float* fn_scale_p,
               const int8_t* up_p, const float* up_scale_p, const half* w_p, float* dots_p, float* post_p,
               void* mixed_p, bool hout, int R, int M, int D, int LR, float rms_eps, cudaStream_t stream)
{
    static const bool enabled = !(std::getenv("EXL3_GR3") && std::getenv("EXL3_GR3")[0] == '0');
    const int max_r = std::min(GR3_MAX_R_CAP, 8192 / LR);
    if (!enabled || R > max_r || LR % 64 || LR > 1024 || D % 256) return false;
    const int nch = D / 256, nit = LR / 64;
    if (!(nch == 8 || nch == 10 || nch == 16 || nch == 20) || !(nit == 4 || nit == 5 || nit == 8 || nit == 16)) return false;
    const int grid_a = (M + 1) / 2 + 1;
    switch (nch)
    {
        case 8:  dots_i8_kernel<8><<<grid_a, 256, 0, stream>>>(s_p, fn_p, fn_scale_p, dots_p, M, D, R); break;
        case 10: dots_i8_kernel<10><<<grid_a, 256, 0, stream>>>(s_p, fn_p, fn_scale_p, dots_p, M, D, R); break;
        case 16: dots_i8_kernel<16><<<grid_a, 256, 0, stream>>>(s_p, fn_p, fn_scale_p, dots_p, M, D, R); break;
        case 20: dots_i8_kernel<20><<<grid_a, 256, 0, stream>>>(s_p, fn_p, fn_scale_p, dots_p, M, D, R); break;
    }
    const int grid_c = D / 4 / 2;
    const size_t smem = (size_t) R * LR * sizeof(float);
    #define GR3_FIN_I8(NIT) \
        if (hout) finalize_i8_kernel<NIT, true><<<grid_c, 256, smem, stream>>>(s_p, dots_p, post_p, up_p, up_scale_p, w_p, mixed_p, M, D, R, rms_eps); \
        else      finalize_i8_kernel<NIT, false><<<grid_c, 256, smem, stream>>>(s_p, dots_p, post_p, up_p, up_scale_p, w_p, mixed_p, M, D, R, rms_eps);
    switch (nit)
    {
        case 4:  GR3_FIN_I8(4) break;
        case 5:  GR3_FIN_I8(5) break;
        case 8:  GR3_FIN_I8(8) break;
        case 16: GR3_FIN_I8(16) break;
    }
    #undef GR3_FIN_I8
    cuda_check(cudaPeekAtLastError());
    return true;
}

}  // namespace gr3
#endif

// ---------------------------------------------------------------------------------------------
// Decode mix, bytes-in-flight version (benchmarks/gr_mix_decode): the fn table is read once per
// site for all rows, with each lane's chunks of GR_J rows issued together, one warp per stream;
// the finalize issues all its 16-byte up loads before use and runs rows in groups. Cold on a PRO
// 6000: 16.1 -> 14.9 us at one row, 33 -> 26 at eight. Shape-templated on the chunks per lane
// (D / 256) and rank iterations (LR / 64); other shapes take the generic kernels above.
#define GR_THREADS_A2 128           // 4 warps: one per stream
#define GR_THREADS_C 128            // 4 warps: one column quad each
#define GR_RB 4                     // rows per accumulator pass
#define GR_MAX_R 32
#define GR_J 2                      // fn rows per dots block (share the stream loads)

// Phase A: dots[r, j, h] = <streams[r, h, :], fn[j, h, :]> for every row r (row M: sum of squares).
// One block per fn row j, one warp per stream h: each lane holds its 10 x 16-byte chunks of the
// fn row in registers (issued together: the whole 20 KB row is in flight per block), then runs
// the rows in groups of GR_RB against the L2-resident streams. The table is read once per site
// regardless of R.
template <int H, int NCH>
__device__ __forceinline__ void gr_dots_block
(
    const float* __restrict__ streams, const half* __restrict__ fn, float* __restrict__ dots,
    const int M, const int D, const int R, const int block
)
{
    const int j0 = block * GR_J;
    const int h = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int D8 = D / 8;                // chunks per stream row
    if (j0 < M)
    {
        int4 f[GR_J][NCH];
        #pragma unroll
        for (int jj = 0; jj < GR_J; ++jj)
        {
            const int4* f8 = (const int4*) (fn + ((size_t) min(j0 + jj, M - 1) * H + h) * D);
            #pragma unroll
            for (int k = 0; k < NCH; ++k)
            {
                const int c = lane + k * 32;
                f[jj][k] = (c < D8) ? f8[c] : make_int4(0, 0, 0, 0);
            }
        }
        for (int r0 = 0; r0 < R; r0 += GR_RB)
        {
            float acc[GR_RB][GR_J];
            #pragma unroll
            for (int q = 0; q < GR_RB; ++q)
                #pragma unroll
                for (int jj = 0; jj < GR_J; ++jj) acc[q][jj] = 0.0f;
            #pragma unroll
            for (int k = 0; k < NCH; ++k)
            {
                const int c = lane + k * 32;
                const bool ok = c < D8;
                #pragma unroll
                for (int q = 0; q < GR_RB; ++q)
                {
                    const int r = r0 + q;
                    const float4* s4 = (const float4*) (streams + ((size_t) min(r, R - 1) * H + h) * D + (ok ? c : 0) * 8);
                    float4 s0 = s4[0], s1 = s4[1];
                    #pragma unroll
                    for (int jj = 0; jj < GR_J; ++jj)
                    {
                        const half2* w2 = (const half2*) &f[jj][k];
                        float2 w0 = __half22float2(w2[0]), w1 = __half22float2(w2[1]), w2_ = __half22float2(w2[2]), w3 = __half22float2(w2[3]);
                        float a = acc[q][jj];
                        a = fmaf(s0.x, w0.x, a); a = fmaf(s0.y, w0.y, a); a = fmaf(s0.z, w1.x, a); a = fmaf(s0.w, w1.y, a);
                        a = fmaf(s1.x, w2_.x, a); a = fmaf(s1.y, w2_.y, a); a = fmaf(s1.z, w3.x, a); a = fmaf(s1.w, w3.y, a);
                        acc[q][jj] = a;
                    }
                }
            }
            #pragma unroll
            for (int q = 0; q < GR_RB; ++q)
                #pragma unroll
                for (int jj = 0; jj < GR_J; ++jj)
                {
                    float a = acc[q][jj];
                    for (int offset = 16; offset > 0; offset >>= 1) a += __shfl_down_sync(EXL3_FULL_MASK, a, offset);
                    if (lane == 0 && r0 + q < R && j0 + jj < M) dots[((size_t) (r0 + q) * (M + 1) + j0 + jj) * H + h] = a;
                }
        }
    }
    else
    {
        // sum of squares per (row, stream)
        for (int r = 0; r < R; ++r)
        {
            const float4* s4 = (const float4*) (streams + ((size_t) r * H + h) * D);
            float a = 0.0f;
            for (int c = lane; c < D / 4; c += 32)
            {
                float4 s = s4[c];
                a = fmaf(s.x, s.x, fmaf(s.y, s.y, fmaf(s.z, s.z, fmaf(s.w, s.w, a))));
            }
            for (int offset = 16; offset > 0; offset >>= 1) a += __shfl_down_sync(EXL3_FULL_MASK, a, offset);
            if (lane == 0) dots[((size_t) r * (M + 1) + M) * H + h] = a;
        }
    }
}

// Phase B: rmr and the silu'd latent per row (redundantly per block, into shared memory), then
// one warp per column quad: the up-gate dots over the low rank with 16-byte loads (two ranks per
// lane, LR / 64 unrolled iterations, all four streams issued together), rows in groups of GR_RB
// re-reading the (L2-resident) up columns; epilogue: sigmoid gates, stream mean, half/float out.
template <int H, bool HALF_OUT, int NIT>
__device__ __forceinline__ void gr_finalize_block
(
    const float* __restrict__ streams, const float* __restrict__ dots, const half* __restrict__ upt,
    const half* __restrict__ w, float* __restrict__ post, void* __restrict__ mixed,
    const int D, const int LR, const int R, const float rms_eps, const int block
)
{
    const int M = LR + (post ? H : 0);
    extern __shared__ float t_s[];       // (R, LR) then rmr (R, H)
    float* rmr_s = t_s + (size_t) R * LR;
    const int tid = threadIdx.x;
    if (tid < R * H)
    {
        const int r = tid / H, h = tid % H;
        rmr_s[tid] = rsqrtf(dots[((size_t) r * (M + 1) + M) * H + h] / (float) D + rms_eps);
    }
    __syncthreads();
    const float inv_h = 1.0f / (float) H;
    for (int idx = tid; idx < R * LR; idx += GR_THREADS_C)
    {
        const int r = idx / LR, i = idx % LR;
        const float* dr = dots + ((size_t) r * (M + 1) + i) * H;
        float v = 0.0f;
        #pragma unroll
        for (int h = 0; h < H; ++h) v = fmaf(rmr_s[r * H + h], dr[h], v);
        v *= inv_h;
        t_s[idx] = v * sigmoidf_(v);
    }
    if (post && block == 0 && tid < R * H)
    {
        const int r = tid / H, h = tid % H;
        const float* dr = dots + ((size_t) r * (M + 1) + LR + h) * H;
        float v = 0.0f;
        #pragma unroll
        for (int hh = 0; hh < H; ++hh) v = fmaf(rmr_s[r * H + hh], dr[hh], v);
        post[tid] = 2.0f * sigmoidf_(v * inv_h);
    }
    __syncthreads();

    const int lane = tid % 32, warp = tid / 32;
    const int c = block * (GR_THREADS_C / 32) + warp;           // column quad
    if (c >= D / 4) return;
    const int D4 = D / 4;
    for (int r0 = 0; r0 < R; r0 += GR_RB)
    {
        float4 g[GR_RB][H];
        #pragma unroll
        for (int q = 0; q < GR_RB; ++q)
            #pragma unroll
            for (int h = 0; h < H; ++h) g[q][h] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        int4 u4[NIT][H];
        #pragma unroll
        for (int it = 0; it < NIT; ++it)
        {
            const int i0 = it * 64 + lane * 2;
            #pragma unroll
            for (int h = 0; h < H; ++h)
                u4[it][h] = (i0 < LR) ? *(const int4*) (upt + ((((size_t) h * D4 + c) * LR + i0) * 4)) : make_int4(0, 0, 0, 0);
        }
        #pragma unroll
        for (int it = 0; it < NIT; ++it)
        {
            const int i0 = it * 64 + lane * 2;              // ranks i0, i0 + 1
            #pragma unroll
            for (int q = 0; q < GR_RB; ++q)
            {
                const int r = r0 + q;
                if (r >= R) continue;
                const float t0 = i0 < LR ? t_s[(size_t) r * LR + i0] : 0.0f;
                const float t1 = i0 + 1 < LR ? t_s[(size_t) r * LR + i0 + 1] : 0.0f;
                #pragma unroll
                for (int h = 0; h < H; ++h)
                {
                    const half2* u2 = (const half2*) &u4[it][h];
                    float2 a0 = __half22float2(u2[0]), a1 = __half22float2(u2[1]);   // rank i0: 4 columns
                    float2 b0 = __half22float2(u2[2]), b1 = __half22float2(u2[3]);   // rank i0 + 1
                    g[q][h].x = fmaf(t0, a0.x, fmaf(t1, b0.x, g[q][h].x));
                    g[q][h].y = fmaf(t0, a0.y, fmaf(t1, b0.y, g[q][h].y));
                    g[q][h].z = fmaf(t0, a1.x, fmaf(t1, b1.x, g[q][h].z));
                    g[q][h].w = fmaf(t0, a1.y, fmaf(t1, b1.y, g[q][h].w));
                }
            }
        }
        #pragma unroll
        for (int q = 0; q < GR_RB; ++q)
            #pragma unroll
            for (int h = 0; h < H; ++h)
                for (int offset = 16; offset > 0; offset >>= 1)
                {
                    g[q][h].x += __shfl_xor_sync(EXL3_FULL_MASK, g[q][h].x, offset);
                    g[q][h].y += __shfl_xor_sync(EXL3_FULL_MASK, g[q][h].y, offset);
                    g[q][h].z += __shfl_xor_sync(EXL3_FULL_MASK, g[q][h].z, offset);
                    g[q][h].w += __shfl_xor_sync(EXL3_FULL_MASK, g[q][h].w, offset);
                }
        if (lane != 0) continue;
        #pragma unroll
        for (int q = 0; q < GR_RB; ++q)
        {
            const int r = r0 + q;
            if (r >= R) continue;
            const float4* s4 = (const float4*) (streams + (size_t) r * H * D);
            float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            #pragma unroll
            for (int h = 0; h < H; ++h)
            {
                float4 sv = s4[(size_t) h * D4 + c];
                const half2* wq = (const half2*) (w + (size_t) h * D + 4 * c);
                float2 w0 = __half22float2(wq[0]), w1 = __half22float2(wq[1]);
                const float coef = rmr_s[r * H + h] * inv_h;
                o.x = fmaf(sigmoidf_(g[q][h].x) * coef * w0.x, sv.x, o.x);
                o.y = fmaf(sigmoidf_(g[q][h].y) * coef * w0.y, sv.y, o.y);
                o.z = fmaf(sigmoidf_(g[q][h].z) * coef * w1.x, sv.z, o.z);
                o.w = fmaf(sigmoidf_(g[q][h].w) * coef * w1.y, sv.w, o.w);
            }
            if (HALF_OUT)
            {
                half2* out2 = (half2*) ((half*) mixed + (size_t) r * D);
                out2[c * 2] = __floats2half2_rn(o.x, o.y);
                out2[c * 2 + 1] = __floats2half2_rn(o.z, o.w);
            }
            else
                ((float4*) ((float*) mixed + (size_t) r * D))[c] = o;
        }
    }
}


template <int H, int NCH>
__global__ __launch_bounds__(GR_THREADS_A2)
void gr_dots_kernel2(const float* __restrict__ streams, const half* __restrict__ fn, float* __restrict__ dots, const int M, const int D, const int R)
{
    gr_dots_block<H, NCH>(streams, fn, dots, M, D, R, blockIdx.x);
}
template <int H, bool HALF_OUT, int NIT>
__global__ __launch_bounds__(GR_THREADS_C)
void gr_finalize_kernel2(const float* __restrict__ streams, const float* __restrict__ dots, const half* __restrict__ upt, const half* __restrict__ w,
                         float* __restrict__ post, void* __restrict__ mixed, const int D, const int LR, const int R, const float rms_eps)
{
    gr_finalize_block<H, HALF_OUT, NIT>(streams, dots, upt, w, post, mixed, D, LR, R, rms_eps, blockIdx.x);
}

// Residual update for one sublayer site: x[h, d] <- post[h] * y[d] + sum_h' comb[h', h] *
// x[h', d]. Without comb (GatedResidual): x[h, d] <- post[h] * y[d] + x[h, d]. Pure per-column
// mix of the H stream rows, so it runs in place: each thread loads all H values of its columns
// into registers before writing any back.

template <int H, typename Y_T, bool HAS_COMB>
__global__ __launch_bounds__(NUM_THREADS)
void hc_apply_kernel
(
    float* __restrict__ x,               // (R, H, D), updated in place
    const Y_T* __restrict__ y,           // (R, D) float or half
    const float* __restrict__ post,      // (R, H)
    const float* __restrict__ comb,      // (R, H, H), or null
    const int D,
    const int chunk_cols                 // multiple of 4
)
{
    const int r = blockIdx.y;
    const int c0 = blockIdx.x * chunk_cols;
    const int c1 = min(c0 + chunk_cols, D);
    const int D4 = D / 4;

    float post_r[H];
    float comb_r[H][H];
    #pragma unroll
    for (int h = 0; h < H; ++h)
    {
        post_r[h] = __ldg(post + (size_t) r * H + h);
        if (HAS_COMB)
        {
            #pragma unroll
            for (int g = 0; g < H; ++g)
                comb_r[h][g] = __ldg(comb + ((size_t) r * H + h) * H + g);
        }
    }

    float4* x4 = (float4*) (x + (size_t) r * H * D);
    for (int c = c0 / 4 + threadIdx.x; c < c1 / 4; c += NUM_THREADS)
    {
        float4 xv[H];
        #pragma unroll
        for (int h = 0; h < H; ++h)
            xv[h] = x4[(size_t) h * D4 + c];

        float4 yv;
        if constexpr (std::is_same_v<Y_T, half>)
        {
            half2 y01 = ((const half2*) (y + (size_t) r * D))[c * 2];
            half2 y23 = ((const half2*) (y + (size_t) r * D))[c * 2 + 1];
            float2 lo = __half22float2(y01);
            float2 hi = __half22float2(y23);
            yv = make_float4(lo.x, lo.y, hi.x, hi.y);
        }
        else
            yv = ((const float4*) (y + (size_t) r * D))[c];

        #pragma unroll
        for (int h = 0; h < H; ++h)
        {
            float4 o;
            o.x = post_r[h] * yv.x;
            o.y = post_r[h] * yv.y;
            o.z = post_r[h] * yv.z;
            o.w = post_r[h] * yv.w;
            if (HAS_COMB)
            {
                #pragma unroll
                for (int g = 0; g < H; ++g)
                {
                    o.x = fmaf(comb_r[g][h], xv[g].x, o.x);
                    o.y = fmaf(comb_r[g][h], xv[g].y, o.y);
                    o.z = fmaf(comb_r[g][h], xv[g].z, o.z);
                    o.w = fmaf(comb_r[g][h], xv[g].w, o.w);
                }
            }
            else
            {
                o.x += xv[h].x;
                o.y += xv[h].y;
                o.z += xv[h].z;
                o.w += xv[h].w;
            }
            x4[(size_t) h * D4 + c] = o;
        }
    }
}

// Shared launch logic. mode: fn rows M = 2H + H^2 (mix) or H (head)

static void hc_mix_launch
(
    const at::Tensor& streams,
    const at::Tensor& fn,
    const at::Tensor& base,
    const at::Tensor& scale,
    float rms_eps,
    float hc_eps,
    int sinkhorn_iters,
    at::Tensor& partials,
    at::Tensor* post,
    at::Tensor* comb,
    at::Tensor& collapsed,
    Graph* graph
)
{
    const at::cuda::OptionalCUDAGuard device_guard(streams.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(streams, kFloat);
    TORCH_CHECK(streams.is_contiguous() && fn.is_contiguous(), "hc_mix: contiguous inputs required");
    int R = streams.size(0);
    int H = streams.size(1);
    int D = streams.size(2);
    int row_len = H * D;
    int M = fn.size(0);
    bool head = M == H;
    TORCH_CHECK(H == 4, "hc_mix: H = 4 only");
    TORCH_CHECK(head || M == 2 * H + H * H, "hc_mix: fn rows must be H or 2H + H^2");
    TORCH_CHECK(fn.size(1) == row_len && D % 4 == 0, "hc_mix: dims");
    bool fn_half = fn.dtype() == at::kHalf;
    if (!fn_half) TORCH_CHECK_DTYPE(fn, kFloat);
    TORCH_CHECK_DTYPE(base, kFloat);
    TORCH_CHECK_DTYPE(scale, kFloat);

    int n_chunks_a = partials.size(1);
    int chunk_cols = ((row_len / n_chunks_a + 4 * NUM_THREADS_A - 1) / (4 * NUM_THREADS_A)) * (4 * NUM_THREADS_A);
    n_chunks_a = (row_len + chunk_cols - 1) / chunk_cols;
    TORCH_CHECK(n_chunks_a <= partials.size(1), "hc_mix: partials workspace too small");

    int chunks_c = std::min(32, std::max(1, 256 / R));
    int chunk_cols_c = ((D / chunks_c + 4 * NUM_THREADS - 1) / (4 * NUM_THREADS)) * (4 * NUM_THREADS);
    int n_chunks_c = (D + chunk_cols_c - 1) / chunk_cols_c;

    bool half_out = collapsed.dtype() == at::kHalf;

    dim3 grid_a(n_chunks_a, R);
    dim3 grid_c(n_chunks_c, R);
    #define ARGS_A(FN_T) \
        (const float*) streams.data_ptr(), (const FN_T*) fn.data_ptr(), \
        (float*) partials.data_ptr(), row_len, chunk_cols
    #define ARGS_C(POST, COMB) \
        (const float*) streams.data_ptr(), (const float*) partials.data_ptr(), \
        (const float*) base.data_ptr(), (const float*) scale.data_ptr(), \
        POST, COMB, collapsed.data_ptr(), \
        D, n_chunks_a, chunk_cols_c, rms_eps, hc_eps, sinkhorn_iters
    if (!head)
    {
        if (fn_half)
            hc_mix_partials_kernel<4, 24, half><<<grid_a, NUM_THREADS_A, 0, stream>>>(ARGS_A(half));
        else { hc_mix_partials_kernel<4, 24, float><<<grid_a, NUM_THREADS_A, 0, stream>>>(ARGS_A(float)); }
        cuda_check(cudaPeekAtLastError());
        float* post_p = (float*) post->data_ptr();
        float* comb_p = (float*) comb->data_ptr();
        if (half_out)
            hc_mix_finalize_kernel<4, 24, false, true><<<grid_c, NUM_THREADS, 0, stream>>>(ARGS_C(post_p, comb_p));
        else
            hc_mix_finalize_kernel<4, 24, false, false><<<grid_c, NUM_THREADS, 0, stream>>>(ARGS_C(post_p, comb_p));
    }
    else
    {
        if (fn_half)
            hc_mix_partials_kernel<4, 4, half><<<grid_a, NUM_THREADS_A, 0, stream>>>(ARGS_A(half));
        else { hc_mix_partials_kernel<4, 4, float><<<grid_a, NUM_THREADS_A, 0, stream>>>(ARGS_A(float)); }
        cuda_check(cudaPeekAtLastError());
        if (half_out)
            hc_mix_finalize_kernel<4, 4, true, true><<<grid_c, NUM_THREADS, 0, stream>>>(ARGS_C(nullptr, nullptr));
        else
            hc_mix_finalize_kernel<4, 4, true, false><<<grid_c, NUM_THREADS, 0, stream>>>(ARGS_C(nullptr, nullptr));
    }
    #undef ARGS_A
    #undef ARGS_C
    cuda_check(cudaPeekAtLastError());
}

int hc_mix_num_chunks(int R, int row_len)
{
    int chunks_a = std::min(128, std::max(1, 512 / std::max(R, 1)));
    int chunk_cols = ((row_len / chunks_a + 4 * NUM_THREADS_A - 1) / (4 * NUM_THREADS_A)) * (4 * NUM_THREADS_A);
    return (row_len + chunk_cols - 1) / chunk_cols;
}

void hc_mix
(
    const at::Tensor& streams,           // (R, H, D) float
    const at::Tensor& fn,                // (2H + H^2, H * D) float
    const at::Tensor& base,              // (2H + H^2) float
    const at::Tensor& scale,             // (3) float
    double rms_eps,
    double hc_eps,
    int64_t sinkhorn_iters,
    at::Tensor partials,                 // (R, chunks, M + 1) float workspace
    at::Tensor post,                     // (R, H) float out
    at::Tensor comb,                     // (R, H, H) float out
    at::Tensor collapsed                 // (R, D) float or half out
)
{
    hc_mix_launch
    (
        streams,
        fn,
        base,
        scale,
        (float) rms_eps,
        (float) hc_eps,
        (int) sinkhorn_iters,
        partials,
        &post,
        &comb,
        collapsed,
        nullptr
    );
}

void hc_head
(
    const at::Tensor& streams,           // (R, H, D) float
    const at::Tensor& fn,                // (H, H * D) float
    const at::Tensor& base,              // (H) float
    const at::Tensor& scale,             // (1) float
    double rms_eps,
    double hc_eps,
    at::Tensor partials,                 // (R, chunks, H + 1) float workspace
    at::Tensor collapsed                 // (R, D) float or half out
)
{
    hc_mix_launch
    (
        streams,
        fn,
        base,
        scale,
        (float) rms_eps,
        (float) hc_eps,
        0,
        partials,
        nullptr,
        nullptr,
        collapsed,
        nullptr
    );
}

template <int H, typename Y_T>
__global__ __launch_bounds__(1024)
void hc_apply_ablate_kernel
(
    float* __restrict__ x,
    const Y_T* __restrict__ y,
    const float* __restrict__ post,
    const float* __restrict__ a,
    const float* __restrict__ b,
    const float* __restrict__ s,
    const int D
)
{
    const int r = blockIdx.x;
    const int D4 = D / 4;
    const Y_T* yr = y + (size_t) r * D;
    const float4* a4 = (const float4*) a;
    const float4* b4 = (const float4*) b;
    const float4* s4 = (const float4*) s;
    const bool cached = D4 <= 2 * (int) blockDim.x;

    auto load_y4 = [&](int c) -> float4 {
        if constexpr (std::is_same_v<Y_T, half>)
        {
            const half2* y2 = (const half2*) yr;
            const float2 lo = __half22float2(y2[c * 2]);
            const float2 hi = __half22float2(y2[c * 2 + 1]);
            return make_float4(lo.x, lo.y, hi.x, hi.y);
        }
        else
            return ((const float4*) yr)[c];
    };

    float4 v[2];
    float acc = 0.0f;
    if (cached)
    {
        #pragma unroll
        for (int j = 0; j < 2; ++j)
        {
            const int c = threadIdx.x + j * blockDim.x;
            if (c < D4)
            {
                v[j] = load_y4(c);
                const float4 w = a4[c];
                acc = fmaf(v[j].x, w.x, acc);
                acc = fmaf(v[j].y, w.y, acc);
                acc = fmaf(v[j].z, w.z, acc);
                acc = fmaf(v[j].w, w.w, acc);
            }
        }
    }
    else
    {
        for (int c = threadIdx.x; c < D4; c += blockDim.x)
        {
            const float4 u = load_y4(c);
            const float4 w = a4[c];
            acc = fmaf(u.x, w.x, acc);
            acc = fmaf(u.y, w.y, acc);
            acc = fmaf(u.z, w.z, acc);
            acc = fmaf(u.w, w.w, acc);
        }
    }

    for (int o = warpSize / 2; o > 0; o >>= 1)
        acc += __shfl_xor_sync(EXL3_FULL_MASK, acc, o);

    __shared__ float red[64];
    const int lane = threadIdx.x % warpSize;
    const int wid = threadIdx.x / warpSize;
    const int nw = blockDim.x / warpSize;
    if (lane == 0) red[wid] = acc;
    __syncthreads();
    float t = 0.0f;
    for (int w = 0; w < nw; ++w) t += red[w];

    float post_r[H];
    #pragma unroll
    for (int h = 0; h < H; ++h)
        post_r[h] = __ldg(post + (size_t) r * H + h);

    float4* x4 = (float4*) (x + (size_t) r * H * D);
    auto apply = [&](float4 u, int c) {
        const float4 q = b4[c];
        if (s)
        {
            const float4 m = s4[c];
            u.x *= m.x; u.y *= m.y; u.z *= m.z; u.w *= m.w;
        }
        u.x = fmaf(-q.x, t, u.x);
        u.y = fmaf(-q.y, t, u.y);
        u.z = fmaf(-q.z, t, u.z);
        u.w = fmaf(-q.w, t, u.w);
        #pragma unroll
        for (int h = 0; h < H; ++h)
        {
            float4 xv = x4[(size_t) h * D4 + c];
            xv.x = fmaf(post_r[h], u.x, xv.x);
            xv.y = fmaf(post_r[h], u.y, xv.y);
            xv.z = fmaf(post_r[h], u.z, xv.z);
            xv.w = fmaf(post_r[h], u.w, xv.w);
            x4[(size_t) h * D4 + c] = xv;
        }
    };

    if (cached)
    {
        #pragma unroll
        for (int j = 0; j < 2; ++j)
        {
            const int c = threadIdx.x + j * blockDim.x;
            if (c < D4) apply(v[j], c);
        }
    }
    else
    {
        for (int c = threadIdx.x; c < D4; c += blockDim.x)
            apply(load_y4(c), c);
    }
}

void hc_apply
(
    at::Tensor x,                        // (R, H, D) float, updated IN PLACE
    const at::Tensor& y,                 // (R, D) float or half
    const at::Tensor& post,              // (R, H) float
    const c10::optional<at::Tensor>& comb,   // (R, H, H) float, or none (x[h] += post[h] * y)
    const c10::optional<at::Tensor>& abl_a,
    const c10::optional<at::Tensor>& abl_b,
    const c10::optional<at::Tensor>& abl_s
)
{
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(x, kFloat);
    TORCH_CHECK_DTYPE(post, kFloat);
    TORCH_CHECK(x.is_contiguous() && y.is_contiguous() && post.is_contiguous(), "hc_apply: contiguous inputs required");
    int R = x.size(0);
    int H = x.size(1);
    int D = x.size(2);
    TORCH_CHECK(H == 4, "hc_apply: H = 4 only");
    TORCH_CHECK(D % 4 == 0, "hc_apply: dims");
    TORCH_CHECK(y.size(0) == R && y.size(-1) == D, "hc_apply: y shape");
    TORCH_CHECK(post.size(0) == R, "hc_apply: gate shapes");
    if (R == 0) return;

    if (abl_a.has_value())
    {
        TORCH_CHECK(!comb.has_value(), "hc_apply: fused ablation does not support comb");
        TORCH_CHECK(abl_b.has_value(), "hc_apply: abl_b required when abl_a is provided");
        TORCH_CHECK(abl_a->dtype() == at::kFloat && abl_b->dtype() == at::kFloat, "hc_apply: abl_a, abl_b must be fp32");
        TORCH_CHECK(abl_a->is_contiguous() && abl_b->is_contiguous(), "hc_apply: abl_a, abl_b must be contiguous");
        TORCH_CHECK(abl_a->numel() == D && abl_b->numel() == D, "hc_apply: abl shape mismatch");
        const float* s_ptr = nullptr;
        if (abl_s.has_value())
        {
            TORCH_CHECK(abl_s->dtype() == at::kFloat && abl_s->is_contiguous() && abl_s->numel() == D, "hc_apply: bad abl_s");
            s_ptr = (const float*) abl_s->data_ptr();
        }
        int threads = ((D / 4 + 1) / 2 + 31) / 32 * 32;
        threads = threads < 32 ? 32 : (threads > 1024 ? 1024 : threads);
        if (y.dtype() == at::kHalf)
        {
            hc_apply_ablate_kernel<4, half><<<R, threads, 0, stream>>>
            (
                (float*) x.data_ptr(), (const half*) y.data_ptr(), (const float*) post.data_ptr(),
                (const float*) abl_a->data_ptr(), (const float*) abl_b->data_ptr(), s_ptr, D
            );
        }
        else
        {
            TORCH_CHECK(y.dtype() == at::kFloat, "hc_apply: y must be half or float");
            hc_apply_ablate_kernel<4, float><<<R, threads, 0, stream>>>
            (
                (float*) x.data_ptr(), (const float*) y.data_ptr(), (const float*) post.data_ptr(),
                (const float*) abl_a->data_ptr(), (const float*) abl_b->data_ptr(), s_ptr, D
            );
        }
        cuda_check(cudaPeekAtLastError());
        return;
    }

    const float* comb_p = nullptr;
    if (comb)
    {
        TORCH_CHECK_DTYPE(comb.value(), kFloat);
        TORCH_CHECK(comb.value().is_contiguous() && comb.value().size(0) == R, "hc_apply: comb shape");
        comb_p = (const float*) comb.value().data_ptr();
    }

    int chunks_c = std::min(32, std::max(1, 256 / R));
    int chunk_cols = ((D / chunks_c + 4 * NUM_THREADS - 1)
                      / (4 * NUM_THREADS)) * (4 * NUM_THREADS);
    int n_chunks = (D + chunk_cols - 1) / chunk_cols;

    dim3 grid(n_chunks, R);
    #define ARGS(Y_T) \
        (float*) x.data_ptr(), (const Y_T*) y.data_ptr(), \
        (const float*) post.data_ptr(), comb_p, D, chunk_cols
    if (y.dtype() == at::kHalf)
    {
        if (comb_p) hc_apply_kernel<4, half, true><<<grid, NUM_THREADS, 0, stream>>>(ARGS(half));
        else        hc_apply_kernel<4, half, false><<<grid, NUM_THREADS, 0, stream>>>(ARGS(half));
    }
    else
    {
        if (comb_p) hc_apply_kernel<4, float, true><<<grid, NUM_THREADS, 0, stream>>>(ARGS(float));
        else        hc_apply_kernel<4, float, false><<<grid, NUM_THREADS, 0, stream>>>(ARGS(float));
    }
    #undef ARGS
    cuda_check(cudaPeekAtLastError());
}

void gr_mix
(
    const at::Tensor& streams,           // (R, H, D) float
    const at::Tensor& fn,                // (M, H * D) half: cat(down, inject) * w
    const at::Tensor& upt,               // (H, D / 4, LR, 4) half: up repacked lane-contiguous
    const at::Tensor& w,                 // (H * D) half norm weight (incl +1)
    double rms_eps,
    at::Tensor dots,                     // (R, M + 1, H) float workspace
    c10::optional<at::Tensor> post,      // (R, H) float out, or none (final-mixer form)
    at::Tensor mixed                     // (R, D) half or float out
)
{
    const at::cuda::OptionalCUDAGuard device_guard(streams.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(streams, kFloat);
    TORCH_CHECK_DTYPE(fn, kHalf);
    TORCH_CHECK_DTYPE(upt, kHalf);
    TORCH_CHECK_DTYPE(w, kHalf);
    TORCH_CHECK_DTYPE(dots, kFloat);
    TORCH_CHECK(streams.is_contiguous() && fn.is_contiguous() && upt.is_contiguous() &&
                w.is_contiguous() && dots.is_contiguous(), "gr_mix: contiguous inputs required");
    int R = streams.size(0);
    int H = streams.size(1);
    int D = streams.size(2);
    int M = fn.size(0);
    TORCH_CHECK(upt.dim() == 4 && upt.size(0) == H && upt.size(1) == D / 4 && upt.size(3) == 4,
                "gr_mix: upt must be the (H, D / 4, LR, 4) repacked layout");
    int LR = upt.size(2);
    TORCH_CHECK(H == 4, "gr_mix: H = 4 only");
    TORCH_CHECK(D % 8 == 0, "gr_mix: dims");
    TORCH_CHECK(M == LR + (post ? H : 0), "gr_mix: fn rows must be LR (+ H with post)");
    TORCH_CHECK(fn.size(1) == H * D && w.numel() == H * D, "gr_mix: dims");
    TORCH_CHECK(dots.size(0) == R && dots.size(1) == M + 1 && dots.size(2) == H, "gr_mix: dots shape");

    #ifdef __HIP_PLATFORM_AMD__
    if (gr3::launch((const float*) streams.data_ptr(), (const half*) fn.data_ptr(), (const half*) upt.data_ptr(),
                    (const half*) w.data_ptr(), (float*) dots.data_ptr(), post ? (float*) post.value().data_ptr() : nullptr,
                    mixed.data_ptr(), mixed.dtype() == at::kHalf, R, M, D, LR, (float) rms_eps, stream))
        return;
    #endif

    const int nch = D / 256, nit = (LR + 63) / 64;
    const bool fast = R <= GR_MAX_R && D % 256 == 0 && (nch == 8 || nch == 10 || nch == 16 || nch == 20) && (nit == 4 || nit == 5 || nit == 8 || nit == 16) && LR % 2 == 0;
    if (fast)
    {
        const float* s_p = (const float*) streams.data_ptr(); const half* fn_p = (const half*) fn.data_ptr(); float* dots_p = (float*) dots.data_ptr();
        const int grid_a2 = (M + GR_J - 1) / GR_J + 1;
        switch (nch)
        {
            case 8:  gr_dots_kernel2<4, 8><<<grid_a2, GR_THREADS_A2, 0, stream>>>(s_p, fn_p, dots_p, M, D, R); break;
            case 10: gr_dots_kernel2<4, 10><<<grid_a2, GR_THREADS_A2, 0, stream>>>(s_p, fn_p, dots_p, M, D, R); break;
            case 16: gr_dots_kernel2<4, 16><<<grid_a2, GR_THREADS_A2, 0, stream>>>(s_p, fn_p, dots_p, M, D, R); break;
            case 20: gr_dots_kernel2<4, 20><<<grid_a2, GR_THREADS_A2, 0, stream>>>(s_p, fn_p, dots_p, M, D, R); break;
        }
        cuda_check(cudaPeekAtLastError());
        const int grid_c2 = D / 4 / (GR_THREADS_C / 32);
        const int smem2 = (R * LR + R * 4) * sizeof(float);
        float* post_p = post ? (float*) post.value().data_ptr() : nullptr;
        #define ARGS2 \
            (const float*) streams.data_ptr(), (const float*) dots.data_ptr(), (const half*) upt.data_ptr(), (const half*) w.data_ptr(), \
            post_p, mixed.data_ptr(), D, LR, R, (float) rms_eps
        const bool hout = mixed.dtype() == at::kHalf;
        switch (nit)
        {
            case 4:  if (hout) { gr_finalize_kernel2<4, true, 4><<<grid_c2, GR_THREADS_C, smem2, stream>>>(ARGS2); } else { gr_finalize_kernel2<4, false, 4><<<grid_c2, GR_THREADS_C, smem2, stream>>>(ARGS2); } break;
            case 5:  if (hout) { gr_finalize_kernel2<4, true, 5><<<grid_c2, GR_THREADS_C, smem2, stream>>>(ARGS2); } else { gr_finalize_kernel2<4, false, 5><<<grid_c2, GR_THREADS_C, smem2, stream>>>(ARGS2); } break;
            case 8:  if (hout) { gr_finalize_kernel2<4, true, 8><<<grid_c2, GR_THREADS_C, smem2, stream>>>(ARGS2); } else { gr_finalize_kernel2<4, false, 8><<<grid_c2, GR_THREADS_C, smem2, stream>>>(ARGS2); } break;
            case 16: if (hout) { gr_finalize_kernel2<4, true, 16><<<grid_c2, GR_THREADS_C, smem2, stream>>>(ARGS2); } else { gr_finalize_kernel2<4, false, 16><<<grid_c2, GR_THREADS_C, smem2, stream>>>(ARGS2); } break;
        }
        #undef ARGS2
        cuda_check(cudaPeekAtLastError());
        return;
    }

    dim3 grid_a(M + 1, R);
    gr_dots_kernel<4><<<grid_a, GR_THREADS_A, 0, stream>>>
    (
        (const float*) streams.data_ptr(), (const half*) fn.data_ptr(),
        (float*) dots.data_ptr(), M, D
    );
    cuda_check(cudaPeekAtLastError());

    // Phase C is warp-per-column-quad: chunk at warp granularity (4 * NUM_THREADS / 32
    // columns) so small R still fills the device
    const int gran = 4 * (NUM_THREADS / 32);
    int chunks_c = std::max(1, std::min((D + gran - 1) / gran, 512 / R));
    int chunk_cols = ((D / chunks_c + gran - 1) / gran) * gran;
    int n_chunks = (D + chunk_cols - 1) / chunk_cols;
    dim3 grid_c(n_chunks, R);
    int smem = LR * sizeof(float);
    float* post_p = post ? (float*) post.value().data_ptr() : nullptr;
    #define ARGS \
        (const float*) streams.data_ptr(), (const float*) dots.data_ptr(), \
        (const half*) upt.data_ptr(), (const half*) w.data_ptr(), \
        post_p, mixed.data_ptr(), D, LR, chunk_cols, (float) rms_eps
    if (mixed.dtype() == at::kHalf)
        gr_finalize_kernel<4, true><<<grid_c, NUM_THREADS, smem, stream>>>(ARGS);
    else { gr_finalize_kernel<4, false><<<grid_c, NUM_THREADS, smem, stream>>>(ARGS); }
    #undef ARGS
    cuda_check(cudaPeekAtLastError());
}

// Generic INT8 GatedResidual fallback kernels (any D % 8 == 0, any R) + prefill dequant helpers

template <int H>
__global__ __launch_bounds__(GR_THREADS_A)
void gr_dots_i8_kernel
(
    const float* __restrict__ streams,
    const int8_t* __restrict__ fn_i8,
    const float* __restrict__ fn_scale,
    float* __restrict__ dots,
    const int M,
    const int D
)
{
    const int r = blockIdx.y;
    const int j = blockIdx.x;
    const int D4 = D / 4;
    const float4* s4 = (const float4*) (streams + (size_t) r * H * D);

    __shared__ float red[H][GR_THREADS_A / 32];
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;

    #pragma unroll
    for (int h = 0; h < H; ++h)
    {
        float a = 0.0f;
        if (j < M)
        {
            const int2* f8 = (const int2*) (fn_i8 + ((size_t) j * H + h) * D);
            for (int c = threadIdx.x; c < D4 / 2; c += GR_THREADS_A)
            {
                const float4 s0 = s4[(size_t) h * D4 + 2 * c];
                const float4 s1 = s4[(size_t) h * D4 + 2 * c + 1];
                const int2 pk = f8[c];
                const uint32_t u0 = (uint32_t) pk.x;
                const uint32_t u1 = (uint32_t) pk.y;
                a = fmaf(s0.x, (float)(int8_t)(u0),       a);
                a = fmaf(s0.y, (float)(int8_t)(u0 >> 8),  a);
                a = fmaf(s0.z, (float)(int8_t)(u0 >> 16), a);
                a = fmaf(s0.w, (float)(int8_t)(u0 >> 24), a);
                a = fmaf(s1.x, (float)(int8_t)(u1),       a);
                a = fmaf(s1.y, (float)(int8_t)(u1 >> 8),  a);
                a = fmaf(s1.z, (float)(int8_t)(u1 >> 16), a);
                a = fmaf(s1.w, (float)(int8_t)(u1 >> 24), a);
            }
        }
        else
        {
            for (int c = threadIdx.x; c < D4; c += GR_THREADS_A)
            {
                const float4 s = s4[(size_t) h * D4 + c];
                a = fmaf(s.x, s.x, fmaf(s.y, s.y, fmaf(s.z, s.z, fmaf(s.w, s.w, a))));
            }
        }
        for (int offset = 16; offset > 0; offset >>= 1)
            a += __shfl_down_sync(EXL3_FULL_MASK, a, offset);
        if (lane == 0) red[h][warp] = a;
    }
    __syncthreads();
    if (threadIdx.x < H)
    {
        float v = 0.0f;
        #pragma unroll
        for (int w = 0; w < GR_THREADS_A / 32; ++w)
            v += red[threadIdx.x][w];
        if (j < M) v *= fn_scale[(size_t) j * H + threadIdx.x];
        dots[((size_t) r * (M + 1) + j) * H + threadIdx.x] = v;
    }
}

template <int H, bool HALF_OUT>
__global__ __launch_bounds__(NUM_THREADS)
void gr_finalize_i8_kernel
(
    const float* __restrict__ streams,
    const float* __restrict__ dots,
    const int8_t* __restrict__ upt_i8,
    const float* __restrict__ up_scale,
    const half* __restrict__ w,
    float* __restrict__ post,
    void* __restrict__ mixed,
    const int D,
    const int LR,
    const int chunk_cols,
    const float rms_eps
)
{
    const int r = blockIdx.y;
    const int M = LR + (post ? H : 0);
    const float* dr = dots + (size_t) r * (M + 1) * H;

    __shared__ float rmr_s[H];
    extern __shared__ float t_s[];
    if (threadIdx.x < H)
        rmr_s[threadIdx.x] = rsqrtf(dr[(size_t) M * H + threadIdx.x] / (float) D + rms_eps);
    __syncthreads();
    const float inv_h = 1.0f / (float) H;
    for (int i = threadIdx.x; i < LR; i += NUM_THREADS)
    {
        float v = 0.0f;
        #pragma unroll
        for (int h = 0; h < H; ++h)
            v = fmaf(rmr_s[h], dr[(size_t) i * H + h], v);
        v *= inv_h;
        t_s[i] = v * sigmoidf_(v);
    }
    if (post && blockIdx.x == 0 && threadIdx.x < H)
    {
        float v = 0.0f;
        #pragma unroll
        for (int h = 0; h < H; ++h)
            v = fmaf(rmr_s[h], dr[(size_t) (LR + threadIdx.x) * H + h], v);
        post[(size_t) r * H + threadIdx.x] = 2.0f * sigmoidf_(v * inv_h);
    }
    __syncthreads();

    const int c0 = blockIdx.x * chunk_cols;
    const int c1 = min(c0 + chunk_cols, D);
    const int D4 = D / 4;
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const float4* s4 = (const float4*) (streams + (size_t) r * H * D);
    for (int c = c0 / 4 + warp; c < c1 / 4; c += NUM_THREADS / 32)
    {
        float4 g[H];
        #pragma unroll
        for (int h = 0; h < H; ++h) g[h] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int i = lane; i < LR; i += 32)
        {
            const float ti = t_s[i];
            #pragma unroll
            for (int h = 0; h < H; ++h)
            {
                const uint32_t uw = (uint32_t) *(const int32_t*) (upt_i8 + ((((size_t) h * D4 + c) * LR + i) * 4));
                g[h].x = fmaf(ti, (float)(int8_t)(uw),       g[h].x);
                g[h].y = fmaf(ti, (float)(int8_t)(uw >> 8),  g[h].y);
                g[h].z = fmaf(ti, (float)(int8_t)(uw >> 16), g[h].z);
                g[h].w = fmaf(ti, (float)(int8_t)(uw >> 24), g[h].w);
            }
        }
        #pragma unroll
        for (int h = 0; h < H; ++h)
            for (int offset = 16; offset > 0; offset >>= 1)
            {
                g[h].x += __shfl_xor_sync(EXL3_FULL_MASK, g[h].x, offset);
                g[h].y += __shfl_xor_sync(EXL3_FULL_MASK, g[h].y, offset);
                g[h].z += __shfl_xor_sync(EXL3_FULL_MASK, g[h].z, offset);
                g[h].w += __shfl_xor_sync(EXL3_FULL_MASK, g[h].w, offset);
            }
        if (lane != 0) continue;
        float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int h = 0; h < H; ++h)
        {
            const float4 usc = ((const float4*) (up_scale + (size_t) h * D))[c];
            g[h].x *= usc.x; g[h].y *= usc.y; g[h].z *= usc.z; g[h].w *= usc.w;
            const float4 s = s4[(size_t) h * D4 + c];
            const half4 wq = *(const half4*) (w + (size_t) h * D + 4 * c);
            const float coef = rmr_s[h] * inv_h;
            o.x = fmaf(sigmoidf_(g[h].x) * coef * LOW_TO_FLOAT(wq.x),  s.x, o.x);
            o.y = fmaf(sigmoidf_(g[h].y) * coef * HIGH_TO_FLOAT(wq.x), s.y, o.y);
            o.z = fmaf(sigmoidf_(g[h].z) * coef * LOW_TO_FLOAT(wq.y),  s.z, o.z);
            o.w = fmaf(sigmoidf_(g[h].w) * coef * HIGH_TO_FLOAT(wq.y), s.w, o.w);
        }
        if (HALF_OUT)
        {
            half2* out2 = (half2*) ((half*) mixed + (size_t) r * D);
            out2[c * 2] = __floats2half2_rn(o.x, o.y);
            out2[c * 2 + 1] = __floats2half2_rn(o.z, o.w);
        }
        else
            ((float4*) ((float*) mixed + (size_t) r * D))[c] = o;
    }
}

void gr_mix_i8
(
    const at::Tensor& streams,
    const at::Tensor& fn_i8,
    const at::Tensor& fn_scale,
    const at::Tensor& upt_i8,
    const at::Tensor& up_scale,
    const at::Tensor& w,
    double rms_eps,
    at::Tensor dots,
    c10::optional<at::Tensor> post,
    at::Tensor mixed
)
{
    const at::cuda::OptionalCUDAGuard device_guard(streams.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(streams, kFloat);
    TORCH_CHECK_DTYPE(fn_i8, kChar);
    TORCH_CHECK_DTYPE(fn_scale, kFloat);
    TORCH_CHECK_DTYPE(upt_i8, kChar);
    TORCH_CHECK_DTYPE(up_scale, kFloat);
    TORCH_CHECK_DTYPE(w, kHalf);
    TORCH_CHECK_DTYPE(dots, kFloat);
    TORCH_CHECK(streams.is_contiguous() && fn_i8.is_contiguous() && fn_scale.is_contiguous() &&
                upt_i8.is_contiguous() && up_scale.is_contiguous() && w.is_contiguous() && dots.is_contiguous(),
                "gr_mix_i8: contiguous inputs required");

    int R = streams.size(0);
    int H = streams.size(1);
    int D = streams.size(2);
    int M = fn_i8.size(0);
    TORCH_CHECK(upt_i8.dim() == 4 && upt_i8.size(0) == H && upt_i8.size(1) == D / 4 && upt_i8.size(3) == 4,
                "gr_mix_i8: upt_i8 must be (H, D / 4, LR, 4)");
    int LR = upt_i8.size(2);
    TORCH_CHECK(H == 4, "gr_mix_i8: H = 4 only");
    TORCH_CHECK(D % 8 == 0, "gr_mix_i8: D must be a multiple of 8");
    TORCH_CHECK(M == LR + (post ? H : 0), "gr_mix_i8: fn rows must be LR (+ H with post)");
    TORCH_CHECK(fn_i8.size(1) == H * D && w.numel() == H * D, "gr_mix_i8: fn/w dims");
    TORCH_CHECK(fn_scale.numel() == (int64_t) M * H && up_scale.numel() == (int64_t) H * D, "gr_mix_i8: scale dims");
    TORCH_CHECK(dots.size(0) == R && dots.size(1) == M + 1 && dots.size(2) == H, "gr_mix_i8: dots shape");

    #ifdef __HIP_PLATFORM_AMD__
    if (gr3::launch_i8((const float*) streams.data_ptr(), (const int8_t*) fn_i8.data_ptr(),
                        (const float*) fn_scale.data_ptr(), (const int8_t*) upt_i8.data_ptr(),
                        (const float*) up_scale.data_ptr(), (const half*) w.data_ptr(),
                        (float*) dots.data_ptr(), post ? (float*) post.value().data_ptr() : nullptr,
                        mixed.data_ptr(), mixed.dtype() == at::kHalf, R, M, D, LR, (float) rms_eps, stream))
        return;
    #endif

    dim3 grid_a(M + 1, R);
    gr_dots_i8_kernel<4><<<grid_a, GR_THREADS_A, 0, stream>>>
    (
        (const float*) streams.data_ptr(),
        (const int8_t*) fn_i8.data_ptr(),
        (const float*) fn_scale.data_ptr(),
        (float*) dots.data_ptr(),
        M, D
    );
    cuda_check(cudaPeekAtLastError());

    const int gran = 4 * (NUM_THREADS / 32);
    int chunks_c = std::max(1, std::min((D + gran - 1) / gran, 512 / R));
    int chunk_cols = ((D / chunks_c + gran - 1) / gran) * gran;
    int n_chunks = (D + chunk_cols - 1) / chunk_cols;
    dim3 grid_c(n_chunks, R);
    int smem = LR * sizeof(float);
    float* post_p = post ? (float*) post.value().data_ptr() : nullptr;
    if (mixed.dtype() == at::kHalf)
    {
        gr_finalize_i8_kernel<4, true><<<grid_c, NUM_THREADS, smem, stream>>>
        (
            (const float*) streams.data_ptr(), (const float*) dots.data_ptr(),
            (const int8_t*) upt_i8.data_ptr(), (const float*) up_scale.data_ptr(),
            (const half*) w.data_ptr(), post_p, mixed.data_ptr(), D, LR, chunk_cols, (float) rms_eps
        );
    }
    else
    {
        gr_finalize_i8_kernel<4, false><<<grid_c, NUM_THREADS, smem, stream>>>
        (
            (const float*) streams.data_ptr(), (const float*) dots.data_ptr(),
            (const int8_t*) upt_i8.data_ptr(), (const float*) up_scale.data_ptr(),
            (const half*) w.data_ptr(), post_p, mixed.data_ptr(), D, LR, chunk_cols, (float) rms_eps
        );
    }
    cuda_check(cudaPeekAtLastError());
}

__global__ __launch_bounds__(256)
void gr_dequant_fn_kernel
(
    const int8_t* __restrict__ fn_i8,
    const float* __restrict__ fn_scale,
    half* __restrict__ fn_out,
    const int D4
)
{
    const int jh = blockIdx.y;
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= D4) return;
    const float sc = fn_scale[jh];
    const size_t base = (size_t) jh * D4 + c;
    const uint32_t uw = (uint32_t) ((const int32_t*) fn_i8)[base];
    uint2 out_u2;
    half2* hp = (half2*) &out_u2;
    hp[0] = __floats2half2_rn((float)(int8_t)(uw) * sc,       (float)(int8_t)(uw >> 8) * sc);
    hp[1] = __floats2half2_rn((float)(int8_t)(uw >> 16) * sc, (float)(int8_t)(uw >> 24) * sc);
    ((uint2*) fn_out)[base] = out_u2;
}

void gr_dequant_fn
(
    const at::Tensor& fn_i8,
    const at::Tensor& fn_scale,
    at::Tensor fn_out
)
{
    const at::cuda::OptionalCUDAGuard device_guard(fn_i8.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(fn_i8, kChar);
    TORCH_CHECK_DTYPE(fn_scale, kFloat);
    TORCH_CHECK_DTYPE(fn_out, kHalf);
    TORCH_CHECK(fn_i8.is_contiguous() && fn_scale.is_contiguous() && fn_out.is_contiguous(),
                "gr_dequant_fn: contiguous tensors required");
    int MH = fn_scale.numel();
    int64_t total = fn_i8.numel();
    TORCH_CHECK(fn_out.numel() == total && total % ((int64_t) MH * 4) == 0, "gr_dequant_fn: shape mismatch");
    int D4 = (int) (total / MH / 4);
    dim3 grid((D4 + 255) / 256, MH);
    gr_dequant_fn_kernel<<<grid, 256, 0, stream>>>
    (
        (const int8_t*) fn_i8.data_ptr(),
        (const float*) fn_scale.data_ptr(),
        (half*) fn_out.data_ptr(),
        D4
    );
    cuda_check(cudaPeekAtLastError());
}

__global__ __launch_bounds__(256)
void gr_dequant_up_kernel
(
    const int8_t* __restrict__ upt_i8,   // (H, D/4, LR, 4)
    const float* __restrict__ up_scale,  // (H, D)
    half* __restrict__ up_out,           // (H * D, LR)
    const int D4,
    const int LR
)
{
    const int c = blockIdx.x;
    const int h = blockIdx.y;
    const int D = D4 * 4;
    const float4 sc = ((const float4*) (up_scale + (size_t) h * D))[c];
    __shared__ half tile[4][256];
    const int q_warp = threadIdx.x >> 6;
    const int t = threadIdx.x & 63;
    const size_t hd_base = (size_t) h * D + 4 * c;
    const int8_t* src_base = upt_i8 + (((size_t) h * D4 + c) * LR) * 4;

    for (int r0 = 0; r0 < LR; r0 += 256)
    {
        const int r = r0 + threadIdx.x;
        if (r < LR)
        {
            const uint32_t uw = (uint32_t) *(const int32_t*) (src_base + (size_t) r * 4);
            tile[0][threadIdx.x] = __float2half((float)(int8_t)(uw)       * sc.x);
            tile[1][threadIdx.x] = __float2half((float)(int8_t)(uw >> 8)  * sc.y);
            tile[2][threadIdx.x] = __float2half((float)(int8_t)(uw >> 16) * sc.z);
            tile[3][threadIdx.x] = __float2half((float)(int8_t)(uw >> 24) * sc.w);
        }
        __syncthreads();
        const int n_valid = min(256, LR - r0);
        half* dst = up_out + (hd_base + q_warp) * LR + r0;
        for (int k = t; k < n_valid; k += 64)
            dst[k] = tile[q_warp][k];
        if (r0 + 256 < LR) __syncthreads();
    }
}

void gr_dequant_up
(
    const at::Tensor& upt_i8,
    const at::Tensor& up_scale,
    at::Tensor up_out
)
{
    const at::cuda::OptionalCUDAGuard device_guard(upt_i8.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(upt_i8, kChar);
    TORCH_CHECK_DTYPE(up_scale, kFloat);
    TORCH_CHECK_DTYPE(up_out, kHalf);
    TORCH_CHECK(upt_i8.is_contiguous() && up_scale.is_contiguous() && up_out.is_contiguous(),
                "gr_dequant_up: contiguous tensors required");
    TORCH_CHECK(upt_i8.dim() == 4 && upt_i8.size(3) == 4, "gr_dequant_up: upt_i8 shape");
    int H = upt_i8.size(0);
    int D4 = upt_i8.size(1);
    int LR = upt_i8.size(2);
    TORCH_CHECK(up_scale.numel() == (int64_t) H * D4 * 4, "gr_dequant_up: up_scale shape");
    TORCH_CHECK(up_out.size(0) == (int64_t) H * D4 * 4 && up_out.size(1) == LR, "gr_dequant_up: up_out shape");

    dim3 grid(D4, H);
    gr_dequant_up_kernel<<<grid, 256, 0, stream>>>
    (
        (const int8_t*) upt_i8.data_ptr(),
        (const float*) up_scale.data_ptr(),
        (half*) up_out.data_ptr(),
        D4, LR
    );
    cuda_check(cudaPeekAtLastError());
}
