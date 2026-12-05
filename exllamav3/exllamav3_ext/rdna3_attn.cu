#include <cuda_fp16.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <memory>
#include "util.h"
#include "util.cuh"
#include "triton_kernel.h"
#include "rdna3_attn.h"

// Flash-decoding split kernel for AMD RDNA3 (gfx11, wave32), a drop-in for the Triton
// _paged_attn_decode_split_kernel on the graphed decode/verify path (bc_attn.py): same launch
// arguments (plus Triton's two hidden scratch pointers), same program/split decomposition and
// the same partial_o / partial_ml layout, so the Triton combine kernel reduces its output.
//
// Per (kv head, split) block of 4 waves; each wave walks 32-token blocks of the split:
// - scores: lane <-> token. The lane reads its token's key row, fp16 or 8-bit (midpoint grid,
//   fp16 scale per 32 values, rotated domain); q rows are LDS broadcasts; v_dot2 per 32-group
// - online softmax with a wave-uniform running max per row
// - values: lane <-> dims (8 per lane at head_dim 256), p broadcast through LDS, fp32 FMAs
// - the four waves merge through LDS, then one partial per (row, split) is stored
//
// Scope: causal, no window / softcap / sinks, q_len <= 16, head_dim 128 or 256, cache fp16 or
// 8-bit for both K and V, softmax scale 1/sqrt(head_dim). Other configurations keep Triton.

#ifdef __HIP_PLATFORM_AMD__

namespace rdna3_attn {

constexpr int PAGE = 256;
constexpr int TB = 32;              // tokens per wave block

typedef _Float16 hv2 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float dot2(uint32_t a, uint32_t b, float c)
{
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(hv2, a), __builtin_bit_cast(hv2, b), c, false);
}

// Two unsigned bytes of w (selected by v_perm; bytes 4-7 of the pair are 0x64) as a half2 of (b - 128):
// 0x64bb is 1024 + b
__device__ __forceinline__ uint32_t bytes_to_h2c(uint32_t w, uint32_t sel)
{
    uint32_t h = __builtin_amdgcn_perm(0x64646464u, w, sel);
    half2 v = *reinterpret_cast<half2*>(&h);
    v = __hsub2(v, __float2half2_rn(1152.0f));
    return *reinterpret_cast<uint32_t*>(&v);
}

__device__ __forceinline__ float wave_max(float v)
{
    #pragma unroll
    for (int i = 16; i > 0; i >>= 1) v = fmaxf(v, __shfl_xor(v, i));
    return v;
}

__device__ __forceinline__ float wave_sum(float v)
{
    #pragma unroll
    for (int i = 16; i > 0; i >>= 1) v += __shfl_xor(v, i);
    return v;
}

}  // namespace rdna3_attn

// Block layout: QL == 1 (decode): TG = 4 waves split the tokens, each computes all GROUP rows,
// merged through LDS. QL > 1 (draft verification): one wave per query position (GROUP rows each)
// over all tokens of the split, no merge; the program for h_block 0 of each kv head computes every
// row and stores the partials of all its h_blocks, the other h_block programs exit (K/V read once)
template <int QL> struct AttnGeom
{
    static constexpr int TG = QL == 1 ? 4 : 1;       // token groups (waves) per row group
    static constexpr int RG = QL;                    // row groups (waves): one per query position
    static constexpr int WAVES = TG * RG;
};

template <int QC, int HD, int QL, int NKV, int GROUP>
__global__ __launch_bounds__(AttnGeom<QL>::WAVES * 32)
void rdna3_attn_decode_split_kernel
(
    const half* __restrict__ q,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const int* __restrict__ block_table,
    const int* __restrict__ cache_seqlens,
    half* __restrict__ out,
    float* __restrict__ partial_o,
    float* __restrict__ partial_ml,
    const half* __restrict__ k_scales,
    const half* __restrict__ v_scales,
    const half* __restrict__ h32,
    int split_len,
    int num_pages_per_seq,
    int num_splits,
    const float* __restrict__ sinks,
    void* scratch0,
    void* scratch1
)
{
    using namespace rdna3_attn;
    constexpr int TG = AttnGeom<QL>::TG;
    constexpr int WAVES = AttnGeom<QL>::WAVES;
    constexpr int NTH = WAVES * 32;
    constexpr int BM = QL <= 1 ? 1 : QL <= 2 ? 2 : QL <= 4 ? 4 : QL <= 8 ? 8 : 16;
    constexpr int BH = 16 / BM;
    constexpr int BLOCK_ROWS = BM * BH;                      // 16, partial layout rows
    constexpr int RW = GROUP;                                // rows per wave (one query position)
    constexpr int NROWS = QL * GROUP;                        // rows of this kv head, query-major
    constexpr int G = HD / 32;                               // 32-value groups per head
    constexpr int DPL = HD / 32;                             // value dims per lane
    constexpr int NQH = NKV * GROUP;
    constexpr int H_BLOCKS = (GROUP + BH - 1) / BH;

    __shared__ uint32_t qs[NROWS][HD / 2];       // q rows as half2 (rotated for 8-bit keys)
    __shared__ float qsum[NROWS][G];             // per-group sums of qs (midpoint correction)
    __shared__ float pbuf[WAVES][TB][RW];        // softmax weights of the current block
    __shared__ float accm[TG > 1 ? RW : 1][TG > 1 ? HD : 1];    // cross-wave merge (decode)
    __shared__ float mw[WAVES][RW], lw[WAVES][RW];

    const int pid = blockIdx.x;
    const int split = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int h_block = pid % H_BLOCKS;
    if (h_block != 0) return;
    const int bh = pid / H_BLOCKS;
    const int batch = bh / NKV;
    const int kvh = bh % NKV;

    const int total_k_len = cache_seqlens[batch] + QL;
    const int n_start = split * split_len;
    const int n_end = min(n_start + split_len, total_k_len);

    // Stage q: one thread per (row, 32-group); 32-point Hadamard for rotated (8-bit) keys
    for (int task = threadIdx.x; task < NROWS * G; task += NTH)
    {
        const int gr = task / G, g = task % G;
        const int qi = gr / GROUP, hl = gr % GROUP;
        float x[32];
        const half* qp = q + ((size_t) (batch * QL + qi) * NQH + kvh * GROUP + hl) * HD + g * 32;
        #pragma unroll
        for (int i = 0; i < 32; ++i) x[i] = __half2float(qp[i]);
        if constexpr (QC > 0)
        {
            #pragma unroll
            for (int h = 1; h < 32; h <<= 1)
                #pragma unroll
                for (int i = 0; i < 32; ++i)
                    if (!(i & h)) { float a = x[i], b = x[i + h]; x[i] = a + b; x[i + h] = a - b; }
            #pragma unroll
            for (int i = 0; i < 32; ++i) x[i] *= 0.17677669529663687f;
        }
        float s = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i)
        {
            half2 v = __floats2half2_rn(x[2 * i], x[2 * i + 1]);
            s += __low2float(v) + __high2float(v);
            qs[gr][g * 16 + i] = *reinterpret_cast<uint32_t*>(&v);
        }
        qsum[gr][g] = s;
    }
    __syncthreads();

    const float sm_scale = QC > 0 ? rsqrtf((float) HD) / 128.0f : rsqrtf((float) HD);

    const int rg = warp / TG;                      // row group = query position
    const int tg = warp % TG;                      // token group
    const int row0 = rg * RW;
    const int q_abs = total_k_len - QL + rg;       // causal bound of this wave's rows

    float m[RW], l[RW], acc[RW][DPL], psum[RW];
    #pragma unroll
    for (int r = 0; r < RW; ++r)
    {
        m[r] = -INFINITY; l[r] = 0.0f; psum[r] = 0.0f;
        #pragma unroll
        for (int j = 0; j < DPL; ++j) acc[r][j] = 0.0f;
    }

    const size_t row_elems = (size_t) NKV * HD;      // per token row: all kv heads
    const int* bt = block_table + (size_t) batch * num_pages_per_seq;
    const int t_last = min(n_end, q_abs + 1);        // causal: no keys past this wave's position

    for (int b0 = n_start + tg * TB; b0 < t_last; b0 += TG * TB)
    {
        const int t = b0 + lane;
        const bool tvalid = t < t_last;
        const int tc = tvalid ? t : t_last - 1;
        const int tok_row = bt[tc / PAGE] * PAGE + (tc % PAGE);
        const size_t kbase = (size_t) tok_row * row_elems + (size_t) kvh * HD;

        // Scores for this lane's token
        float s[RW];
        #pragma unroll
        for (int r = 0; r < RW; ++r) s[r] = 0.0f;

        #pragma unroll 1
        for (int g = 0; g < G; ++g)
        {
            uint32_t kw[16];
            float gs = 1.0f;
            if constexpr (QC > 0)
            {
                const uint4* kp = (const uint4*) ((const uint8_t*) k_cache + kbase + g * 32);
                uint4 a = kp[0], b = kp[1];
                uint32_t w8[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
                #pragma unroll
                for (int i = 0; i < 8; ++i)
                {
                    kw[2 * i] = rdna3_attn::bytes_to_h2c(w8[i], 0x04010400u);
                    kw[2 * i + 1] = rdna3_attn::bytes_to_h2c(w8[i], 0x04030402u);
                }
                gs = __half2float(k_scales[(size_t) tok_row * (NKV * G) + kvh * G + g]);
            }
            else
            {
                const uint4* kp = (const uint4*) ((const half*) k_cache + kbase + g * 32);
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                {
                    uint4 v = kp[i];
                    kw[4 * i] = v.x; kw[4 * i + 1] = v.y; kw[4 * i + 2] = v.z; kw[4 * i + 3] = v.w;
                }
            }
            #pragma unroll
            for (int r = 0; r < RW; ++r)
            {
                const uint4* qp = (const uint4*) &qs[row0 + r][g * 16];
                float d = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                {
                    uint4 qv = qp[i];
                    d = rdna3_attn::dot2(kw[4 * i], qv.x, d);
                    d = rdna3_attn::dot2(kw[4 * i + 1], qv.y, d);
                    d = rdna3_attn::dot2(kw[4 * i + 2], qv.z, d);
                    d = rdna3_attn::dot2(kw[4 * i + 3], qv.w, d);
                }
                if constexpr (QC > 0) d = (d + 0.5f * qsum[row0 + r][g]) * gs;   // (b - 128) + 0.5 = b - 127.5
                s[r] += d;
            }
        }

        // Online softmax, wave-uniform running max per row
        #pragma unroll
        for (int r = 0; r < RW; ++r)
        {
            const float sc = tvalid ? s[r] * sm_scale : -INFINITY;
            const float m_new = fmaxf(m[r], rdna3_attn::wave_max(sc));
            const float alpha = m[r] == -INFINITY ? 0.0f : __expf(m[r] - m_new);
            const float p = tvalid ? __expf(sc - m_new) : 0.0f;
            l[r] = l[r] * alpha + p;
            psum[r] *= alpha;
            #pragma unroll
            for (int j = 0; j < DPL; ++j) acc[r][j] *= alpha;
            m[r] = m_new;
            pbuf[warp][lane][r] = p;
        }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
        __builtin_amdgcn_wave_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");

        // Values: lane <-> dims
        const int nt = min(TB, t_last - b0);
        for (int tt = 0; tt < nt; ++tt)
        {
            const int vrow = __shfl(tok_row, tt);
            const size_t vbase = (size_t) vrow * row_elems + (size_t) kvh * HD + lane * DPL;
            float vf[DPL];
            float vs = 1.0f;
            if constexpr (QC > 0)
            {
                const uint8_t* vp = (const uint8_t*) v_cache + vbase;
                #pragma unroll
                for (int j = 0; j < DPL; j += 4)
                {
                    uint32_t w = *(const uint32_t*) (vp + j);
                    vf[j] = (float) ((w >> 0) & 0xffu);
                    vf[j + 1] = (float) ((w >> 8) & 0xffu);
                    vf[j + 2] = (float) ((w >> 16) & 0xffu);
                    vf[j + 3] = (float) ((w >> 24) & 0xffu);
                }
                vs = __half2float(v_scales[(size_t) vrow * (NKV * G) + kvh * G + (lane * DPL) / 32]) * (1.0f / 128.0f);
            }
            else
            {
                const half2* vp = (const half2*) ((const half*) v_cache + vbase);
                #pragma unroll
                for (int j = 0; j < DPL / 2; ++j)
                {
                    half2 v = vp[j];
                    vf[2 * j] = __low2float(v);
                    vf[2 * j + 1] = __high2float(v);
                }
            }
            #pragma unroll
            for (int r = 0; r < RW; ++r)
            {
                const float pp = pbuf[warp][tt][r] * vs;
                psum[r] += pp;
                #pragma unroll
                for (int j = 0; j < DPL; ++j) acc[r][j] = fmaf(pp, vf[j], acc[r][j]);
            }
        }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
        __builtin_amdgcn_wave_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
    }

    #pragma unroll
    for (int r = 0; r < RW; ++r)
    {
        l[r] = rdna3_attn::wave_sum(l[r]);
        if constexpr (QC > 0)
        {
            #pragma unroll
            for (int j = 0; j < DPL; ++j) acc[r][j] -= 127.5f * psum[r];
        }
    }

    // Row (qi, hl) -> partial slot of its h_block program: r16 = (hl % BH) * BM + qi
    auto slot = [&] (int qi, int hl, float*& po, float*& pm)
    {
        const int hb = hl / BH;
        const int r16 = (hl % BH) * BM + qi;
        const size_t pbase = ((size_t) (bh * H_BLOCKS + hb) * num_splits + split);
        po = partial_o + (pbase * BLOCK_ROWS + r16) * HD;
        pm = partial_ml + (pbase * BLOCK_ROWS + r16) * 2;
    };

    if constexpr (TG == 1)
    {
        if (split >= num_splits) return;
        #pragma unroll
        for (int r = 0; r < RW; ++r)
        {
            float* po; float* pm;
            slot(rg, r, po, pm);
            #pragma unroll
            for (int j = 0; j < DPL; ++j) po[lane * DPL + j] = acc[r][j];
            if (lane == 0) { pm[0] = m[r]; pm[1] = l[r]; }
        }
        // Padded / out-of-group rows of the partial tiles are never read back into valid outputs
    }
    else
    {
        // Merge the token-group waves through LDS in fixed wave order (w = 0 .. TG - 1)
        // for bitwise-reproducible FP32 accumulation without LDS atomicAdd contention
        #pragma unroll
        for (int r = 0; r < RW; ++r)
            if (lane == 0) { mw[warp][r] = m[r]; lw[warp][r] = l[r]; }
        __syncthreads();
        #pragma unroll
        for (int w = 0; w < TG; ++w)
        {
            if (warp == w)
            {
                #pragma unroll
                for (int r = 0; r < RW; ++r)
                {
                    float mt = -INFINITY;
                    #pragma unroll
                    for (int ww = 0; ww < TG; ++ww) mt = fmaxf(mt, mw[ww][r]);
                    const float f = m[r] == -INFINITY ? 0.0f : __expf(m[r] - mt);
                    #pragma unroll
                    for (int j = 0; j < DPL; ++j)
                    {
                        const float val = acc[r][j] * f;
                        if (w == 0) accm[r][lane * DPL + j] = val;
                        else        accm[r][lane * DPL + j] += val;
                    }
                }
            }
            __syncthreads();
        }
        if (split >= num_splits) return;
        for (int i = threadIdx.x; i < BLOCK_ROWS * HD; i += NTH)
        {
            const int r16 = i / HD;            // QL == 1: r16 = head within h_block 0
            float* po = partial_o + ((size_t) (bh * H_BLOCKS) * num_splits + split) * BLOCK_ROWS * HD;
            po[i] = r16 < RW ? accm[r16][i % HD] : 0.0f;
        }
        if (threadIdx.x < BLOCK_ROWS)
        {
            const int r = threadIdx.x;
            float mt = -INFINITY, lt = 0.0f;
            if (r < RW)
            {
                #pragma unroll
                for (int w = 0; w < TG; ++w) mt = fmaxf(mt, mw[w][r]);
                #pragma unroll
                for (int w = 0; w < TG; ++w)
                    if (mw[w][r] != -INFINITY) lt += lw[w][r] * __expf(mw[w][r] - mt);
            }
            float* pm = partial_ml + ((size_t) (bh * H_BLOCKS) * num_splits + split) * BLOCK_ROWS * 2;
            pm[r * 2] = mt;
            pm[r * 2 + 1] = lt;
        }
    }
}

// Verification (2 <= q_len <= 8), 8-bit cache: K/V tiles of TB tokens are staged in LDS once per
// program (register prefetch of the next tile overlaps the compute of the current one); one wave
// per query position computes its GROUP rows from LDS. Same partial layout as above
template <int HD, int QL, int NKV, int GROUP>
__global__ __launch_bounds__(QL * 32)
void rdna3_attn_verify_q8_kernel
(
    const half* __restrict__ q,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const int* __restrict__ block_table,
    const int* __restrict__ cache_seqlens,
    half* __restrict__ out,
    float* __restrict__ partial_o,
    float* __restrict__ partial_ml,
    const half* __restrict__ k_scales,
    const half* __restrict__ v_scales,
    const half* __restrict__ h32,
    int split_len,
    int num_pages_per_seq,
    int num_splits,
    const float* __restrict__ sinks,
    void* scratch0,
    void* scratch1
)
{
    using namespace rdna3_attn;
    constexpr int NTH = QL * 32;
    constexpr int BM = QL <= 2 ? 2 : QL <= 4 ? 4 : 8;
    constexpr int BH = 16 / BM;
    constexpr int BLOCK_ROWS = BM * BH;
    constexpr int RW = GROUP;
    constexpr int NROWS = QL * GROUP;
    constexpr int G = HD / 32;
    constexpr int DPL = HD / 32;
    constexpr int NQH = NKV * GROUP;
    constexpr int H_BLOCKS = (GROUP + BH - 1) / BH;
    constexpr int KROW = HD / 4 + 4;              // padded key row, words: conflict-free lane <-> token reads
    constexpr int VROW = HD / 4;
    constexpr int CPR = HD / 16;                  // 16-byte chunks per row
    constexpr int NCHUNK = 2 * TB * CPR;          // K and V
    constexpr int NSC = 2 * TB * G;               // K and V scales (halves)
    constexpr int PER_T = (NCHUNK + NTH - 1) / NTH;
    constexpr int PER_S = (NSC + NTH - 1) / NTH;

    __shared__ uint32_t qs[NROWS][HD / 2];
    __shared__ float qsum[NROWS][G];
    __shared__ uint32_t kt[TB][KROW];
    __shared__ uint32_t vt[TB][VROW];
    __shared__ half sct[2][TB][G];
    __shared__ int trow[TB];
    __shared__ float pbuf[QL][TB][RW];

    const int pid = blockIdx.x;
    const int split = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int h_block = pid % H_BLOCKS;
    if (h_block != 0) return;
    const int bh = pid / H_BLOCKS;
    const int batch = bh / NKV;
    const int kvh = bh % NKV;

    const int total_k_len = cache_seqlens[batch] + QL;
    const int n_start = split * split_len;
    const int n_end = min(n_start + split_len, total_k_len);

    for (int task = threadIdx.x; task < NROWS * G; task += NTH)
    {
        const int gr = task / G, g = task % G;
        const int qi = gr / GROUP, hl = gr % GROUP;
        float x[32];
        const half* qp = q + ((size_t) (batch * QL + qi) * NQH + kvh * GROUP + hl) * HD + g * 32;
        #pragma unroll
        for (int i = 0; i < 32; ++i) x[i] = __half2float(qp[i]);
        #pragma unroll
        for (int h = 1; h < 32; h <<= 1)
            #pragma unroll
            for (int i = 0; i < 32; ++i)
                if (!(i & h)) { float a = x[i], b = x[i + h]; x[i] = a + b; x[i + h] = a - b; }
        float sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i)
        {
            half2 v = __floats2half2_rn(x[2 * i] * 0.17677669529663687f, x[2 * i + 1] * 0.17677669529663687f);
            sq += __low2float(v) + __high2float(v);
            qs[gr][g * 16 + i] = *reinterpret_cast<uint32_t*>(&v);
        }
        qsum[gr][g] = sq;
    }

    const float sm_scale = rsqrtf((float) HD) / 128.0f;
    const int row0 = warp * RW;
    const int q_abs = total_k_len - QL + warp;

    float m[RW], l[RW], acc[RW][DPL], psum[RW];
    #pragma unroll
    for (int r = 0; r < RW; ++r)
    {
        m[r] = -INFINITY; l[r] = 0.0f; psum[r] = 0.0f;
        #pragma unroll
        for (int j = 0; j < DPL; ++j) acc[r][j] = 0.0f;
    }

    const size_t row_elems = (size_t) NKV * HD;
    const int* bt = block_table + (size_t) batch * num_pages_per_seq;
    const uint8_t* kc = (const uint8_t*) k_cache;
    const uint8_t* vc = (const uint8_t*) v_cache;

    // Register prefetch of one tile: 16-byte K/V chunks and scale halves
    uint4 pr[PER_T];
    half ps[PER_S];
    auto fetch = [&] (int tb)
    {
        #pragma unroll
        for (int i = 0; i < PER_T; ++i)
        {
            const int c = threadIdx.x + i * NTH;
            if (c < NCHUNK)
            {
                const int isv = c / (TB * CPR);
                const int cc = c % (TB * CPR);
                const int tk = cc / CPR, ch = cc % CPR;
                const int t = min(tb + tk, n_end - 1);
                const int tr = bt[t / PAGE] * PAGE + (t % PAGE);
                const uint8_t* src = (isv ? vc : kc) + ((size_t) tr * row_elems + (size_t) kvh * HD) + ch * 16;
                pr[i] = *(const uint4*) src;
            }
        }
        #pragma unroll
        for (int i = 0; i < PER_S; ++i)
        {
            const int c = threadIdx.x + i * NTH;
            if (c < NSC)
            {
                const int isv = c / (TB * G);
                const int cc = c % (TB * G);
                const int tk = cc / G, g = cc % G;
                const int t = min(tb + tk, n_end - 1);
                const int tr = bt[t / PAGE] * PAGE + (t % PAGE);
                ps[i] = (isv ? v_scales : k_scales)[(size_t) tr * (NKV * G) + kvh * G + g];
            }
        }
    };
    auto commit = [&] ()
    {
        #pragma unroll
        for (int i = 0; i < PER_T; ++i)
        {
            const int c = threadIdx.x + i * NTH;
            if (c < NCHUNK)
            {
                const int isv = c / (TB * CPR);
                const int cc = c % (TB * CPR);
                const int tk = cc / CPR, ch = cc % CPR;
                uint32_t* dst = isv ? &vt[tk][ch * 4] : &kt[tk][ch * 4];
                *(uint4*) dst = pr[i];
            }
        }
        #pragma unroll
        for (int i = 0; i < PER_S; ++i)
        {
            const int c = threadIdx.x + i * NTH;
            if (c < NSC)
            {
                const int isv = c / (TB * G);
                const int cc = c % (TB * G);
                sct[isv][cc / G][cc % G] = ps[i];
            }
        }
    };

    if (n_start < n_end) fetch(n_start);
    for (int tb = n_start; tb < n_end; tb += TB)
    {
        __syncthreads();              // previous tile consumed (and q staged, first pass)
        commit();
        __syncthreads();
        if (tb + TB < n_end) fetch(tb + TB);

        const int t = tb + lane;
        const bool tvalid = t < n_end && t <= q_abs;
        const int nt = max(0, min(min(TB, n_end - tb), q_abs + 1 - tb));
        if (nt == 0) continue;        // wave-uniform: this wave's rows see none of the tile

        float s[RW];
        #pragma unroll
        for (int r = 0; r < RW; ++r) s[r] = 0.0f;
        #pragma unroll 2
        for (int g = 0; g < G; ++g)
        {
            const uint4 a = *(const uint4*) &kt[lane][g * 8];
            const uint4 b = *(const uint4*) &kt[lane][g * 8 + 4];
            const uint32_t w8[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
            uint32_t kw[16];
            #pragma unroll
            for (int i = 0; i < 8; ++i)
            {
                kw[2 * i] = rdna3_attn::bytes_to_h2c(w8[i], 0x04010400u);
                kw[2 * i + 1] = rdna3_attn::bytes_to_h2c(w8[i], 0x04030402u);
            }
            const float gs = __half2float(sct[0][lane][g]);
            #pragma unroll
            for (int r = 0; r < RW; ++r)
            {
                const uint4* qp = (const uint4*) &qs[row0 + r][g * 16];
                float d = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                {
                    uint4 qv = qp[i];
                    d = rdna3_attn::dot2(kw[4 * i], qv.x, d);
                    d = rdna3_attn::dot2(kw[4 * i + 1], qv.y, d);
                    d = rdna3_attn::dot2(kw[4 * i + 2], qv.z, d);
                    d = rdna3_attn::dot2(kw[4 * i + 3], qv.w, d);
                }
                s[r] += (d + 0.5f * qsum[row0 + r][g]) * gs;
            }
        }

        #pragma unroll
        for (int r = 0; r < RW; ++r)
        {
            const float sc = tvalid ? s[r] * sm_scale : -INFINITY;
            const float m_new = fmaxf(m[r], rdna3_attn::wave_max(sc));
            const float alpha = m[r] == -INFINITY ? 0.0f : __expf(m[r] - m_new);
            const float p = tvalid ? __expf(sc - m_new) : 0.0f;
            l[r] = l[r] * alpha + p;
            psum[r] *= alpha;
            #pragma unroll
            for (int j = 0; j < DPL; ++j) acc[r][j] *= alpha;
            m[r] = m_new;
            pbuf[warp][lane][r] = p;
        }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
        __builtin_amdgcn_wave_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");

        #pragma unroll 4
        for (int tt = 0; tt < nt; ++tt)
        {
            float vf[DPL];
            #pragma unroll
            for (int j = 0; j < DPL; j += 4)
            {
                const uint32_t w = vt[tt][(lane * DPL + j) / 4];
                vf[j] = (float) (w & 0xffu);
                vf[j + 1] = (float) ((w >> 8) & 0xffu);
                vf[j + 2] = (float) ((w >> 16) & 0xffu);
                vf[j + 3] = (float) ((w >> 24) & 0xffu);
            }
            const float vs = __half2float(sct[1][tt][(lane * DPL) / 32]) * (1.0f / 128.0f);
            #pragma unroll
            for (int r = 0; r < RW; ++r)
            {
                const float pp = pbuf[warp][tt][r] * vs;
                psum[r] += pp;
                #pragma unroll
                for (int j = 0; j < DPL; ++j) acc[r][j] = fmaf(pp, vf[j], acc[r][j]);
            }
        }
    }

    if (split >= num_splits) return;
    #pragma unroll
    for (int r = 0; r < RW; ++r)
    {
        const float lt = rdna3_attn::wave_sum(l[r]);
        const int hb = r / BH;
        const int r16 = (r % BH) * BM + warp;
        const size_t pbase = ((size_t) (bh * H_BLOCKS + hb) * num_splits + split);
        float* po = partial_o + (pbase * BLOCK_ROWS + r16) * HD;
        #pragma unroll
        for (int j = 0; j < DPL; ++j) po[lane * DPL + j] = acc[r][j] - 127.5f * psum[r];
        if (lane == 0)
        {
            partial_ml[(pbase * BLOCK_ROWS + r16) * 2] = m[r];
            partial_ml[(pbase * BLOCK_ROWS + r16) * 2 + 1] = lt;
        }
    }
}

// Verification (2 <= q_len <= 8), 8-bit cache, matrix cores: S = Q K^T and O += P V as
// v_wmma_f32_16x16x16_f16 tiles. Rows (q_len x GROUP, query-major) pad to 16-row tiles; K/V tiles
// of TB tokens are staged in LDS (V transposed by 4-dim words so a WMMA B fragment is 4 contiguous
// reads), with a register prefetch of the next tile
typedef _Float16 v16h __attribute__((ext_vector_type(16)));
typedef float v8f __attribute__((ext_vector_type(8)));

template <int HD, int QL, int NKV, int GROUP>
__global__ __launch_bounds__(256)
void rdna3_attn_verify_wmma_kernel
(
    const half* __restrict__ q,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const int* __restrict__ block_table,
    const int* __restrict__ cache_seqlens,
    half* __restrict__ out,
    float* __restrict__ partial_o,
    float* __restrict__ partial_ml,
    const half* __restrict__ k_scales,
    const half* __restrict__ v_scales,
    const half* __restrict__ h32,
    int split_len,
    int num_pages_per_seq,
    int num_splits,
    const float* __restrict__ sinks,
    void* scratch0,
    void* scratch1
)
{
    using namespace rdna3_attn;
    constexpr int NTH = 256;
    constexpr int W = 8;
    constexpr int BM = QL <= 2 ? 2 : QL <= 4 ? 4 : 8;
    constexpr int BH = 16 / BM;
    constexpr int BLOCK_ROWS = BM * BH;
    constexpr int NR = QL * GROUP;
    constexpr int RT = (NR + 15) / 16;              // 16-row tiles
    constexpr int NRP = RT * 16;
    constexpr int G = HD / 32;
    constexpr int KS = HD / 16;                     // k-steps over dims
    constexpr int DT = HD / 16;                     // 16-wide dim tiles
    constexpr int DTW = DT / W;                     // dim tiles per wave (PV)
    constexpr int NQH = NKV * GROUP;
    constexpr int H_BLOCKS = (GROUP + BH - 1) / BH;
    constexpr int QSTR = HD + 8;                    // q row stride (halves), conflict-free fragment reads
    constexpr int KSTR = HD + 16;                   // key row stride (bytes)
    constexpr int VSTR = TB + 4;                    // transposed value row stride (words)
    constexpr int PSTR = TB + 8;                    // p row stride (halves)
    constexpr int CPR = HD / 16;
    constexpr int NCHUNK = 2 * TB * CPR;
    constexpr int NSC = 2 * TB * G;
    constexpr int PER_T = (NCHUNK + NTH - 1) / NTH;
    constexpr int PER_S = (NSC + NTH - 1) / NTH;
    static_assert(RT * 2 <= W && DT % W == 0, "tile decomposition");

    __shared__ __attribute__((aligned(16))) _Float16 qh[NRP][QSTR];
    __shared__ float qsum[NRP][G];
    __shared__ __attribute__((aligned(16))) uint8_t kt[TB][KSTR];
    __shared__ __attribute__((aligned(16))) uint32_t vtt[HD / 4][VSTR];
    __shared__ half ksc[TB][G];
    __shared__ __attribute__((aligned(16))) half vsc[G][TB];
    __shared__ float sbuf[NRP][TB];
    __shared__ __attribute__((aligned(16))) _Float16 pbuf[NRP][PSTR];
    __shared__ float mrow[NRP], lrow[NRP], arow[NRP];

    const int pid = blockIdx.x;
    const int split = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;

    const int h_block = pid % H_BLOCKS;
    if (h_block != 0) return;
    const int bh = pid / H_BLOCKS;
    const int batch = bh / NKV;
    const int kvh = bh % NKV;

    const int total_k_len = cache_seqlens[batch] + QL;
    const int n_start = split * split_len;
    const int n_end = min(n_start + split_len, total_k_len);

    // Stage q (rotated, fp16) and per-group sums; zero padding rows
    for (int task = threadIdx.x; task < NRP * G; task += NTH)
    {
        const int gr = task / G, g = task % G;
        float x[32];
        if (gr < NR)
        {
            const int qi = gr / GROUP, hl = gr % GROUP;
            const half* qp = q + ((size_t) (batch * QL + qi) * NQH + kvh * GROUP + hl) * HD + g * 32;
            #pragma unroll
            for (int i = 0; i < 32; ++i) x[i] = __half2float(qp[i]);
            #pragma unroll
            for (int h = 1; h < 32; h <<= 1)
                #pragma unroll
                for (int i = 0; i < 32; ++i)
                    if (!(i & h)) { float a = x[i], b = x[i + h]; x[i] = a + b; x[i + h] = a - b; }
        }
        else
        {
            #pragma unroll
            for (int i = 0; i < 32; ++i) x[i] = 0.0f;
        }
        float sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; ++i)
        {
            const _Float16 v = (_Float16) (x[i] * 0.17677669529663687f);
            sq += (float) v;
            qh[gr][g * 32 + i] = v;
        }
        qsum[gr][g] = sq;
    }
    for (int r = threadIdx.x; r < NRP; r += NTH) { mrow[r] = -INFINITY; lrow[r] = 0.0f; }

    const float sm_scale = rsqrtf((float) HD) / 128.0f;
    const size_t row_elems = (size_t) NKV * HD;
    const int* bt = block_table + (size_t) batch * num_pages_per_seq;
    const uint8_t* kc = (const uint8_t*) k_cache;
    const uint8_t* vc = (const uint8_t*) v_cache;

    uint4 pr[PER_T];
    half ps[PER_S];
    auto fetch = [&] (int tb)
    {
        #pragma unroll
        for (int i = 0; i < PER_T; ++i)
        {
            const int c = threadIdx.x + i * NTH;
            if (c < NCHUNK)
            {
                const int isv = c / (TB * CPR);
                const int cc = c % (TB * CPR);
                const int tk = cc / CPR, ch = cc % CPR;
                const int t = min(tb + tk, n_end - 1);
                const int tr = bt[t / PAGE] * PAGE + (t % PAGE);
                pr[i] = *(const uint4*) ((isv ? vc : kc) + ((size_t) tr * row_elems + (size_t) kvh * HD) + ch * 16);
            }
        }
        #pragma unroll
        for (int i = 0; i < PER_S; ++i)
        {
            const int c = threadIdx.x + i * NTH;
            if (c < NSC)
            {
                const int isv = c / (TB * G);
                const int cc = c % (TB * G);
                const int tk = cc / G, g = cc % G;
                const int t = min(tb + tk, n_end - 1);
                const int tr = bt[t / PAGE] * PAGE + (t % PAGE);
                ps[i] = (isv ? v_scales : k_scales)[(size_t) tr * (NKV * G) + kvh * G + g];
            }
        }
    };
    auto commit = [&] ()
    {
        #pragma unroll
        for (int i = 0; i < PER_T; ++i)
        {
            const int c = threadIdx.x + i * NTH;
            if (c < NCHUNK)
            {
                const int isv = c / (TB * CPR);
                const int cc = c % (TB * CPR);
                const int tk = cc / CPR, ch = cc % CPR;
                if (isv)
                {
                    vtt[ch * 4 + 0][tk] = pr[i].x;
                    vtt[ch * 4 + 1][tk] = pr[i].y;
                    vtt[ch * 4 + 2][tk] = pr[i].z;
                    vtt[ch * 4 + 3][tk] = pr[i].w;
                }
                else *(uint4*) &kt[tk][ch * 16] = pr[i];
            }
        }
        #pragma unroll
        for (int i = 0; i < PER_S; ++i)
        {
            const int c = threadIdx.x + i * NTH;
            if (c < NSC)
            {
                const int isv = c / (TB * G);
                const int cc = c % (TB * G);
                const int tk = cc / G, g = cc % G;
                if (isv) vsc[g][tk] = ps[i]; else ksc[tk][g] = ps[i];
            }
        }
    };

    // Output accumulators: this wave's dim tiles for every row tile, D layout
    v8f oacc[RT][DTW];
    #pragma unroll
    for (int rt = 0; rt < RT; ++rt)
        #pragma unroll
        for (int k = 0; k < DTW; ++k)
            #pragma unroll
            for (int v = 0; v < 8; ++v) oacc[rt][k][v] = 0.0f;

    if (n_start < n_end) fetch(n_start);
    for (int tb = n_start; tb < n_end; tb += TB)
    {
        __syncthreads();
        commit();
        __syncthreads();
        if (tb + TB < n_end) fetch(tb + TB);

        // Scores: wave (rt, tt) computes a 16 x 16 tile of S
        if (warp < RT * 2)
        {
            const int rt = warp >> 1, tt = warp & 1;
            const int tcol = tt * 16 + l16;
            v8f sacc;
            #pragma unroll
            for (int v = 0; v < 8; ++v) sacc[v] = 0.0f;
            #pragma unroll 2
            for (int g = 0; g < G; ++g)
            {
                v8f c;
                #pragma unroll
                for (int v = 0; v < 8; ++v) c[v] = 0.0f;
                #pragma unroll
                for (int h = 0; h < 2; ++h)
                {
                    const int ks = g * 2 + h;
                    v16h a = *(const v16h*) &qh[rt * 16 + l16][ks * 16];
                    const uint4 kb = *(const uint4*) &kt[tcol][ks * 16];
                    const uint32_t w4[4] = {kb.x, kb.y, kb.z, kb.w};
                    uint32_t bw[8];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                    {
                        bw[2 * i] = rdna3_attn::bytes_to_h2c(w4[i], 0x04010400u);
                        bw[2 * i + 1] = rdna3_attn::bytes_to_h2c(w4[i], 0x04030402u);
                    }
                    v16h b = *(v16h*) bw;
                    c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
                }
                const float gs = __half2float(ksc[tcol][g]);
                #pragma unroll
                for (int v = 0; v < 8; ++v)
                    sacc[v] += (c[v] + 0.5f * qsum[rt * 16 + 2 * v + hi][g]) * gs;
            }
            #pragma unroll
            for (int v = 0; v < 8; ++v)
            {
                const int gr = rt * 16 + 2 * v + hi;
                const int t = tb + tcol;
                const int qi = gr / GROUP;
                const bool ok = gr < NR && t < n_end && t <= total_k_len - QL + qi;
                sbuf[gr][tcol] = ok ? sacc[v] * sm_scale : -INFINITY;
            }
        }
        __syncthreads();

        // Online softmax: 8 lanes per row, 4 tokens each
        for (int task = threadIdx.x; task < NRP * 8; task += NTH)
        {
            const int r = task >> 3, sub = task & 7;
            float sv[4];
            float mx = -INFINITY;
            #pragma unroll
            for (int i = 0; i < 4; ++i) { sv[i] = sbuf[r][sub * 4 + i]; mx = fmaxf(mx, sv[i]); }
            #pragma unroll
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor(mx, o));
            const float m_old = mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float ps4 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                const float p = sv[i] == -INFINITY ? 0.0f : __expf(sv[i] - m_new);
                ps4 += p;
                pbuf[r][sub * 4 + i] = (_Float16) p;
            }
            #pragma unroll
            for (int o = 1; o < 8; o <<= 1) ps4 += __shfl_xor(ps4, o);
            if (sub == 0)
            {
                const float alpha = m_old == -INFINITY ? 0.0f : __expf(m_old - m_new);
                arow[r] = alpha;
                lrow[r] = lrow[r] * alpha + ps4;
                mrow[r] = m_new;
            }
        }
        __syncthreads();

        // O = O * alpha + P V over this wave's dim tiles
        #pragma unroll
        for (int rt = 0; rt < RT; ++rt)
        {
            float al[8];
            #pragma unroll
            for (int v = 0; v < 8; ++v) al[v] = arow[rt * 16 + 2 * v + hi];
            #pragma unroll
            for (int k = 0; k < DTW; ++k)
                #pragma unroll
                for (int v = 0; v < 8; ++v) oacc[rt][k][v] *= al[v];
        }
        #pragma unroll
        for (int k = 0; k < DTW; ++k)
        {
            const int d = (warp * DTW + k) * 16 + l16;
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks)
            {
                const uint32_t* vr = &vtt[d >> 2][ks * 16];
                const uint4 w0 = *(const uint4*) (vr + 0), w1 = *(const uint4*) (vr + 4);
                const uint4 w2 = *(const uint4*) (vr + 8), w3 = *(const uint4*) (vr + 12);
                const uint32_t wv[16] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w,
                                         w2.x, w2.y, w2.z, w2.w, w3.x, w3.y, w3.z, w3.w};
                // byte (d & 3) of tokens 2i (low half) and 2i + 1 (high half), as 0x64bb halves
                const uint32_t bsel = (uint32_t) (d & 3);
                const half2* vs2 = (const half2*) &vsc[d >> 5][ks * 16];
                uint32_t bw[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i)
                {
                    // 0x64bb halves (1024 + b) for tokens 2i, 2i + 1, then (b - 128) + 0.5 exactly, then scale
                    const uint32_t lo = (wv[2 * i] >> (8 * bsel)) & 0xffu;
                    const uint32_t hb = (wv[2 * i + 1] >> (8 * bsel)) & 0xffu;
                    const uint32_t hw = 0x64006400u | lo | (hb << 16);
                    half2 v = *reinterpret_cast<const half2*>(&hw);
                    v = __hsub2(v, __float2half2_rn(1152.0f));
                    v = __hadd2(v, __float2half2_rn(0.5f));
                    v = __hmul2(v, vs2[i]);
                    bw[i] = *reinterpret_cast<uint32_t*>(&v);
                }
                const v16h b = *(v16h*) bw;
                #pragma unroll
                for (int rt = 0; rt < RT; ++rt)
                {
                    const v16h a = *(const v16h*) &pbuf[rt * 16 + l16][ks * 16];
                    oacc[rt][k] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, oacc[rt][k]);
                }
            }
        }
    }

    __syncthreads();
    if (split >= num_splits) return;
    #pragma unroll
    for (int rt = 0; rt < RT; ++rt)
        #pragma unroll
        for (int k = 0; k < DTW; ++k)
            #pragma unroll
            for (int v = 0; v < 8; ++v)
            {
                const int gr = rt * 16 + 2 * v + hi;
                if (gr >= NR) continue;
                const int qi = gr / GROUP, hl = gr % GROUP;
                const int hb = hl / BH, r16 = (hl % BH) * BM + qi;
                const size_t pbase = ((size_t) (bh * H_BLOCKS + hb) * num_splits + split);
                partial_o[(pbase * BLOCK_ROWS + r16) * HD + (warp * DTW + k) * 16 + l16] = oacc[rt][k][v] * (1.0f / 128.0f);   // 8-bit grid step
            }
    for (int gr = threadIdx.x; gr < NR; gr += NTH)
    {
        const int qi = gr / GROUP, hl = gr % GROUP;
        const int hb = hl / BH, r16 = (hl % BH) * BM + qi;
        const size_t pbase = ((size_t) (bh * H_BLOCKS + hb) * num_splits + split);
        partial_ml[(pbase * BLOCK_ROWS + r16) * 2] = mrow[gr];
        partial_ml[(pbase * BLOCK_ROWS + r16) * 2 + 1] = lrow[gr];
    }
}

typedef void (*fp_rdna3_attn)(const half*, const void*, const void*, const int*, const int*, half*, float*, float*,
                              const half*, const half*, const half*, int, int, int, const float*, void*, void*);

template <int QC, int HD, int NKV, int GROUP>
static fp_rdna3_attn pick_ql(int ql)
{
    if constexpr (QC == 8)
    {
        switch (ql)
        {
            case 2: return rdna3_attn_verify_wmma_kernel<HD, 2, NKV, GROUP>;
            case 3: return rdna3_attn_verify_wmma_kernel<HD, 3, NKV, GROUP>;
            case 4: return rdna3_attn_verify_wmma_kernel<HD, 4, NKV, GROUP>;
            case 5: return rdna3_attn_verify_wmma_kernel<HD, 5, NKV, GROUP>;
            case 6: return rdna3_attn_verify_wmma_kernel<HD, 6, NKV, GROUP>;
            case 7: return rdna3_attn_verify_wmma_kernel<HD, 7, NKV, GROUP>;
            case 8: return rdna3_attn_verify_wmma_kernel<HD, 8, NKV, GROUP>;
        }
    }
    switch (ql)
    {
        case 1:  return rdna3_attn_decode_split_kernel<QC, HD, 1, NKV, GROUP>;
        case 2:  return rdna3_attn_decode_split_kernel<QC, HD, 2, NKV, GROUP>;
        case 3:  return rdna3_attn_decode_split_kernel<QC, HD, 3, NKV, GROUP>;
        case 4:  return rdna3_attn_decode_split_kernel<QC, HD, 4, NKV, GROUP>;
        case 5:  return rdna3_attn_decode_split_kernel<QC, HD, 5, NKV, GROUP>;
        case 6:  return rdna3_attn_decode_split_kernel<QC, HD, 6, NKV, GROUP>;
        case 7:  return rdna3_attn_decode_split_kernel<QC, HD, 7, NKV, GROUP>;
        case 8:  return rdna3_attn_decode_split_kernel<QC, HD, 8, NKV, GROUP>;
        case 9:  return rdna3_attn_decode_split_kernel<QC, HD, 9, NKV, GROUP>;
        case 10: return rdna3_attn_decode_split_kernel<QC, HD, 10, NKV, GROUP>;
        case 11: return rdna3_attn_decode_split_kernel<QC, HD, 11, NKV, GROUP>;
        case 12: return rdna3_attn_decode_split_kernel<QC, HD, 12, NKV, GROUP>;
        case 13: return rdna3_attn_decode_split_kernel<QC, HD, 13, NKV, GROUP>;
        case 14: return rdna3_attn_decode_split_kernel<QC, HD, 14, NKV, GROUP>;
        case 15: return rdna3_attn_decode_split_kernel<QC, HD, 15, NKV, GROUP>;
        case 16: return rdna3_attn_decode_split_kernel<QC, HD, 16, NKV, GROUP>;
    }
    return nullptr;
}

template <int QC, int HD>
static fp_rdna3_attn pick_heads(int nkv, int group, int ql)
{
    if (nkv == 4 && group == 6) return pick_ql<QC, HD, 4, 6>(ql);
    if (nkv == 8 && group == 4) return pick_ql<QC, HD, 8, 4>(ql);
    if (nkv == 4 && group == 4) return pick_ql<QC, HD, 4, 4>(ql);
    return nullptr;
}

// -------------------------------------------------------------------------------------------------
// Native RDNA3 QSA sparse gathered GQA split + combine kernels (gfx11, Wave32).
// Exact RW = GROUP query heads per KV head (zero 10/16 WMMA padding waste on group=6),
// v_perm_b32 Q8 unpack + v_dot2_f32_f16, wave-any early skip on -1 padding blocks, and
// deterministic fixed-order 4-wave LDS merge. Covers both PAGED=1 (BC_Attention HIP graphs &
// paged eager) and PAGED=0 (EXL3_KV_STREAM=1 flat staged K/V).
// -------------------------------------------------------------------------------------------------

template <int QC, int HD, int NKV, int GROUP, int PAGED>
__global__ __launch_bounds__(128)
void rdna3_qsa_sparse_split_kernel_impl
(
    const half* __restrict__ q,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const int* __restrict__ block_table,
    const int* __restrict__ indices,
    float* __restrict__ partial_o,
    float* __restrict__ partial_ml,
    int k_len,
    int num_pages_per_seq,
    int num_splits,
    int split_len,
    const half* __restrict__ k_scales,
    const half* __restrict__ v_scales,
    const half* __restrict__ h32,
    void* scratch0,
    void* scratch1
)
{
    using namespace rdna3_attn;
    (void) h32; (void) scratch0; (void) scratch1;
    constexpr int TG = 4;
    constexpr int WAVES = 4;
    constexpr int NTH = 128;
    constexpr int BLOCK_ROWS = 16;
    constexpr int RW = GROUP;
    constexpr int G = HD / 32;
    constexpr int DPL = HD / 32;
    constexpr int NQH = NKV * GROUP;
    constexpr int H_BLOCKS = (GROUP + 15) / 16;

    __shared__ uint32_t qs[RW][HD / 2];
    __shared__ float qsum[RW][G];
    __shared__ float pbuf[WAVES][TB][RW];
    __shared__ float accm[RW][HD];
    __shared__ float mw[WAVES][RW], lw[WAVES][RW];

    const int pid = blockIdx.x;
    const int split = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int h_block = pid % H_BLOCKS;
    if (h_block != 0) return;
    const int bh = pid / H_BLOCKS;
    const int batch = bh / NKV;
    const int kvh = bh % NKV;

    const int n_start = split * split_len;
    const int n_end = min(n_start + split_len, k_len);

    for (int task = threadIdx.x; task < RW * G; task += NTH)
    {
        const int hl = task / G, g = task % G;
        float x[32];
        const half* qp = q + ((size_t) (batch * NQH + kvh * GROUP + hl)) * HD + g * 32;
        #pragma unroll
        for (int i = 0; i < 32; ++i) x[i] = __half2float(qp[i]);
        if constexpr (QC > 0)
        {
            #pragma unroll
            for (int h = 1; h < 32; h <<= 1)
                #pragma unroll
                for (int i = 0; i < 32; ++i)
                    if (!(i & h)) { float a = x[i], b = x[i + h]; x[i] = a + b; x[i + h] = a - b; }
            #pragma unroll
            for (int i = 0; i < 32; ++i) x[i] *= 0.17677669529663687f;
        }
        float s = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i)
        {
            half2 v = __floats2half2_rn(x[2 * i], x[2 * i + 1]);
            s += __low2float(v) + __high2float(v);
            qs[hl][g * 16 + i] = *reinterpret_cast<uint32_t*>(&v);
        }
        qsum[hl][g] = s;
    }
    __syncthreads();

    const float sm_scale = QC > 0 ? rsqrtf((float) HD) / 128.0f : rsqrtf((float) HD);

    float m[RW], l[RW], acc[RW][DPL], psum[RW];
    #pragma unroll
    for (int r = 0; r < RW; ++r)
    {
        m[r] = -INFINITY; l[r] = 0.0f; psum[r] = 0.0f;
        #pragma unroll
        for (int j = 0; j < DPL; ++j) acc[r][j] = 0.0f;
    }

    const size_t row_elems = (size_t) NKV * HD;
    const int* bt = PAGED ? (block_table + (size_t) batch * num_pages_per_seq) : nullptr;
    const int* idx_row = indices + (size_t) batch * k_len;

    for (int b0 = n_start + warp * TB; b0 < n_end; b0 += TG * TB)
    {
        const int pos = b0 + lane;
        const int idx = pos < n_end ? idx_row[pos] : -1;
        const bool tvalid = idx >= 0;
        const uint32_t valid_mask = __ballot(tvalid);
        if (!valid_mask) continue;

        const int fallback_lane = __ffs(valid_mask) - 1;
        const int idx_safe = tvalid ? idx : __shfl(idx, fallback_lane);
        const int tok_row = PAGED ? (bt[idx_safe / PAGE] * PAGE + (idx_safe % PAGE)) : idx_safe;
        const size_t kbase = (size_t) tok_row * row_elems + (size_t) kvh * HD;

        float s[RW];
        #pragma unroll
        for (int r = 0; r < RW; ++r) s[r] = 0.0f;

        #pragma unroll 1
        for (int g = 0; g < G; ++g)
        {
            uint32_t kw[16];
            float gs = 1.0f;
            if constexpr (QC > 0)
            {
                const uint4* kp = (const uint4*) ((const uint8_t*) k_cache + kbase + g * 32);
                uint4 a = kp[0], b = kp[1];
                uint32_t w8[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
                #pragma unroll
                for (int i = 0; i < 8; ++i)
                {
                    kw[2 * i]     = rdna3_attn::bytes_to_h2c(w8[i], 0x04010400u);
                    kw[2 * i + 1] = rdna3_attn::bytes_to_h2c(w8[i], 0x04030402u);
                }
                gs = __half2float(k_scales[(size_t) tok_row * (NKV * G) + kvh * G + g]);
            }
            else
            {
                const uint4* kp = (const uint4*) ((const half*) k_cache + kbase + g * 32);
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                {
                    uint4 v = kp[i];
                    kw[4 * i] = v.x; kw[4 * i + 1] = v.y; kw[4 * i + 2] = v.z; kw[4 * i + 3] = v.w;
                }
            }
            #pragma unroll
            for (int r = 0; r < RW; ++r)
            {
                float d = 0.0f;
                #pragma unroll
                for (int i = 0; i < 16; ++i) d = rdna3_attn::dot2(qs[r][g * 16 + i], kw[i], d);
                if constexpr (QC > 0) s[r] += (d + 0.5f * qsum[r][g]) * gs;
                else                  s[r] += d;
            }
        }

        #pragma unroll
        for (int r = 0; r < RW; ++r)
        {
            const float sc = tvalid ? s[r] * sm_scale : -INFINITY;
            const float bmax = rdna3_attn::wave_max(sc);
            const float m_new = fmaxf(m[r], bmax);
            const float alpha = m[r] == -INFINITY ? 0.0f : __expf(m[r] - m_new);
            const float p = sc == -INFINITY ? 0.0f : __expf(sc - m_new);
            l[r] = l[r] * alpha + p;
            if constexpr (QC > 0) psum[r] *= alpha;
            #pragma unroll
            for (int j = 0; j < DPL; ++j) acc[r][j] *= alpha;
            m[r] = m_new;
            pbuf[warp][lane][r] = p;
        }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
        __builtin_amdgcn_wave_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");

        #pragma unroll 4
        for (int tt = 0; tt < TB; ++tt)
        {
            if (!(valid_mask & (1u << tt))) continue;
            const int ti = __shfl(tok_row, tt);
            const size_t vbase = (size_t) ti * row_elems + (size_t) kvh * HD;
            float vf[DPL];
            float vs = 1.0f;
            if constexpr (QC > 0)
            {
                const uint8_t* vp = (const uint8_t*) v_cache + vbase + lane * DPL;
                #pragma unroll
                for (int j = 0; j < DPL; j += 4)
                {
                    uint32_t w = *(const uint32_t*) (vp + j);
                    vf[j]     = (float) (w & 0xffu);
                    vf[j + 1] = (float) ((w >> 8) & 0xffu);
                    vf[j + 2] = (float) ((w >> 16) & 0xffu);
                    vf[j + 3] = (float) ((w >> 24) & 0xffu);
                }
                vs = __half2float(v_scales[(size_t) ti * (NKV * G) + kvh * G + (lane * DPL) / 32]) * (1.0f / 128.0f);
            }
            else
            {
                const half2* vp = (const half2*) ((const half*) v_cache + vbase + lane * DPL);
                #pragma unroll
                for (int j = 0; j < DPL; j += 2)
                {
                    float2 f = __half22float2(vp[j / 2]);
                    vf[j] = f.x; vf[j + 1] = f.y;
                }
            }
            #pragma unroll
            for (int r = 0; r < RW; ++r)
            {
                const float pp = pbuf[warp][tt][r] * vs;
                if constexpr (QC > 0) psum[r] += pp;
                #pragma unroll
                for (int j = 0; j < DPL; ++j) acc[r][j] = fmaf(pp, vf[j], acc[r][j]);
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < RW; ++r)
    {
        l[r] = rdna3_attn::wave_sum(l[r]);
        if constexpr (QC > 0)
        {
            #pragma unroll
            for (int j = 0; j < DPL; ++j) acc[r][j] -= 127.5f * psum[r];
        }
        if (lane == 0) { mw[warp][r] = m[r]; lw[warp][r] = l[r]; }
    }
    __syncthreads();

    #pragma unroll
    for (int w = 0; w < TG; ++w)
    {
        if (warp == w)
        {
            #pragma unroll
            for (int r = 0; r < RW; ++r)
            {
                float mt = -INFINITY;
                #pragma unroll
                for (int ww = 0; ww < TG; ++ww) mt = fmaxf(mt, mw[ww][r]);
                const float f = m[r] == -INFINITY ? 0.0f : __expf(m[r] - mt);
                #pragma unroll
                for (int j = 0; j < DPL; ++j)
                {
                    const float val = acc[r][j] * f;
                    if (w == 0) accm[r][lane * DPL + j] = val;
                    else        accm[r][lane * DPL + j] += val;
                }
            }
        }
        __syncthreads();
    }

    if (split >= num_splits) return;
    for (int i = threadIdx.x; i < BLOCK_ROWS * HD; i += NTH)
    {
        const int r16 = i / HD;
        float* po = partial_o + ((size_t) (bh * H_BLOCKS) * num_splits + split) * BLOCK_ROWS * HD;
        po[i] = r16 < RW ? accm[r16][i % HD] : 0.0f;
    }
    if (threadIdx.x < BLOCK_ROWS)
    {
        const int r = threadIdx.x;
        float mt = -INFINITY, lt = 0.0f;
        if (r < RW)
        {
            #pragma unroll
            for (int w = 0; w < TG; ++w) mt = fmaxf(mt, mw[w][r]);
            #pragma unroll
            for (int w = 0; w < TG; ++w)
                if (mw[w][r] != -INFINITY) lt += lw[w][r] * __expf(mw[w][r] - mt);
        }
        float* pm = partial_ml + ((size_t) (bh * H_BLOCKS) * num_splits + split) * BLOCK_ROWS * 2;
        pm[r * 2] = mt;
        pm[r * 2 + 1] = lt;
    }
}

template <int QC, int HD, int NKV, int GROUP>
__global__ __launch_bounds__(256)
void rdna3_qsa_combine_kernel
(
    const float* __restrict__ partial_o,
    const float* __restrict__ partial_ml,
    half* __restrict__ out,
    int num_splits
)
{
    constexpr int BLOCK_ROWS = 16;
    constexpr int DPL = HD / 32;
    constexpr int NQH = NKV * GROUP;

    const int bh = blockIdx.x;
    const int batch = bh / NKV;
    const int kvh = bh % NKV;
    const int hl = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (hl >= GROUP) return;

    float m = -INFINITY, l = 0.0f;
    float acc[DPL];
    #pragma unroll
    for (int j = 0; j < DPL; ++j) acc[j] = 0.0f;

    for (int s = 0; s < num_splits; ++s)
    {
        const size_t pbase = ((size_t) bh * num_splits + s);
        const float* pm = partial_ml + (pbase * BLOCK_ROWS + hl) * 2;
        const float ms = pm[0];
        const float ls = pm[1];
        if (ms == -INFINITY) continue;
        const float m_new = fmaxf(m, ms);
        const float a0 = m == -INFINITY ? 0.0f : __expf(m - m_new);
        const float a1 = __expf(ms - m_new);
        l = l * a0 + ls * a1;
        m = m_new;
        const float* po = partial_o + (pbase * BLOCK_ROWS + hl) * HD + lane * DPL;
        #pragma unroll
        for (int j = 0; j < DPL; ++j) acc[j] = acc[j] * a0 + po[j] * a1;
    }

    const float inv_l = l > 0.0f ? 1.0f / l : 0.0f;
    #pragma unroll
    for (int j = 0; j < DPL; ++j) acc[j] *= inv_l;

    if constexpr (QC > 0)
    {
        // Fast 32-point Walsh-Hadamard inverse rotation across the 32 lanes of the wave:
        // transpose [lane][0..DPL-1]? Each 32-element group g has 1 element per lane at index g
        // if strided by 32, or here lane holds contiguous elements [lane * DPL .. +DPL-1].
        // Stage the wave's HD floats in wave-private LDS for exact 32-point group butterflies.
        __shared__ float s_rot[8][HD];
        #pragma unroll
        for (int j = 0; j < DPL; ++j) s_rot[hl][lane * DPL + j] = acc[j];
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
        __builtin_amdgcn_wave_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
        half* out_row = out + ((size_t) (batch * NQH + kvh * GROUP + hl)) * HD;
        #pragma unroll
        for (int g = 0; g < HD / 32; ++g)
        {
            float v = s_rot[hl][g * 32 + lane];
            #pragma unroll
            for (int h = 1; h < 32; h <<= 1)
            {
                float peer = __shfl_xor(v, h);
                v = (lane & h) ? (peer - v) : (v + peer);
            }
            out_row[g * 32 + lane] = __float2half_rn(v * 0.17677669529663687f);
        }
    }
    else
    {
        half* out_row = out + ((size_t) (batch * NQH + kvh * GROUP + hl)) * HD + lane * DPL;
        #pragma unroll
        for (int j = 0; j < DPL; ++j) out_row[j] = __float2half_rn(acc[j]);
    }
}

typedef void (*fp_rdna3_qsa_split)(const half*, const void*, const void*, const int*, const int*,
                                   float*, float*, int, int, int, int,
                                   const half*, const half*, const half*, void*, void*);

template <int QC, int HD, int PAGED>
static fp_rdna3_qsa_split pick_qsa_heads(int nkv, int group)
{
    if (nkv == 4 && group == 6) return rdna3_qsa_sparse_split_kernel_impl<QC, HD, 4, 6, PAGED>;
    if (nkv == 8 && group == 4) return rdna3_qsa_sparse_split_kernel_impl<QC, HD, 8, 4, PAGED>;
    if (nkv == 4 && group == 4) return rdna3_qsa_sparse_split_kernel_impl<QC, HD, 4, 4, PAGED>;
    if (nkv == 2 && group == 6) return rdna3_qsa_sparse_split_kernel_impl<QC, HD, 2, 6, PAGED>;
    return nullptr;
}

template <int QC, int HD>
static void launch_qsa_combine(int programs, int nkv, int group, const float* po, const float* pm, half* out, int splits, cudaStream_t stream)
{
    if      (nkv == 4 && group == 6) rdna3_qsa_combine_kernel<QC, HD, 4, 6><<<programs, 256, 0, stream>>>(po, pm, out, splits);
    else if (nkv == 8 && group == 4) rdna3_qsa_combine_kernel<QC, HD, 8, 4><<<programs, 256, 0, stream>>>(po, pm, out, splits);
    else if (nkv == 4 && group == 4) rdna3_qsa_combine_kernel<QC, HD, 4, 4><<<programs, 256, 0, stream>>>(po, pm, out, splits);
    else if (nkv == 2 && group == 6) rdna3_qsa_combine_kernel<QC, HD, 2, 6><<<programs, 256, 0, stream>>>(po, pm, out, splits);
}

static bool rdna3_qsa_enabled()
{
    static const bool en = !(std::getenv("EXL3_RDNA3_QSA") && std::getenv("EXL3_RDNA3_QSA")[0] == '0');
    return en;
}

#endif

std::shared_ptr<TritonKernel> rdna3_qsa_sparse_split_kernel(int qc, int head_dim, int n_kv_heads, int group)
{
    #ifdef __HIP_PLATFORM_AMD__
        if (!rdna3_qsa_enabled()) return nullptr;
        fp_rdna3_qsa_split k = nullptr;
        if (qc == 8 && head_dim == 256) k = pick_qsa_heads<8, 256, 1>(n_kv_heads, group);
        if (qc == 0 && head_dim == 256) k = pick_qsa_heads<0, 256, 1>(n_kv_heads, group);
        if (qc == 8 && head_dim == 128) k = pick_qsa_heads<8, 128, 1>(n_kv_heads, group);
        if (qc == 0 && head_dim == 128) k = pick_qsa_heads<0, 128, 1>(n_kv_heads, group);
        if (!k) return nullptr;
        hipFunction_t fn;
        cuda_check(hipGetFuncBySymbol(&fn, (const void*) k));
        return std::make_shared<TritonKernel>((void*) fn, std::string("rdna3_qsa_sparse_split"), 4, 0);
    #else
        (void) qc; (void) head_dim; (void) n_kv_heads; (void) group;
        return nullptr;
    #endif
}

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
)
{
    #ifdef __HIP_PLATFORM_AMD__
        if (!rdna3_qsa_enabled()) return false;
        const int R = (int) q.size(0);
        const int n_q_heads = (int) q.size(1);
        const int hd = (int) q.size(2);
        if (R <= 0 || R > 64 || (hd != 128 && hd != 256)) return false;
        if (qc_bits != 0 && qc_bits != 8) return false;
        if (n_kv_heads <= 0 || n_q_heads % n_kv_heads != 0) return false;
        const int group = n_q_heads / n_kv_heads;
        if (group > 8) return false;
        if (fabs(sm_scale - 1.0 / sqrt((double) hd)) > 1e-5) return false;
        const bool paged = block_table.has_value();
        if (paged && page_size != 256) return false;
        if (qc_bits > 0 && (!k_scales.has_value() || !v_scales.has_value())) return false;

        fp_rdna3_qsa_split k_fn = nullptr;
        if (paged)
        {
            if (qc_bits == 8 && hd == 256) k_fn = pick_qsa_heads<8, 256, 1>(n_kv_heads, group);
            if (qc_bits == 0 && hd == 256) k_fn = pick_qsa_heads<0, 256, 1>(n_kv_heads, group);
            if (qc_bits == 8 && hd == 128) k_fn = pick_qsa_heads<8, 128, 1>(n_kv_heads, group);
            if (qc_bits == 0 && hd == 128) k_fn = pick_qsa_heads<0, 128, 1>(n_kv_heads, group);
        }
        else
        {
            if (qc_bits == 8 && hd == 256) k_fn = pick_qsa_heads<8, 256, 0>(n_kv_heads, group);
            if (qc_bits == 0 && hd == 256) k_fn = pick_qsa_heads<0, 256, 0>(n_kv_heads, group);
            if (qc_bits == 8 && hd == 128) k_fn = pick_qsa_heads<8, 128, 0>(n_kv_heads, group);
            if (qc_bits == 0 && hd == 128) k_fn = pick_qsa_heads<0, 128, 0>(n_kv_heads, group);
        }
        if (!k_fn) return false;

        const at::cuda::OptionalCUDAGuard device_guard(q.device());
        cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

        const int K_pad = (int) indices.size(1);
        const int programs = R * n_kv_heads;
        const int num_splits = (int) (partial_ml.numel() / ((int64_t) programs * 16 * 2));
        if (num_splits < 1) return false;
        const int per_split = CEIL_DIVIDE(K_pad, num_splits);
        const int split_len = CEIL_DIVIDE(per_split, 32) * 32;
        if (partial_o.numel() < (int64_t) programs * num_splits * 16 * hd) return false;

        k_fn<<<dim3(programs, num_splits), 128, 0, stream>>>
        (
            (const half*) q.data_ptr(),
            k.data_ptr(),
            v.data_ptr(),
            paged ? (const int*) block_table->data_ptr() : (const int*) indices.data_ptr(),
            (const int*) indices.data_ptr(),
            (float*) partial_o.data_ptr(),
            (float*) partial_ml.data_ptr(),
            K_pad,
            paged ? (int) block_table->size(1) : 0,
            num_splits,
            split_len,
            qc_bits > 0 ? (const half*) k_scales->data_ptr() : (const half*) q.data_ptr(),
            qc_bits > 0 ? (const half*) v_scales->data_ptr() : (const half*) q.data_ptr(),
            (const half*) q.data_ptr(),
            nullptr,
            nullptr
        );

        if      (qc_bits == 8 && hd == 256) launch_qsa_combine<8, 256>(programs, n_kv_heads, group, (const float*) partial_o.data_ptr(), (const float*) partial_ml.data_ptr(), (half*) out.data_ptr(), num_splits, stream);
        else if (qc_bits == 0 && hd == 256) launch_qsa_combine<0, 256>(programs, n_kv_heads, group, (const float*) partial_o.data_ptr(), (const float*) partial_ml.data_ptr(), (half*) out.data_ptr(), num_splits, stream);
        else if (qc_bits == 8 && hd == 128) launch_qsa_combine<8, 128>(programs, n_kv_heads, group, (const float*) partial_o.data_ptr(), (const float*) partial_ml.data_ptr(), (half*) out.data_ptr(), num_splits, stream);
        else                                launch_qsa_combine<0, 128>(programs, n_kv_heads, group, (const float*) partial_o.data_ptr(), (const float*) partial_ml.data_ptr(), (half*) out.data_ptr(), num_splits, stream);

        cuda_check(cudaPeekAtLastError());
        return true;
    #else
        (void) q; (void) k; (void) v; (void) indices; (void) block_table; (void) page_size;
        (void) qc_bits; (void) k_scales; (void) v_scales; (void) n_kv_heads; (void) sm_scale;
        (void) partial_o; (void) partial_ml; (void) out;
        return false;
    #endif
}

std::shared_ptr<TritonKernel> rdna3_attn_split_kernel(int qc, int head_dim, int q_len, int n_kv_heads, int group)
{
    #ifdef __HIP_PLATFORM_AMD__
        fp_rdna3_attn k = nullptr;
        if (qc == 8 && head_dim == 256) k = pick_heads<8, 256>(n_kv_heads, group, q_len);
        if (qc == 0 && head_dim == 256) k = pick_heads<0, 256>(n_kv_heads, group, q_len);
        if (qc == 8 && head_dim == 128) k = pick_heads<8, 128>(n_kv_heads, group, q_len);
        if (qc == 0 && head_dim == 128) k = pick_heads<0, 128>(n_kv_heads, group, q_len);
        if (!k) return nullptr;
        hipFunction_t fn;
        cuda_check(hipGetFuncBySymbol(&fn, (const void*) k));
        const int waves = q_len == 1 ? 4 : (qc == 8 && q_len <= 8) ? 8 : q_len;
        return std::make_shared<TritonKernel>((void*) fn, std::string("rdna3_attn_decode_split"), waves, 0);
    #else
        return nullptr;
    #endif
}

#ifdef __HIP_PLATFORM_AMD__
namespace {

bool rdna3_qsa_fused_planes_enabled()
{
    static const bool en = !(std::getenv("EXL3_QSA_FUSED_PLANES") && std::getenv("EXL3_QSA_FUSED_PLANES")[0] == '0');
    return en;
}

template <int MAX_D>
__device__ __forceinline__ float qsa_block_rstd(float v, int d, int D, float eps, float* red)
{
    float s = rdna3_attn::wave_sum(v * v);
    if ((d & 31) == 0) red[d >> 5] = s;
    __syncthreads();
    if (d == 0)
    {
        float tot = 0.0f;
        const int nw = D >> 5;
        #pragma unroll
        for (int w = 0; w < 8; ++w)
            if (w < nw) tot += red[w];
        red[0] = rsqrtf(tot / (float) D + eps);
    }
    __syncthreads();
    return red[0];
}

// Single-launch fused QSA indexer update for decode (seqlen == 1).
// Grid: (bsz, H + 1), Block: D threads (D <= 256, D % 32 == 0).
__global__ __launch_bounds__(256)
void qsa_update_planes_seq1_kernel
(
    const half* __restrict__ qk,
    const half* __restrict__ q_norm_w,
    const half* __restrict__ k_norm_w,
    const float* __restrict__ inv_freq,
    const int* __restrict__ block_table,
    const int* __restrict__ cache_seqlens,
    half* __restrict__ q_out,
    half* __restrict__ raw_plane,
    half* __restrict__ pool_plane,
    int H,
    int D,
    int rope_r,
    int P,
    int page_size,
    int npr,
    float attn_factor,
    float q_eps,
    float k_eps
)
{
    const int b = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;

    __shared__ float red[8];
    __shared__ half sh_y[256];

    const int pos0 = cache_seqlens[b];
    const half in_h = qk[(size_t) (b * (H + 1) + h) * D + d];

    if (h < H)
    {
        const float xf = __half2float(in_h);
        const float rstd = qsa_block_rstd<256>(xf, d, D, q_eps, red);
        const float nw = __half2float(q_norm_w[d]) + 1.0f;
        sh_y[d] = __float2half_rn(xf * rstd * nw);
        __syncthreads();

        half out_v = sh_y[d];
        if (d < rope_r)
        {
            const int half_r = rope_r >> 1;
            const bool hi = d >= half_r;
            const int f_idx = hi ? (d - half_r) : d;
            const float fr = inv_freq[f_idx] * (float) pos0;
            const float sinv = __sinf(fr) * attn_factor;
            const float cosv = __cosf(fr) * attn_factor;
            const float v1 = __half2float(sh_y[f_idx]);
            const float v2 = __half2float(sh_y[f_idx + half_r]);
            out_v = __float2half_rn(hi ? (v2 * cosv + v1 * sinv) : (v1 * cosv - v2 * sinv));
        }
        q_out[(size_t) (b * H + h) * D + d] = out_v;
        return;
    }

    // Raw key scatter + pool block rebuild for pos0 (all P tokens of the pool lie in one page since page_size % P == 0)
    const int page = pos0 / page_size;
    const int poff = pos0 - page * page_size;
    const int phys = block_table[b * npr + page];
    const half* page_raw = raw_plane + (size_t) phys * page_size * D;
    raw_plane[((size_t) phys * page_size + poff) * D + d] = in_h;

    const int pool_in_page = poff / P;
    const int start_off = pool_in_page * P;
    const int cnt = poff - start_off + 1;
    float acc = 0.0f;
    for (int j = 0; j < P - 1; ++j)
    {
        if (j < cnt - 1)
            acc += __half2float(page_raw[(size_t) (start_off + j) * D + d]);
    }
    acc += __half2float(in_h);

    const float m = __half2float(__float2half_rn(acc / (float) cnt));
    const float rstd = qsa_block_rstd<256>(m, d, D, k_eps, red);
    const float knw = __half2float(k_norm_w[d]) + 1.0f;
    sh_y[d] = __float2half_rn(m * rstd * knw);
    __syncthreads();

    half out_p = sh_y[d];
    if (d < rope_r)
    {
        const int half_r = rope_r >> 1;
        const bool hi = d >= half_r;
        const int f_idx = hi ? (d - half_r) : d;
        const int pool = pos0 / P;
        const float fr = inv_freq[f_idx] * (float) (pool * P);
        const half cosv = __float2half_rn(__cosf(fr) * attn_factor);
        const half sinv = __float2half_rn(__sinf(fr) * attn_factor);
        const half y1 = sh_y[f_idx];
        const half y2 = sh_y[f_idx + half_r];
        out_p = hi ? __hadd(__hmul(y2, cosv), __hmul(y1, sinv))
                   : __hsub(__hmul(y1, cosv), __hmul(y2, sinv));
    }
    const int bpp = page_size / P;
    pool_plane[((size_t) phys * bpp + pool_in_page) * D + d] = out_p;
}

// Launch 1 for seqlen > 1 (prefill / MTP verify): stage Q + RMSNorm + NEOX RoPE -> q_out,
// and scatter raw K straight into raw_plane. Grid: (bsz * seqlen, H + 1), Block: D threads.
__global__ __launch_bounds__(256)
void qsa_stage_rope_raw_kernel
(
    const half* __restrict__ qk,
    const half* __restrict__ q_norm_w,
    const float* __restrict__ inv_freq,
    const int* __restrict__ block_table,
    const int* __restrict__ cache_seqlens,
    half* __restrict__ q_out,
    half* __restrict__ raw_plane,
    int seqlen,
    int H,
    int D,
    int rope_r,
    int page_size,
    int npr,
    float attn_factor,
    float q_eps
)
{
    const int row = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    const int b = row / seqlen;
    const int s = row - b * seqlen;
    const int abs_pos = cache_seqlens[b] + s;

    const half in_h = qk[(size_t) (row * (H + 1) + h) * D + d];
    if (h == H)
    {
        const int page = abs_pos / page_size;
        const int poff = abs_pos - page * page_size;
        const int phys = block_table[b * npr + page];
        raw_plane[((size_t) phys * page_size + poff) * D + d] = in_h;
        return;
    }

    __shared__ float red[8];
    __shared__ half sh_y[256];

    const float xf = __half2float(in_h);
    const float rstd = qsa_block_rstd<256>(xf, d, D, q_eps, red);
    const float nw = __half2float(q_norm_w[d]) + 1.0f;
    sh_y[d] = __float2half_rn(xf * rstd * nw);
    __syncthreads();

    half out_v = sh_y[d];
    if (d < rope_r)
    {
        const int half_r = rope_r >> 1;
        const bool hi = d >= half_r;
        const int f_idx = hi ? (d - half_r) : d;
        const float fr = inv_freq[f_idx] * (float) abs_pos;
        const float sinv = __sinf(fr) * attn_factor;
        const float cosv = __cosf(fr) * attn_factor;
        const float v1 = __half2float(sh_y[f_idx]);
        const float v2 = __half2float(sh_y[f_idx + half_r]);
        out_v = __float2half_rn(hi ? (v2 * cosv + v1 * sinv) : (v1 * cosv - v2 * sinv));
    }
    q_out[(size_t) (row * H + h) * D + d] = out_v;
}

// Launch 2 for seqlen > 1: rebuild touched pool blocks from raw_plane. Grid: (bsz, seqlen / P + 1), Block: D.
__global__ __launch_bounds__(256)
void qsa_pool_update_seqn_kernel
(
    const half* __restrict__ raw_plane,
    half* __restrict__ pool_plane,
    const half* __restrict__ k_norm_w,
    const float* __restrict__ inv_freq,
    const int* __restrict__ block_table,
    const int* __restrict__ cache_seqlens,
    int append_len,
    int P,
    int D,
    int rope_r,
    int page_size,
    int npr,
    float attn_factor,
    float k_eps
)
{
    const int b = blockIdx.x;
    const int pi = blockIdx.y;
    const int d = threadIdx.x;

    const int pos0 = cache_seqlens[b];
    const int t_end = pos0 + append_len;
    const int pool = pos0 / P + pi;
    const int tok0 = pool * P;
    if (tok0 >= t_end) return;

    __shared__ float red[8];
    __shared__ half sh_y[256];

    const int page = tok0 / page_size;
    const int phys = block_table[b * npr + page];
    const int start_off = tok0 - page * page_size;
    const half* page_raw = raw_plane + (size_t) phys * page_size * D;

    const int rem = t_end - tok0;
    const int cnt = rem < P ? rem : P;
    float acc = 0.0f;
    for (int j = 0; j < P; ++j)
    {
        if (j < cnt)
            acc += __half2float(page_raw[(size_t) (start_off + j) * D + d]);
    }

    const float m = __half2float(__float2half_rn(acc / (float) cnt));
    const float rstd = qsa_block_rstd<256>(m, d, D, k_eps, red);
    const float knw = __half2float(k_norm_w[d]) + 1.0f;
    sh_y[d] = __float2half_rn(m * rstd * knw);
    __syncthreads();

    half out_p = sh_y[d];
    if (d < rope_r)
    {
        const int half_r = rope_r >> 1;
        const bool hi = d >= half_r;
        const int f_idx = hi ? (d - half_r) : d;
        const float fr = inv_freq[f_idx] * (float) tok0;
        const half cosv = __float2half_rn(__cosf(fr) * attn_factor);
        const half sinv = __float2half_rn(__sinf(fr) * attn_factor);
        const half y1 = sh_y[f_idx];
        const half y2 = sh_y[f_idx + half_r];
        out_p = hi ? __hadd(__hmul(y2, cosv), __hmul(y1, sinv))
                   : __hsub(__hmul(y1, cosv), __hmul(y2, sinv));
    }
    const int bpp = page_size / P;
    pool_plane[((size_t) phys * bpp + (tok0 % page_size) / P) * D + d] = out_p;
}

}  // namespace
#endif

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
)
{
    #ifdef __HIP_PLATFORM_AMD__
        if (!rdna3_qsa_fused_planes_enabled()) return false;
        if (bsz <= 0 || seqlen <= 0 || compress_ratio <= 0 || page_size <= 0) return false;
        if (page_size % compress_ratio != 0) return false;
        if (q_out.dim() != 4) return false;
        const int H = (int) q_out.size(2);
        const int D = (int) q_out.size(3);
        if (D < 32 || D > 256 || (D & 31) != 0) return false;
        if (inv_freq.dim() != 1) return false;
        const int rope_r = (int) inv_freq.numel() * 2;
        if (rope_r > D || (rope_r & 1) != 0) return false;
        if (qk.scalar_type() != at::kHalf || q_norm_w.scalar_type() != at::kHalf ||
            k_norm_w.scalar_type() != at::kHalf || q_out.scalar_type() != at::kHalf ||
            raw_plane.scalar_type() != at::kHalf || pool_plane.scalar_type() != at::kHalf ||
            inv_freq.scalar_type() != at::kFloat ||
            block_table.scalar_type() != at::kInt || cache_seqlens.scalar_type() != at::kInt)
            return false;
        if (!qk.is_contiguous() || !q_norm_w.is_contiguous() || !k_norm_w.is_contiguous() ||
            !inv_freq.is_contiguous() || !block_table.is_contiguous() || !cache_seqlens.is_contiguous() ||
            !q_out.is_contiguous() || !raw_plane.is_contiguous() || !pool_plane.is_contiguous())
            return false;
        if ((int) qk.size(0) != bsz * seqlen || (int) qk.size(1) != (H + 1) * D) return false;
        if ((int) q_out.size(0) != bsz || (int) q_out.size(1) != seqlen) return false;
        if ((int) raw_plane.size(1) != page_size || (int) raw_plane.size(2) != D) return false;
        if ((int) pool_plane.size(1) != page_size / compress_ratio || (int) pool_plane.size(2) != D) return false;

        const at::cuda::OptionalCUDAGuard device_guard(qk.device());
        cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
        const int npr = (int) block_table.size(1);

        if (seqlen == 1)
        {
            qsa_update_planes_seq1_kernel<<<dim3(bsz, H + 1), D, 0, stream>>>
            (
                (const half*) qk.data_ptr(),
                (const half*) q_norm_w.data_ptr(),
                (const half*) k_norm_w.data_ptr(),
                (const float*) inv_freq.data_ptr(),
                (const int*) block_table.data_ptr(),
                (const int*) cache_seqlens.data_ptr(),
                (half*) q_out.data_ptr(),
                (half*) raw_plane.data_ptr(),
                (half*) pool_plane.data_ptr(),
                H, D, rope_r, compress_ratio, page_size, npr,
                (float) attn_factor, (float) q_eps, (float) k_eps
            );
        }
        else
        {
            const int R = bsz * seqlen;
            qsa_stage_rope_raw_kernel<<<dim3(R, H + 1), D, 0, stream>>>
            (
                (const half*) qk.data_ptr(),
                (const half*) q_norm_w.data_ptr(),
                (const float*) inv_freq.data_ptr(),
                (const int*) block_table.data_ptr(),
                (const int*) cache_seqlens.data_ptr(),
                (half*) q_out.data_ptr(),
                (half*) raw_plane.data_ptr(),
                seqlen, H, D, rope_r, page_size, npr,
                (float) attn_factor, (float) q_eps
            );
            const int max_pools = (seqlen + compress_ratio - 1) / compress_ratio + 1;
            qsa_pool_update_seqn_kernel<<<dim3(bsz, max_pools), D, 0, stream>>>
            (
                (const half*) raw_plane.data_ptr(),
                (half*) pool_plane.data_ptr(),
                (const half*) k_norm_w.data_ptr(),
                (const float*) inv_freq.data_ptr(),
                (const int*) block_table.data_ptr(),
                (const int*) cache_seqlens.data_ptr(),
                seqlen, compress_ratio, D, rope_r, page_size, npr,
                (float) attn_factor, (float) k_eps
            );
        }
        cuda_check(cudaPeekAtLastError());
        return true;
    #else
        (void) qk; (void) q_norm_w; (void) k_norm_w; (void) inv_freq; (void) block_table;
        (void) cache_seqlens; (void) q_out; (void) raw_plane; (void) pool_plane;
        (void) bsz; (void) seqlen; (void) compress_ratio; (void) page_size;
        (void) attn_factor; (void) q_eps; (void) k_eps;
        return false;
    #endif
}
