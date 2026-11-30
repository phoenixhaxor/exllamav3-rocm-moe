#include <cuda_fp16.h>
#include "rdna3_wmma.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <cstdlib>
#include <cstdint>
#include "util.h"
#include "util.cuh"

/*
Native AMD RDNA3 (gfx11, Wave32) WMMA matrix-core GEMM (fp16 x fp16 -> fp32 or fp16, true IEEE fp32
accumulation via __builtin_amdgcn_wmma_f32_16x16x16_f16_w32).

Motivation:
- rocBLAS on gfx1100 has no WMMA matrix-core kernel for fp16 x fp16 -> fp32 output, dropping ~5x
  from ~85 TFLOPS to ~16 TFLOPS scalar FMA on MoE down-projections (both batched reconstruct and
  single-matrix paths) and dense fp32 projections, or forcing an extra fp16 temporary + truncation copy.
- Small-M strided-batched MoE projections (M <= 64) waste tiles in 128-row rocBLAS kernels.

Uses <= 20 KB LDS per 256-thread (8-wave) workgroup with register prefetch of the next K=32 slice
and L2-friendly swizzled tile scheduling.
*/

#ifdef __HIP_PLATFORM_AMD__

namespace {

typedef _Float16 v16h __attribute__((ext_vector_type(16)));
typedef float v8f __attribute__((ext_vector_type(8)));

static int rdna3_wmma_mode()
{
    static const int mode = []() {
        const char* e = std::getenv("EXL3_RDNA3_WMMA");
        return e ? std::atoi(e) : 1;   // 0: off, 1: fp32 outputs + small-M batched fp16 (default), 2: all eligible
    }();
    return mode;
}

__device__ __forceinline__ int bs_row_swz(int n)
{
    return n ^ ((n >> 3) & 3);
}

__device__ __forceinline__ v16h load_lds_v16h(const _Float16* p)
{
    union { uint4 u[2]; v16h v; } tmp;
    const uint4* p4 = reinterpret_cast<const uint4*>(p);
    tmp.u[0] = p4[0];
    tmp.u[1] = p4[1];
    return tmp.v;
}

template <int BM, int BN, int WARPS_M, int WARPS_N, bool OUT_FP32>
__global__ __launch_bounds__(256)
void rdna3_wmma_gemm_kernel
(
    const half* __restrict__ A,
    const half* __restrict__ B,
    void* __restrict__ C,
    const int M,
    const int N,
    const int K,
    const int64_t a_batch_stride,
    const int64_t b_batch_stride,
    const int64_t c_batch_stride,
    const int64_t c_stride_m,
    const int grid_m,
    const int grid_n
)
{
    constexpr int NTH = 256;
    constexpr int BK = 32;
    constexpr int ASTR = BK + 8;       // 40 halves = 80 bytes (16B aligned)
    constexpr int BSTR = BK + 8;       // 40 halves = 80 bytes (16B aligned)
    constexpr int MT = (BM / WARPS_M) / 16;
    constexpr int NT = (BN / WARPS_N) / 16;
    constexpr int GROUP_M = 8;

    static_assert(WARPS_M * WARPS_N == 8, "8 waves per block");
    static_assert(BN == 128, "BN == 128");

    __shared__ __attribute__((aligned(16))) _Float16 as[BM][ASTR];
    __shared__ __attribute__((aligned(16))) _Float16 bs[BN][BSTR];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int wm = warp / WARPS_N;
    const int wn = warp % WARPS_N;

    // 2D L2-swizzled block coordinates
    const int pid = blockIdx.x;
    const int num_pid_in_group = GROUP_M * grid_n;
    const int group_id = pid / num_pid_in_group;
    const int first_pid_m = group_id * GROUP_M;
    const int group_size_m = min(grid_m - first_pid_m, GROUP_M);
    const int rem = pid % num_pid_in_group;
    const int pid_m = first_pid_m + (rem % group_size_m);
    const int pid_n = rem / group_size_m;

    const int b_idx = blockIdx.z;
    const half* Ab = A + (size_t) b_idx * (size_t) a_batch_stride;
    const half* Bb = B + (size_t) b_idx * (size_t) b_batch_stride;
    const int m0 = pid_m * BM;
    const int n0 = pid_n * BN;

    constexpr int A_CHUNKS = BM * (BK / 8);                 // BM * 4 uint4s
    constexpr int A_PER = (A_CHUNKS + NTH - 1) / NTH;
    constexpr int B_CHUNKS = BK * (BN / 8);                 // 512 uint4s
    constexpr int B_PER = B_CHUNKS / NTH;                   // 2 uint4s

    uint4 pa[A_PER];
    uint4 pb[B_PER];

    auto fetch = [&](int k0)
    {
        #pragma unroll
        for (int i = 0; i < A_PER; ++i)
        {
            const int c = tid + i * NTH;
            if (BM >= 64 || c < A_CHUNKS)
            {
                const int rm = c >> 2;
                const int rk = (c & 3) * 8;
                pa[i] = (m0 + rm < M)
                    ? *reinterpret_cast<const uint4*>(Ab + (size_t) (m0 + rm) * K + k0 + rk)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
        }
        #pragma unroll
        for (int i = 0; i < B_PER; ++i)
        {
            const int c = tid + i * NTH;
            const int rk = c >> 4;
            const int rn = (c & 15) * 8;
            pb[i] = (n0 + rn < N)
                ? *reinterpret_cast<const uint4*>(Bb + (size_t) (k0 + rk) * N + n0 + rn)
                : make_uint4(0u, 0u, 0u, 0u);
        }
    };

    auto commit = [&]()
    {
        #pragma unroll
        for (int i = 0; i < A_PER; ++i)
        {
            const int c = tid + i * NTH;
            if (BM >= 64 || c < A_CHUNKS)
            {
                const int rm = c >> 2;
                const int rk = (c & 3) * 8;
                *reinterpret_cast<uint4*>(&as[rm][rk]) = pa[i];
            }
        }
        #pragma unroll
        for (int i = 0; i < B_PER; ++i)
        {
            const int c = tid + i * NTH;
            const int rk = c >> 4;
            const int rn = (c & 15) * 8;
            union { uint4 u; _Float16 h[8]; } u8;
            u8.u = pb[i];
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                bs[bs_row_swz(rn + j)][rk] = u8.h[j];
        }
    };

    v8f acc[MT][NT];
    #pragma unroll
    for (int mi = 0; mi < MT; ++mi)
        #pragma unroll
        for (int ni = 0; ni < NT; ++ni)
            #pragma unroll
            for (int v = 0; v < 8; ++v)
                acc[mi][ni][v] = 0.0f;

    fetch(0);
    for (int k0 = 0; k0 < K; k0 += BK)
    {
        __syncthreads();
        commit();
        __syncthreads();
        if (k0 + BK < K) fetch(k0 + BK);

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks)
        {
            v16h af[MT];
            v16h bf[NT];
            #pragma unroll
            for (int mi = 0; mi < MT; ++mi)
            {
                const int a_row = wm * (MT * 16) + mi * 16 + l16;
                af[mi] = load_lds_v16h(&as[a_row][ks * 16]);
            }
            #pragma unroll
            for (int ni = 0; ni < NT; ++ni)
            {
                const int b_col = wn * (NT * 16) + ni * 16 + l16;
                bf[ni] = load_lds_v16h(&bs[bs_row_swz(b_col)][ks * 16]);
            }
            #pragma unroll
            for (int mi = 0; mi < MT; ++mi)
                #pragma unroll
                for (int ni = 0; ni < NT; ++ni)
                    acc[mi][ni] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af[mi], bf[ni], acc[mi][ni]);
        }
    }

    if constexpr (OUT_FP32)
    {
        float* Cb = reinterpret_cast<float*>(C) + (size_t) b_idx * (size_t) c_batch_stride;
        #pragma unroll
        for (int mi = 0; mi < MT; ++mi)
        {
            #pragma unroll
            for (int ni = 0; ni < NT; ++ni)
            {
                const int gn = n0 + wn * (NT * 16) + ni * 16 + l16;
                if (gn < N)
                {
                    #pragma unroll
                    for (int v = 0; v < 8; ++v)
                    {
                        const int gm = m0 + wm * (MT * 16) + mi * 16 + 2 * v + hi;
                        if (gm < M)
                            Cb[(size_t) gm * (size_t) c_stride_m + gn] = acc[mi][ni][v];
                    }
                }
            }
        }
    }
    else
    {
        half* Cb = reinterpret_cast<half*>(C) + (size_t) b_idx * (size_t) c_batch_stride;
        #pragma unroll
        for (int mi = 0; mi < MT; ++mi)
        {
            #pragma unroll
            for (int ni = 0; ni < NT; ++ni)
            {
                const int gn = n0 + wn * (NT * 16) + ni * 16 + l16;
                if (gn < N)
                {
                    #pragma unroll
                    for (int v = 0; v < 8; ++v)
                    {
                        const int gm = m0 + wm * (MT * 16) + mi * 16 + 2 * v + hi;
                        if (gm < M)
                            Cb[(size_t) gm * (size_t) c_stride_m + gn] = __float2half_rn(acc[mi][ni][v]);
                    }
                }
            }
        }
    }
}

static bool launch_rdna3_wmma
(
    const half* a_ptr,
    const half* b_ptr,
    void* c_ptr,
    int batch,
    int M,
    int N,
    int K,
    int64_t a_bstride,
    int64_t b_bstride,
    int64_t c_bstride,
    int64_t c_stride_m,
    bool out_fp32,
    cudaStream_t stream
)
{
    if (batch <= 0 || M <= 0 || N <= 0 || K <= 0) return false;
    if ((K & 31) != 0 || (N & 7) != 0) return false;
    if ((((uintptr_t) a_ptr | (uintptr_t) b_ptr) & 15u) != 0) return false;
    if ((a_bstride & 7) != 0 || (b_bstride & 7) != 0) return false;

    const int grid_n = CEIL_DIVIDE(N, 128);
    if (M <= 32)
    {
        const int grid_m = CEIL_DIVIDE(M, 32);
        dim3 grid(grid_m * grid_n, 1, batch);
        if (out_fp32)
            rdna3_wmma_gemm_kernel<32, 128, 2, 4, true><<<grid, 256, 0, stream>>>(
                a_ptr, b_ptr, c_ptr, M, N, K, a_bstride, b_bstride, c_bstride, c_stride_m, grid_m, grid_n);
        else
            rdna3_wmma_gemm_kernel<32, 128, 2, 4, false><<<grid, 256, 0, stream>>>(
                a_ptr, b_ptr, c_ptr, M, N, K, a_bstride, b_bstride, c_bstride, c_stride_m, grid_m, grid_n);
    }
    else if (M <= 96)
    {
        const int grid_m = CEIL_DIVIDE(M, 64);
        dim3 grid(grid_m * grid_n, 1, batch);
        if (out_fp32)
            rdna3_wmma_gemm_kernel<64, 128, 2, 4, true><<<grid, 256, 0, stream>>>(
                a_ptr, b_ptr, c_ptr, M, N, K, a_bstride, b_bstride, c_bstride, c_stride_m, grid_m, grid_n);
        else
            rdna3_wmma_gemm_kernel<64, 128, 2, 4, false><<<grid, 256, 0, stream>>>(
                a_ptr, b_ptr, c_ptr, M, N, K, a_bstride, b_bstride, c_bstride, c_stride_m, grid_m, grid_n);
    }
    else
    {
        const int grid_m = CEIL_DIVIDE(M, 128);
        dim3 grid(grid_m * grid_n, 1, batch);
        if (out_fp32)
            rdna3_wmma_gemm_kernel<128, 128, 4, 2, true><<<grid, 256, 0, stream>>>(
                a_ptr, b_ptr, c_ptr, M, N, K, a_bstride, b_bstride, c_bstride, c_stride_m, grid_m, grid_n);
        else
            rdna3_wmma_gemm_kernel<128, 128, 4, 2, false><<<grid, 256, 0, stream>>>(
                a_ptr, b_ptr, c_ptr, M, N, K, a_bstride, b_bstride, c_bstride, c_stride_m, grid_m, grid_n);
    }
    cuda_check(cudaPeekAtLastError());
    return true;
}

}  // namespace

#endif  // __HIP_PLATFORM_AMD__

bool rdna3_wmma_gemm_try
(
    const at::Tensor& a,
    const at::Tensor& b,
    at::Tensor& c,
    cudaStream_t stream
)
{
    #ifdef __HIP_PLATFORM_AMD__
        const int mode = rdna3_wmma_mode();
        if (mode <= 0) return false;
        const bool out_fp32 = c.dtype() == at::kFloat;
        const bool out_fp16 = c.dtype() == at::kHalf;
        if (!out_fp32 && !(out_fp16 && mode >= 2)) return false;
        if (a.dtype() != at::kHalf || b.dtype() != at::kHalf) return false;
        if (!a.is_contiguous() || !b.is_contiguous() || b.dim() != 2 || c.dim() < 2) return false;
        if (c.stride(-1) != 1) return false;
        const int K = (int) a.size(-1);
        if (K == 0 || b.size(0) != K) return false;
        const int M = (int) (a.numel() / K);
        const int N = (int) b.size(1);
        const int64_t c_stride_m = c.stride(-2);
        if (c.size(-1) != N || c_stride_m < N) return false;
        // For M == 1 skinny GEMVs, rocBLAS GEMV is slightly leaner than a 32x128 WMMA tile
        if (M < 2 && mode < 2) return false;
        const at::cuda::OptionalCUDAGuard device_guard(a.device());
        return launch_rdna3_wmma(
            (const half*) a.data_ptr(),
            (const half*) b.data_ptr(),
            c.data_ptr(),
            1, M, N, K,
            (int64_t) M * K, (int64_t) K * N, (int64_t) M * c_stride_m, c_stride_m,
            out_fp32, stream
        );
    #else
        (void) a; (void) b; (void) c; (void) stream;
        return false;
    #endif
}

bool rdna3_wmma_batched_try
(
    const at::Tensor& a,
    const at::Tensor& w,
    at::Tensor& c,
    cudaStream_t stream
)
{
    #ifdef __HIP_PLATFORM_AMD__
        const int mode = rdna3_wmma_mode();
        if (mode <= 0) return false;
        if (a.dtype() != at::kHalf || w.dtype() != at::kHalf) return false;
        const bool out_fp32 = c.dtype() == at::kFloat;
        const bool out_fp16 = c.dtype() == at::kHalf;
        if (!out_fp32 && !out_fp16) return false;
        if (a.dim() != 3 || w.dim() != 3 || c.dim() != 3) return false;
        if (!a.is_contiguous() || !w.is_contiguous() || !c.is_contiguous()) return false;
        const int batch = (int) a.size(0);
        const int M = (int) a.size(1);
        const int K = (int) a.size(2);
        const int N = (int) w.size(2);
        if (w.size(0) != batch || c.size(0) != batch || w.size(1) != K || c.size(1) != M || c.size(2) != N)
            return false;
        // Always handle fp32 outputs (avoids rocBLAS non-WMMA 16 TFLOPS cliff) and small-M fp16
        // batched MoE slabs (M <= 64) where 32x128 / 64x128 WMMA tiles eliminate 128-row padding
        if (!out_fp32 && M > 64 && mode < 2) return false;
        const at::cuda::OptionalCUDAGuard device_guard(a.device());
        return launch_rdna3_wmma(
            (const half*) a.data_ptr(),
            (const half*) w.data_ptr(),
            c.data_ptr(),
            batch, M, N, K,
            (int64_t) M * K, (int64_t) K * N, (int64_t) M * N, (int64_t) N,
            out_fp32, stream
        );
    #else
        (void) a; (void) w; (void) c; (void) stream;
        return false;
    #endif
}
