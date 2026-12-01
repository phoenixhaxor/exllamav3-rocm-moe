#include <cuda_fp16.h>
#include "exl3_rdna3_fused_wmma.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <cstdlib>
#include <cstdint>
#include "../util.h"
#include "../util.cuh"
#include "../ptx.cuh"
#include "exl3_dq.cuh"
#include "bits_k.cuh"

/*
Fused native AMD RDNA3 (gfx11, Wave32) EXL3 dequant + WMMA batched GEMM kernel.

Replaces the two-stage reconstruct_batch + hgemm_batched sequence inside BatchReconLayer
for MoE prefill slabs [B, M, K] x [B, K, N] -> [B, M, N]:
- Directly dequantizes EXL3 16x16 tiles (both native and swizzled CPU-streamed layout)
  via dq_dispatch and writes half2 fragments straight into ping-pong WMMA B LDS tiles
  with ZERO __shfl_down_sync shuffles and ZERO intermediate global weight slabs.
- Ping-pong double-buffered LDS stays <= 18.4 KB per workgroup (>= 3 WG / WGP).
- True IEEE FP32 accumulation via __builtin_amdgcn_wmma_f32_16x16x16_f16_w32, emitting
  either fp16 (gate/up) or fp32 (down/interm_fp32) directly.
*/

#ifdef __HIP_PLATFORM_AMD__

namespace {

typedef _Float16 v16h __attribute__((ext_vector_type(16)));
typedef float v8f __attribute__((ext_vector_type(8)));

static bool rdna3_fused_bmm_enabled()
{
    static const bool enabled = []() {
        const char* e = std::getenv("EXL3_RDNA3_FUSED_BMM");
        return e ? (std::atoi(e) != 0) : true;
    }();
    return enabled;
}

__device__ __forceinline__ v16h load_lds_v16h(const _Float16* p)
{
    union { uint4 u[2]; v16h v; } tmp;
    const uint4* p4 = reinterpret_cast<const uint4*>(p);
    tmp.u[0] = p4[0];
    tmp.u[1] = p4[1];
    return tmp.v;
}

__device__ __forceinline__ void store_h2_to_lds(_Float16* dst, half2 h2)
{
    union { half2 h; uint32_t u; } cvt { h2 };
    *reinterpret_cast<uint32_t*>(dst) = cvt.u;
}

template <int K_BITS, int CB, bool HALF, int BM, int WARPS_M, int WARPS_N, bool OUT_FP32>
__global__ __launch_bounds__(256)
void exl3_rdna3_fused_bmm_kernel
(
    const half* __restrict__ A,
    const uint16_t* const* __restrict__ packed_ptrs,
    void* __restrict__ C,
    const int M,
    const int N,
    const int K_dim,
    const int grid_m,
    const int grid_n,
    const bool swizzled
)
{
    constexpr int BN = 128;
    constexpr int BK = 16;
    constexpr int ASTR = 24;   // 48 bytes = 16B aligned
    constexpr int BSTR = 24;   // 48 bytes = 16B aligned, bank-conflict-free for half2 fragment stores
    constexpr int MT = (BM / WARPS_M) / 16;
    constexpr int NT = (BN / WARPS_N) / 16;
    constexpr int GROUP_M = 8;
    constexpr int packed_size = 16 * K_BITS + (HALF ? 8 : 0);

    static_assert(WARPS_M * WARPS_N == 8, "8 waves per block");

    __shared__ __attribute__((aligned(16))) _Float16 as[2][BM][ASTR];
    __shared__ __attribute__((aligned(16))) _Float16 bs[2][BN][BSTR];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int wm = warp / WARPS_N;
    const int wn = warp % WARPS_N;

    // 2D L2-swizzled block coordinates (matching rdna3_wmma.cu)
    const int pid = blockIdx.x;
    const int num_pid_in_group = GROUP_M * grid_n;
    const int group_id = pid / num_pid_in_group;
    const int first_pid_m = group_id * GROUP_M;
    const int group_size_m = min(grid_m - first_pid_m, GROUP_M);
    const int rem = pid % num_pid_in_group;
    const int pid_m = first_pid_m + (rem % group_size_m);
    const int pid_n = rem / group_size_m;

    const int b_idx = blockIdx.z;
    const half* Ab = A + (size_t) b_idx * (size_t) M * (size_t) K_dim;
    const uint16_t* g_packed = packed_ptrs[b_idx];
    const int m0 = pid_m * BM;
    const int n0 = pid_n * BN;
    const int tiles_k = K_dim >> 4;
    const int tiles_n = N >> 4;

    constexpr int A_CHUNKS = BM * 2;  // 2 uint4s (16 halves) per M row

    auto load_tile = [&](int buf, int kt)
    {
        if (tid < A_CHUNKS)
        {
            const int rm = tid >> 1;
            const int rk = (tid & 1) * 8;
            *reinterpret_cast<uint4*>(&as[buf][rm][rk]) = (m0 + rm < M)
                ? *reinterpret_cast<const uint4*>(Ab + (size_t) (m0 + rm) * (size_t) K_dim + ((size_t) kt << 4) + rk)
                : make_uint4(0u, 0u, 0u, 0u);
        }

        // 8 waves dequantize 8 consecutive 16x16 EXL3 tiles across BN = 128
        const size_t tile_idx = swizzled
            ? ((size_t) (pid_n * tiles_k + kt) * 8 + warp)
            : ((size_t) kt * (size_t) tiles_n + ((size_t) pid_n << 3) + warp);
        const uint32_t* gp_tile = reinterpret_cast<const uint32_t*>(g_packed + tile_idx * packed_size);
        FragB frag[2];
        dq_dispatch<K_BITS, CB, HALF>(gp_tile, lane << 3, frag[0], frag[1]);

        const int r0 = (lane & 3) << 1;
        const int r2 = r0 + 8;
        const int col0 = (warp << 4) + (lane >> 2);
        const int col1 = col0 + 8;
        store_h2_to_lds(&bs[buf][col0][r0], frag[0][0]);
        store_h2_to_lds(&bs[buf][col0][r2], frag[0][1]);
        store_h2_to_lds(&bs[buf][col1][r0], frag[1][0]);
        store_h2_to_lds(&bs[buf][col1][r2], frag[1][1]);
    };

    v8f acc[MT][NT];
    #pragma unroll
    for (int mi = 0; mi < MT; ++mi)
        #pragma unroll
        for (int ni = 0; ni < NT; ++ni)
            #pragma unroll
            for (int v = 0; v < 8; ++v)
                acc[mi][ni][v] = 0.0f;

    load_tile(0, 0);
    __syncthreads();

    for (int kt = 0; kt < tiles_k; ++kt)
    {
        const int buf = kt & 1;
        if (kt + 1 < tiles_k) load_tile(buf ^ 1, kt + 1);

        v16h af[MT];
        v16h bf[NT];
        #pragma unroll
        for (int mi = 0; mi < MT; ++mi)
        {
            const int a_row = wm * (MT * 16) + mi * 16 + l16;
            af[mi] = load_lds_v16h(&as[buf][a_row][0]);
        }
        #pragma unroll
        for (int ni = 0; ni < NT; ++ni)
        {
            const int b_col = wn * (NT * 16) + ni * 16 + l16;
            bf[ni] = load_lds_v16h(&bs[buf][b_col][0]);
        }
        #pragma unroll
        for (int mi = 0; mi < MT; ++mi)
            #pragma unroll
            for (int ni = 0; ni < NT; ++ni)
                acc[mi][ni] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af[mi], bf[ni], acc[mi][ni]);

        if (kt + 1 < tiles_k) __syncthreads();
    }

    if constexpr (OUT_FP32)
    {
        float* Cb = reinterpret_cast<float*>(C) + (size_t) b_idx * (size_t) M * (size_t) N;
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
                            Cb[(size_t) gm * (size_t) N + gn] = acc[mi][ni][v];
                    }
                }
            }
        }
    }
    else
    {
        half* Cb = reinterpret_cast<half*>(C) + (size_t) b_idx * (size_t) M * (size_t) N;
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
                            Cb[(size_t) gm * (size_t) N + gn] = __float2half_rn(acc[mi][ni][v]);
                    }
                }
            }
        }
    }
}

template <int K_BITS, int CB, bool HALF>
static bool launch_combo
(
    const half* a_ptr,
    const uint16_t* const* packed_ptrs,
    void* c_ptr,
    int batch,
    int M,
    int N,
    int K_dim,
    bool out_fp32,
    bool swizzled,
    cudaStream_t stream
)
{
    const int grid_n = N / 128;
    if (M <= 16)
    {
        constexpr int BM = 16;
        const int grid_m = 1;
        dim3 grid(grid_m * grid_n, 1, batch);
        if (out_fp32)
            exl3_rdna3_fused_bmm_kernel<K_BITS, CB, HALF, BM, 1, 8, true><<<grid, 256, 0, stream>>>(
                a_ptr, packed_ptrs, c_ptr, M, N, K_dim, grid_m, grid_n, swizzled);
        else
            exl3_rdna3_fused_bmm_kernel<K_BITS, CB, HALF, BM, 1, 8, false><<<grid, 256, 0, stream>>>(
                a_ptr, packed_ptrs, c_ptr, M, N, K_dim, grid_m, grid_n, swizzled);
    }
    else if (M <= 32)
    {
        constexpr int BM = 32;
        const int grid_m = 1;
        dim3 grid(grid_m * grid_n, 1, batch);
        if (out_fp32)
            exl3_rdna3_fused_bmm_kernel<K_BITS, CB, HALF, BM, 2, 4, true><<<grid, 256, 0, stream>>>(
                a_ptr, packed_ptrs, c_ptr, M, N, K_dim, grid_m, grid_n, swizzled);
        else
            exl3_rdna3_fused_bmm_kernel<K_BITS, CB, HALF, BM, 2, 4, false><<<grid, 256, 0, stream>>>(
                a_ptr, packed_ptrs, c_ptr, M, N, K_dim, grid_m, grid_n, swizzled);
    }
    else
    {
        constexpr int BM = 64;
        const int grid_m = CEIL_DIVIDE(M, BM);
        dim3 grid(grid_m * grid_n, 1, batch);
        if (out_fp32)
            exl3_rdna3_fused_bmm_kernel<K_BITS, CB, HALF, BM, 2, 4, true><<<grid, 256, 0, stream>>>(
                a_ptr, packed_ptrs, c_ptr, M, N, K_dim, grid_m, grid_n, swizzled);
        else
            exl3_rdna3_fused_bmm_kernel<K_BITS, CB, HALF, BM, 2, 4, false><<<grid, 256, 0, stream>>>(
                a_ptr, packed_ptrs, c_ptr, M, N, K_dim, grid_m, grid_n, swizzled);
    }
    cuda_check(cudaPeekAtLastError());
    return true;
}

}  // namespace

#endif  // __HIP_PLATFORM_AMD__

bool exl3_rdna3_fused_bmm
(
    const at::Tensor& A,
    const at::Tensor& packed_ptrs,
    at::Tensor& C,
    float K_,
    bool mcg,
    bool mul1,
    bool swizzled
)
{
    #ifdef __HIP_PLATFORM_AMD__
        if (!rdna3_fused_bmm_enabled()) return false;

        if (A.dim() != 3 || C.dim() != 3) return false;
        if (!A.is_contiguous() || !C.is_contiguous()) return false;
        if (A.dtype() != at::kHalf) return false;
        const bool out_fp32 = C.dtype() == at::kFloat;
        const bool out_fp16 = C.dtype() == at::kHalf;
        if (!out_fp32 && !out_fp16) return false;
        if (packed_ptrs.dtype() != at::kLong || !packed_ptrs.is_contiguous()) return false;

        const int batch = (int) A.size(0);
        const int M = (int) A.size(1);
        const int K_dim = (int) A.size(2);
        const int N = (int) C.size(2);
        if (C.size(0) != batch || C.size(1) != M) return false;
        if (packed_ptrs.numel() < batch) return false;
        if (batch <= 0 || M <= 0 || K_dim <= 0 || N <= 0) return false;
        if ((K_dim & 127) != 0 || (N & 127) != 0) return false;
        if (((uintptr_t) A.data_ptr() & 15u) != 0) return false;

        const BitsK bk = bits_from_K(K_);
        if (bk.half && !mul1) return false;

        const at::cuda::OptionalCUDAGuard device_guard(A.device());
        cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
        const half* a_ptr = reinterpret_cast<const half*>(A.data_ptr());
        const uint16_t* const* ptrs = reinterpret_cast<const uint16_t* const*>(packed_ptrs.data_ptr());
        void* c_ptr = C.data_ptr();

        #define LAUNCH_FUSED(KB, CB, HF) \
            return launch_combo<KB, CB, HF>(a_ptr, ptrs, c_ptr, batch, M, N, K_dim, out_fp32, swizzled, stream)

        if (mul1 && !mcg)
        {
            if (bk.half)
            {
                switch (bk.bits)
                {
                    case 1: LAUNCH_FUSED(1, 2, true);
                    case 2: LAUNCH_FUSED(2, 2, true);
                    case 3: LAUNCH_FUSED(3, 2, true);
                    default: return false;
                }
            }
            else
            {
                switch (bk.bits)
                {
                    case 2: LAUNCH_FUSED(2, 2, false);
                    case 3: LAUNCH_FUSED(3, 2, false);
                    case 4: LAUNCH_FUSED(4, 2, false);
                    case 5: LAUNCH_FUSED(5, 2, false);
                    case 6: LAUNCH_FUSED(6, 2, false);
                    case 7: LAUNCH_FUSED(7, 2, false);
                    case 8: LAUNCH_FUSED(8, 2, false);
                    default: return false;
                }
            }
        }
        else if (mcg && !mul1 && !bk.half)
        {
            switch (bk.bits)
            {
                case 2: LAUNCH_FUSED(2, 1, false);
                case 3: LAUNCH_FUSED(3, 1, false);
                case 4: LAUNCH_FUSED(4, 1, false);
                case 5: LAUNCH_FUSED(5, 1, false);
                case 6: LAUNCH_FUSED(6, 1, false);
                default: return false;
            }
        }
        #undef LAUNCH_FUSED
        return false;
    #else
        return false;
    #endif
}
