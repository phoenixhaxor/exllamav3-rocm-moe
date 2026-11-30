#pragma once

#include <ATen/Tensor.h>
#include <cuda_runtime.h>

bool rdna3_wmma_gemm_try
(
    const at::Tensor& a,
    const at::Tensor& b,
    at::Tensor& c,
    cudaStream_t stream
);

bool rdna3_wmma_batched_try
(
    const at::Tensor& a,
    const at::Tensor& w,
    at::Tensor& c,
    cudaStream_t stream
);
