#pragma once
#include <ATen/Tensor.h>

bool exl3_rdna3_fused_bmm
(
    const at::Tensor& A,
    const at::Tensor& packed_ptrs,
    at::Tensor& C,
    float K_,
    bool mcg,
    bool mul1,
    bool swizzled = false
);
