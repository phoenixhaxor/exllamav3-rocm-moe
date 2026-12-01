#!/usr/bin/env bash
# Production ROCm / RDNA3 (RX 7900 XTX + Ryzen AVX-512) environment & thermal guardrails.
# Usage:
#   source rocm_tests/rocm_env_and_thermal.sh            # export recommended env vars
#   bash rocm_tests/rocm_env_and_thermal.sh --apply-cap 305  # also cap GPU socket power (watts)
#   bash rocm_tests/rocm_env_and_thermal.sh --status     # print GPU/CPU thermals & power

# 1. Prevent ROCm KFD `userptr` MMU-notifier eviction hangs under heavy host RAM allocation
#    (53+ GB pinned CPU MoE arena + host KV stream + n-gram cache on 64 GB RAM systems).
export HSA_USERPTR_FOR_PAGED_MEM=0

# 2. Lossless quality + full RDNA3 / Zen 4 acceleration defaults:
export EXL3_MOE_TAIL_SKIP=0           # 0 = lossless (never drop routed CPU experts)
export EXL3_MOE_TAIL_RENORM=1         # if EXL3_MOE_TAIL_SKIP > 0 is ever set, preserve per-row weight sum
export EXL3_MOE_FUSED_DET=1           # bitwise-deterministic slot+gather MoE reduction
export EXL3_ROUTING_DET=1             # deterministic int8 Ozaki router GEMM on ROCm (<=32.25 KB LDS)
export EXL3_RDNA3_WMMA=1              # native RDNA3 Wave32 WMMA FP32-accum GEMM (avoids rocBLAS 16 TFLOPS cliff)
export EXL3_RDNA3_FUSED_BMM=1         # native RDNA3 fused EXL3-WMMA MoE batched linear (skips Wu/scratch1 slabs)
export EXL3_RDNA3_QSA=1               # native RDNA3 Wave32 QSA sparse attention split+combine
export EXL3_RDNA3_QSA_MIN_R=2         # use Triton fast path for single-row R=1 decode, native RDNA3 for R>=2
export EXL3_MOE_RECON_MIN_ROWS=2      # batch GPU experts >=3 rows at prefill (avoids 50k serial launches/chunk)
export EXL3_MOE_WATERFILL=1           # non-uniform per-layer GPU expert slot budget from stats JSON
export EXL3_MOE_DIRECT_SWIZZLE=1      # direct swizzled GPU reconstruct (skip moe_unswizzle_trellis + native_slots)
export EXL3_PREFILL_GROUP=1           # safe grouped concurrent prefill (greenlet isolation, zero permanent VRAM)
export EXL3_PREFILL_GROUP_MAX_TOKENS=4096 # cap grouped prefill token sum to protect 512K VRAM headroom
export EXL3_MOE_ASYNC_SWAP=1          # zero-stall background expert swap stream + batched multi-layer IPC
export EXL3_MOE_ASYNC_SWAP_BATCH=12   # experts staged per micro-batch (~34 MB transient VRAM)
export EXL3_NGRAM_CACHE_MB=512        # 512 MB 64-shard C++ RAM row cache (~4.2M hot 102B n-gram rows)
export EXL3_NGRAM_THREADS=8           # saturate NVMe QD without preempting pinned CPU MoE worker cores
export EXL3_MOE_IDLE_SLEEP_US=1000    # 1 ms deep-idle worker sleep (>55 ms idle) so CPU CCDs enter C6

# Optional strict bitwise reproducibility mode (disables midstream FP16<->INT8 expert migration):
# export EXL3_MOE_CPU_SWAP=0

print_thermal_status() {
    echo "=== ROCm GPU Thermal & Power Status ==="
    if command -v rocm-smi >/dev/null 2>&1; then
        rocm-smi --showtemp --showpower --showmaxpower --showclocks --showmeminfo vram
    else
        echo "rocm-smi not found in PATH"
    fi
    echo ""
    echo "=== Host CPU & Chassis Sensors ==="
    if command -v sensors >/dev/null 2>&1; then
        sensors
    else
        for z in /sys/class/thermal/thermal_zone*; do
            [ -r "$z/temp" ] && printf "%s (%s): %s mC\n" "$(basename "$z")" "$(cat "$z/type" 2>/dev/null)" "$(cat "$z/temp")"
        done
    fi
}

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    case "${1:-}" in
        --status)
            print_thermal_status
            ;;
        --apply-cap)
            WATTS="${2:-305}"
            echo "Applying GPU power cap: ${WATTS} W (prevents 110C junction hotspot thermal shutdown on sustained decode/prefill)..."
            sudo rocm-smi -d 0 --setpoweroverdrive "${WATTS}"
            print_thermal_status
            ;;
        --enable-thp)
            echo "Enabling 2MB THP for shmem memfd CPU MoE arena (shmem_enabled=within_size, defrag=defer+madvise)..."
            echo within_size | sudo tee /sys/kernel/mm/transparent_hugepage/shmem_enabled >/dev/null
            echo defer+madvise | sudo tee /sys/kernel/mm/transparent_hugepage/defrag >/dev/null
            cat /sys/kernel/mm/transparent_hugepage/shmem_enabled
            cat /sys/kernel/mm/transparent_hugepage/defrag
            grep -E 'ShmemHugePages|Huge' /proc/meminfo
            ;;
        *)
            print_thermal_status
            echo ""
            echo "Tip: source this script before starting TabbyAPI / ExLlamaV3, or run:"
            echo "  bash rocm_tests/rocm_env_and_thermal.sh --apply-cap 305"
            ;;
    esac
fi
