// Copyright 2026 ETH Zurich and University of Bologna.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Standalone BatchNorm-at-inference kernel: Y = kappa*X + lambda, per channel.
// `layout` in params.json selects dense (site x channel grid) or csr
// (pattern-preserving over stored nonzeros). Variant selection through
// data.h, not -D flags. See kernels.md for the fold and measurements.

#include "snrt.h"
#include "stddef.h"
#include "runtime.h"
#include "dma.h"
#include "data.h"
#include "bn.h"

typedef LANE_T lane_t;
static_assert(sizeof(lane_t) * SIMD_COLS == sizeof(double),
              "SIMD_COLS lanes of lane_t must exactly fill one 64-bit word");

// Not NUM_WORKERS: with fewer than 8 workers that would be a compute core.
#define IS_DMA_CORE() snrt_is_dm_core()

// The in-binary check is split over the compute cores to cut simulation time;
// it is outside every timed window.
#define VERIFY_CORES 8

double   __attribute__((section(".data"))) res_vals[RES_WORDS];

// Kernel-only cycle counts: worker 0's windows, and _max/_min over workers.
// The expand symbols stay 0 under layout=dense.
uint32_t __attribute__((section(".data"))) cycle_count;    // the affine map
uint32_t __attribute__((section(".data"))) cycle_max;
uint32_t __attribute__((section(".data"))) cycle_min;
uint32_t __attribute__((section(".data"))) cycle_expand;   // kl build, 0 if host
uint32_t __attribute__((section(".data"))) expand_max;
uint32_t __attribute__((section(".data"))) expand_min;

// DMA windows, issue to completion: x in, kappa/lambda source in, y out.
uint32_t __attribute__((section(".data"))) cycle_dma_in;
uint32_t __attribute__((section(".data"))) cycle_dma_kl;
uint32_t __attribute__((section(".data"))) cycle_dma_out;

// Wide window: DMA-in to DMA-out, barriers included. Verify is outside it.
uint32_t __attribute__((section(".data"))) cycle_wide_max;
uint32_t __attribute__((section(".data"))) cycle_wide_min;

// Reduce the per-worker windows parked in TCDM. Both stages, one shape.
static inline void reduce_windows(uint32_t const * const per, uint32_t n,
                                  uint32_t * const mx, uint32_t * const mn) {
    uint32_t hi = 0, lo = 0xFFFFFFFFu;
    for (uint32_t c = 0; c < n; ++c) {
        if (per[c] > hi) hi = per[c];
        if (per[c] < lo) lo = per[c];
    }
    *mx = hi;
    *mn = lo;
}

// ===========================================================================
#if BN_LAYOUT == BN_LAYOUT_DENSE
// ===========================================================================

#if   BN_KERNEL == BN_KERNEL_PLAIN_C
    #define KTYPE bn_apply_c
#elif BN_KERNEL == BN_KERNEL_FP64
    #define KTYPE bn_apply_fp64
#elif BN_KERNEL == BN_KERNEL_FP32X2
    #define KTYPE bn_apply_fp32x2
#elif BN_KERNEL == BN_KERNEL_FP16X4
    #define KTYPE bn_apply_fp16x4
#else
    #error "BN_KERNEL is not one of the values data.h defines, check `kernel` and `mode`"
#endif

static_assert(CWORDS * SIMD_COLS == CHANNELS, "CWORDS must tile CHANNELS");
static_assert(CWORDS % (NUM_WORKERS * UNROLL) == 0,
              "channel words must tile num_workers*unroll (see datagen.py)");
static_assert(CWORDS_PER_CORE * NUM_WORKERS == CWORDS, "channel split must be exact");
static_assert(BLOCKS_PER_CORE * UNROLL == CWORDS_PER_CORE * SITES,
              "frep trip count must cover the core's words exactly");
static_assert(UNROLL == BN_KERNEL_UNROLL,
              "UNROLL must match the selected kernel (see datagen.py)");

typedef struct {
    double x[RES_WORDS];
    double y[RES_WORDS];
    double kl[KL_WORDS];
    uint32_t cyc[NUM_WORKERS];      // each worker's own affine-map window
    uint32_t wide[NUM_WORKERS];     // each worker's wide window
    uint32_t errs[VERIFY_CORES];    // each verifier's share of the mismatches
} tcdm_t;
tcdm_t __tcdm __attribute__((section(".tcdm")));
static_assert(sizeof(tcdm_t) <= 112 * 1024, "TCDM heap overflow (112 KiB usable)");

// Golden is evaluated in the lane dtype op-for-op, so comparison is exact.
// Strided by core, so the shares partition the check.
static inline uint32_t verify_y(uint32_t coreid, uint32_t num_cores) {
    lane_t const * const got = (lane_t const *)res_vals;
    uint32_t errs = 0;
    for (uint32_t i = coreid; i < TOTAL; i += num_cores)
        if ((double)got[i] != (double)golden_y[i]) ++errs;
    return errs;
}

int main() {
    uint32_t coreid = snrt_cluster_core_idx();

    snrt_cluster_hw_barrier();
    volatile uint32_t wide = __rt_get_timer();

    if (IS_DMA_CORE()) {
        volatile uint32_t t = __rt_get_timer();
        snrt_dma_start_1d(__tcdm.x,  x_vals,  sizeof(x_vals),  0);
        snrt_dma_wait_all(0);
        cycle_dma_in = __rt_get_timer() - t;
        t = __rt_get_timer();
        snrt_dma_start_1d(__tcdm.kl, kl_vals, sizeof(kl_vals), 0);
        snrt_dma_wait_all(0);
        cycle_dma_kl = __rt_get_timer() - t;
    }
    snrt_cluster_hw_barrier();

    volatile uint32_t cycles = __rt_get_timer();
    if (coreid < NUM_WORKERS) {
        KTYPE(__tcdm.x  + coreid * CWORDS_PER_CORE,
              __tcdm.y  + coreid * CWORDS_PER_CORE,
              __tcdm.kl + coreid * 2 * CWORDS_PER_CORE,
              BLOCKS_PER_CORE);
    }
    // Fence before the read, else the timer returns issue time.
    __rt_fpu_fence_full();
    cycles = __rt_get_timer() - cycles;
    if (coreid < NUM_WORKERS) __tcdm.cyc[coreid] = cycles;
    snrt_cluster_hw_barrier();

    if (IS_DMA_CORE()) {
        volatile uint32_t t = __rt_get_timer();
        snrt_dma_start_1d(res_vals, __tcdm.y, sizeof(res_vals), 0);
        snrt_dma_wait_all(0);
        cycle_dma_out = __rt_get_timer() - t;
    }
    snrt_cluster_hw_barrier();          // results visible in L3
    wide = __rt_get_timer() - wide;
    if (coreid < NUM_WORKERS) __tcdm.wide[coreid] = wide;

    // Compute cores only, and never more of them than errs[] has room for.
    if (snrt_is_compute_core() && coreid < VERIFY_CORES)
        __tcdm.errs[coreid] = verify_y(coreid, VERIFY_CORES);
    snrt_cluster_hw_barrier();          // every share counted

    if (coreid == 0) {
        cycle_count = cycles;
        reduce_windows(__tcdm.cyc, NUM_WORKERS, &cycle_max, &cycle_min);
        reduce_windows(__tcdm.wide, NUM_WORKERS, &cycle_wide_max, &cycle_wide_min);
        uint32_t errs = 0;
        for (uint32_t c = 0; c < VERIFY_CORES; ++c) errs += __tcdm.errs[c];
        // Clamped: the exit code truncates to 8 bits.
        return errs > 255u ? 255u : errs;
    }
    return 0;
}

// ===========================================================================
#else  // BN_LAYOUT == BN_LAYOUT_CSR
// ===========================================================================

// KTYPE is the apply, same signature (x, y, kl, words) for all variants.
#if   BN_KERNEL == BN_KERNEL_PLAIN_C
    #define KTYPE bn_csr_apply_c
#elif BN_KERNEL == BN_KERNEL_FP64
    #define KTYPE bn_csr_apply_fp64
#elif BN_KERNEL == BN_KERNEL_FP32X2
    #define KTYPE bn_csr_apply_fp32x2
#elif BN_KERNEL == BN_KERNEL_FP16X4
    #define KTYPE bn_csr_apply_fp16x4
#else
    #error "BN_KERNEL is not one of the values data.h defines, check `kernel` and `mode`"
#endif

// ETYPE is the kappa/lambda expand, selected by BN_EXPAND (derived from `mode`
// alone, not `kernel`). Called only when kl_source = expand.
#if   BN_EXPAND == BN_EXPAND_FP64
    #define ETYPE bn_csr_expand_fp64
#elif BN_EXPAND == BN_EXPAND_FP32X2
    #define ETYPE bn_csr_expand_fp32x2
#elif BN_EXPAND == BN_EXPAND_FP16X4
    #define ETYPE bn_csr_expand_fp16x4
#else
    #error "BN_EXPAND is not one of the values data.h defines, check `mode`"
#endif

static_assert(NNZ_WORDS * SIMD_COLS == NNZ_PAD, "NNZ_WORDS must tile NNZ_PAD");
static_assert(WORDS_PER_CORE * NUM_WORKERS == NNZ_WORDS, "word split must be exact");

typedef struct {
    double   x[NNZ_WORDS];
    double   y[NNZ_WORDS];
    double   kl[2 * NNZ_WORDS];     // interleaved kappa/lambda, packed pairs
#if BN_KL_SOURCE == BN_KL_EXPAND
    // O(CHANNELS) tables plus the index list, against the host source's
    // O(nnz) pre-gathered stream. fp64 because the indirect SSR addresses
    // 8-byte words only (bn.h).
    uint16_t idcs[NNZ_PAD];
    double   kappa_d[CHANNELS];
    double   lambda_d[CHANNELS];
#endif
    uint32_t cyc[NUM_WORKERS];      // each worker's own affine-map window
    uint32_t exp[NUM_WORKERS];      // each worker's own expand window
    uint32_t wide[NUM_WORKERS];     // each worker's wide window
    uint32_t errs[VERIFY_CORES];    // each verifier's share of the mismatches
} tcdm_t;
tcdm_t __tcdm __attribute__((section(".tcdm")));
static_assert(sizeof(tcdm_t) <= 112 * 1024, "TCDM heap overflow (112 KiB usable)");

// Only values are checked; idcs/ptrs are untouched by the kernel.
// golden_idcs/golden_ptrs are emitted for a future structural verify.
// Strided by core, as in the dense branch.
static inline uint32_t verify_y(uint32_t coreid, uint32_t num_cores) {
    lane_t const * const got = (lane_t const *)res_vals;
    uint32_t errs = 0;
    for (uint32_t i = coreid; i < NNZ; i += num_cores)   // real nonzeros only
        if ((double)got[i] != (double)golden_y_vals[i]) ++errs;
    return errs;
}

int main() {
    uint32_t coreid = snrt_cluster_core_idx();

    snrt_cluster_hw_barrier();
    volatile uint32_t wide = __rt_get_timer();

    if (IS_DMA_CORE()) {
        volatile uint32_t t = __rt_get_timer();
        snrt_dma_start_1d(__tcdm.x, x_vals, sizeof(x_vals), 0);
        snrt_dma_wait_all(0);
        cycle_dma_in = __rt_get_timer() - t;
        t = __rt_get_timer();
#if BN_KL_SOURCE == BN_KL_HOST
        snrt_dma_start_1d(__tcdm.kl, kl_vals, sizeof(kl_vals), 0);
#else
        snrt_dma_start_1d(__tcdm.idcs,     idcs_vals,     sizeof(idcs_vals),     0);
        snrt_dma_start_1d(__tcdm.kappa_d,  kappa_d_vals,  sizeof(kappa_d_vals),  0);
        snrt_dma_start_1d(__tcdm.lambda_d, lambda_d_vals, sizeof(lambda_d_vals), 0);
#endif
        snrt_dma_wait_all(0);
        cycle_dma_kl = __rt_get_timer() - t;
    }
    snrt_cluster_hw_barrier();

    // Stage 1: build the interleaved kappa/lambda stream if not host-shipped.
    // Timed separately so the expand cost is visible.
    volatile uint32_t t_exp = __rt_get_timer();
#if BN_KL_SOURCE == BN_KL_EXPAND
    if (coreid < NUM_WORKERS) {
        uint32_t const off = coreid * WORDS_PER_CORE;
        ETYPE(__tcdm.kappa_d,  __tcdm.idcs + off * SIMD_COLS,
              __tcdm.kl + 2 * off,     WORDS_PER_CORE);
        ETYPE(__tcdm.lambda_d, __tcdm.idcs + off * SIMD_COLS,
              __tcdm.kl + 2 * off + 1, WORDS_PER_CORE);
    }
#endif
    __rt_fpu_fence_full();
    t_exp = __rt_get_timer() - t_exp;
    if (coreid < NUM_WORKERS) __tcdm.exp[coreid] = t_exp;
    snrt_cluster_hw_barrier();

    // Stage 2: the affine map itself.
    volatile uint32_t cycles = __rt_get_timer();
    if (coreid < NUM_WORKERS) {
        uint32_t const off = coreid * WORDS_PER_CORE;
        KTYPE(__tcdm.x + off, __tcdm.y + off, __tcdm.kl + 2 * off,
              WORDS_PER_CORE);
    }
    // Fence before the read, else the timer returns issue time.
    __rt_fpu_fence_full();
    cycles = __rt_get_timer() - cycles;
    if (coreid < NUM_WORKERS) __tcdm.cyc[coreid] = cycles;
    snrt_cluster_hw_barrier();

    if (IS_DMA_CORE()) {
        volatile uint32_t t = __rt_get_timer();
        snrt_dma_start_1d(res_vals, __tcdm.y, sizeof(res_vals), 0);
        snrt_dma_wait_all(0);
        cycle_dma_out = __rt_get_timer() - t;
    }
    snrt_cluster_hw_barrier();          // results visible in L3
    wide = __rt_get_timer() - wide;
    if (coreid < NUM_WORKERS) __tcdm.wide[coreid] = wide;

    if (snrt_is_compute_core() && coreid < VERIFY_CORES)
        __tcdm.errs[coreid] = verify_y(coreid, VERIFY_CORES);
    snrt_cluster_hw_barrier();          // every share counted

    if (coreid == 0) {
        cycle_count  = cycles;
        cycle_expand = t_exp;
        reduce_windows(__tcdm.cyc, NUM_WORKERS, &cycle_max, &cycle_min);
        reduce_windows(__tcdm.wide, NUM_WORKERS, &cycle_wide_max, &cycle_wide_min);
        reduce_windows(__tcdm.exp, NUM_WORKERS, &expand_max, &expand_min);
        uint32_t errs = 0;
        for (uint32_t c = 0; c < VERIFY_CORES; ++c) errs += __tcdm.errs[c];
        return errs > 255u ? 255u : errs;
    }
    return 0;
}

#endif
