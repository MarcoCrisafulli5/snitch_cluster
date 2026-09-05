// Copyright 2026 ETH Zurich and University of Bologna.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Standalone BatchNorm-at-inference kernel: Y = kappa*X + lambda, per channel.
//
// This is the normalisation stage of MS_SSA_Conv (STAtten, arXiv 2409.19764),
// where every one of the four live 1x1 convs is followed by a BN and then a
// LIF.
//
// Two layouts, `layout` in params.json:
//   dense  Y[site][channel] over a [SITES, CHANNELS] grid. Work splits over
//          *channels* so each core owns a disjoint kappa/lambda slice and the
//          TCDM bank conflict a shared table would cause never arises.
//   csr    Pattern-preserving: the affine map over the nonzeros a CSR carries,
//          ptr/idcs unchanged. For the all-CSR conv/BN/LIF path where the
//          expensive dense->CSR compaction is done once, up front. kappa/lambda
//          are gathered per nonzero (bn_csr_gather) then the arithmetic streams
//          like the dense body. Work splits over packed nonzero words.
//
// Everything below is derived from data.h. The KTYPE selection block is the
// only kernel conditional; BN_LAYOUT gates the pipeline shape (there is no -D
// flag).

#include "snrt.h"
#include "stddef.h"
#include "runtime.h"
#include "dma.h"
#include "data.h"
#include "bn.h"

typedef LANE_T lane_t;
static_assert(sizeof(lane_t) * SIMD_COLS == sizeof(double),
              "SIMD_COLS lanes of lane_t must exactly fill one 64-bit word");

#define DMA_CORE NUM_WORKERS

double   __attribute__((section(".data"))) res_vals[RES_WORDS];
uint32_t __attribute__((section(".data"))) cycle_count;    // the affine map
uint32_t __attribute__((section(".data"))) cycle_expand;   // kl build, 0 if host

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
    #error "BN_KERNEL is not one of the values data.h defines -- check `kernel` and `mode`"
#endif

static_assert(CWORDS * SIMD_COLS == CHANNELS, "CWORDS must tile CHANNELS");
static_assert(CWORDS % (NUM_WORKERS * UNROLL) == 0,
              "channel words must tile num_workers*unroll -- see datagen.py");
static_assert(CWORDS_PER_CORE * NUM_WORKERS == CWORDS, "channel split must be exact");
static_assert(BLOCKS_PER_CORE * UNROLL == CWORDS_PER_CORE * SITES,
              "frep trip count must cover the core's words exactly");
static_assert(UNROLL == BN_KERNEL_UNROLL,
              "UNROLL must match the selected kernel -- see datagen.py");

typedef struct {
    double x[RES_WORDS];
    double y[RES_WORDS];
    double kl[KL_WORDS];
} tcdm_t;
tcdm_t __tcdm __attribute__((section(".tcdm")));
static_assert(sizeof(tcdm_t) <= 112 * 1024, "TCDM heap overflow (112 KiB usable)");

static inline uint32_t verify_y(void) {
    lane_t const * const got = (lane_t const *)res_vals;
    uint32_t errs = 0;
    for (uint32_t i = 0; i < TOTAL; ++i)
        if ((double)got[i] != (double)golden_y[i]) ++errs;
    return errs > 255u ? 255u : errs;
}

int main() {
    uint32_t coreid = snrt_cluster_core_idx();

    if (coreid == DMA_CORE) {
        snrt_dma_start_1d(__tcdm.x,  x_vals,  sizeof(x_vals),  0);
        snrt_dma_start_1d(__tcdm.kl, kl_vals, sizeof(kl_vals), 0);
        snrt_dma_wait_all(0);
    }
    snrt_cluster_hw_barrier();

    volatile uint32_t cycles = __rt_get_timer();
    if (coreid < NUM_WORKERS) {
        KTYPE(__tcdm.x  + coreid * CWORDS_PER_CORE,
              __tcdm.y  + coreid * CWORDS_PER_CORE,
              __tcdm.kl + coreid * 2 * CWORDS_PER_CORE,
              BLOCKS_PER_CORE);
    }
    cycles = __rt_get_timer() - cycles;
    __rt_fpu_fence_full();
    snrt_cluster_hw_barrier();

    if (coreid == DMA_CORE) {
        snrt_dma_start_1d(res_vals, __tcdm.y, sizeof(res_vals), 0);
        snrt_dma_wait_all(0);
    }
    snrt_cluster_hw_barrier();

    if (coreid == 0) { cycle_count = cycles; return verify_y(); }
    return 0;
}

// ===========================================================================
#else  // BN_LAYOUT == BN_LAYOUT_CSR
// ===========================================================================

// KTYPE is the apply, selected by `kernel` x `mode` as everywhere else. Both
// variants take one signature -- (x, y, kl, words) -- so the call site is
// unconditional; the plain-C reference reads the same interleaved kl stream.
#if   BN_KERNEL == BN_KERNEL_PLAIN_C
    #define KTYPE bn_csr_apply_c
#elif BN_KERNEL == BN_KERNEL_FP64
    #define KTYPE bn_csr_apply_fp64
#elif BN_KERNEL == BN_KERNEL_FP32X2
    #define KTYPE bn_csr_apply_fp32x2
#elif BN_KERNEL == BN_KERNEL_FP16X4
    #define KTYPE bn_csr_apply_fp16x4
#else
    #error "BN_KERNEL is not one of the values data.h defines -- check `kernel` and `mode`"
#endif

// ETYPE is the kappa/lambda expand. It is selected by BN_EXPAND, which datagen
// derives from `mode` alone -- how many lanes get packed into a word is a lane
// -width property, not a kernel choice, so the plain-C apply pairs with the
// same expand its SIMD sibling does. Bound unconditionally; called only when
// kl_source = expand.
#if   BN_EXPAND == BN_EXPAND_FP64
    #define ETYPE bn_csr_expand_fp64
#elif BN_EXPAND == BN_EXPAND_FP32X2
    #define ETYPE bn_csr_expand_fp32x2
#elif BN_EXPAND == BN_EXPAND_FP16X4
    #define ETYPE bn_csr_expand_fp16x4
#else
    #error "BN_EXPAND is not one of the values data.h defines -- check `mode`"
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
    // 8-byte words only -- bn.h.
    uint16_t idcs[NNZ_PAD];
    double   kappa_d[CHANNELS];
    double   lambda_d[CHANNELS];
#endif
} tcdm_t;
tcdm_t __tcdm __attribute__((section(".tcdm")));
static_assert(sizeof(tcdm_t) <= 112 * 1024, "TCDM heap overflow (112 KiB usable)");

// idcs / ptrs are pattern-preserving -- the kernel never writes them, so only
// the values are checked. datagen emits golden_idcs / golden_ptrs for a
// future verify.py that reads the input CSR back and diffs, but nothing writes
// those arrays today.
static inline uint32_t verify_y(void) {
    lane_t const * const got = (lane_t const *)res_vals;
    uint32_t errs = 0;
    for (uint32_t i = 0; i < NNZ; ++i)               // real nonzeros only
        if ((double)got[i] != (double)golden_y_vals[i]) ++errs;
    return errs > 255u ? 255u : errs;
}

int main() {
    uint32_t coreid = snrt_cluster_core_idx();

    if (coreid == DMA_CORE) {
        snrt_dma_start_1d(__tcdm.x, x_vals, sizeof(x_vals), 0);
#if BN_KL_SOURCE == BN_KL_HOST
        snrt_dma_start_1d(__tcdm.kl, kl_vals, sizeof(kl_vals), 0);
#else
        snrt_dma_start_1d(__tcdm.idcs,     idcs_vals,     sizeof(idcs_vals),     0);
        snrt_dma_start_1d(__tcdm.kappa_d,  kappa_d_vals,  sizeof(kappa_d_vals),  0);
        snrt_dma_start_1d(__tcdm.lambda_d, lambda_d_vals, sizeof(lambda_d_vals), 0);
#endif
        snrt_dma_wait_all(0);
    }
    snrt_cluster_hw_barrier();

    // Stage 1: build the interleaved kappa/lambda stream, if it was not
    // shipped. Splits over the same disjoint word ranges the apply uses -- no
    // running total, so it parallelises across all workers. Timed separately:
    // it is the cost the host-side source is trading away, and a stage outside
    // the timed region is a stage being quoted as free.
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
    t_exp = __rt_get_timer() - t_exp;
    __rt_fpu_fence_full();
    snrt_cluster_hw_barrier();

    // Stage 2: the affine map itself.
    volatile uint32_t cycles = __rt_get_timer();
    if (coreid < NUM_WORKERS) {
        uint32_t const off = coreid * WORDS_PER_CORE;
        KTYPE(__tcdm.x + off, __tcdm.y + off, __tcdm.kl + 2 * off,
              WORDS_PER_CORE);
    }
    cycles = __rt_get_timer() - cycles;
    __rt_fpu_fence_full();
    snrt_cluster_hw_barrier();

    if (coreid == DMA_CORE) {
        snrt_dma_start_1d(res_vals, __tcdm.y, sizeof(res_vals), 0);
        snrt_dma_wait_all(0);
    }
    snrt_cluster_hw_barrier();

    if (coreid == 0) {
        cycle_count  = cycles;
        cycle_expand = t_exp;
        return verify_y();
    }
    return 0;
}

#endif
