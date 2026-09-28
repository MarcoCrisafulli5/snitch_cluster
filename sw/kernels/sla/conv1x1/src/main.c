// Copyright 2026 ETH Zurich and University of Bologna.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// The 1x1 convolution of MS_SSA_Conv (STAtten, arXiv 2409.19764):
//     out[site][cout] = sum over cin of x[site][cin] * W[cin][cout]
// with x binary, so it is a sum of the weight rows the active channels select.
// The maths, the layout and the register budget are in conv1x1.h.
//
// This file is a small pipeline, not a single kernel:
//
//     conv  ->  [compact to CSR, if layout=csr]  ->  [BN, if fused]
//
// The conv stage is one of two engines -- `indir` (explicit slli/add/fld) or
// `innerp` (sla/snn's fadd_simd inner-product kernel) selected by
// CONV_KERNEL, which datagen.py resolves from `kernel` x `mode` x `engine` in
// params.json. That selection block is the only variant conditional here; the
// BN and compaction stages are gated by CONV_FUSE_BN / CONV_OUT_CSR, which are
// datagen-emitted 0/1 pipeline-shape constants, not kernel choices (the same
// structure sla/snn_merge uses). 



#include "snrt.h"
#include "stddef.h"
#include "runtime.h"
#include "dma.h"
#include "data.h"
#include "conv1x1.h"

#if CONV_FUSE_BN
#include "bn.h"          // sla/bn/src, on the include path via app.mk
#endif

// -- the one selection block: bind the conv engine to KTYPE + its index array
#if   CONV_KERNEL == CONV_KERNEL_PLAIN_C
    #define KTYPE      conv1x1_c
    #define KIDX       __tcdm.idx
    #define MODE_NAME  "plain C"
#elif CONV_KERNEL == CONV_KERNEL_FP64
    #define KTYPE      conv1x1_fp64
    #define KIDX       __tcdm.idx
    #define MODE_NAME  "indir fp64"
#elif CONV_KERNEL == CONV_KERNEL_FP32X2
    #define KTYPE      conv1x1_fp32x2
    #define KIDX       __tcdm.idx
    #define MODE_NAME  "indir fp32x2"
#elif CONV_KERNEL == CONV_KERNEL_FP16X4
    #define KTYPE      conv1x1_fp16x4
    #define KIDX       __tcdm.idx
    #define MODE_NAME  "indir fp16x4"
#elif CONV_KERNEL == CONV_KERNEL_INNERP_FP64
    #define KTYPE      conv1x1_innerp_fp64
    #define KIDX       __tcdm.idx_b
    #define MODE_NAME  "innerp fp64"
#elif CONV_KERNEL == CONV_KERNEL_INNERP_FP32X2
    #define KTYPE      conv1x1_innerp_fp32x2
    #define KIDX       __tcdm.idx_b
    #define MODE_NAME  "innerp fp32x2"
#elif CONV_KERNEL == CONV_KERNEL_INNERP_FP16X4
    #define KTYPE      conv1x1_innerp_fp16x4
    #define KIDX       __tcdm.idx_b
    #define MODE_NAME  "innerp fp16x4"
#else
    #error "CONV_KERNEL is not one of the values data.h defines -- check `kernel`, `mode` and `engine` in data/params.json"
#endif

// BTYPE is the fused BatchNorm, selected by lane width alone
#if CONV_FUSE_BN
#if   CONV_BN == CONV_BN_FP64
    #define BTYPE bn_csr_apply_fp64
#elif CONV_BN == CONV_BN_FP32X2
    #define BTYPE bn_csr_apply_fp32x2
#elif CONV_BN == CONV_BN_FP16X4
    #define BTYPE bn_csr_apply_fp16x4
#else
    #error "CONV_BN is not one of the values data.h defines -- check `mode`"
#endif
#endif

typedef LANE_T lane_t;

static_assert(sizeof(lane_t) * SIMD_COLS == sizeof(double),
              "SIMD_COLS lanes of lane_t must exactly fill one 64-bit word");
static_assert(SITES_PER_CORE * NUM_WORKERS == SITES, "site split must be exact");
#if CONV_ENGINE == CONV_ENGINE_INDIR
static_assert(COUT_WORDS * SIMD_COLS == COUT, "COUT_WORDS must tile COUT");
static_assert(NTILES * ACC_WORDS == COUT_WORDS,
              "cout tiles must cover the row exactly -- see datagen.py");
// The `indir` kernel turns a channel index into a row address with one shift.
static_assert((1u << ROW_SHIFT) == COUT_WORDS * 8,
              "ROW_SHIFT must be log2 of the W row size in bytes");
#else
// `innerp` carries the W-row stride in the index; datagen.py checks the uint16
// bound. The shift is unused.
static_assert((uint32_t)(CIN - 1) * COUT_WORDS <= 0xFFFFu,
              "scaled index (channel*COUT_WORDS) must fit uint16 -- PLAN.md S3");
#endif

// Not NUM_WORKERS: with fewer than 8 workers that would be a compute core.
#define IS_DMA_CORE() snrt_is_dm_core()

// Raw dense kernel output: packed 64-bit words, reinterpreted as lane_t on
// verify. Always produced; the CSR output (when requested) is compacted from it.
double __attribute__((section(".data"))) res_vals[RES_WORDS];

#if CONV_OUT_CSR
// Row-sparse container: <= SITES non-empty rows of COUT values each.
double   __attribute__((section(".data"))) res_csr_vals[CSR_WORDS];
uint16_t __attribute__((section(".data"))) res_csr_idcs[TOTAL];
uint32_t __attribute__((section(".data"))) res_csr_ptrs[SITES + 1];
uint32_t __attribute__((section(".data"))) res_csr_nnz;
#endif

// Per-stage cycle counts of worker 0 (core 0 for the single-core stages).
uint32_t __attribute__((section(".data"))) cycle_count;    // the conv itself
uint32_t __attribute__((section(".data"))) cycle_compact;  // CSR compaction
uint32_t __attribute__((section(".data"))) cycle_bn;       // fused CSR BN, slowest worker

// DMA windows, issue to completion: W+idx+ptr in, kappa/lambda in, result out.
uint32_t __attribute__((section(".data"))) cycle_dma_in;
uint32_t __attribute__((section(".data"))) cycle_dma_kl;
uint32_t __attribute__((section(".data"))) cycle_dma_out;

// The conv splits over sites and CSR rows have unequal length, so worker 0's
// window is not the kernel's cost. 
// cycle_max is the slowest worker
// cycle_min is the fastest worker
uint32_t __attribute__((section(".data"))) cycle_max;
uint32_t __attribute__((section(".data"))) cycle_min;

// Wide window: DMA-in to DMA-out of the whole pipeline, barriers included.
uint32_t __attribute__((section(".data"))) cycle_wide_max;
uint32_t __attribute__((section(".data"))) cycle_wide_min;

typedef struct {
    double   w[W_WORDS];
    double   out[RES_WORDS];
#if CONV_ENGINE == CONV_ENGINE_INNERP
    // Pre-scaled by datagen; the unscaled uint32 index is never loaded.
    uint16_t idx_b[NNZ];
#else
    uint32_t idx[NNZ];
#endif
    uint32_t ptr[SITES + 1];
    uint32_t cycles[NUM_WORKERS];   // each worker's own kernel window
    uint32_t wide[NUM_WORKERS];     // each worker's wide window
#if CONV_OUT_CSR
    // CSR_WORDS, not TOTAL: the container holds TOTAL *lanes*, which is
    // TOTAL/SIMD_COLS 64-bit words. See datagen.py.
    double   csr_vals[CSR_WORDS];
    uint16_t csr_idcs[TOTAL];
    uint32_t csr_ptrs[SITES + 1];
#endif
    // Last, so fused and unfused builds share the same TCDM layout.
#if CONV_FUSE_BN
    double   kl[2 * OUT_WORDS];     // interleaved kappa/lambda, from datagen
    uint32_t bn[NUM_WORKERS];       // each worker's fused-BN window
#endif
} tcdm_t;

tcdm_t __tcdm __attribute__((section(".tcdm")));

static_assert(sizeof(tcdm_t) <= 112 * 1024, "TCDM heap overflow (112 KiB usable)");

// The golden sums the same rows in the same order in the lane dtype, so this is
// equality, not a tolerance check. main()'s return value is the 8-bit exit code
static inline uint32_t verify_dense(void) {
    lane_t const * const got = (lane_t const *)res_vals;
    lane_t const * const exp = (lane_t const *)golden_out;
    uint32_t errs = 0;
    for (uint32_t i = 0; i < TOTAL; ++i)
        if ((double)got[i] != (double)exp[i]) ++errs;
    return errs > 255u ? 255u : errs;
}

#if CONV_OUT_CSR
static inline uint32_t verify_csr(void) {
    lane_t const * const got = (lane_t const *)res_csr_vals;
    lane_t const * const exp = (lane_t const *)golden_csr_vals;
    uint32_t errs = 0;
    if (res_csr_nnz != OUT_NNZ) ++errs;
    for (uint32_t i = 0; i < OUT_NNZ; ++i) {
        if ((double)got[i] != (double)exp[i]) ++errs;
        if (res_csr_idcs[i] != golden_csr_idcs[i]) ++errs;
    }
    for (uint32_t s = 0; s <= SITES; ++s)
        if (res_csr_ptrs[s] != golden_csr_ptrs[s]) ++errs;
    return errs > 255u ? 255u : errs;
}
#endif

int main() {
    uint32_t coreid = snrt_cluster_core_idx();

    // Every core opens the wide window at the same cycle, before any transfer.
    snrt_cluster_hw_barrier();
    volatile uint32_t wide = __rt_get_timer();

    if (IS_DMA_CORE()) {
        volatile uint32_t t = __rt_get_timer();
        snrt_dma_start_1d(__tcdm.w,   w_vals,   sizeof(w_vals),   0);
#if CONV_ENGINE == CONV_ENGINE_INNERP
        snrt_dma_start_1d(__tcdm.idx_b, idx_b_vals, sizeof(idx_b_vals), 0);
#else
        snrt_dma_start_1d(__tcdm.idx,   idx_vals,   sizeof(idx_vals),   0);
#endif
        snrt_dma_start_1d(__tcdm.ptr, ptr_vals, sizeof(ptr_vals), 0);
        snrt_dma_wait_all(0);
        cycle_dma_in = __rt_get_timer() - t;
#if CONV_FUSE_BN
        // Waited on separately so its cost is its own number.
        t = __rt_get_timer();
        snrt_dma_start_1d(__tcdm.kl, kl_vals, sizeof(kl_vals), 0);
        snrt_dma_wait_all(0);
        cycle_dma_kl = __rt_get_timer() - t;
#endif
    }
    snrt_cluster_hw_barrier();          // weights and index structure in TCDM

    volatile uint32_t cycles = __rt_get_timer();
    if (coreid < NUM_WORKERS) {
        KTYPE(__tcdm.w,
              KIDX,
              __tcdm.ptr + coreid * SITES_PER_CORE,
              __tcdm.out + coreid * SITES_PER_CORE * COUT_WORDS,
              SITES_PER_CORE);
    }
    // Fence before the read, else the timer returns issue time.
    __rt_fpu_fence_full();
    cycles = __rt_get_timer() - cycles;
    if (coreid < NUM_WORKERS) __tcdm.cycles[coreid] = cycles;
    snrt_cluster_hw_barrier();          // convolution complete

#if !CONV_OUT_CSR
    if (IS_DMA_CORE()) {
        volatile uint32_t t = __rt_get_timer();
        snrt_dma_start_1d(res_vals, __tcdm.out, sizeof(res_vals), 0);
        snrt_dma_wait_all(0);
        cycle_dma_out = __rt_get_timer() - t;
    }
    snrt_cluster_hw_barrier();
#else
    // Single-core: out_ptrs is a running total.
    if (coreid == 0) {
        volatile uint32_t t = __rt_get_timer();
        res_csr_nnz = conv_compact_csr(__tcdm.out, __tcdm.ptr,
                                       __tcdm.csr_vals, __tcdm.csr_idcs,
                                       __tcdm.csr_ptrs, SITES);
        __rt_fpu_fence_full();
        cycle_compact = __rt_get_timer() - t;
    }
    // The compaction stores fp16 through the FPU; the stores must retire
    // before anything else reads the buffer.
    __rt_fpu_fence_full();
    snrt_cluster_hw_barrier();

#if CONV_FUSE_BN
    // Pattern-preserving CSR BatchNorm, in place, over all eight workers.
    volatile uint32_t t_bn = __rt_get_timer();
    if (coreid < NUM_WORKERS) {
        uint32_t const off = coreid * OUT_WORDS_PER_CORE;
        BTYPE(__tcdm.csr_vals + off, __tcdm.csr_vals + off,
              __tcdm.kl + 2 * off, OUT_WORDS_PER_CORE);
    }
    __rt_fpu_fence_full();
    t_bn = __rt_get_timer() - t_bn;
    if (coreid < NUM_WORKERS) __tcdm.bn[coreid] = t_bn;
    snrt_cluster_hw_barrier();
#endif
    if (IS_DMA_CORE()) {
        volatile uint32_t t = __rt_get_timer();
        snrt_dma_start_1d(res_csr_vals, __tcdm.csr_vals, sizeof(res_csr_vals), 0);
        snrt_dma_start_1d(res_csr_idcs, __tcdm.csr_idcs, sizeof(res_csr_idcs), 0);
        snrt_dma_start_1d(res_csr_ptrs, __tcdm.csr_ptrs, sizeof(res_csr_ptrs), 0);
        snrt_dma_wait_all(0);
        cycle_dma_out = __rt_get_timer() - t;
    }
    snrt_cluster_hw_barrier();
#endif

    wide = __rt_get_timer() - wide;
    if (coreid < NUM_WORKERS) __tcdm.wide[coreid] = wide;

#if CONV_OUT_CSR
    // Dense scratch, for the pre-BN check only: outside the window.
    if (IS_DMA_CORE()) {
        snrt_dma_start_1d(res_vals, __tcdm.out, sizeof(res_vals), 0);
        snrt_dma_wait_all(0);
    }
    snrt_cluster_hw_barrier();
#endif

    if (coreid == 0) {
#if CONV_FUSE_BN
        cycle_bn = 0;
        for (uint32_t c = 0; c < NUM_WORKERS; ++c)
            if (__tcdm.bn[c] > cycle_bn) cycle_bn = __tcdm.bn[c];
#endif
        cycle_count = cycles;
        cycle_max = 0;
        cycle_min = 0xFFFFFFFFu;
        cycle_wide_max = 0;
        cycle_wide_min = 0xFFFFFFFFu;
        for (uint32_t c = 0; c < NUM_WORKERS; ++c) {
            if (__tcdm.cycles[c] > cycle_max) cycle_max = __tcdm.cycles[c];
            if (__tcdm.cycles[c] < cycle_min) cycle_min = __tcdm.cycles[c];
            if (__tcdm.wide[c] > cycle_wide_max) cycle_wide_max = __tcdm.wide[c];
            if (__tcdm.wide[c] < cycle_wide_min) cycle_wide_min = __tcdm.wide[c];
        }
        uint32_t errs = verify_dense();
#if CONV_OUT_CSR
        errs += verify_csr();
#endif
        return errs > 255u ? 255u : errs;
    }
    return 0;
}
