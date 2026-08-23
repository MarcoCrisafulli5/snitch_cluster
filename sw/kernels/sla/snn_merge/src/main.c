// Copyright 2026 ETH Zurich and University of Bologna.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// The merged pipeline, end to end on one cluster:
//
//   A  K, V generated host-side as binary [seq, hd] fp64          (datagen.py)
//   B  K^T  = transpose(K)                                        sm_transpose
//   C  K^T -> CSR (a_vals / a_idcs / a_ptrs)                      sm_to_csr
//   D  res  = K^T @ V, CSR rows split over the workers            sm_spmm
//
// Step C is run twice: once over the materialised K^T from step B, and once
// straight over K with the transpose folded into the read strides. Both must
// produce the same CSR, so the pair measures what materialising the transpose
// actually costs
//
// Every stage is compared against its own golden at atol = 0. Nothing here
// rounds: the transpose and the compaction are pure moves, and the product is a
// sum of 0/1 values small enough to be exact in fp64.
//
// Each kernel and its plain-C reference write *separate* buffers.

#include "snrt.h"
#include "stddef.h"
#include "runtime.h"
#include "dma.h"
#include "data.h"
#include "snn_merge.h"

#define DMA_CORE  NUM_WORKERS
#define MAX_NNZ   (CSR_ROWS * CSR_COLS)

// Every plain-C reference costs a second copy of its output. That is affordable
// at toy sizes and not at the real one: K^T V is [hd, hd], so the result grows
// as hd^2 while the operands grow as seq*hd, and at head_dim = 96 a single fp64
// result is 96*96*8 = 73.7 kB against 128 kB of TCDM -- two do not fit.
//
// SM_PLAIN_C = 1 (the default) runs them; `SNN_MERGE_DEFS=-DSM_PLAIN_C=0`
// drops them. Verification coverage is unchanged either way: data.h's goldens
// are the reference, and the plain-C twins were only ever a second opinion plus
// a cycle baseline. What is lost at 0 is that baseline, so the *_c cycle counts
// read 0 and verify.py says n/a.
//
// Remember `rm build/snn_merge.elf build/snn_merge.d` when switching -- make
// does not track the *_DEFS variables (notes/build-run-measure.md).
#ifndef SM_PLAIN_C
#define SM_PLAIN_C 1
#endif

// Outputs, in L3 so verify.py can read them back after simulation.
double   __attribute__((section(".data"))) res_kt[CSR_ROWS * CSR_COLS];
double   __attribute__((section(".data"))) res_a_vals[MAX_NNZ];
uint16_t __attribute__((section(".data"))) res_a_idcs[MAX_NNZ];
uint32_t __attribute__((section(".data"))) res_a_ptrs[CSR_ROWS + 1];
double   __attribute__((section(".data"))) res_out[RES_LEN];
uint32_t __attribute__((section(".data"))) res_nnz, res_nnz_fused, res_nnz_c;

// Cycles. The single-core stages report one number; the product reports worker
// 0 and the slowest worker (the CSR is not load-balanced).
uint32_t __attribute__((section(".data"))) cycle_transpose, cycle_transpose_c;
uint32_t __attribute__((section(".data"))) cycle_csr, cycle_csr_fused, cycle_csr_c;
uint32_t __attribute__((section(".data"))) cycle_spmm, cycle_spmm_max, cycle_spmm_c;
uint32_t __attribute__((section(".data"))) busy_spmm;

typedef struct {
    double   k [SEQ_LEN * HEAD_DIM];
    double   v [SEQ_LEN * HEAD_DIM];
    double   kt  [CSR_ROWS * CSR_COLS];     // step B, streamed
    // Step C, from the materialised K^T and fused straight off K. Separate
    // buffers so neither can stand in for the other.
    double   a_vals[MAX_NNZ]; uint16_t a_idcs[MAX_NNZ]; uint32_t a_ptrs[CSR_ROWS + 1];
    double   f_vals[MAX_NNZ]; uint16_t f_idcs[MAX_NNZ]; uint32_t f_ptrs[CSR_ROWS + 1];
    double   res  [RES_LEN];                // step D, streamed
    uint32_t cycles[NUM_WORKERS];
#if SM_PLAIN_C
    double   kt_c[CSR_ROWS * CSR_COLS];     // step B, plain C
    double   c_vals[MAX_NNZ]; uint16_t c_idcs[MAX_NNZ]; uint32_t c_ptrs[CSR_ROWS + 1];
    double   res_c[RES_LEN];                // step D, plain C
    uint32_t cycles_c[NUM_WORKERS];
#endif
} tcdm_t;

tcdm_t __tcdm __attribute__((section(".tcdm")));

// 112 KiB, not the cluster's full 128 -- the rest is stack and runtime state.
// This is the same limit datagen.py's validate_tcdm_footprint() enforces
// (TCDM_HEAP_SIZE, util/sim/data_utils_SNN.py), so the two agree by
// construction rather than by luck.
static_assert(sizeof(tcdm_t) <= 112 * 1024, "TCDM heap overflow (112 KiB usable)");
static_assert(RES_LEN == HEAD_DIM * HEAD_DIM, "res is [hd, hd]");
static_assert(CSR_ROWS == HEAD_DIM && CSR_COLS == SEQ_LEN, "K^T is [hd, seq]");

int main() {
    uint32_t const coreid = snrt_cluster_core_idx();
    uint32_t       t;

    if (coreid == DMA_CORE) {
        snrt_dma_start_1d(__tcdm.k, k_src, sizeof(k_src), 0);
        snrt_dma_start_1d(__tcdm.v, v_src, sizeof(v_src), 0);
        snrt_dma_wait_all(0);
    }
    snrt_cluster_hw_barrier();

    // --STEP B: K^T, and STEP C: K^T -> CSR ----------------------------------------
    // Both single-core: at the toy sizes 256 words is well under the ~480-cycle
    // fixed cost of splitting a copy eight ways (notes/kernels.md). One real
    // (chunk, head) slice is seq x hd = 8 x 96, so 768 words -- still small, and
    // the compaction cannot be split at all while a_ptrs is a running total.
    if (coreid == 0) {
        // K^T streamed
        t = __rt_get_timer();
        sm_transpose(__tcdm.k, __tcdm.kt, SEQ_LEN, HEAD_DIM);
        __rt_fpu_fence_full();
        cycle_transpose = __rt_get_timer() - t;

#if SM_PLAIN_C
        // K^T plain C
        t = __rt_get_timer();
        sm_transpose_c(__tcdm.k, __tcdm.kt_c, SEQ_LEN, HEAD_DIM);
        __rt_fpu_fence_full();
        cycle_transpose_c = __rt_get_timer() - t;
#endif

        // K^T to CSR streamed
        t = __rt_get_timer();
        res_nnz = sm_to_csr(__tcdm.kt, CSR_ROWS, CSR_COLS, CSR_COLS, 1,
                            __tcdm.a_vals, __tcdm.a_idcs, __tcdm.a_ptrs);
        cycle_csr = __rt_get_timer() - t;

        // Fused: the same CSR read straight off K, transpose expressed as
        // strides. Step B never happens, and this is the version a pipeline
        // would actually run.
        t = __rt_get_timer();
        res_nnz_fused = sm_to_csr(__tcdm.k, CSR_ROWS, CSR_COLS, 1, HEAD_DIM,
                                  __tcdm.f_vals, __tcdm.f_idcs, __tcdm.f_ptrs);
        cycle_csr_fused = __rt_get_timer() - t;
        
#if SM_PLAIN_C
        // K^T to CSR plain C
        t = __rt_get_timer();
        res_nnz_c = sm_to_csr_c(__tcdm.kt, CSR_ROWS, CSR_COLS, CSR_COLS, 1,
                                __tcdm.c_vals, __tcdm.c_idcs, __tcdm.c_ptrs);
        cycle_csr_c = __rt_get_timer() - t;
#endif
    }
    snrt_cluster_hw_barrier();

    // -- STEP D: res = K^T @ V --------------------------------------------------
    // Split on whole CSR rows, which is also what keeps the output slices
    // disjoint. Rows are not equal length, so the slowest worker is the number
    // that matters.
    if (coreid < NUM_WORKERS) {
        uint32_t const r0 = (coreid * CSR_ROWS) / NUM_WORKERS;
        uint32_t const r1 = ((coreid + 1) * CSR_ROWS) / NUM_WORKERS;

        t = __rt_get_timer();
        sm_spmm(__tcdm.a_vals, __tcdm.a_idcs, __tcdm.a_ptrs,
                __tcdm.v, HEAD_DIM, r0, r1, __tcdm.res);
        __rt_fpu_fence_full();
        __tcdm.cycles[coreid] = __rt_get_timer() - t;

#if SM_PLAIN_C
        // The reference runs the *same* split, so the two numbers differ only
        // in the kernel. Timing a single-core reference against one worker's
        // slice would quietly fold the 8x into the speedup.
        t = __rt_get_timer();
        sm_spmm_c(__tcdm.a_vals, __tcdm.a_idcs, __tcdm.a_ptrs,
                  __tcdm.v, HEAD_DIM, r0, r1, __tcdm.res_c);
        __rt_fpu_fence_full();
        __tcdm.cycles_c[coreid] = __rt_get_timer() - t;
#endif
    }
    snrt_cluster_hw_barrier();

    if (coreid == 0) {
        uint32_t m = 0, mc = 0, n = 0;
        for (uint32_t c = 0; c < NUM_WORKERS; ++c) {
            if (__tcdm.cycles  [c] > m)  m  = __tcdm.cycles[c];
            n += (__tcdm.cycles[c] != 0);
#if SM_PLAIN_C
            if (__tcdm.cycles_c[c] > mc) mc = __tcdm.cycles_c[c];
#endif
        }
        cycle_spmm     = __tcdm.cycles[0];
        cycle_spmm_max = m;
        cycle_spmm_c   = mc;
        busy_spmm      = n;
    }
    snrt_cluster_hw_barrier();

    if (coreid == DMA_CORE) {
        snrt_dma_start_1d(res_kt,     __tcdm.kt,     sizeof(res_kt), 0);
        snrt_dma_start_1d(res_a_vals, __tcdm.a_vals, sizeof(res_a_vals), 0);
        snrt_dma_start_1d(res_a_idcs, __tcdm.a_idcs, sizeof(res_a_idcs), 0);
        snrt_dma_start_1d(res_a_ptrs, __tcdm.a_ptrs, sizeof(res_a_ptrs), 0);
        snrt_dma_start_1d(res_out,    __tcdm.res,    sizeof(res_out), 0);
        snrt_dma_wait_all(0);
    }
    snrt_cluster_hw_barrier();

    if (coreid != 0) return 0;

    // -- verify -------------------------------------------------------------
    uint32_t errs = 0;

    // B: the transpose, against the golden.
    for (uint32_t i = 0; i < CSR_ROWS * CSR_COLS; ++i) {
        if (__tcdm.kt[i] != golden_kt[i]) ++errs;
#if SM_PLAIN_C
        if (__tcdm.kt_c[i] != golden_kt[i]) ++errs;
#endif
    }

    // C: the streamed CSR and the fused one, against the same golden. The fused
    // one is the check that the strided read really is K^T, not K read sideways.
    if (res_nnz != CSR_NNZ)       ++errs;
    if (res_nnz_fused != CSR_NNZ) ++errs;
    for (uint32_t i = 0; i < CSR_NNZ; ++i) {
        if (__tcdm.a_vals[i] != golden_a_vals[i]) ++errs;
        if (__tcdm.a_idcs[i] != golden_a_idcs[i]) ++errs;
        if (__tcdm.f_vals[i] != golden_a_vals[i]) ++errs;
        if (__tcdm.f_idcs[i] != golden_a_idcs[i]) ++errs;
    }
    for (uint32_t r = 0; r <= CSR_ROWS; ++r) {
        if (__tcdm.a_ptrs[r] != golden_a_ptrs[r]) ++errs;
        if (__tcdm.f_ptrs[r] != golden_a_ptrs[r]) ++errs;
    }

    // D: the product.
    for (uint32_t i = 0; i < RES_LEN; ++i)
        if (__tcdm.res[i] != golden_res[i]) ++errs;

#if SM_PLAIN_C
    if (res_nnz_c != CSR_NNZ) ++errs;
    for (uint32_t i = 0; i < CSR_NNZ; ++i) {
        if (__tcdm.c_vals[i] != golden_a_vals[i]) ++errs;
        if (__tcdm.c_idcs[i] != golden_a_idcs[i]) ++errs;
    }
    for (uint32_t r = 0; r <= CSR_ROWS; ++r)
        if (__tcdm.c_ptrs[r] != golden_a_ptrs[r]) ++errs;
    for (uint32_t i = 0; i < RES_LEN; ++i)
        if (__tcdm.res_c[i] != golden_res[i]) ++errs;
#endif

    return errs;
}
