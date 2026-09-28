// Copyright 2025 ETH Zurich and University of Bologna.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// SNN sparse attention: res = (K_T @ V) * SCALING_FACTOR for one slice.
// K_T is spiking (all nonzeros are 1.0), so the kernels are fadd-only.
// Variant selection through data.h, not -D flags. See kernels.md.

#include <math.h>
#include "snrt.h"
#include "snn.h"
#include "unpack.h"
#include "stddef.h"
#include "runtime.h"
#include "dma.h"
#include "data.h"

// Engine + lane width from data.h: the one selection block in this file.
#if   SNN_ENGINE == SNN_ENGINE_ISSR_FADD && SIMD_COLS == 1
    #define KTYPE     __sla_inl_issr_sm16_dv_innerp_d_fadd
    #define MODE_NAME "issr fadd, scalar fp64"
    typedef double lane_t;
#elif SNN_ENGINE == SNN_ENGINE_ISSR_FADD && SIMD_COLS == 2
    #define KTYPE     __sla_inl_issr_sm16_dv_innerp_d_fadd_simd32
    #define MODE_NAME "issr fadd, simd 2x fp32"
    typedef float lane_t;
#elif SNN_ENGINE == SNN_ENGINE_ISSR_FADD && SIMD_COLS == 4
    #define KTYPE     __sla_inl_issr_sm16_dv_innerp_d_fadd_simd16
    #define MODE_NAME "issr fadd, simd 4x fp16"
    typedef __fp16 lane_t;
#elif SNN_ENGINE == SNN_ENGINE_ISSR_FMADD && SIMD_COLS == 1
    #define KTYPE     __sla_inl_issr_sm16_dv_innerp_d
    #define MODE_NAME "issr fmadd, scalar fp64"
    typedef double lane_t;
#elif SNN_ENGINE == SNN_ENGINE_SSR && SIMD_COLS == 1
    #define KTYPE     __sla_inl_ssr_sm16_dv_innerp_d
    #define MODE_NAME "ssr fmadd (no indirection), scalar fp64"
    typedef double lane_t;
#elif SNN_ENGINE == SNN_ENGINE_OPT && SIMD_COLS == 1
    #define KTYPE     __sla_inl_opt_sm16_dv_innerp_d
    #define MODE_NAME "hand asm, no stream engine, scalar fp64"
    typedef double lane_t;
#elif SNN_ENGINE == SNN_ENGINE_PLAIN_C && SIMD_COLS == 1
    #define KTYPE     __sla_inl_c_sm16_dv_innerp_d
    #define MODE_NAME "plain C, scalar fp64"
    typedef double lane_t;
#else
    #error "no kernel for this (engine, mode) - check data/params.json"
#endif

// Un-interleave selection: (output_mode, mode) collapsed into SNN_UNPACK by
// datagen.py. Unhandled combinations fail at compile time.
#if   SNN_UNPACK == SNN_UNPACK_NONE
    #define UTYPE       snn_unpack_none
    #define UNPACK_NAME "none"
#elif SNN_UNPACK == SNN_UNPACK_FP32X2
    #define UTYPE       snn_unpack_fp32x2
    #define UNPACK_NAME "2x fp32 -> 2 columns"
#elif SNN_UNPACK == SNN_UNPACK_FP16X4
    #define UTYPE       snn_unpack_fp16x4
    #define UNPACK_NAME "4x fp16 -> 4 columns"
#else
    #error "SNN_UNPACK is not one of the values data.h defines - check output_mode/mode in data/params.json"
#endif

// One 64-bit word per row, SIMD_COLS lanes per word.
static_assert(sizeof(lane_t) * SIMD_COLS == sizeof(double),
              "SIMD_COLS lanes of lane_t must exactly fill one 64-bit word");

static_assert(GOLD_LEN == A_ROWS * SIMD_COLS,
              "golden_res must hold SIMD_COLS lanes for each of the A_ROWS rows");

#define SSR_BEGIN __RT_SSSR_BLOCK_BEGIN
#define SSR_END   __RT_SSSR_BLOCK_END

#include "cluster_spmv.h"

#define FS_CORE 8

// One 64-bit word per row, reinterpreted as lane_t on verify.
double __attribute__((section(".data"))) res_vals[A_ROWS];

// Per-stage cycle counts of worker 0.
uint32_t __attribute__((section(".data"))) cycle_count;
uint32_t __attribute__((section(".data"))) cycle_unpack;
uint32_t __attribute__((section(".data"))) cycle_unpack_core;

// Slowest / fastest worker, kernel-only window.
uint32_t __attribute__((section(".data"))) cycle_kernel_max;
uint32_t __attribute__((section(".data"))) cycle_kernel_min;

// Slowest / fastest worker, wide window: DMA pipeline and barriers included.
uint32_t __attribute__((section(".data"))) cycle_wide_max;
uint32_t __attribute__((section(".data"))) cycle_wide_min;

// The kernel reads one lane-block of V: SEQ_LEN words, not all of b_vals.
#define VEC_WORDS SEQ_LEN

typedef struct {
    fscc_mbuf_t mbuf[2];
    double vec[VEC_WORDS];
    // Un-interleave staging: permute runs TCDM to TCDM.
    double res_pack[A_ROWS];
    double res_unp[A_ROWS];
    fscc_info_t fscc;
    // Per-core windows, reduced on core 0.
    uint32_t wide_cycles[FS_CORE];
    uint32_t kernel_cycles[FS_CORE];
} tcdm_t;

tcdm_t __tcdm __attribute__((section(".tcdm")));

static_assert(sizeof(tcdm_t) <= 128 * 1024, "TCDM overflow (128 kB per cluster)");

// Only the first NUM_WORKERS cores take scoops; the rest still hit the barriers.
static void __attribute__ ((noinline)) worker_main(uint32_t coreid, uint32_t num_cores) {
    worker_spmv_slice(&__tcdm.fscc, __tcdm.mbuf, __tcdm.vec, NULL, 0,
                      coreid < NUM_WORKERS, &__tcdm.kernel_cycles[coreid]);
}

static void __attribute__ ((noinline)) fs_main(uint32_t coreid, uint32_t num_cores) {
    snrt_dma_start_1d(__tcdm.vec, b_vals, VEC_WORDS * sizeof(double), 0);
    // a_ptrs+1: scipy indptr[0] is always 0; cluster_spmv.h expects row-end pointers.
    fs_spmv_slice(&__tcdm.fscc, __tcdm.mbuf, 0, A_ROWS, a_ptrs+1, a_idcs, a_vals, res_vals);
}

// VERIFY_TOL from datagen.py; 0 is an exact check.
// Compare packed result words against golden_res lane by lane.
static inline void verify_dd(
    uint32_t const coreid,
    uint32_t const num_cores,
    double * const res_words,
    uint32_t const num_lanes,
    volatile uint32_t* err_cnt_amo
) {
    uint32_t corr_cnt = 0;
    if (coreid == 0) *err_cnt_amo = num_lanes + (num_lanes == 0);
    __rt_barrier();

    lane_t const * const lanes = (lane_t const *)res_words;

    for (uint32_t i = coreid; i < num_lanes; i += num_cores) {
        // TODO: fold SCALING_FACTOR into the kernel so this becomes a plain
        // compare (golden_res already has it applied).
        double got  = (double)lanes[i] * SCALING_FACTOR;
        double want = (double)golden_res[i];
        if (fabs(want - got) <= VERIFY_TOL) ++corr_cnt;
    }

    __atomic_fetch_add(err_cnt_amo, -corr_cnt, __ATOMIC_RELAXED);
    snrt_cluster_hw_barrier();
}

// Un-interleave stage: deliberately unfused, timed separately from the spmv.
// cycle_unpack_core = permute only; cycle_unpack = permute + staging DMAs.
static void __attribute__((noinline)) unpack_stage(uint32_t coreid, uint32_t num_cores) {
    uint32_t const workers = num_cores - 1;      // FS_CORE drives the DMAs

    // Row split: disjoint ranges, each core reads only its own words.
    uint32_t const per = (A_ROWS + workers - 1) / workers;
    uint32_t const r0  = coreid * per;
    uint32_t const r1  = (r0 + per < A_ROWS) ? r0 + per : A_ROWS;

    volatile uint32_t t = __rt_get_timer();

    if (coreid == FS_CORE) {
        snrt_dma_start_1d(__tcdm.res_pack, res_vals, sizeof(res_vals), 0);
        snrt_dma_wait_all(0);
    }
    snrt_cluster_hw_barrier();

    volatile uint32_t t_core = __rt_get_timer();
    if (coreid != FS_CORE)
        UTYPE(__tcdm.res_pack, __tcdm.res_unp, A_ROWS, r0, r1);
    __rt_fpu_fence_full();
    snrt_cluster_hw_barrier();
    t_core = __rt_get_timer() - t_core;

    if (coreid == FS_CORE) {
        snrt_dma_start_1d(res_vals, __tcdm.res_unp, sizeof(res_vals), 0);
        snrt_dma_wait_all(0);
    }
    snrt_cluster_hw_barrier();

    t = __rt_get_timer() - t;
    if (coreid == 0) {
        cycle_unpack      = t;
        cycle_unpack_core = t_core;
    }
}

int main() {
    uint32_t coreid = snrt_cluster_core_idx();
    uint32_t num_cores = snrt_cluster_core_num();

    volatile uint32_t time;
    time = __rt_get_timer();
    if (coreid == FS_CORE) fs_main(coreid, num_cores);
    else                   worker_main(coreid, num_cores);
    time = __rt_get_timer() - time;
    if (coreid != FS_CORE) __tcdm.wide_cycles[coreid] = time;
    snrt_cluster_hw_barrier();

    if (coreid == 0) {
        cycle_count = __tcdm.kernel_cycles[0];
        cycle_wide_max = 0; cycle_wide_min = 0xFFFFFFFFu;
        cycle_kernel_max = 0; cycle_kernel_min = 0xFFFFFFFFu;
        // Active workers only: a parked core only waits at barriers.
        for (uint32_t c = 0; c < NUM_WORKERS; ++c) {
            if (__tcdm.wide_cycles[c] > cycle_wide_max) cycle_wide_max = __tcdm.wide_cycles[c];
            if (__tcdm.wide_cycles[c] < cycle_wide_min) cycle_wide_min = __tcdm.wide_cycles[c];
            if (__tcdm.kernel_cycles[c] > cycle_kernel_max) cycle_kernel_max = __tcdm.kernel_cycles[c];
            if (__tcdm.kernel_cycles[c] < cycle_kernel_min) cycle_kernel_min = __tcdm.kernel_cycles[c];
        }
    }
    snrt_cluster_hw_barrier();

    // No-op when interleaved or when one lane per word (the zero control).
    if (SNN_OUT_MODE == SNN_OUT_UNPACKED && SNN_UNPACK != SNN_UNPACK_NONE)
        unpack_stage(coreid, num_cores);

    // Reuse the row_idx atomic for the error count.
    volatile uint32_t * err_cnt_accum = &__tcdm.fscc.row_idx;
    if (coreid != FS_CORE) {
        verify_dd(coreid, num_cores-1, res_vals, GOLD_LEN, err_cnt_accum);
    } else {
        // Match the two barriers in verify_dd.
        snrt_cluster_hw_barrier();
        snrt_cluster_hw_barrier();
    }
    return (coreid == 0 ? *err_cnt_accum : 0);
}
