// Copyright 2025 ETH Zurich and University of Bologna.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// SNN sparse attention:  res = (K_T @ V) * SCALING_FACTOR
//
// K_T is a spiking matrix held in CSR form (a_vals / a_idcs / a_ptrs). Its
// values are all 1.0, so the inner product degenerates to a plain sum of the
// selected V rows -- which is why the kernels below are fadd-only and carry no
// fmadd.
//
// One 64-bit FP register holds SIMD_COLS output columns, so a single pass over
// a CSR row produces SIMD_COLS results at once:
//
//   SIMD_COLS | lane type | kernel                            | mode in params.json
//   ----------+-----------+-----------------------------------+--------------------
//   1         | double    | __sla_..._fadd                    | "single"
//   2         | float     | __sla_..._fadd_simd32             | "simd_single_il"
//   4         | __fp16    | __sla_..._fadd_simd16             | "simd_single_il_16"
//
// SIMD_COLS is defined by data.h, i.e. it is chosen by scripts/datagen.py from
// data/params.json. Everything in this file derives from it, so the binary can
// never disagree with the data it was built against. Do not hand-pick the
// kernel here -- change "mode" in params.json and rebuild.

#include <math.h>
#include "snrt.h"
#include "snn.h"
#include "stddef.h"
#include "runtime.h"
#include "dma.h"
#include "data.h"

// ---------------------------------------------------------------------------
// Mode selection -- derived from data.h
// ---------------------------------------------------------------------------

#ifndef SIMD_COLS
#define SIMD_COLS 1     // "single" mode emits no SIMD_COLS define
#endif

#if SIMD_COLS == 1
    #define KTYPE     __sla_inl_issr_sm16_dv_innerp_d_fadd
    #define MODE_NAME "scalar fp64"
    typedef double lane_t;
#elif SIMD_COLS == 2
    #define KTYPE     __sla_inl_issr_sm16_dv_innerp_d_fadd_simd32
    #define MODE_NAME "simd 2x fp32"
    typedef float lane_t;
#elif SIMD_COLS == 4
    #define KTYPE     __sla_inl_issr_sm16_dv_innerp_d_fadd_simd16
    #define MODE_NAME "simd 4x fp16"
    typedef __fp16 lane_t;
#else
    #error "SIMD_COLS must be 1, 2 or 4 -- check mode/simd in data/params.json"
#endif

// The kernel packs its accumulators into one 64-bit word per row and stores it
// with a single fsd, so the lanes have to tile that word exactly.
static_assert(sizeof(lane_t) * SIMD_COLS == sizeof(double),
              "SIMD_COLS lanes of lane_t must exactly fill one 64-bit word");

// One word (= SIMD_COLS lanes) is produced per CSR row.
static_assert(GOLD_LEN == A_ROWS * SIMD_COLS,
              "golden_res must hold SIMD_COLS lanes for each of the A_ROWS rows");

#define SSR_BEGIN __RT_SSSR_BLOCK_BEGIN
#define SSR_END   __RT_SSSR_BLOCK_END

#include "cluster_spmv.h"

// Core that fetches operands and stores results; the rest are workers.
#define FS_CORE 8

// ---------------------------------------------------------------------------
// Buffers
// ---------------------------------------------------------------------------

// Raw kernel output: one 64-bit word per row, reinterpreted as lane_t on verify.
double __attribute__((section(".data"))) res_vals[A_ROWS];

// V is DMA'd verbatim into `vec`, so size it from b_vals rather than a magic
// constant -- b_vals is fp64/fp32/fp16 depending on mode, and this keeps the
// buffer and the transfer in lockstep automatically.
#define VEC_WORDS ((sizeof(b_vals) + sizeof(double) - 1) / sizeof(double))

typedef struct {
    fscc_mbuf_t mbuf[2];
    double vec[VEC_WORDS];
    fscc_info_t fscc;
} tcdm_t;

tcdm_t __tcdm __attribute__((section(".tcdm")));

static_assert(sizeof(tcdm_t) <= 128 * 1024, "TCDM overflow (128 kB per cluster)");

// ---------------------------------------------------------------------------
// Cluster roles
// ---------------------------------------------------------------------------

static void __attribute__ ((noinline)) worker_main(uint32_t coreid, uint32_t num_cores) {
    worker_spmv_slice(&__tcdm.fscc, __tcdm.mbuf, __tcdm.vec, NULL, 0);
}

static void __attribute__ ((noinline)) fs_main(uint32_t coreid, uint32_t num_cores) {
    snrt_dma_start_1d(__tcdm.vec, b_vals, sizeof(b_vals), 0);
    // a_ptrs+1: datagen emits scipy's indptr (no leading sentinel) but the
    // pipeline indexes row *end* pointers.
    fs_spmv_slice(&__tcdm.fscc, __tcdm.mbuf, 0, A_ROWS, a_ptrs+1, a_idcs, a_vals, res_vals);
}

// ---------------------------------------------------------------------------
// Verification
// ---------------------------------------------------------------------------

#define VERIFY_TOL 0.01

// Dump every lane. One printf per element on every core -- slow, off by default.
#ifndef VERIFY_VERBOSE
#define VERIFY_VERBOSE 0
#endif

// Compare packed result words against golden_res lane by lane.
//
// Both buffers are flat arrays of A_ROWS*SIMD_COLS elements in row-major order
// (row r, lane l -> index r*SIMD_COLS + l), so one loop covers every mode.
// golden_res is read through its own declared type from data.h -- indexing it
// promotes to double by itself, which is why it is used directly instead of
// being passed in as a parameter that would force one fixed type.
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
#if VERIFY_VERBOSE
        printf("res[%u] = %f (want %f)\n", i, got, want);
#endif
        // Comparisons against NaN are always false, so NaN counts as an error.
        if (fabs(want - got) < VERIFY_TOL) ++corr_cnt;
    }

    __atomic_fetch_add(err_cnt_amo, -corr_cnt, __ATOMIC_RELAXED);
    snrt_cluster_hw_barrier();
}

// ---------------------------------------------------------------------------

int main() {
    uint32_t coreid = snrt_cluster_core_idx();
    uint32_t num_cores = snrt_cluster_core_num();

    volatile uint32_t time;
    time = __rt_get_timer();
    if (coreid == FS_CORE) fs_main(coreid, num_cores);
    else                   worker_main(coreid, num_cores);
    time = __rt_get_timer() - time;

    // Reuse the shared row index atomic for the error count
    volatile uint32_t * err_cnt_accum = &__tcdm.fscc.row_idx;
    if (coreid != FS_CORE) {
        verify_dd(coreid, num_cores-1, res_vals, GOLD_LEN, err_cnt_accum);
    } else {
        // Match the two barriers the workers pass through in verify_dd
        snrt_cluster_hw_barrier();
        snrt_cluster_hw_barrier();
    }
    return (coreid == 0 ? *err_cnt_accum : 0);
}
