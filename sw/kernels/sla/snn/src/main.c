// Copyright 2025 ETH Zurich and University of Bologna.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// csrmv compressed sparse row matrix-vector multiplication benchmark

#include <math.h>
#include "snrt.h"
#include "snn.h"
#include "stddef.h"
#include "runtime.h"
#include "dma.h"
#include "data.h"


#define VEC_LENGTH 3324

#ifndef KTYPE
#define KTYPE __sla_inl_issr_sm16_dv_innerp_d_fadd_simd16
#endif

#define SSR_BEGIN __RT_SSSR_BLOCK_BEGIN
#define SSR_END __RT_SSSR_BLOCK_END


#include "cluster_spmv.h"

double __attribute__((section(".data"))) res_vals[GOLD_LEN];


// Cluster TCDM

typedef struct {
    fscc_mbuf_t mbuf[2];
    double vec[VEC_LENGTH];
    fscc_info_t fscc;
} tcdm_t;
 
tcdm_t __tcdm __attribute__((section(".tcdm")));

// Main function for workers
static void __attribute__ ((noinline)) worker_main(uint32_t coreid, uint32_t num_cores) {
    worker_spmv_slice(&__tcdm.fscc, __tcdm.mbuf, __tcdm.vec, NULL, 0);
}

// Main function for FS core
static void __attribute__ ((noinline)) fs_main(uint32_t coreid, uint32_t num_cores) {
    snrt_dma_start_1d(__tcdm.vec, b_vals, B_LEN * sizeof(__fp16), 0);
    fs_spmv_slice(&__tcdm.fscc, __tcdm.mbuf, 0, A_ROWS, a_ptrs+1, a_idcs, a_vals, res_vals);
}
/*
// Check two dense vectors against each other using multiple cores
static inline void verify_dd(
    uint32_t const coreid,
    uint32_t const num_cores,
    double * const gold_vals,
    double * const res_vals,
    uint32_t const res_len,
    volatile uint32_t* err_cnt_amo
) {
    uint32_t corr_cnt = 0;
    if (coreid == 0) *err_cnt_amo = res_len + (res_len == 0);
    __rt_barrier();
    double * vals = res_vals;
    for (int i=coreid; i<res_len; i+=num_cores) {
        if (fabs(gold_vals[i] - vals[i]) < 0.01)  // Comparisons with NaN always trigger increase!
            ++corr_cnt;
    }
    __atomic_fetch_add(err_cnt_amo, -corr_cnt, __ATOMIC_RELAXED);
    snrt_cluster_hw_barrier();
}
*/
#if SIMD_COLS > 1

static inline void unpack_res(double *res, uint32_t n_rows) {
    float *fres = (float *)res;
    float *tmp = (float *)__builtin_alloca(n_rows * SIMD_COLS * sizeof(float));

    for (uint32_t i = 0; i < n_rows*2; i++) {
        tmp[i] = fres[i] * SCALING_FACTOR;
    }
    
    for (uint32_t i = 0; i < n_rows * SIMD_COLS; i++) {
        printf("res[%u] = %f\n", i, tmp[i]);
        fres[i] = tmp[i];
    }
}
#endif

static inline void verify_dd(
    uint32_t const coreid,
    uint32_t const num_cores,
    __fp16 * const gold_vals,
    double * const res_vals,
    uint32_t const res_len,
    volatile uint32_t* err_cnt_amo
) {
    /*
#if SIMD_COLS > 1
    // Unpack on core 0 only, then barrier before parallel verify
    if (coreid == 0) unpack_res(res_vals, res_len / SIMD_COLS);
    __rt_barrier();
#endif
    */
    uint32_t corr_cnt = 0;
    if (coreid == 0) *err_cnt_amo = res_len + (res_len == 0);
    __rt_barrier();

#if SIMD_COLS == 2
    float *fres  = (float *)res_vals;
    float *fgold = (float *)gold_vals;
    for (int i = coreid; i < res_len; i += num_cores) {
        fres[i] = fres[i]*SCALING_FACTOR;
        printf("res[%u] = %f\n", i, fres[i]);
        if (fabsf(fgold[i] - fres[i]) < 0.01f)
            ++corr_cnt;
    }
#elif SIMD_COLS == 4
    __fp16 *fres  = (__fp16 *)res_vals;
    __fp16 *fgold = (__fp16 *)gold_vals;
    for (int i = coreid; i < res_len; i += num_cores) {
        fres[i] = fres[i]*SCALING_FACTOR;
        if (fabsf((__fp16)fgold[i] - (__fp16)fres[i]) < 0.01f)
            ++corr_cnt;
    }
#else
    for (int i = coreid; i < res_len; i += num_cores) {
        if (fabs(gold_vals[i] - (res_vals[i])) < 0.01)
            ++corr_cnt;
    }
#endif

    __atomic_fetch_add(err_cnt_amo, -corr_cnt, __ATOMIC_RELAXED);
    snrt_cluster_hw_barrier();
}

// Common entry function
int main() {
    uint32_t coreid= snrt_cluster_core_idx();
    uint32_t num_cores = snrt_cluster_core_num();
    volatile uint32_t time;
    time = __rt_get_timer();
    if (coreid == 8) fs_main(coreid, num_cores);
    else worker_main(coreid, num_cores);
    time = __rt_get_timer() - time;
    // Reuse shared row index atomic for error count
    volatile uint32_t * err_cnt_accum = &__tcdm.fscc.row_idx;
    if (coreid != 8) verify_dd(coreid, num_cores-1, golden_res, res_vals, GOLD_LEN, err_cnt_accum);
    else {snrt_cluster_hw_barrier(); snrt_cluster_hw_barrier();}
    return (coreid == 0 ? *err_cnt_accum : 0);
}
