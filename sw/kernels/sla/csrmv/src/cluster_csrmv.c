#include "math.h"
#include "stddef.h"
#include "runtime.h"
#include "dma.h"
#include "sla.h"

#define VEC_LENGTH 3324

#ifndef KTYPE
#define KTYPE __sla_inl_c_sm16_dv_innerp_d
#endif

#ifdef SSRS
#define SSR_BEGIN __RT_SSSR_BLOCK_BEGIN
#define SSR_END __RT_SSSR_BLOCK_END
#else
#define SSR_BEGIN
#define SSR_END
#endif

#include "cluster_spmv.h"

// Cluster TCDM
extern struct {
    fscc_mbuf_t mbuf[2];
    double vec[VEC_LENGTH];
    fscc_info_t fscc;
} __tcdm;

// Global data (in DRAM)
double __attribute__((section(".data"))) res_vals[GOLD_LEN];

// Main function for workers
static void __attribute__ ((noinline)) worker_main(uint32_t coreid, uint32_t num_cores) {
    worker_spmv_slice(&__tcdm.fscc, __tcdm.mbuf, __tcdm.vec, NULL, 0);
}

// Main function for FS core
static void __attribute__ ((noinline)) fs_main(uint32_t coreid, uint32_t num_cores) {
    __rt_dma_start_1d(__tcdm.vec, b_vals, B_LEN * sizeof(double));
    fs_spmv_slice(&__tcdm.fscc, __tcdm.mbuf, 0, A_ROWS, a_ptrs+1, a_idcs, a_vals, res_vals);
}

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
    __rt_barrier();
}

// Common entry function
int main(uint32_t coreid, uint32_t num_cores) {
    volatile uint32_t time;
    time = __rt_get_timer();
    if (coreid == 8) fs_main(coreid, num_cores);
    else worker_main(coreid, num_cores);
    time = __rt_get_timer() - time;
    // Reuse shared row index atomic for error count
    volatile uint32_t * err_cnt_accum = &__tcdm.fscc.row_idx;
    if (coreid != 8) verify_dd(coreid, num_cores-1, gold_vals, res_vals, GOLD_LEN, err_cnt_accum);
    else {__rt_barrier(); __rt_barrier();}
    return (coreid == 0 ? *err_cnt_accum : 0);
}