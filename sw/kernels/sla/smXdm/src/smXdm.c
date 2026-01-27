#include <math.h>
#include "sla.h"

#include PROB_HDR

#define CAT3_I(a,b,c) a##b##c
#define CAT3(a,b,c) CAT3_I(a, b, c)

#ifndef PROB_SSUFF
#define PROB_SSUFF 32
#endif

double const EPS = 1e-6;

uint32_t __attribute__((section(".l1"))) time_gcc, time_opt, time_ssr, time_issr;
double __attribute__((section(".l1"))) res_gcc[GOLD_LEN];
double __attribute__((section(".l1"))) res_opt[GOLD_LEN];
double __attribute__((section(".l1"))) res_ssr[GOLD_LEN];
double __attribute__((section(".l1"))) res_issr[GOLD_LEN];


int32_t ilog2(uint32_t x) {return 31-__builtin_clz(x);}


int main(uint32_t coreid, uint32_t num_cores) {
    if (coreid != 0) while (1) asm volatile ("wfi");
    uint32_t start_time, stop_time;

    // GCC
    start_time = __rt_get_timer();
    CAT3(sla_c_sm,PROB_SSUFF,_dmp2_innerp_d)(
        a_vals, a_idcs, a_ptrs, A_ROWS,
        b_vals, 1, ilog2(B_COLS),
        res_gcc, 1, B_COLS, B_COLS
    );
    stop_time = __rt_get_timer();
    time_gcc = stop_time - start_time;

    // OPT
    start_time = __rt_get_timer();
    CAT3(sla_opt_sm,PROB_SSUFF,_dmp2_innerp_d)(
        a_vals, a_idcs, a_ptrs, A_ROWS,
        b_vals, 1, ilog2(B_COLS),
        res_opt, 1, B_COLS, B_COLS
    );
    stop_time = __rt_get_timer();
    time_opt = stop_time - start_time;

    // SSR
    start_time = __rt_get_timer();
    CAT3(sla_ssr_sm,PROB_SSUFF,_dmp2_innerp_d)(
        a_vals, a_idcs, a_ptrs, A_ROWS,
        b_vals, 1, ilog2(B_COLS),
        res_ssr, 1, B_COLS, B_COLS
    );
    stop_time = __rt_get_timer();
    __rt_fpu_fence_full();
    time_ssr = stop_time - start_time;

    // ISSR
    start_time = __rt_get_timer();
    CAT3(sla_issr_sm,PROB_SSUFF,_dmp2_innerp_d)(
        a_vals, a_idcs, a_ptrs, A_ROWS,
        b_vals, 1, ilog2(B_COLS),
        res_issr, 1, B_COLS, B_COLS
    );
    stop_time = __rt_get_timer();
    __rt_fpu_fence_full();
    time_issr = stop_time - start_time;

    // Check result
    int errors = GOLD_LEN;
    for (int i=0; i<GOLD_LEN; ++i) {
        if (
            fabs(res_gcc[i] - gold_vals[i]) < EPS &&
            fabs(res_opt[i] - gold_vals[i]) < EPS &&
            fabs(res_ssr[i] - gold_vals[i]) < EPS &&
            fabs(res_issr[i] - gold_vals[i]) < EPS
        ) --errors;
    }
    return errors;
}