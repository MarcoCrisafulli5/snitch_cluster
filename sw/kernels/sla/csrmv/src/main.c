// Copyright 2025 ETH Zurich and University of Bologna.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// csrmv compressed sparse row matrix-vector multiplication benchmark

#include <math.h>
#include "snrt.h"
#include "sla.h"
#include "data.h"

double const EPS = 1e-6;

uint32_t __attribute__((section(".l1"))) time_gcc, time_opt;
double __attribute__((section(".l1"))) res_gcc[GOLD_LEN];
double __attribute__((section(".l1"))) res_opt[GOLD_LEN];

int main() {
    // Only core 0 executes
    if (snrt_cluster_core_idx() != 0) {
        snrt_cluster_hw_barrier();
        return 0;
    }

    uint32_t start_time, stop_time;

    // GCC version
    start_time = snrt_mcycle();
    sla_c_csrmv_d(
        a_vals, a_idcs, a_ptrs, A_ROWS, A_COLS,
        b_vals,
        res_gcc);
    stop_time = snrt_mcycle();
    time_gcc = stop_time - start_time;

    // OPT version
    start_time = snrt_mcycle();
    sla_opt_csrmv_d(
        a_vals, a_idcs, a_ptrs, A_ROWS, A_COLS,
        b_vals,
        res_opt);
    stop_time = snrt_mcycle();
    time_opt = stop_time - start_time;

    // Check results against gold
    int errors = GOLD_LEN;
    for (int i = 0; i < GOLD_LEN; ++i) {
        if (fabs(res_gcc[i] - gold_vals[i]) < EPS &&
            fabs(res_opt[i] - gold_vals[i]) < EPS) {
            --errors;
        }
    }

#ifdef BIST
    printf("GCC: %u cycles\n", time_gcc);
    printf("OPT: %u cycles\n", time_opt);
    printf("Errors: %d / %d\n", errors, GOLD_LEN);
#endif

    return errors;
}
