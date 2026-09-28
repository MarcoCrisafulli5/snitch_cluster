// Copyright 2026 ETH Zurich and University of Bologna.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Standalone LIF kernel: S = LIF(X) over TIMESTEPS steps and NEURONS neurons.
// Work splits over neurons; each core holds membrane state in registers.
// Variant selection through data.h, not -D flags. See kernels.md.

#include "snrt.h"
#include "stddef.h"
#include "runtime.h"
#include "dma.h"
#include "data.h"
#include "lif.h"

// All variants share (x, s, words, k); k is the core's pre-packed constants.
#if   LIF_KERNEL == LIF_KERNEL_PLAIN_C
    #define KTYPE lif_update_c
#elif LIF_KERNEL == LIF_KERNEL_SCALAR
    #define KTYPE lif_update_scalar
#elif LIF_KERNEL == LIF_KERNEL_FP64
    #define KTYPE lif_update_fp64
#elif LIF_KERNEL == LIF_KERNEL_FP32X2
    #define KTYPE lif_update_fp32x2
#elif LIF_KERNEL == LIF_KERNEL_FP16X4
    #define KTYPE lif_update_fp16x4
#elif LIF_KERNEL == LIF_KERNEL_PACKED_FP32X2
    #define KTYPE lif_update_packed_fp32x2
#elif LIF_KERNEL == LIF_KERNEL_PACKED_FP16X4
    #define KTYPE lif_update_packed_fp16x4
#else
    #error "LIF_KERNEL is not one of the values data.h defines, check `kernel` and `mode` in data/params.json"
#endif

// LANE_T is the C type of one lane, emitted alongside SIMD_COLS.
typedef LANE_T lane_t;

static_assert(sizeof(lane_t) * SIMD_COLS == sizeof(double),
              "SIMD_COLS lanes of lane_t must exactly fill one 64-bit word");
static_assert(WORDS * SIMD_COLS == NEURONS, "WORDS must tile NEURONS");
static_assert(WORDS % (NUM_WORKERS * UNROLL) == 0,
              "neuron words must tile num_workers*unroll (see datagen.py)");
// Each kernel fixes its own chain count
static_assert(UNROLL == LIF_KERNEL_UNROLL,
              "UNROLL must match the selected kernel (see datagen.py)");

// Not NUM_WORKERS_CFG: with fewer than 8 workers that would be a compute core.
#define IS_DMA_CORE() snrt_is_dm_core()

// The in-binary check is split over the compute cores to cut simulation time;
// it is outside the timed window.
#define VERIFY_CORES 8

// Raw kernel output: packed 64-bit words, reinterpreted as lane_t on verify.
double __attribute__((section(".data"))) res_vals[RES_WORDS];

// Kernel-only cycle counts: worker 0's window, and max/min over workers.
uint32_t __attribute__((section(".data"))) cycle_count;
uint32_t __attribute__((section(".data"))) cycle_max;
uint32_t __attribute__((section(".data"))) cycle_min;

typedef struct {
    double x[RES_WORDS];
    double s[RES_WORDS];
    // Pre-packed constants, replicated per worker to avoid TCDM bank conflicts.
    double k[NUM_WORKERS * LIF_CONST_WORDS];
    uint32_t cycles[NUM_WORKERS];   // each worker's own kernel window
    uint32_t errs[VERIFY_CORES];    // each verifier's share of the mismatches
} tcdm_t;

tcdm_t __tcdm __attribute__((section(".tcdm")));

static_assert(sizeof(tcdm_t) <= 112 * 1024, "TCDM heap overflow (112 KiB usable)");

// Golden is simulated in the lane dtype op-for-op, so comparison is exact.
static inline uint32_t verify_spikes(uint32_t coreid, uint32_t num_cores) {
    lane_t const * const got = (lane_t const *)res_vals;
    uint32_t errs = 0;
    for (uint32_t i = coreid; i < TOTAL; i += num_cores)
        if ((double)got[i] != (double)golden_spikes[i]) ++errs;
    return errs;
}

int main() {
    uint32_t coreid = snrt_cluster_core_idx();

    if (IS_DMA_CORE()) {
        snrt_dma_start_1d(__tcdm.x, x_vals, sizeof(x_vals), 0);
        snrt_dma_start_1d(__tcdm.k, lif_consts, sizeof(lif_consts), 0);
        snrt_dma_wait_all(0);
    }
    snrt_cluster_hw_barrier();          // stimulus and constants are in TCDM

    volatile uint32_t cycles = __rt_get_timer();
    if (coreid < NUM_WORKERS) {
        // Contiguous slice of neuron words, same slice in every timestep.
        uint32_t const words_per_core = WORDS / NUM_WORKERS;
        KTYPE(__tcdm.x + coreid * words_per_core,
              __tcdm.s + coreid * words_per_core,
              words_per_core,
              __tcdm.k + coreid * LIF_CONST_WORDS);
    }
    cycles = __rt_get_timer() - cycles;
    if (coreid < NUM_WORKERS) __tcdm.cycles[coreid] = cycles;
    __rt_fpu_fence_full();
    snrt_cluster_hw_barrier();          // spikes complete

    if (IS_DMA_CORE()) {
        snrt_dma_start_1d(res_vals, __tcdm.s, sizeof(res_vals), 0);
        snrt_dma_wait_all(0);
    }
    snrt_cluster_hw_barrier();          // results visible in L3

    // Compute cores only, and never more of them than errs[] has room for.
    if (snrt_is_compute_core() && coreid < VERIFY_CORES)
        __tcdm.errs[coreid] = verify_spikes(coreid, VERIFY_CORES);
    snrt_cluster_hw_barrier();          // every share counted

    if (coreid == 0) {
        cycle_count = cycles;
        cycle_max = 0;
        cycle_min = 0xFFFFFFFFu;
        for (uint32_t c = 0; c < NUM_WORKERS; ++c) {
            if (__tcdm.cycles[c] > cycle_max) cycle_max = __tcdm.cycles[c];
            if (__tcdm.cycles[c] < cycle_min) cycle_min = __tcdm.cycles[c];
        }
        uint32_t errs = 0;
        for (uint32_t c = 0; c < VERIFY_CORES; ++c) errs += __tcdm.errs[c];
        // Clamped: the exit code truncates to 8 bits.
        return errs > 255u ? 255u : errs;
    }
    return 0;
}
