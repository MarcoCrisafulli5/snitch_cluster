// Copyright 2026 ETH Zurich and University of Bologna.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Standalone LIF kernel: S = LIF(X) over TIMESTEPS steps and NEURONS neurons.
//
// This is the spike-generation stage of STAtten (arXiv 2409.19764),
//   STAtten(X[b]) = LIF(Q[b] K^T[b] V[b] * alpha),
// split out from the attention itself. The stimulus is synthetic for now; once
// Q(K^T V)*alpha exists it feeds this kernel directly.
//
// Parallelisation: LIF's recurrence runs along *time*, and every neuron is
// independent of every other, so the work splits over neurons and each core
// runs the whole timestep loop on membrane state held privately in registers.
// No inter-core communication, no barriers inside the kernel.
//
// Everything below is derived from data.h, i.e. from data/params.json, so the
// binary cannot disagree with the data it was built against. That includes
// *which kernel runs*: `kernel` and `mode` in params.json pick it, datagen.py
// validates the pair and emits LIF_KERNEL, and the block below is the only
// conditional in this file. There is no -D flag to get out of step with.

#include "snrt.h"
#include "stddef.h"
#include "runtime.h"
#include "dma.h"
#include "data.h"
#include "lif.h"

// Every kernel takes (x, s, words) with the pointers already offset to this
// core's slice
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
#else
    #error "LIF_KERNEL is not one of the values data.h defines -- check `kernel` and `mode` in data/params.json"
#endif

// LANE_T is the C type of one lane, emitted alongside SIMD_COLS.
typedef LANE_T lane_t;

static_assert(sizeof(lane_t) * SIMD_COLS == sizeof(double),
              "SIMD_COLS lanes of lane_t must exactly fill one 64-bit word");
static_assert(WORDS * SIMD_COLS == NEURONS, "WORDS must tile NEURONS");
static_assert(WORDS % (NUM_WORKERS * UNROLL) == 0,
              "neuron words must tile num_workers*unroll -- see datagen.py");
// Each kernel fixes its own chain count
static_assert(UNROLL == LIF_KERNEL_UNROLL,
              "UNROLL must match the selected kernel -- see datagen.py");

#define DMA_CORE NUM_WORKERS

// Raw kernel output: packed 64-bit words, reinterpreted as lane_t on verify.
double __attribute__((section(".data"))) res_vals[RES_WORDS];

// Kernel-only cycle count of worker 0, readable from the ELF after a run.
uint32_t __attribute__((section(".data"))) cycle_count;

typedef struct {
    double x[RES_WORDS];
    double s[RES_WORDS];
} tcdm_t;

tcdm_t __tcdm __attribute__((section(".tcdm")));

static_assert(sizeof(tcdm_t) <= 112 * 1024, "TCDM heap overflow (112 KiB usable)");

// Spikes are exactly 0.0 or 1.0 in every format, and the golden is simulated in
// the lane dtype op-for-op
static inline uint32_t verify_spikes(uint32_t coreid, uint32_t num_cores) {
    lane_t const * const got = (lane_t const *)res_vals;
    uint32_t errs = 0;
    for (uint32_t i = coreid; i < TOTAL; i += num_cores)
        if ((double)got[i] != (double)golden_spikes[i]) ++errs;
    return errs;
}

int main() {
    uint32_t coreid = snrt_cluster_core_idx();

    if (coreid == DMA_CORE) {
        snrt_dma_start_1d(__tcdm.x, x_vals, sizeof(x_vals), 0);
        snrt_dma_wait_all(0);
    }
    snrt_cluster_hw_barrier();          // stimulus is in TCDM

    volatile uint32_t cycles = __rt_get_timer();
    if (coreid < NUM_WORKERS) {
        // Contiguous slice of neuron words, same slice in every timestep.
        uint32_t const words_per_core = WORDS / NUM_WORKERS;
        KTYPE(__tcdm.x + coreid * words_per_core,
              __tcdm.s + coreid * words_per_core,
              words_per_core);
    }
    cycles = __rt_get_timer() - cycles;
    __rt_fpu_fence_full();
    snrt_cluster_hw_barrier();          // spikes complete

    if (coreid == DMA_CORE) {
        snrt_dma_start_1d(res_vals, __tcdm.s, sizeof(res_vals), 0);
        snrt_dma_wait_all(0);
    }
    snrt_cluster_hw_barrier();          // results visible in L3

    if (coreid == 0) {
        cycle_count = cycles;
        return verify_spikes(0, 1);
    }
    return 0;
}
