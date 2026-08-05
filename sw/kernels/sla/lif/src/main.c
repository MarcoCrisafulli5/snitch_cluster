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
// binary cannot disagree with the data it was built against.

#include "snrt.h"
#include "stddef.h"
#include "runtime.h"
#include "dma.h"
#include "data.h"
#include "lif.h"

#if SIMD_COLS == 1
typedef double lane_t;
#elif SIMD_COLS == 2
typedef float lane_t;
#elif SIMD_COLS == 4
typedef __fp16 lane_t;
#endif

static_assert(sizeof(lane_t) * SIMD_COLS == sizeof(double),
              "SIMD_COLS lanes of lane_t must exactly fill one 64-bit word");
static_assert(WORDS * SIMD_COLS == NEURONS, "WORDS must tile NEURONS");
static_assert(WORDS % (NUM_WORKERS * UNROLL) == 0,
              "neuron words must tile num_workers*unroll -- see datagen.py");
// lif.h has two kernels and each fixes its own chain count; datagen emits
// UNROLL so params.json and the assembly cannot drift apart.
#if SIMD_COLS == 1
static_assert(UNROLL == 1, "the scalar kernel walks one neuron at a time");
#else
static_assert(UNROLL == 4, "the SIMD kernel implements exactly 4 chains");
#endif

// The DM core has no FPU, so it ferries data while cores 0..NUM_WORKERS-1 work.
#define DMA_CORE NUM_WORKERS

// Raw kernel output: packed 64-bit words, reinterpreted as lane_t on verify.
double __attribute__((section(".data"))) res_vals[RES_WORDS];

// Kernel-only cycle count of worker 0, readable from the ELF after a run.
// (This branch's linker script defines no __periph_putc, so there is no printf.)
uint32_t __attribute__((section(".data"))) cycle_count;

typedef struct {
    double x[RES_WORDS];
    double s[RES_WORDS];
} tcdm_t;

tcdm_t __tcdm __attribute__((section(".tcdm")));

static_assert(sizeof(tcdm_t) <= 128 * 1024, "TCDM overflow (128 kB per cluster)");

// Plain-C reference path: the same neuron written the obvious way, one neuron
// at a time. Build with -DLIF_PLAIN_C=1 to select it. Kept for debugging and to
// measure what the assembly actually buys -- it is the honest baseline.
#if LIF_PLAIN_C
static void __attribute__((noinline)) lif_update_c(
    const lane_t * const x,
    lane_t * const       s,
    uint32_t const       n_lo,
    uint32_t const       n_hi
) {
    for (uint32_t n = n_lo; n < n_hi; ++n) {
        lane_t v = (lane_t)0.0;
        for (uint32_t t = 0; t < TIMESTEPS; ++t) {
            lane_t h  = (lane_t)(v * (lane_t)LIF_K1);
            h         = (lane_t)(h + x[t * NEURONS + n] * (lane_t)LIF_K2);
            lane_t sp = (h >= (lane_t)LIF_VTH) ? (lane_t)1.0 : (lane_t)0.0;
            s[t * NEURONS + n] = sp;
            v = (lane_t)(h * (lane_t)((lane_t)1.0 - sp));
        }
    }
}
#endif

// Spikes are exactly 0.0 or 1.0 in every format, and the golden is simulated in
// the lane dtype op-for-op, so this is an exact comparison rather than a
// tolerance check -- any drift is a real divergence, not rounding.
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
#if LIF_PLAIN_C
        uint32_t const n_per_core = NEURONS / NUM_WORKERS;
        lif_update_c((const lane_t *)__tcdm.x, (lane_t *)__tcdm.s,
                     coreid * n_per_core, (coreid + 1) * n_per_core);
#elif SIMD_COLS == 1
        lif_update_scalar(__tcdm.x + coreid * words_per_core,
                          __tcdm.s + coreid * words_per_core,
                          words_per_core);
#else
        lif_update(__tcdm.x + coreid * words_per_core,
                   __tcdm.s + coreid * words_per_core,
                   words_per_core / UNROLL);
#endif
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
