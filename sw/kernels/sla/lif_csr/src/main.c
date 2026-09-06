// Copyright 2026 ETH Zurich and University of Bologna.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Sparse LIF: stimulus in CSR (neuron-major, compressed along time), spikes out
// in CSR. Kernel is in lif_csr.h.
//
// Two outputs, because "spikes in CSR" has two useful meanings:
//   res_vals            spike mask over the input's nonzeros; with
//                       (x_ptrs, x_idcs) already a CSR, explicit zeros and all
//   res_idcs/res_ptrs   compacted. This is what chains into sla/snn, which sums
//                       rows by index and would accumulate a row for a neuron
//                       that never fired if the zeros were left in.

#include "snrt.h"
#include "stddef.h"
#include "runtime.h"
#include "dma.h"
#include "data.h"
#include "lif_csr.h"

// The only conditional in this file: `kernel` in data/params.json picks the
// variant, datagen.py collapses it to LIF_CSR_KERNEL in data.h. Both kernels
// take the same arguments, so the call site below is unconditional.
#if   LIF_CSR_KERNEL == LIF_CSR_KERNEL_SSR
    #define KTYPE     lif_csr_update_ssr
#elif LIF_CSR_KERNEL == LIF_CSR_KERNEL_PLAIN_C
    #define KTYPE     lif_csr_update_c
#else
    #error "LIF_CSR_KERNEL is not one of the values data.h defines, check `kernel` in data/params.json"
#endif

static_assert(UNROLL == 4, "the assembly kernel implements exactly 4 chains");

#define DMA_CORE NUM_WORKERS

// Outputs, in L3 so the verifier can read them back.
double   __attribute__((section(".data"))) res_vals[NNZ];
uint16_t __attribute__((section(".data"))) res_idcs[NNZ];   // <= NNZ spikes
uint32_t __attribute__((section(".data"))) res_ptrs[NEURONS + 1];
uint32_t __attribute__((section(".data"))) res_nnz;
// cycle_max is the honest number: rows have unequal length, so an equal split of
// the nonzeros is only as equal as whole rows allow, and the barrier waits.
uint32_t __attribute__((section(".data"))) cycle_count;
uint32_t __attribute__((section(".data"))) cycle_max;

typedef struct {
    double   x_vals[NNZ];
    uint16_t x_idcs[NNZ];
    uint8_t  x_gaps[NNZ];
    uint32_t x_ptrs[NEURONS + 1];
    // One leak table per worker: most gaps are 0, so a shared copy has all 8
    // cores hitting the one TCDM bank holding leak[0] (worth 105 cycles). TCDM
    // interleaves 32 banks every 8 B and a row of TIMESTEPS+1 doubles is 17
    // wide, coprime with 32, so the copies start in banks 0, 17, 2, 19, ...
    double   leak[NUM_WORKERS][TIMESTEPS + 1];
    double   x_leak[NNZ];       // scratch: leak[x_gaps[i]], see lif_csr_expand
    double   s_vals[NNZ];
    uint32_t cycles[NUM_WORKERS];
} tcdm_t;

tcdm_t __tcdm __attribute__((section(".tcdm")));

static_assert(sizeof(tcdm_t) <= 128 * 1024, "TCDM overflow (128 kB per cluster)");

int main() {
    uint32_t coreid = snrt_cluster_core_idx();

    if (coreid == DMA_CORE) {
        snrt_dma_start_1d(__tcdm.x_vals, x_vals, sizeof(x_vals), 0);
        snrt_dma_start_1d(__tcdm.x_idcs, x_idcs, sizeof(x_idcs), 0);
        snrt_dma_start_1d(__tcdm.x_gaps, x_gaps, sizeof(x_gaps), 0);
        snrt_dma_start_1d(__tcdm.x_ptrs, x_ptrs, sizeof(x_ptrs), 0);
        for (uint32_t c = 0; c < NUM_WORKERS; ++c)
            snrt_dma_start_1d(__tcdm.leak[c], leak, sizeof(leak), 0);
        snrt_dma_wait_all(0);
    }
    snrt_cluster_hw_barrier();          // stimulus is in TCDM

    volatile uint32_t cycles = __rt_get_timer();
    if (coreid < NUM_WORKERS) {
        // Row-aligned slice, cut as close to an equal share of the *nonzeros*
        // as whole rows allow. Splitting the neurons evenly instead leaves the
        // busiest core with ~2x the average: row lengths are Poisson here.
        uint32_t const lo = lif_csr_row_start(
            __tcdm.x_gaps, (coreid * NNZ) / NUM_WORKERS, NNZ);
        uint32_t const hi = lif_csr_row_start(
            __tcdm.x_gaps, ((coreid + 1) * NNZ) / NUM_WORKERS, NNZ);

        KTYPE(__tcdm.x_vals, __tcdm.x_gaps, __tcdm.leak[coreid],
              __tcdm.x_leak, __tcdm.s_vals, lo, hi);
    }
    cycles = __rt_get_timer() - cycles;
    __rt_fpu_fence_full();
    if (coreid < NUM_WORKERS) __tcdm.cycles[coreid] = cycles;
    snrt_cluster_hw_barrier();          // spike mask complete

    // Compaction reads every neuron's slice, so it has to wait for all workers.
    if (coreid == 0) {
        res_nnz = lif_csr_compact(__tcdm.s_vals, __tcdm.x_idcs, __tcdm.x_ptrs,
                                  res_idcs, res_ptrs, NEURONS);
        cycle_count = __tcdm.cycles[0];
        cycle_max   = 0;
        for (uint32_t c = 0; c < NUM_WORKERS; ++c)
            if (__tcdm.cycles[c] > cycle_max) cycle_max = __tcdm.cycles[c];
    }
    if (coreid == DMA_CORE)
        snrt_dma_start_1d(res_vals, __tcdm.s_vals, sizeof(res_vals), 0);
    snrt_cluster_hw_barrier();

    if (coreid == DMA_CORE) snrt_dma_wait_all(0);
    snrt_cluster_hw_barrier();          // results visible in L3

    if (coreid != 0) return 0;

    // Spikes are exactly 0.0 or 1.0, so every comparison here is exact.
    uint32_t errs = 0;
    for (uint32_t i = 0; i < NNZ; ++i)
        if (res_vals[i] != golden_s[i]) ++errs;
    if (res_nnz != SPIKE_NNZ) ++errs;
    for (uint32_t i = 0; i < SPIKE_NNZ; ++i)
        if (res_idcs[i] != golden_idcs[i]) ++errs;
    for (uint32_t n = 0; n <= NEURONS; ++n)
        if (res_ptrs[n] != golden_ptrs[n]) ++errs;
    return errs;
}
