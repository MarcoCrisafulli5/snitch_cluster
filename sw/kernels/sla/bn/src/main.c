// Copyright 2026 ETH Zurich and University of Bologna.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Standalone BatchNorm-at-inference kernel: Y = kappa*X + lambda, per channel,
// over SITES rows of CHANNELS values.
//
// This is the normalisation stage of MS_SSA_Conv (STAtten, arXiv 2409.19764),
// where every one of the four live 1x1 convs is followed by a BN and then a
// LIF. It is built standalone even though the intent is to fold BN into the
// conv's epilogue: it is the fallback if the ULP-to-threshold test forbids
// folding, and it is where the kappa/lambda derivation gets tested on its own.
//
// Parallelisation: BN is elementwise and every channel is independent, so the
// work splits over *channels* -- which also gives each core a disjoint slice of
// the kappa/lambda table and avoids the TCDM bank conflict a shared table would
// cause. No inter-core communication, no barriers inside the kernel.
//
// Everything below is derived from data.h, i.e. from data/params.json, so the
// binary cannot disagree with the data it was built against. That includes
// *which kernel runs*: `kernel` and `mode` in params.json pick it, datagen.py
// validates the pair and emits BN_KERNEL, and the block below is the only
// conditional in this file. There is no -D flag to get out of step with.

#include "snrt.h"
#include "stddef.h"
#include "runtime.h"
#include "dma.h"
#include "data.h"
#include "bn.h"

// Every kernel takes (x, y, kl, blocks) with the pointers already offset to
// this core's channel slice
#if   BN_KERNEL == BN_KERNEL_PLAIN_C
    #define KTYPE bn_apply_c
#elif BN_KERNEL == BN_KERNEL_FP64
    #define KTYPE bn_apply_fp64
#elif BN_KERNEL == BN_KERNEL_FP32X2
    #define KTYPE bn_apply_fp32x2
#elif BN_KERNEL == BN_KERNEL_FP16X4
    #define KTYPE bn_apply_fp16x4
#else
    #error "BN_KERNEL is not one of the values data.h defines -- check `kernel` and `mode` in data/params.json"
#endif

// LANE_T is the C type of one lane, emitted alongside SIMD_COLS.
typedef LANE_T lane_t;

static_assert(sizeof(lane_t) * SIMD_COLS == sizeof(double),
              "SIMD_COLS lanes of lane_t must exactly fill one 64-bit word");
static_assert(CWORDS * SIMD_COLS == CHANNELS, "CWORDS must tile CHANNELS");
static_assert(CWORDS % (NUM_WORKERS * UNROLL) == 0,
              "channel words must tile num_workers*unroll -- see datagen.py");
static_assert(CWORDS_PER_CORE * NUM_WORKERS == CWORDS, "channel split must be exact");
static_assert(BLOCKS_PER_CORE * UNROLL == CWORDS_PER_CORE * SITES,
              "frep trip count must cover the core's words exactly");
// Each kernel fixes its own chain count
static_assert(UNROLL == BN_KERNEL_UNROLL,
              "UNROLL must match the selected kernel -- see datagen.py");

#define DMA_CORE NUM_WORKERS

// Raw kernel output: packed 64-bit words, reinterpreted as lane_t on verify.
double __attribute__((section(".data"))) res_vals[RES_WORDS];

// Kernel-only cycle count of worker 0, readable from the ELF after a run.
uint32_t __attribute__((section(".data"))) cycle_count;

typedef struct {
    double x[RES_WORDS];
    double y[RES_WORDS];
    double kl[KL_WORDS];
} tcdm_t;

tcdm_t __tcdm __attribute__((section(".tcdm")));

static_assert(sizeof(tcdm_t) <= 112 * 1024, "TCDM heap overflow (112 KiB usable)");

// The golden is evaluated in the lane dtype with the same two roundings the
// kernel performs, so this is equality, not a tolerance check.
// main()'s return value becomes the process exit code, which is only 8 bits
// wide -- so a raw count of TOTAL elements can alias to 0 and read as a pass.
// Clamp to 255 so "nonzero means failure" actually holds; verify.py reports the
// real mismatch count from simulation memory.
static inline uint32_t verify_y(uint32_t coreid, uint32_t num_cores) {
    lane_t const * const got = (lane_t const *)res_vals;
    uint32_t errs = 0;
    for (uint32_t i = coreid; i < TOTAL; i += num_cores)
        if ((double)got[i] != (double)golden_y[i]) ++errs;
    return errs > 255u ? 255u : errs;
}

int main() {
    uint32_t coreid = snrt_cluster_core_idx();

    if (coreid == DMA_CORE) {
        snrt_dma_start_1d(__tcdm.x,  x_vals,  sizeof(x_vals),  0);
        snrt_dma_start_1d(__tcdm.kl, kl_vals, sizeof(kl_vals), 0);
        snrt_dma_wait_all(0);
    }
    snrt_cluster_hw_barrier();          // stimulus and tables are in TCDM

    volatile uint32_t cycles = __rt_get_timer();
    if (coreid < NUM_WORKERS) {
        // Contiguous slice of channel words, the same slice in every site, and
        // the matching disjoint slice of the kappa/lambda table.
        KTYPE(__tcdm.x  + coreid * CWORDS_PER_CORE,
              __tcdm.y  + coreid * CWORDS_PER_CORE,
              __tcdm.kl + coreid * 2 * CWORDS_PER_CORE,
              BLOCKS_PER_CORE);
    }
    cycles = __rt_get_timer() - cycles;
    __rt_fpu_fence_full();
    snrt_cluster_hw_barrier();          // normalisation complete

    if (coreid == DMA_CORE) {
        snrt_dma_start_1d(res_vals, __tcdm.y, sizeof(res_vals), 0);
        snrt_dma_wait_all(0);
    }
    snrt_cluster_hw_barrier();          // results visible in L3

    if (coreid == 0) {
        cycle_count = cycles;
        return verify_y(0, 1);
    }
    return 0;
}
