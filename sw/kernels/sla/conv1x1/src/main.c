// Copyright 2026 ETH Zurich and University of Bologna.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// The 1x1 convolution of MS_SSA_Conv (STAtten, arXiv 2409.19764):
//     out[site][cout] = sum over cin of x[site][cin] * W[cin][cout]
// with x binary, so it is a sum of the weight rows the active channels select.
// The maths, the layout and the register budget are in conv1x1.h.
//
// Parallelisation: every site is independent -- it reads a disjoint slice of
// the index list and writes a disjoint row of the output -- so the work splits
// over sites with no communication and no barriers inside the kernel. W is
// shared read-only; the cores index it by different, effectively scattered
// channel lists, so the accesses do not line up on one bank the way a shared
// coefficient table would (notes/snitch-platform.md).
//
// Shape: this is a *tile* of the deployment conv, not the whole thing. cin is
// the real 768 because it sets the accumulation depth; cout and sites are
// scaled down because one full 224px conv is 5.36 M cycles ~ 2.5 h of
// Verilator. The kernel is measured as a rate and extrapolated -- see
// notes/build-run-measure.md and PLAN.md C2.
//
// Everything below is derived from data.h, i.e. from data/params.json, so the
// binary cannot disagree with the data it was built against. That includes
// *which kernel runs*: `kernel` and `mode` in params.json pick it, datagen.py
// validates the pair and emits CONV_KERNEL, and the block below is the only
// conditional in this file. There is no -D flag to get out of step with.

#include "snrt.h"
#include "stddef.h"
#include "runtime.h"
#include "dma.h"
#include "data.h"
#include "conv1x1.h"

// Every kernel takes (w, idx, ptr, out, sites) with out and ptr already offset
// to this core's first site
#if   CONV_KERNEL == CONV_KERNEL_PLAIN_C
    #define KTYPE conv1x1_c
#elif CONV_KERNEL == CONV_KERNEL_FP64
    #define KTYPE conv1x1_fp64
#elif CONV_KERNEL == CONV_KERNEL_FP32X2
    #define KTYPE conv1x1_fp32x2
#elif CONV_KERNEL == CONV_KERNEL_FP16X4
    #define KTYPE conv1x1_fp16x4
#else
    #error "CONV_KERNEL is not one of the values data.h defines -- check `kernel` and `mode` in data/params.json"
#endif

typedef LANE_T lane_t;

static_assert(sizeof(lane_t) * SIMD_COLS == sizeof(double),
              "SIMD_COLS lanes of lane_t must exactly fill one 64-bit word");
static_assert(COUT_WORDS * SIMD_COLS == COUT, "COUT_WORDS must tile COUT");
static_assert(NTILES * ACC_WORDS == COUT_WORDS,
              "cout tiles must cover the row exactly -- see datagen.py");
static_assert(SITES_PER_CORE * NUM_WORKERS == SITES, "site split must be exact");
// The kernel turns a channel index into a row address with one shift.
static_assert((1u << ROW_SHIFT) == COUT_WORDS * 8,
              "ROW_SHIFT must be log2 of the W row size in bytes");

#define DMA_CORE NUM_WORKERS

// Raw kernel output: packed 64-bit words, reinterpreted as lane_t on verify.
double __attribute__((section(".data"))) res_vals[RES_WORDS];

// Kernel-only cycle count of worker 0, readable from the ELF after a run.
uint32_t __attribute__((section(".data"))) cycle_count;

// W dominates: at the deployment shape it is 1152 kB against a 112 kB heap,
// which is the whole reason this kernel streams rather than resides. At this
// tile shape it still fits, so C2.1 holds it whole and C2.3 introduces the
// double-buffered stream.
typedef struct {
    double   w[W_WORDS];
    double   out[RES_WORDS];
    uint32_t idx[NNZ];
    uint32_t ptr[SITES + 1];
} tcdm_t;

tcdm_t __tcdm __attribute__((section(".tcdm")));

static_assert(sizeof(tcdm_t) <= 112 * 1024, "TCDM heap overflow (112 KiB usable)");

// The golden sums the same rows in the same order in the lane dtype, so this is
// equality, not a tolerance check.
// main()'s return value becomes the process exit code, which is only 8 bits
// wide -- so a raw count of TOTAL = TOTAL elements can alias to 0 and read as a
// pass. (The conv-empty mutation surfaced 448 errors as exit 192.) Clamp to 255
// so "nonzero means failure" actually holds; verify.py reports the real
// mismatch count from simulation memory.
static inline uint32_t verify_out(uint32_t coreid, uint32_t num_cores) {
    lane_t const * const got = (lane_t const *)res_vals;
    uint32_t errs = 0;
    for (uint32_t i = coreid; i < TOTAL; i += num_cores)
        if ((double)got[i] != (double)golden_out[i]) ++errs;
    return errs > 255u ? 255u : errs;
}

int main() {
    uint32_t coreid = snrt_cluster_core_idx();

    if (coreid == DMA_CORE) {
        snrt_dma_start_1d(__tcdm.w,   w_vals,   sizeof(w_vals),   0);
        snrt_dma_start_1d(__tcdm.idx, idx_vals, sizeof(idx_vals), 0);
        snrt_dma_start_1d(__tcdm.ptr, ptr_vals, sizeof(ptr_vals), 0);
        snrt_dma_wait_all(0);
    }
    snrt_cluster_hw_barrier();          // weights and index structure in TCDM

    volatile uint32_t cycles = __rt_get_timer();
    if (coreid < NUM_WORKERS) {
        // A contiguous run of sites. ptr is offset with it, so the kernel's
        // ptr[0] is this core's first row pointer -- and since ptr holds
        // absolute offsets into idx, idx itself is passed unoffset.
        KTYPE(__tcdm.w,
              __tcdm.idx,
              __tcdm.ptr + coreid * SITES_PER_CORE,
              __tcdm.out + coreid * SITES_PER_CORE * COUT_WORDS,
              SITES_PER_CORE);
    }
    cycles = __rt_get_timer() - cycles;
    __rt_fpu_fence_full();
    snrt_cluster_hw_barrier();          // convolution complete

    if (coreid == DMA_CORE) {
        snrt_dma_start_1d(res_vals, __tcdm.out, sizeof(res_vals), 0);
        snrt_dma_wait_all(0);
    }
    snrt_cluster_hw_barrier();          // results visible in L3

    if (coreid == 0) {
        cycle_count = cycles;
        return verify_out(0, 1);
    }
    return 0;
}
