// Copyright 2026 ETH Zurich and University of Bologna.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// BatchNorm at inference, folded to an affine map per channel:
//
//     y[s][c] = kappa[c] * x[s][c] + lambda[c]
//
// kappa and lambda are derived on the host from the five trained tensors
// (gamma, beta, running_mean, running_var, eps) and, where the conv feeding
// this BN carries a bias, from that bias too -- datagen.py does the fold and
// documents both formulas. The kernel never sees gamma or sqrt().
//
// ---------------------------------------------------------------------------
//  Four operands, three SSRs
// ---------------------------------------------------------------------------
// x, y, kappa and lambda are four streams and Snitch has three SSRs. Hoisting
// kappa/lambda to registers -- what dnn/batchnorm does -- needs the channel to
// be the *outer* loop so a whole run of sites shares one pair; our layout is
// [site][channel] with channel innermost (it is the conv's natural output
// order, so choosing otherwise would buy a transpose). So instead kappa and
// lambda share one stream, popped in the order the body consumes them.
//
// The table is laid out in exactly that pop order: per group of UNROLL words,
// the UNROLL kappa words first, then the UNROLL lambda words. datagen.py builds
// it that way. **Reordering it desynchronises the stream from the arithmetic
// and produces plausible wrong numbers rather than an error.**
//
// ---------------------------------------------------------------------------
//  Two roundings, not one
// ---------------------------------------------------------------------------
// The body is a multiply then an add, deliberately *not* a fused vfmac. vfmac
// accumulates into its destination, so the accumulator would have to be
// preloaded with lambda -- an extra move per word, i.e. 3 instructions instead
// of 2 -- and it would round once where this rounds twice. The golden mirrors
// the two roundings; if this ever becomes a vfmac, bn_apply() in datagen.py
// must change with it.
//
// ---------------------------------------------------------------------------
//  Work split: over channels, not sites
// ---------------------------------------------------------------------------
// Splitting over sites would have all eight cores sweeping the *same*
// kappa/lambda table in lockstep, which serialises them on one TCDM bank
// (notes/snitch-platform.md). Splitting over channels gives each core a
// disjoint slice of the table, so the conflict never arises and no replication
// is needed. x and y become 2D streams -- CWORDS_PER_CORE words, then jump to
// the next site -- which costs nothing, the address generator does it.
//
// Stream geometry, identical in every dtype (the streams move 64-bit words; how
// many lanes sit inside one is the FPU's business, not the address
// generator's):
//   SSR0  x  dim0 CWORDS_PER_CORE words 8 B apart, dim1 SITES, CWORDS*8 apart
//   SSR1  y  same geometry, write
//   SSR2  kl dim0 2*CWORDS_PER_CORE words 8 B apart, dim1 SITES, stride 0
//
// The stride-0 outer dimension on SSR2 is what replays the table for every
// site: __rt_sssr_bound_stride_2d pre-compensates the inner advance, so a
// nominal outer stride of 0 becomes the exact negative rewind to the base.
//
// ---------------------------------------------------------------------------
//  Register budget
// ---------------------------------------------------------------------------
// ft0  x stream (SSR0)     ft3..ft6  the UNROLL products, one per chain
// ft1  y stream (SSR1)
// ft2  kappa/lambda (SSR2)
//
// Instructions are emitted interleaved by row across the four chains: the four
// multiplies issue back to back before the first add consumes ft3, so the
// dependency distance is UNROLL and the FPU latency is covered. The row order
// is also the order SSR2 is popped in -- reorder it and the table
// desynchronises.

#pragma once

#include <stdint.h>
#include "runtime.h"

// Every kernel takes (x, y, kl, blocks) with x and y already offset to this
// core's channel slice and kl to its slice of the table.
//   blocks = CWORDS_PER_CORE * SITES / UNROLL

// ---------------------------------------------------------------------------
//  4x __fp16, 4 interleaved chains
// ---------------------------------------------------------------------------
static inline void bn_apply_fp16x4(
    const double * const x,
    double * const       y,
    const double * const kl,
    uint32_t const       blocks
) {
    if (!blocks) return;                    // arming a stream at bound 0 hangs

    __rt_sssr_cfg_write(0, 0, __RT_SSSR_REG_REPEAT);
    __rt_sssr_cfg_write(0, 1, __RT_SSSR_REG_REPEAT);
    __rt_sssr_cfg_write(0, 2, __RT_SSSR_REG_REPEAT);
    __rt_sssr_bound_stride_2d(0, CWORDS_PER_CORE,     8, SITES, CWORDS * 8);
    __rt_sssr_bound_stride_2d(1, CWORDS_PER_CORE,     8, SITES, CWORDS * 8);
    __rt_sssr_bound_stride_2d(2, 2 * CWORDS_PER_CORE, 8, SITES, 0);
    __rt_sssr_cfg_write_ptr((void *)x,  0, __RT_SSSR_REG_RPTR_1);
    __rt_sssr_cfg_write_ptr(y,          1, __RT_SSSR_REG_WPTR_1);
    __rt_sssr_cfg_write_ptr((void *)kl, 2, __RT_SSSR_REG_RPTR_1);

    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        "frep.o    %[nm1], 8, 0, 0      \n"     // the 8 below, blocks times
        "vfmul.h   ft3, ft0, ft2        \n"     // t0 = x*kappa0  (pops x, kappa)
        "vfmul.h   ft4, ft0, ft2        \n"     // t1 = x*kappa1
        "vfmul.h   ft5, ft0, ft2        \n"     // t2 = x*kappa2
        "vfmul.h   ft6, ft0, ft2        \n"     // t3 = x*kappa3
        "vfadd.h   ft1, ft3, ft2        \n"     // y0 = t0 + lambda0  (pushes y)
        "vfadd.h   ft1, ft4, ft2        \n"     // y1 = t1 + lambda1
        "vfadd.h   ft1, ft5, ft2        \n"     // y2 = t2 + lambda2
        "vfadd.h   ft1, ft6, ft2        \n"     // y3 = t3 + lambda3
        :
        :   [nm1]"r"(blocks - 1)
        :   "memory", "ft3", "ft4", "ft5", "ft6"
    );
    __rt_sssr_wait_done(1);         // drain before the SSRs are torn down
    __RT_SSSR_BLOCK_END
}

// ---------------------------------------------------------------------------
//  2x float, 4 interleaved chains
// ---------------------------------------------------------------------------
// Same body with the .s suffix.
static inline void bn_apply_fp32x2(
    const double * const x,
    double * const       y,
    const double * const kl,
    uint32_t const       blocks
) {
    if (!blocks) return;

    __rt_sssr_cfg_write(0, 0, __RT_SSSR_REG_REPEAT);
    __rt_sssr_cfg_write(0, 1, __RT_SSSR_REG_REPEAT);
    __rt_sssr_cfg_write(0, 2, __RT_SSSR_REG_REPEAT);
    __rt_sssr_bound_stride_2d(0, CWORDS_PER_CORE,     8, SITES, CWORDS * 8);
    __rt_sssr_bound_stride_2d(1, CWORDS_PER_CORE,     8, SITES, CWORDS * 8);
    __rt_sssr_bound_stride_2d(2, 2 * CWORDS_PER_CORE, 8, SITES, 0);
    __rt_sssr_cfg_write_ptr((void *)x,  0, __RT_SSSR_REG_RPTR_1);
    __rt_sssr_cfg_write_ptr(y,          1, __RT_SSSR_REG_WPTR_1);
    __rt_sssr_cfg_write_ptr((void *)kl, 2, __RT_SSSR_REG_RPTR_1);

    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        "frep.o    %[nm1], 8, 0, 0      \n"
        "vfmul.s   ft3, ft0, ft2        \n"
        "vfmul.s   ft4, ft0, ft2        \n"
        "vfmul.s   ft5, ft0, ft2        \n"
        "vfmul.s   ft6, ft0, ft2        \n"
        "vfadd.s   ft1, ft3, ft2        \n"
        "vfadd.s   ft1, ft4, ft2        \n"
        "vfadd.s   ft1, ft5, ft2        \n"
        "vfadd.s   ft1, ft6, ft2        \n"
        :
        :   [nm1]"r"(blocks - 1)
        :   "memory", "ft3", "ft4", "ft5", "ft6"
    );
    __rt_sssr_wait_done(1);
    __RT_SSSR_BLOCK_END
}

// ---------------------------------------------------------------------------
//  scalar double, 4 interleaved chains
// ---------------------------------------------------------------------------
// One lane per word, so this is the control for the interleave on its own.
static inline void bn_apply_fp64(
    const double * const x,
    double * const       y,
    const double * const kl,
    uint32_t const       blocks
) {
    if (!blocks) return;

    __rt_sssr_cfg_write(0, 0, __RT_SSSR_REG_REPEAT);
    __rt_sssr_cfg_write(0, 1, __RT_SSSR_REG_REPEAT);
    __rt_sssr_cfg_write(0, 2, __RT_SSSR_REG_REPEAT);
    __rt_sssr_bound_stride_2d(0, CWORDS_PER_CORE,     8, SITES, CWORDS * 8);
    __rt_sssr_bound_stride_2d(1, CWORDS_PER_CORE,     8, SITES, CWORDS * 8);
    __rt_sssr_bound_stride_2d(2, 2 * CWORDS_PER_CORE, 8, SITES, 0);
    __rt_sssr_cfg_write_ptr((void *)x,  0, __RT_SSSR_REG_RPTR_1);
    __rt_sssr_cfg_write_ptr(y,          1, __RT_SSSR_REG_WPTR_1);
    __rt_sssr_cfg_write_ptr((void *)kl, 2, __RT_SSSR_REG_RPTR_1);

    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        "frep.o    %[nm1], 8, 0, 0      \n"
        "fmul.d    ft3, ft0, ft2        \n"
        "fmul.d    ft4, ft0, ft2        \n"
        "fmul.d    ft5, ft0, ft2        \n"
        "fmul.d    ft6, ft0, ft2        \n"
        "fadd.d    ft1, ft3, ft2        \n"
        "fadd.d    ft1, ft4, ft2        \n"
        "fadd.d    ft1, ft5, ft2        \n"
        "fadd.d    ft1, ft6, ft2        \n"
        :
        :   [nm1]"r"(blocks - 1)
        :   "memory", "ft3", "ft4", "ft5", "ft6"
    );
    __rt_sssr_wait_done(1);
    __RT_SSSR_BLOCK_END
}

// ---------------------------------------------------------------------------
//  Plain C reference
// ---------------------------------------------------------------------------
// The same map written the obvious way. Kept for debugging and to measure what
// the assembly buys -- the honest baseline. Works in every dtype: LANE_T comes
// from data.h.
//
// It reads the same group-interleaved kl table the assembly does, so the layout
// is exercised by this path too rather than only by the streams.
static void __attribute__((noinline)) bn_apply_c(
    const double * const x,
    double * const       y,
    const double * const kl,
    uint32_t const       blocks
) {
    const LANE_T * const xl  = (const LANE_T *)x;
    LANE_T * const       yl  = (LANE_T *)y;
    const LANE_T * const kll = (const LANE_T *)kl;

    uint32_t const groups = CWORDS_PER_CORE / UNROLL;

    for (uint32_t s = 0; s < SITES; ++s) {
        for (uint32_t g = 0; g < groups; ++g) {
            for (uint32_t u = 0; u < UNROLL; ++u) {
                for (uint32_t l = 0; l < SIMD_COLS; ++l) {
                    // kappa word u of group g, then lambda word u of group g
                    uint32_t const koff = (g * 2 * UNROLL + u)          * SIMD_COLS + l;
                    uint32_t const loff = (g * 2 * UNROLL + UNROLL + u) * SIMD_COLS + l;
                    uint32_t const xoff = s * CWORDS * SIMD_COLS
                                        + (g * UNROLL + u) * SIMD_COLS + l;
                    LANE_T const t = (LANE_T)(xl[xoff] * kll[koff]);
                    yl[xoff] = (LANE_T)(t + kll[loff]);
                }
            }
        }
    }
    (void)blocks;
}
