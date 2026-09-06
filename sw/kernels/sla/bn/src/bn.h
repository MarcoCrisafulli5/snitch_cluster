// Copyright 2026 ETH Zurich and University of Bologna.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// BatchNorm at inference, folded to an affine map per channel:
//
//     y[s][c] = kappa[c] * x[s][c] + lambda[c]
//
// kappa/lambda are derived on the host from the five trained BN tensors
// (and any conv bias). datagen.py does the fold. The kernel never sees
// gamma or sqrt(). See kernels.md for the fold formulas and measurements.
//

#pragma once

#include <stdint.h>
#include "runtime.h"

// Every kernel takes (x, y, kl, blocks) with x/y offset to this core's
// channel slice and kl to its table slice.
//   blocks = CWORDS_PER_CORE * SITES / UNROLL
//
// The dense block needs CWORDS and is fenced behind #ifdef CWORDS so
// CSR-only callers (sla/conv1x1 fuse_bn) can include this header.
#ifdef CWORDS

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
// Same map in plain C for debugging and as a baseline. Reads the same
// interleaved kl table the assembly does, so the layout is exercised here too.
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

#endif  // CWORDS, the dense [site][channel] BN block

// ===========================================================================
//  CSR -> CSR: pattern-preserving BatchNorm over the stored nonzeros
// ===========================================================================
// y = kappa[c]*x + lambda[c] over the CSR vals only; ptr/idcs are unchanged.
// CSR vals are flat scalar lane values (one channel each). To use the packed
// FPU, kappa/lambda per nonzero are gathered into an interleaved stream first
// (bn_csr_expand_*), then the apply streams vfmul + vfadd like the dense body.
// nnz is padded to SIMD_COLS * NUM_WORKERS; pad lanes are never copied out.
//
// `kl_source` in params.json: "host" ships the gathered stream from datagen
// (measures arithmetic alone), "expand" builds it on-chip from O(CHANNELS)
// tables (the deployable path). Both produce the same stream, so the apply
// kernels are identical either way.

// ---------------------------------------------------------------------------
//  expand: gather table[idcs[k]] and pack SIMD_COLS of them per word
// ---------------------------------------------------------------------------
// Indirect SSR reads table[idcs[k]], body packs to lane width, write stream
// steps two words so calling twice (kappa into 2g, lambda into 2g+1)
// interleaves them. Tables are fp64 because the indirect SSR addresses 8-byte
// words only (snitch-platform.md). datagen widens the lane-rounded fold back
// to double so the fcvt/vfcpk conversion is exact.

// 4x __fp16
static inline void bn_csr_expand_fp16x4(
    const double * const   table,   // [CHANNELS], fp64
    const uint16_t * const idcs,    // this core's first nonzero
    double * const         dst,     // this core's first kappa (or lambda) word
    uint32_t const         words    // output words for this core
) {
    if (!words) return;                     // arming a stream at bound 0 hangs

    __rt_sssr_cfg_write(0, 0, __RT_SSSR_REG_REPEAT);
    __rt_sssr_cfg_write(0, 1, __RT_SSSR_REG_REPEAT);
    __rt_sssr_cfg_write(__RT_SSSR_IDX_CFG(__RT_SSSR_IDXSIZE_U16, 0, 0), 0,
                        __RT_SSSR_REG_IDX_CFG);
    __rt_sssr_cfg_write(words * 4 - 1, 0, __RT_SSSR_REG_BOUND_0);
    __rt_sssr_bound_stride_1d(1, words, 16);        // every other word
    __rt_sssr_cfg_write_ptr((void *)table, 0, __RT_SSSR_REG_IDX_BASE);
    __rt_sssr_cfg_write_ptr((void *)idcs,  0, __RT_SSSR_REG_RPTR_INDIR);
    __rt_sssr_cfg_write_ptr(dst,           1, __RT_SSSR_REG_WPTR_0);

    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        "frep.o     %[nm1], 7, 0, 0     \n"
        "fcvt.s.d   ft4, ft0            \n"     // lane 0  (gathered)
        "fcvt.s.d   ft5, ft0            \n"     // lane 1
        "fcvt.s.d   ft6, ft0            \n"     // lane 2
        "fcvt.s.d   ft7, ft0            \n"     // lane 3
        "vfcpka.h.s ft3, ft4, ft5       \n"     // lanes 0-1
        "vfcpkb.h.s ft3, ft6, ft7       \n"     // lanes 2-3, same word
        "fsgnj.d    ft1, ft3, ft3       \n"     // push
        :: [nm1]"r"(words - 1)
        : "memory", "ft3", "ft4", "ft5", "ft6", "ft7"
    );
    __rt_sssr_wait_done(1);
    __RT_SSSR_BLOCK_END
}

// 2x float
static inline void bn_csr_expand_fp32x2(
    const double * const table, const uint16_t * const idcs,
    double * const dst, uint32_t const words
) {
    if (!words) return;

    __rt_sssr_cfg_write(0, 0, __RT_SSSR_REG_REPEAT);
    __rt_sssr_cfg_write(0, 1, __RT_SSSR_REG_REPEAT);
    __rt_sssr_cfg_write(__RT_SSSR_IDX_CFG(__RT_SSSR_IDXSIZE_U16, 0, 0), 0,
                        __RT_SSSR_REG_IDX_CFG);
    __rt_sssr_cfg_write(words * 2 - 1, 0, __RT_SSSR_REG_BOUND_0);
    __rt_sssr_bound_stride_1d(1, words, 16);
    __rt_sssr_cfg_write_ptr((void *)table, 0, __RT_SSSR_REG_IDX_BASE);
    __rt_sssr_cfg_write_ptr((void *)idcs,  0, __RT_SSSR_REG_RPTR_INDIR);
    __rt_sssr_cfg_write_ptr(dst,           1, __RT_SSSR_REG_WPTR_0);

    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        "frep.o     %[nm1], 4, 0, 0     \n"
        "fcvt.s.d   ft4, ft0            \n"
        "fcvt.s.d   ft5, ft0            \n"
        "vfcpka.s.s ft3, ft4, ft5       \n"
        "fsgnj.d    ft1, ft3, ft3       \n"
        :: [nm1]"r"(words - 1)
        : "memory", "ft3", "ft4", "ft5"
    );
    __rt_sssr_wait_done(1);
    __RT_SSSR_BLOCK_END
}

// scalar double: one gathered value per word, so no pack
static inline void bn_csr_expand_fp64(
    const double * const table, const uint16_t * const idcs,
    double * const dst, uint32_t const words
) {
    if (!words) return;

    __rt_sssr_cfg_write(0, 0, __RT_SSSR_REG_REPEAT);
    __rt_sssr_cfg_write(0, 1, __RT_SSSR_REG_REPEAT);
    __rt_sssr_cfg_write(__RT_SSSR_IDX_CFG(__RT_SSSR_IDXSIZE_U16, 0, 0), 0,
                        __RT_SSSR_REG_IDX_CFG);
    __rt_sssr_cfg_write(words - 1, 0, __RT_SSSR_REG_BOUND_0);
    __rt_sssr_bound_stride_1d(1, words, 16);
    __rt_sssr_cfg_write_ptr((void *)table, 0, __RT_SSSR_REG_IDX_BASE);
    __rt_sssr_cfg_write_ptr((void *)idcs,  0, __RT_SSSR_REG_RPTR_INDIR);
    __rt_sssr_cfg_write_ptr(dst,           1, __RT_SSSR_REG_WPTR_0);

    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        "frep.o  %[nm1], 1, 0, 0 \n"
        "fsgnj.d ft1, ft0, ft0   \n"
        :: [nm1]"r"(words - 1) : "memory"
    );
    __rt_sssr_wait_done(1);
    __RT_SSSR_BLOCK_END
}

static inline void bn_csr_apply_fp16x4(
    const double * const x_vals,      // [words] packed, words = nnz_pad/4
    double * const       y_vals,
    const double * const kl_scratch,  // [2*words] packed
    uint32_t const       words
) {
    if (!words) return;
    __rt_sssr_cfg_write(0, 0, __RT_SSSR_REG_REPEAT);
    __rt_sssr_cfg_write(0, 1, __RT_SSSR_REG_REPEAT);
    __rt_sssr_cfg_write(0, 2, __RT_SSSR_REG_REPEAT);
    __rt_sssr_bound_stride_1d(0, words,     sizeof(double));
    __rt_sssr_bound_stride_1d(1, words,     sizeof(double));
    __rt_sssr_bound_stride_1d(2, 2 * words, sizeof(double));
    __rt_sssr_cfg_write_ptr((void *)x_vals,     0, __RT_SSSR_REG_RPTR_0);
    __rt_sssr_cfg_write_ptr(y_vals,             1, __RT_SSSR_REG_WPTR_0);
    __rt_sssr_cfg_write_ptr((void *)kl_scratch, 2, __RT_SSSR_REG_RPTR_0);

    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        "frep.o  %[nm1], 2, 0, 0   \n"
        "vfmul.h ft3, ft0, ft2     \n"     // x * kappa-word   (pops x, kappa)
        "vfadd.h ft1, ft3, ft2     \n"     // + lambda-word    (pops lambda, push y)
        :: [nm1]"r"(words - 1) : "memory", "ft3"
    );
    __rt_sssr_wait_done(1);
    __RT_SSSR_BLOCK_END
}

static inline void bn_csr_apply_fp32x2(
    const double * const x_vals, double * const y_vals,
    const double * const kl_scratch, uint32_t const words
) {
    if (!words) return;
    __rt_sssr_cfg_write(0, 0, __RT_SSSR_REG_REPEAT);
    __rt_sssr_cfg_write(0, 1, __RT_SSSR_REG_REPEAT);
    __rt_sssr_cfg_write(0, 2, __RT_SSSR_REG_REPEAT);
    __rt_sssr_bound_stride_1d(0, words,     sizeof(double));
    __rt_sssr_bound_stride_1d(1, words,     sizeof(double));
    __rt_sssr_bound_stride_1d(2, 2 * words, sizeof(double));
    __rt_sssr_cfg_write_ptr((void *)x_vals,     0, __RT_SSSR_REG_RPTR_0);
    __rt_sssr_cfg_write_ptr(y_vals,             1, __RT_SSSR_REG_WPTR_0);
    __rt_sssr_cfg_write_ptr((void *)kl_scratch, 2, __RT_SSSR_REG_RPTR_0);
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        "frep.o  %[nm1], 2, 0, 0   \n"
        "vfmul.s ft3, ft0, ft2     \n"
        "vfadd.s ft1, ft3, ft2     \n"
        :: [nm1]"r"(words - 1) : "memory", "ft3"
    );
    __rt_sssr_wait_done(1);
    __RT_SSSR_BLOCK_END
}

static inline void bn_csr_apply_fp64(
    const double * const x_vals, double * const y_vals,
    const double * const kl_scratch, uint32_t const words
) {
    if (!words) return;
    __rt_sssr_cfg_write(0, 0, __RT_SSSR_REG_REPEAT);
    __rt_sssr_cfg_write(0, 1, __RT_SSSR_REG_REPEAT);
    __rt_sssr_cfg_write(0, 2, __RT_SSSR_REG_REPEAT);
    __rt_sssr_bound_stride_1d(0, words,     sizeof(double));
    __rt_sssr_bound_stride_1d(1, words,     sizeof(double));
    __rt_sssr_bound_stride_1d(2, 2 * words, sizeof(double));
    __rt_sssr_cfg_write_ptr((void *)x_vals,     0, __RT_SSSR_REG_RPTR_0);
    __rt_sssr_cfg_write_ptr(y_vals,             1, __RT_SSSR_REG_WPTR_0);
    __rt_sssr_cfg_write_ptr((void *)kl_scratch, 2, __RT_SSSR_REG_RPTR_0);
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        "frep.o %[nm1], 2, 0, 0    \n"
        "fmul.d ft3, ft0, ft2      \n"
        "fadd.d ft1, ft3, ft2      \n"
        :: [nm1]"r"(words - 1) : "memory", "ft3"
    );
    __rt_sssr_wait_done(1);
    __RT_SSSR_BLOCK_END
}

// Plain-C reference. Same signature and same interleaved kl stream as the
// streamed kernels, so the layout is exercised by this path too.
static void __attribute__((noinline)) bn_csr_apply_c(
    const double * const x_vals,
    double * const       y_vals,
    const double * const kl,
    uint32_t const       words
) {
    const LANE_T * const xl  = (const LANE_T *)x_vals;
    LANE_T * const       yl  = (LANE_T *)y_vals;
    const LANE_T * const kll = (const LANE_T *)kl;

    for (uint32_t w = 0; w < words; ++w) {
        for (uint32_t l = 0; l < SIMD_COLS; ++l) {
            uint32_t const xo = w * SIMD_COLS + l;              // x / y lane
            uint32_t const ko = (2 * w)     * SIMD_COLS + l;    // kappa lane
            uint32_t const lo = (2 * w + 1) * SIMD_COLS + l;    // lambda lane
            LANE_T const t = (LANE_T)(xl[xo] * kll[ko]);
            yl[xo] = (LANE_T)(t + kll[lo]);
        }
    }
}
