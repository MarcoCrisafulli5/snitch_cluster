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
// this BN carries a bias, from that bias too - datagen.py does the fold and
// documents both formulas. The kernel never sees gamma or sqrt().
//

#pragma once

#include <stdint.h>
#include "runtime.h"

// Every kernel takes (x, y, kl, blocks) with x and y already offset to this
// core's channel slice and kl to its slice of the table.
//   blocks = CWORDS_PER_CORE * SITES / UNROLL
//
// The dense kernels need the [site][channel] grid macros (CWORDS,
// CWORDS_PER_CORE, SITES). A caller that only wants the CSR->CSR kernels below
// -- sla/bn with layout=csr, or sla/conv1x1's fuse_bn path -- does not emit
// them, so the dense block is compiled only where CWORDS is defined.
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

#endif  // CWORDS -- the dense [site][channel] BN block

// ===========================================================================
//  CSR -> CSR: pattern-preserving BatchNorm over the stored nonzeros
// ===========================================================================
// The affine map y = kappa[c]*x + lambda[c] applied only to the entries a CSR
// carries, ptr and idcs are unchanged, only vals. Used when the whole
// conv/BN/LIF path is kept in CSR (the conv1x1 fuse_bn path, and sla/lif_csr
// downstream) so the expensive dense->CSR compaction happens once, up front.
//
// The vals of such a CSR are flat scalar lane values (one channel each), not
// SIMD words -- csr_idcs[k] is the channel of csr_vals[k]. To use the packed
// FPU the kappa/lambda for each nonzero are gathered into a scratch buffer
// first, de-scattering the channel axis so 4 consecutive nonzeros form one
// word. The gather is plain integer+load work (bn_csr_gather); the arithmetic
// then streams exactly like bn_apply above -- one kappa/lambda stream shared,
// two roundings (vfmul then vfadd), the golden mirroring both.
//
// nnz is padded to a multiple of SIMD_COLS by the caller (datagen emits
// NNZ_PAD and zero-fills); the padding lanes compute lambda[0] and are never
// copied out.
//
// ---------------------------------------------------------------------------
//  Where the kappa/lambda stream comes from: `kl_source` in params.json
// ---------------------------------------------------------------------------
// Both sources produce the *same* interleaved stream, so bn_csr_apply_* below
// is identical either way and only the provenance differs:
//
//   host    datagen emits it, already gathered. Measures the arithmetic alone.
//           Ships 2*nnz lane values, which grows with the problem -- it is a
//           reference, not a deployment.
//   expand  built on-chip by bn_csr_expand_* from O(CHANNELS) tables, timed as
//           its own stage. This is the deployable one.
//
// Layout, per group of SIMD_COLS nonzeros: SIMD_COLS kappa lanes (one word)
// then SIMD_COLS lambda lanes (one word) -- the body's pop order.

// ---------------------------------------------------------------------------
//  expand: gather table[idcs[k]] and pack SIMD_COLS of them per word
// ---------------------------------------------------------------------------
// One indirect SSR reads the table, the body packs, and the write stream steps
// *two* words at a time so calling this twice -- once for kappa into word 2g,
// once for lambda into word 2g+1 -- interleaves into the layout above.
//
// The tables are fp64, not the lane dtype, and that is forced: the indirect SSR
// forms its address as base + idx*8 bytes (snitch_ssr_indirector.sv scales by
// the data width, which is why lif_csr_expand passes shift 0), so a 2-byte fp16
// entry is not addressable. datagen widens the *already lane-rounded* fold to
// double, so fp64 -> fp32 -> fp16 through fcvt/vfcpk is exact and the host and
// expand sources agree bit for bit -- no double-rounding gap.
// Cost: CHANNELS*8 B per table (6 kB at 768) against the host form's 2*nnz
// lane values. That trade -- O(channels) resident plus a pass, or O(nnz)
// shipped -- is the whole point of the knob.
//
// The body is sm_pack_*'s, with an indirect read in place of the affine one, so
// it freps: everything in it is FP. Splits over nonzero groups exactly as the
// apply does -- disjoint ranges, no running total, so unlike a CSR compaction
// this parallelises for free.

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

// Plain-C reference: the same map written in whatever lane
// type data.h names. Same two roundings as the streamed body, and it takes the
// *same signature*  (x, y, kl, words) 
// It reads the interleaved kl stream the streamed kernels read, so the layout is
// exercised by this path too rather than only by the SSRs.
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
