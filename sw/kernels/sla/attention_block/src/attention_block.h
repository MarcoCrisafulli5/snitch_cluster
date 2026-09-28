// Copyright 2026 ETH Zurich and University of Bologna.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// The kernels sla/attention_block needs and no other app has, fp16x4.
//
//   ab_compact_fp16x4  fp16 spike rows -> CSR (lane index * scale)  x, K, Q, attn
//   ab_conv_fp16x4     1x1 spike conv, byte-offset indices, cout = C   q/k/v, proj
//   ab_ktv_fp16x4      K^T V as a row scatter over K's own CSR
//   ab_qktv_fp16x4     Q (K^T V), one output row per core
//   ab_add_fp16x4      the residual
//
// lif.h and bn.h are included unmodified. The conv and the product rows are
// ports of snn_merge.h's sm_conv1x1_fp64 and sm_spmm_row_fp16x4.

#pragma once

#include <stdint.h>
#include "runtime.h"

// ---------------------------------------------------------------------------
//  Compaction: fp16 spike rows -> CSR
// ---------------------------------------------------------------------------
// `rows` rows of `words` words, `stride` words apart: any 2D window of a
// [SITES][CWORDS] buffer. Emits (word*LANES + lane) * scale per nonzero lane,
// ascending; ptr[0] = 0. Integer work (no frep), so plain C. A lane is +1.0
// or +0.0, so "any bit set" is "fired".
//
// Tested per group of AB_CMP_GROUP words, then per word, then per lane.
//
// Returns the nonzero count; past `cap` it counts but stops storing.
#define AB_CMP_GROUP 4

static inline uint32_t ab_emit_word(
    uint32_t const lo, uint32_t const hi, uint32_t const base,
    uint32_t const scale, uint32_t * const idx, uint32_t n, uint32_t const cap
) {
    if (lo & 0xFFFFu) { if (n < cap) idx[n] = (base + 0) * scale; ++n; }
    if (lo >> 16)     { if (n < cap) idx[n] = (base + 1) * scale; ++n; }
    if (hi & 0xFFFFu) { if (n < cap) idx[n] = (base + 2) * scale; ++n; }
    if (hi >> 16)     { if (n < cap) idx[n] = (base + 3) * scale; ++n; }
    return n;
}

static uint32_t __attribute__((noinline)) ab_compact_fp16x4(
    const double * const src,
    uint32_t const       rows,
    uint32_t const       stride,
    uint32_t const       words,
    uint32_t const       scale,
    uint32_t * const     idx,
    uint32_t * const     ptr,
    uint32_t const       cap
) {
    const uint32_t * const s32 = (const uint32_t *)src;
    uint32_t const whole = words - words % AB_CMP_GROUP;
    uint32_t n = 0;
    ptr[0] = 0;
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t * const row = s32 + 2 * r * stride;
        uint32_t w = 0;
        for (; w < whole; w += AB_CMP_GROUP) {
            const uint32_t * const g = row + 2 * w;
            if (!(g[0] | g[1] | g[2] | g[3] | g[4] | g[5] | g[6] | g[7])) continue;
            for (uint32_t k = 0; k < AB_CMP_GROUP; ++k) {
                uint32_t const lo = g[2 * k], hi = g[2 * k + 1];
                if (lo | hi)
                    n = ab_emit_word(lo, hi, (w + k) * LANES, scale, idx, n, cap);
            }
        }
        for (; w < words; ++w) {
            uint32_t const lo = row[2 * w], hi = row[2 * w + 1];
            if (lo | hi)
                n = ab_emit_word(lo, hi, w * LANES, scale, idx, n, cap);
        }
        ptr[r + 1] = n;
    }
    return n;
}

// ---------------------------------------------------------------------------
//  The 1x1 spike conv at cout = C
// ---------------------------------------------------------------------------
//     out[site] = sum over ci in active(site) of W[ci]
//
// snn_merge.h's sm_conv1x1_fp64 in vfadd.h, with byte-offset indices: a W row
// at C = 768 is not a power of two, so conv1x1.h's `slli` cannot address it.
// fs0..fs7 accumulate, ft3..ft10 take the loads; cout in NTILES tiles.
//
// Empty sites must not enter the row loop: it is bottom-tested, so z = 0 would
// wrap the counter to 2^32 iterations.
static inline void ab_conv_zero_tile(double * const ot) {
    for (uint32_t k = 0; k < ACC_WORDS; ++k) ot[k] = 0.0;
}

static void __attribute__((noinline)) ab_conv_fp16x4(
    const double * const   w,
    const uint32_t * const idx,     // byte offsets into w
    const uint32_t * const ptr,
    double * const         out,
    uint32_t const         sites
) {
    for (uint32_t s = 0; s < sites; ++s) {
        uint32_t const beg = ptr[s];
        uint32_t const z   = ptr[s + 1] - beg;

        for (uint32_t t = 0; t < NTILES; ++t) {
            double * const ot = out + s * COUT_WORDS + t * ACC_WORDS;
            if (!z) { ab_conv_zero_tile(ot); continue; }

            asm volatile (
                "fcvt.d.w  fs0, zero            \n"     // +0.0 in every lane
                "fcvt.d.w  fs1, zero            \n"
                "fcvt.d.w  fs2, zero            \n"
                "fcvt.d.w  fs3, zero            \n"
                "fcvt.d.w  fs4, zero            \n"
                "fcvt.d.w  fs5, zero            \n"
                "fcvt.d.w  fs6, zero            \n"
                "fcvt.d.w  fs7, zero            \n"
                "mv        t1, %[idx]           \n"
                "mv        t2, %[z]             \n"

            "1:  lw        t0, 0(t1)            \n"     // byte offset of W[ci]
                "addi      t1, t1, 4            \n"
                "add       t0, %[w], t0         \n"     // &W[ci][tile]
                "fld       ft3,  0(t0)          \n"
                "fld       ft4,  8(t0)          \n"
                "fld       ft5,  16(t0)         \n"
                "fld       ft6,  24(t0)         \n"
                "fld       ft7,  32(t0)         \n"
                "fld       ft8,  40(t0)         \n"
                "fld       ft9,  48(t0)         \n"
                "fld       ft10, 56(t0)         \n"
                "vfadd.h   fs0, fs0, ft3        \n"
                "vfadd.h   fs1, fs1, ft4        \n"
                "vfadd.h   fs2, fs2, ft5        \n"
                "vfadd.h   fs3, fs3, ft6        \n"
                "vfadd.h   fs4, fs4, ft7        \n"
                "vfadd.h   fs5, fs5, ft8        \n"
                "vfadd.h   fs6, fs6, ft9        \n"
                "vfadd.h   fs7, fs7, ft10       \n"
                "addi      t2, t2, -1           \n"
                "bnez      t2, 1b               \n"

                "fsd       fs0, 0(%[ot])        \n"
                "fsd       fs1, 8(%[ot])        \n"
                "fsd       fs2, 16(%[ot])       \n"
                "fsd       fs3, 24(%[ot])       \n"
                "fsd       fs4, 32(%[ot])       \n"
                "fsd       fs5, 40(%[ot])       \n"
                "fsd       fs6, 48(%[ot])       \n"
                "fsd       fs7, 56(%[ot])       \n"
                :
                :   [w]"r"(w + t * ACC_WORDS), [idx]"r"(idx + beg),
                    [z]"r"(z), [ot]"r"(ot)
                :   "memory", "t0", "t1", "t2",
                    "ft3", "ft4", "ft5", "ft6", "ft7", "ft8", "ft9", "ft10",
                    "fs0", "fs1", "fs2", "fs3", "fs4", "fs5", "fs6", "fs7"
            );
        }
    }
}

// ---------------------------------------------------------------------------
//  Streamed zero-fill and row accumulate
// ---------------------------------------------------------------------------
// Row-accumulate, as snn_merge.h's sm_spmm_row_fp16x4, but with word-offset
// indices: a V tile here is a strided window, not contiguous rows.

// dst[0..words) = +0.0, one SSR write per cycle.
static inline void ab_zero(double * const dst, uint32_t const words) {
    if (!words) return;                         // a bound of 0 arms a hang
    __rt_sssr_cfg_write(0, 2, __RT_SSSR_REG_REPEAT);
    __rt_sssr_bound_stride_1d(2, words, sizeof(double));
    __rt_sssr_cfg_write_ptr(dst, 2, __RT_SSSR_REG_WPTR_0);
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        "fcvt.d.w  ft3, zero            \n"
        "frep.o    %[nm1], 1, 0, 0      \n"
        "fmv.d     ft2, ft3             \n"     // push +0.0  (SSR2)
        :: [nm1]"r"(words - 1) : "memory", "ft3"
    );
    __rt_sssr_wait_done(2);
    __RT_SSSR_BLOCK_END
}

// Arm the three row-add streams: HEAD_WORDS words each, unit stride. Bounds
// and strides never change between adds, so each add rewrites pointers only.
static inline void ab_rowadd_arm(void) {
    __rt_sssr_cfg_write(0, 0, __RT_SSSR_REG_REPEAT);
    __rt_sssr_cfg_write(0, 1, __RT_SSSR_REG_REPEAT);
    __rt_sssr_cfg_write(0, 2, __RT_SSSR_REG_REPEAT);
    __rt_sssr_bound_stride_1d(0, HEAD_WORDS, sizeof(double));
    __rt_sssr_bound_stride_1d(1, HEAD_WORDS, sizeof(double));
    __rt_sssr_bound_stride_1d(2, HEAD_WORDS, sizeof(double));
}

// dst[0..HEAD_WORDS) += src[0..HEAD_WORDS), inside an SSR block. dst is read
// before it is written; the drain is for the next add reading it back.
static inline void ab_rowadd(const double * const src, double * const dst) {
    __rt_sssr_cfg_write_ptr((void *)src, 0, __RT_SSSR_REG_RPTR_0);
    __rt_sssr_cfg_write_ptr(dst,         1, __RT_SSSR_REG_RPTR_0);
    __rt_sssr_cfg_write_ptr(dst,         2, __RT_SSSR_REG_WPTR_0);
    asm volatile (
        "frep.o    %[nm1], 1, 0, 0      \n"
        "vfadd.h   ft2, ft0, ft1        \n"     // dst += src
        :: [nm1]"r"(HEAD_WORDS - 1) : "memory"
    );
    __rt_sssr_wait_done(2);
}

// ---------------------------------------------------------------------------
//  K^T V, one (chunk, head) tile
// ---------------------------------------------------------------------------
//     KTV[d] = sum over r with K[r][d] = 1 of V[r]
//
// A row scatter over K's own CSR, so the transpose is folded into the product.
// This core owns KTV rows [lo, hi) and skips entries outside them: no two
// cores write one row. `vt` is V's tile base, rows CWORDS words apart.
static void __attribute__((noinline)) ab_ktv_fp16x4(
    const double * const   vt,
    const uint32_t * const kptr,
    const uint32_t * const kidx,
    uint32_t const         lo,
    uint32_t const         hi,
    double * const         ktv
) {
    ab_zero(ktv + lo, hi - lo);
    ab_rowadd_arm();
    __RT_SSSR_BLOCK_BEGIN
    for (uint32_t r = 0; r < CHUNK_ROWS; ++r) {
        for (uint32_t k = kptr[r]; k < kptr[r + 1]; ++k) {
            uint32_t const off = kidx[k];
            if (off < lo || off >= hi) continue;
            ab_rowadd(vt + r * CWORDS, ktv + off);
        }
    }
    __RT_SSSR_BLOCK_END
}

// ---------------------------------------------------------------------------
//  Q (K^T V), one output row
// ---------------------------------------------------------------------------
//     out[r] = sum over d with Q[r][d] = 1 of KTV[d]
//
// One row per core, written straight to its (site, head) place in the output.
// alpha is not applied: it rides in attn_lif's K2.
static void __attribute__((noinline)) ab_qktv_fp16x4(
    const double * const   ktv,
    const uint32_t * const qptr,
    const uint32_t * const qidx,
    uint32_t const         r,
    double * const         out_row
) {
    ab_zero(out_row, HEAD_WORDS);
    if (qptr[r + 1] == qptr[r]) return;
    ab_rowadd_arm();
    __RT_SSSR_BLOCK_BEGIN
    for (uint32_t k = qptr[r]; k < qptr[r + 1]; ++k)
        ab_rowadd(ktv + qidx[k], out_row);
    __RT_SSSR_BLOCK_END
}

// ---------------------------------------------------------------------------
//  The residual: out = a + b
// ---------------------------------------------------------------------------
// Three streams, one vfadd.h per word. `out` may alias `b`.
static void __attribute__((noinline)) ab_add_fp16x4(
    const double * const a,
    const double * const b,
    double * const       out,
    uint32_t const       words
) {
    if (!words) return;
    __rt_sssr_cfg_write(0, 0, __RT_SSSR_REG_REPEAT);
    __rt_sssr_cfg_write(0, 1, __RT_SSSR_REG_REPEAT);
    __rt_sssr_cfg_write(0, 2, __RT_SSSR_REG_REPEAT);
    __rt_sssr_bound_stride_1d(0, words, sizeof(double));
    __rt_sssr_bound_stride_1d(1, words, sizeof(double));
    __rt_sssr_bound_stride_1d(2, words, sizeof(double));
    __rt_sssr_cfg_write_ptr((void *)a, 0, __RT_SSSR_REG_RPTR_0);
    __rt_sssr_cfg_write_ptr((void *)b, 1, __RT_SSSR_REG_RPTR_0);
    __rt_sssr_cfg_write_ptr(out,       2, __RT_SSSR_REG_WPTR_0);
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        "frep.o    %[nm1], 1, 0, 0      \n"
        "vfadd.h   ft2, ft0, ft1        \n"
        :: [nm1]"r"(words - 1) : "memory"
    );
    __rt_sssr_wait_done(2);
    __RT_SSSR_BLOCK_END
}
