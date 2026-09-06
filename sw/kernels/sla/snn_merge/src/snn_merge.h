// Copyright 2026 ETH Zurich and University of Bologna.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// The attention half-product and the conv that feeds it: K -> CSR -> K^T @ V.
//
//     res = K^T V,   K, V binary [seq, hd],   res [hd, hd]
//
//   sm_conv1x1_fp64  x (CSR, byte-offset idx) @ W -> [site, cout]  (stage A)
//   sm_to_csr        dense (strided) -> vals / idcs / ptrs         (stage 1)
//   sm_pack_*        fp64 -> OUT_LANES lanes per word              (stage 1b)
//   sm_spmm_*        CSR @ dense -> dense, two forms               (stage 2)
//
// The CSR lands on K^T, not on V: a CSR-times-dense kernel walks the sparse
// operand's *rows*, so the sparse matrix has to be the left one.
//
// sm_to_csr takes explicit row/column strides, so the transpose is fused into
// the read -- (row_stride, col_stride) = (1, hd) walks K^T without
// materialising it (notes/shape-ops.md: a permute is a configuration, not a
// kernel). K and stage 1 stay fp64; only V and the result pack.

#pragma once

#include <stdint.h>
#include "runtime.h"
#include "snn.h"       // sla/snn/src, on the include path via app.mk

// Every frep here repeats a matrix dimension's worth of times, far below the
// 2^16 an frep can express (notes/snitch-platform.md), so none needs chunking.

// ---------------------------------------------------------------------------
//  Stage 1 -- dense -> CSR
// ---------------------------------------------------------------------------
// Emits the a_vals / a_idcs / a_ptrs triple sla/snn and sla/csrmv read: scipy
// indptr of length rows+1 with a leading 0, uint16 column indices ascending
// within a row, fp64 values.
//
// `row_stride` / `col_stride` are in elements, so the source is any 2D view:
//   row-major [rows, cols]        -> (cols, 1)
//   its transpose, unmaterialised -> (1, rows)
//
// The dense read streams, but the compaction cannot be frep'd -- testing for
// zero writes the integer regfile, which FREP excludes
// (notes/snitch-platform.md) -- so the body is a scalar loop, one fmv.d pop per
// element. Single-core: a_ptrs is a running total across rows.
//
// Returns nnz. `a_idcs` is uint16, so cols must be < 65536.
static inline uint32_t sm_to_csr(
    const double * const src,
    uint32_t const       rows,
    uint32_t const       cols,
    uint32_t const       row_stride,
    uint32_t const       col_stride,
    double * const       a_vals,
    uint16_t * const     a_idcs,
    uint32_t * const     a_ptrs
) {
    a_ptrs[0] = 0;
    if (!rows || !cols) return 0;

    __rt_sssr_cfg_write(0, 0, __RT_SSSR_REG_REPEAT);
    __rt_sssr_bound_stride_2d(0, cols, col_stride * sizeof(double),
                                 rows, row_stride * sizeof(double));
    __rt_sssr_cfg_write_ptr((void *)src, 0, __RT_SSSR_REG_RPTR_1);

    uint32_t nnz = 0;

    __RT_SSSR_BLOCK_BEGIN
    // The pop destination must be a register the SSRs do not own: ft0 would
    // make `fmv.d ft0, ft0` pop an extra element and discard it, silently
    // shifting everything after it (notes/snitch-platform.md).
    register double x asm("ft3");
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t c = 0; c < cols; ++c) {
            asm volatile ("fmv.d %[x], ft0" : [x]"=f"(x));
            if (x != 0.0) {
                a_vals[nnz] = x;
                a_idcs[nnz] = (uint16_t)c;
                ++nnz;
            }
        }
        a_ptrs[r + 1] = nnz;
    }
    __RT_SSSR_BLOCK_END

    return nnz;
}

// Plain-C reference: isolates what streaming buys on a loop that cannot frep.
static inline uint32_t sm_to_csr_c(
    const double * const src,
    uint32_t const       rows,
    uint32_t const       cols,
    uint32_t const       row_stride,
    uint32_t const       col_stride,
    double * const       a_vals,
    uint16_t * const     a_idcs,
    uint32_t * const     a_ptrs
) {
    uint32_t nnz = 0;
    a_ptrs[0] = 0;
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t c = 0; c < cols; ++c) {
            double const x = src[r * row_stride + c * col_stride];
            if (x != 0.0) {
                a_vals[nnz] = x;
                a_idcs[nnz] = (uint16_t)c;
                ++nnz;
            }
        }
        a_ptrs[r + 1] = nnz;
    }
    return nnz;
}


// ===========================================================================
//  Lane packing, and the packed product
// ===========================================================================
// Only V and the result pack. K is [seq][hd] with hd innermost, so a packed
// word holds LANES adjacent *channels* and K^T's rows are channels: the
// transpose moves the lane axis from innermost to outermost, a class-C repack
// no stride can express (notes/shape-ops.md), so sm_to_csr cannot read K^T out
// of a packed K.
//
// The product has no such problem -- it accumulates whole rows,
// res[r][:] += V[a_idcs[k]][:], and a row is a row whatever is packed inside
// it, so the same three streams carry LANES times as many elements per word.
// Measurements per width are in notes/kernels.md.
//
// All the packed kernels are **fadd-only**: K^T is a LIF's output, so every
// nonzero is exactly 1.0 and the multiply is the identity (datagen.py asserts
// it). Same reasoning as sla/snn's inner kernels, which leave a_vals unread.

// ---------------------------------------------------------------------------
//  fp64 -> 2x fp32
// ---------------------------------------------------------------------------
// `n` source doubles -> n/2 packed words. vfcpka.s.s builds one word from two
// fp32 sources: two converts, one pack, one push. All FP, so it freps.
static inline void sm_pack_fp32x2(
    const double * const src,
    double * const       dst,
    uint32_t const       n
) {
    uint32_t const wout = n / 2;
    if (!wout) return;

    __rt_sssr_cfg_write(0, 0, __RT_SSSR_REG_REPEAT);
    __rt_sssr_cfg_write(0, 1, __RT_SSSR_REG_REPEAT);
    __rt_sssr_bound_stride_1d(0, n, sizeof(double));
    __rt_sssr_bound_stride_1d(1, wout, sizeof(double));
    __rt_sssr_cfg_write_ptr((void *)src, 0, __RT_SSSR_REG_RPTR_0);
    __rt_sssr_cfg_write_ptr(dst,         1, __RT_SSSR_REG_WPTR_0);

    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        "frep.o     %[nm1], 4, 0, 0     \n"
        "fcvt.s.d   ft4, ft0            \n"     // lane 0  (pops SSR0)
        "fcvt.s.d   ft5, ft0            \n"     // lane 1
        "vfcpka.s.s ft3, ft4, ft5       \n"     // pack into one word
        "fsgnj.d    ft1, ft3, ft3       \n"     // push   (SSR1)
        :: [nm1]"r"(wout - 1)
        : "memory", "ft3", "ft4", "ft5"
    );
    __rt_sssr_wait_done(1);
    __RT_SSSR_BLOCK_END
}

// ---------------------------------------------------------------------------
//  fp64 -> 4x fp16
// ---------------------------------------------------------------------------
// vfcpk*.h.s takes fp32 sources, so each lane converts first. Two packs per
// word -- vfcpka fills lanes 0-1, vfcpkb lanes 2-3 of the *same* register -- so
// the word is assembled in ft3 and pushed once: writing ft1 twice pushes two
// words.
static inline void sm_pack_fp16x4(
    const double * const src,
    double * const       dst,
    uint32_t const       n
) {
    uint32_t const wout = n / 4;
    if (!wout) return;

    __rt_sssr_cfg_write(0, 0, __RT_SSSR_REG_REPEAT);
    __rt_sssr_cfg_write(0, 1, __RT_SSSR_REG_REPEAT);
    __rt_sssr_bound_stride_1d(0, n, sizeof(double));
    __rt_sssr_bound_stride_1d(1, wout, sizeof(double));
    __rt_sssr_cfg_write_ptr((void *)src, 0, __RT_SSSR_REG_RPTR_0);
    __rt_sssr_cfg_write_ptr(dst,         1, __RT_SSSR_REG_WPTR_0);

    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        "frep.o     %[nm1], 7, 0, 0     \n"
        "fcvt.s.d   ft4, ft0            \n"     // lane 0  (pops SSR0)
        "fcvt.s.d   ft5, ft0            \n"     // lane 1
        "fcvt.s.d   ft6, ft0            \n"     // lane 2
        "fcvt.s.d   ft7, ft0            \n"     // lane 3
        "vfcpka.h.s ft3, ft4, ft5       \n"     // lanes 0-1
        "vfcpkb.h.s ft3, ft6, ft7       \n"     // lanes 2-3, same word
        "fsgnj.d    ft1, ft3, ft3       \n"     // push   (SSR1)
        :: [nm1]"r"(wout - 1)
        : "memory", "ft3", "ft4", "ft5", "ft6", "ft7"
    );
    __rt_sssr_wait_done(1);
    __RT_SSSR_BLOCK_END
}

// ---------------------------------------------------------------------------
//  Packed product: 2x fp32
// ---------------------------------------------------------------------------
// One output row, `words` 64-bit words wide (= cols/2 lanes). Three streams:
// V's row in, res_row in, res_row out; one vfadd.s per word.
static inline void sm_spmm_row_fp32x2(
    const double * const   b,
    uint32_t const         words,
    const uint16_t * const a_idcs,
    uint32_t const         k0,
    uint32_t const         k1,
    double * const         res_row
) {
    for (uint32_t j = 0; j < words; ++j) res_row[j] = 0.0;
    if (k1 == k0 || !words) return;

    __rt_sssr_cfg_write(0, 0, __RT_SSSR_REG_REPEAT);
    __rt_sssr_cfg_write(0, 1, __RT_SSSR_REG_REPEAT);
    __rt_sssr_cfg_write(0, 2, __RT_SSSR_REG_REPEAT);
    __rt_sssr_bound_stride_1d(0, words, sizeof(double));
    __rt_sssr_bound_stride_1d(1, words, sizeof(double));
    __rt_sssr_bound_stride_1d(2, words, sizeof(double));

    __RT_SSSR_BLOCK_BEGIN
    for (uint32_t k = k0; k < k1; ++k) {
        __rt_sssr_cfg_write_ptr((void *)(b + (uint32_t)a_idcs[k] * words),
                                0, __RT_SSSR_REG_RPTR_0);
        __rt_sssr_cfg_write_ptr(res_row, 1, __RT_SSSR_REG_RPTR_0);
        __rt_sssr_cfg_write_ptr(res_row, 2, __RT_SSSR_REG_WPTR_0);
        asm volatile (
            "frep.o   %[nm1], 1, 0, 0   \n"
            "vfadd.s  ft2, ft0, ft1     \n"     // res += V[row]
            :: [nm1]"r"(words - 1) : "memory"
        );
        __rt_sssr_wait_done(2);         // next pass reads back what this wrote
    }
    __RT_SSSR_BLOCK_END
}

// ---------------------------------------------------------------------------
//  Packed product: 4x fp16
// ---------------------------------------------------------------------------
static inline void sm_spmm_row_fp16x4(
    const double * const   b,
    uint32_t const         words,
    const uint16_t * const a_idcs,
    uint32_t const         k0,
    uint32_t const         k1,
    double * const         res_row
) {
    for (uint32_t j = 0; j < words; ++j) res_row[j] = 0.0;
    if (k1 == k0 || !words) return;

    __rt_sssr_cfg_write(0, 0, __RT_SSSR_REG_REPEAT);
    __rt_sssr_cfg_write(0, 1, __RT_SSSR_REG_REPEAT);
    __rt_sssr_cfg_write(0, 2, __RT_SSSR_REG_REPEAT);
    __rt_sssr_bound_stride_1d(0, words, sizeof(double));
    __rt_sssr_bound_stride_1d(1, words, sizeof(double));
    __rt_sssr_bound_stride_1d(2, words, sizeof(double));

    __RT_SSSR_BLOCK_BEGIN
    for (uint32_t k = k0; k < k1; ++k) {
        __rt_sssr_cfg_write_ptr((void *)(b + (uint32_t)a_idcs[k] * words),
                                0, __RT_SSSR_REG_RPTR_0);
        __rt_sssr_cfg_write_ptr(res_row, 1, __RT_SSSR_REG_RPTR_0);
        __rt_sssr_cfg_write_ptr(res_row, 2, __RT_SSSR_REG_WPTR_0);
        asm volatile (
            "frep.o   %[nm1], 1, 0, 0   \n"
            "vfadd.h  ft2, ft0, ft1     \n"     // res += V[row]
            :: [nm1]"r"(words - 1) : "memory"
        );
        __rt_sssr_wait_done(2);
    }
    __RT_SSSR_BLOCK_END
}

// Rows [r0, r1) of the packed product. `words` is the packed width of one row.
static inline void sm_spmm_fp32x2(
    const uint16_t * const a_idcs,
    const uint16_t * const a_idcs_b,
    const uint32_t * const a_ptrs,
    const double * const   b,
    uint32_t const         words,
    uint32_t const         r0,
    uint32_t const         r1,
    double * const         res
) {
    (void)a_idcs_b;              // the row-accumulate form scales inline
    for (uint32_t r = r0; r < r1; ++r)
        sm_spmm_row_fp32x2(b, words, a_idcs, a_ptrs[r], a_ptrs[r + 1],
                           res + r * words);
}

static inline void sm_spmm_fp16x4(
    const uint16_t * const a_idcs,
    const uint16_t * const a_idcs_b,
    const uint32_t * const a_ptrs,
    const double * const   b,
    uint32_t const         words,
    uint32_t const         r0,
    uint32_t const         r1,
    double * const         res
) {
    (void)a_idcs_b;              // the row-accumulate form scales inline
    for (uint32_t r = r0; r < r1; ++r)
        sm_spmm_row_fp16x4(b, words, a_idcs, a_ptrs[r], a_ptrs[r + 1],
                           res + r * words);
}

// ---------------------------------------------------------------------------
//  fp64 "packing": a straight copy
// ---------------------------------------------------------------------------
// Nothing to pack at one lane per word, but the stage exists in every build, so
// fp64 gets a real kernel: main.c's call site stays unconditional and the stage
// is priced honestly (a copy where the packed builds pay a convert).
static inline void sm_pack_fp64(
    const double * const src,
    double * const       dst,
    uint32_t const       n
) {
    if (!n) return;

    __rt_sssr_cfg_write(0, 0, __RT_SSSR_REG_REPEAT);
    __rt_sssr_cfg_write(0, 1, __RT_SSSR_REG_REPEAT);
    __rt_sssr_bound_stride_1d(0, n, sizeof(double));
    __rt_sssr_bound_stride_1d(1, n, sizeof(double));
    __rt_sssr_cfg_write_ptr((void *)src, 0, __RT_SSSR_REG_RPTR_0);
    __rt_sssr_cfg_write_ptr(dst,         1, __RT_SSSR_REG_WPTR_0);

    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        "frep.o  %[nm1], 1, 0, 0 \n"
        "fsgnj.d ft1, ft0, ft0   \n"
        :: [nm1]"r"(n - 1) : "memory"
    );
    __rt_sssr_wait_done(1);
    __RT_SSSR_BLOCK_END
}

// Plain-C pack, in whatever lane type data.h names. It converts through double
// as the hardware does (fcvt.s.d then vfcpk), so the rounding matches.
static void __attribute__((noinline)) sm_pack_c(
    const double * const src,
    double * const       dst,
    uint32_t const       n
) {
    OUT_LANE_T * const out = (OUT_LANE_T *)dst;
    for (uint32_t i = 0; i < n; ++i) out[i] = (OUT_LANE_T)src[i];
}

// ---------------------------------------------------------------------------
//  Unpacked product: fp64, one lane per word
// ---------------------------------------------------------------------------
// The same fadd-only shape as the packed kernels, so every variant shares one
// signature.
static inline void sm_spmm_row_fp64(
    const double * const   b,
    uint32_t const         words,
    const uint16_t * const a_idcs,
    uint32_t const         k0,
    uint32_t const         k1,
    double * const         res_row
) {
    for (uint32_t j = 0; j < words; ++j) res_row[j] = 0.0;
    if (k1 == k0 || !words) return;

    __rt_sssr_cfg_write(0, 0, __RT_SSSR_REG_REPEAT);
    __rt_sssr_cfg_write(0, 1, __RT_SSSR_REG_REPEAT);
    __rt_sssr_cfg_write(0, 2, __RT_SSSR_REG_REPEAT);
    __rt_sssr_bound_stride_1d(0, words, sizeof(double));
    __rt_sssr_bound_stride_1d(1, words, sizeof(double));
    __rt_sssr_bound_stride_1d(2, words, sizeof(double));

    __RT_SSSR_BLOCK_BEGIN
    for (uint32_t k = k0; k < k1; ++k) {
        __rt_sssr_cfg_write_ptr((void *)(b + (uint32_t)a_idcs[k] * words),
                                0, __RT_SSSR_REG_RPTR_0);
        __rt_sssr_cfg_write_ptr(res_row, 1, __RT_SSSR_REG_RPTR_0);
        __rt_sssr_cfg_write_ptr(res_row, 2, __RT_SSSR_REG_WPTR_0);
        asm volatile (
            "frep.o %[nm1], 1, 0, 0     \n"
            "fadd.d ft2, ft0, ft1       \n"     // res += V[row]
            :: [nm1]"r"(words - 1) : "memory"
        );
        __rt_sssr_wait_done(2);
    }
    __RT_SSSR_BLOCK_END
}

static inline void sm_spmm_fp64(
    const uint16_t * const a_idcs,
    const uint16_t * const a_idcs_b,
    const uint32_t * const a_ptrs,
    const double * const   b,
    uint32_t const         words,
    uint32_t const         r0,
    uint32_t const         r1,
    double * const         res
) {
    (void)a_idcs_b;              // the row-accumulate form scales inline
    for (uint32_t r = r0; r < r1; ++r)
        sm_spmm_row_fp64(b, words, a_idcs, a_ptrs[r], a_ptrs[r + 1],
                         res + r * words);
}

// Plain-C product, in lanes rather than words so it is dtype-agnostic. Same
// accumulation order as the streamed kernels -- nonzero by nonzero, lane by
// lane -- which is what lets both be checked against one golden at atol = 0.
static void __attribute__((noinline)) sm_spmm_c_lanes(
    const uint16_t * const a_idcs,
    const uint16_t * const a_idcs_b,
    const uint32_t * const a_ptrs,
    const double * const   b,
    uint32_t const         words,
    uint32_t const         r0,
    uint32_t const         r1,
    double * const         res
) {
    (void)a_idcs_b;              // the row-accumulate form scales inline
    const OUT_LANE_T * const bl = (const OUT_LANE_T *)b;
    OUT_LANE_T * const       rl = (OUT_LANE_T *)res;
    uint32_t const           lanes = words * OUT_LANES;

    for (uint32_t r = r0; r < r1; ++r) {
        OUT_LANE_T * const row = rl + r * lanes;
        for (uint32_t j = 0; j < lanes; ++j) row[j] = (OUT_LANE_T)0.0;
        for (uint32_t k = a_ptrs[r]; k < a_ptrs[r + 1]; ++k) {
            const OUT_LANE_T * const brow = bl + (uint32_t)a_idcs[k] * lanes;
            for (uint32_t j = 0; j < lanes; ++j)
                row[j] = (OUT_LANE_T)(row[j] + brow[j]);
        }
    }
}

// ---------------------------------------------------------------------------
//  The inner-product form: sla/snn's kernels, over the whole of B
// ---------------------------------------------------------------------------
// The kernels above walk the nonzeros in the *outer* loop and frep over a row
// of B. sla/snn does the opposite -- frep over the CSR row's nonzeros, gather B
// through an indirect SSR -- and which wins is set by which count is larger:
//
//     row-accumulate  frep = words       arm 3 streams + drain, per nonzero
//     inner-product   frep = nnz/row     arm 1 stream, per call
//
// PLAN.md S-F3 has the cost model and the measured points. Both forms live in
// the same binary against the same goldens, so the choice is a measurement.
//
// snn.h's `__sla_inl_issr_sm16_dv_innerp_d_fadd*` already multiply a CSR by a
// dense operand, just a *one-word-wide* one (`dv`: one 64-bit register holds a
// row's whole result, i.e. SIMD_COLS columns). The `dm` wrappers below sweep
// the full matrix by advancing the B and result bases one word at a time,
// `b_cols_words` times. **They do not touch the kernels** -- it is an outer
// loop, ~5 instructions per (row range, column word) against a frep of nnz.
// Folding it into an affine dimension nested inside the indirect one is
// PLAN.md S7: worth ~3% here, and it needs undocumented RTL semantics.
//
// The indirect SSR addresses B as `b_vals + (idx << b_shift)` in 64-bit words,
// which cannot express a row that is not a power-of-two number of words -- ours
// never is (96 / 48 / 24 at fp64 / fp32x2 / fp16x4). So `b_shift` stays 0, the
// configuration sla/snn verifies, and the row stride rides in a second index
// array instead: `a_idcs_b[k] = a_idcs[k] * words`, bounded by uint16 (options
// and the trade in decisions.md). `a_idcs` stays the true column index, which
// is what stage 1's golden checks.

// Scale CSR column indices into B-row word offsets. Integer work, so no frep
// (notes/snitch-platform.md).
static inline void sm_scale_idcs(
    const uint16_t * const src,
    uint16_t * const       dst,
    uint32_t const         nnz,
    uint32_t const         words
) {
    for (uint32_t k = 0; k < nnz; ++k)
        dst[k] = (uint16_t)((uint32_t)src[k] * words);
}

// -- the dense-matrix wrappers, one per lane width --------------------------
// snn.h's `dv` signature with `b_cols_words` inserted after b_shift, matching
// how `__sla_inl_issr_sm8_dm_bstatic` carries `res_maj_len`. `a_vals` is unused
// here as in the `dv` kernels -- the product is fadd-only.

static inline void __sla_inl_issr_sm16_dm_innerp_d_fadd(
    double *   a_vals,
    uint16_t * a_idcs,
    uint32_t * a_ptrs,
    uint32_t   a_rows,
    double *   b_vals,
    uint32_t   b_shift,
    uint32_t   b_cols_words,
    double *   res,
    uint32_t   res_stride
) {
    for (uint32_t w = 0; w < b_cols_words; ++w)
        __sla_inl_issr_sm16_dv_innerp_d_fadd(
            a_vals, a_idcs, a_ptrs, a_rows,
            b_vals + w, b_shift, res + w, res_stride);
}

static inline void __sla_inl_issr_sm16_dm_innerp_d_fadd_simd32(
    double *   a_vals,
    uint16_t * a_idcs,
    uint32_t * a_ptrs,
    uint32_t   a_rows,
    double *   b_vals,
    uint32_t   b_shift,
    uint32_t   b_cols_words,
    double *   res,
    uint32_t   res_stride
) {
    for (uint32_t w = 0; w < b_cols_words; ++w)
        __sla_inl_issr_sm16_dv_innerp_d_fadd_simd32(
            a_vals, a_idcs, a_ptrs, a_rows,
            b_vals + w, b_shift, res + w, res_stride);
}

static inline void __sla_inl_issr_sm16_dm_innerp_d_fadd_simd16(
    double *   a_vals,
    uint16_t * a_idcs,
    uint32_t * a_ptrs,
    uint32_t   a_rows,
    double *   b_vals,
    uint32_t   b_shift,
    uint32_t   b_cols_words,
    double *   res,
    uint32_t   res_stride
) {
    for (uint32_t w = 0; w < b_cols_words; ++w)
        __sla_inl_issr_sm16_dv_innerp_d_fadd_simd16(
            a_vals, a_idcs, a_ptrs, a_rows,
            b_vals + w, b_shift, res + w, res_stride);
}

// -- bound to KTYPE_SPMM, so they carry the row-accumulate signature --------
// `a_ptrs + r0`: the dv kernels read a_ptrs[0] as the pre-pointer of their
// first row, as cluster_spmv.h hands them `info->rowptrs + (r_scoop - 1)`.
// `words` is B's row stride (already baked into a_idcs_b) and the result's, so
// it is passed as res_stride too. The `r1 <= r0` guard is load-bearing: on an
// empty row range the kernel would read a_ptrs[0] as its own end pointer.

static inline void sm_spmm_innerp_fp64(
    const uint16_t * const a_idcs,
    const uint16_t * const a_idcs_b,
    const uint32_t * const a_ptrs,
    const double * const   b,
    uint32_t const         words,
    uint32_t const         r0,
    uint32_t const         r1,
    double * const         res
) {
    (void)a_idcs;                // the inner-product form reads the scaled view
    if (r1 <= r0 || !words) return;
    __sla_inl_issr_sm16_dm_innerp_d_fadd(
        (double *)0, (uint16_t *)a_idcs_b, (uint32_t *)a_ptrs + r0, r1 - r0,
        (double *)b, 0, words, res + (uint32_t)r0 * words, words);
}

static inline void sm_spmm_innerp_fp32x2(
    const uint16_t * const a_idcs,
    const uint16_t * const a_idcs_b,
    const uint32_t * const a_ptrs,
    const double * const   b,
    uint32_t const         words,
    uint32_t const         r0,
    uint32_t const         r1,
    double * const         res
) {
    (void)a_idcs;
    if (r1 <= r0 || !words) return;
    __sla_inl_issr_sm16_dm_innerp_d_fadd_simd32(
        (double *)0, (uint16_t *)a_idcs_b, (uint32_t *)a_ptrs + r0, r1 - r0,
        (double *)b, 0, words, res + (uint32_t)r0 * words, words);
}

static inline void sm_spmm_innerp_fp16x4(
    const uint16_t * const a_idcs,
    const uint16_t * const a_idcs_b,
    const uint32_t * const a_ptrs,
    const double * const   b,
    uint32_t const         words,
    uint32_t const         r0,
    uint32_t const         r1,
    double * const         res
) {
    (void)a_idcs;
    if (r1 <= r0 || !words) return;
    __sla_inl_issr_sm16_dm_innerp_d_fadd_simd16(
        (double *)0, (uint16_t *)a_idcs_b, (uint32_t *)a_ptrs + r0, r1 - r0,
        (double *)b, 0, words, res + (uint32_t)r0 * words, words);
}

// ---------------------------------------------------------------------------
//  Stage A: the 1x1 convolution, one weight matrix per branch
// ---------------------------------------------------------------------------
//
//     out[site][cout] = sum over cin of x[site][cin] * W[cin][cout]
//
// x_for_qkv is binary, so the multiply vanishes and the conv is a sum of the
// weight rows the active input channels select -- sla/conv1x1's kernel, and
// sla/snn's fadd-only idiom before it. W is stored cin-major, so one active
// channel selects one contiguous COUT-long row.
//
// **This is not conv1x1.h**: that kernel forms a row address with one `slli`,
// which needs a power-of-two W row, and cout = head_dim = 96 gives 768 B (384 /
// 192 packed) in every lane width. Instead the index list arrives **pre-scaled
// to byte offsets** and `add` alone forms the address -- the same trick as
// a_idcs_b above. Options and the cost of the duplication are in decisions.md;
// datagen.py's csr_rows() builds the offsets, ROW_BYTES is the scale, and
// main.c asserts it against COUT_WORDS.
//
// Registers, as conv1x1.h documents them: fs0..fs7 are the ACC_WORDS
// accumulators, live across the whole row loop; ft3..ft10 take the loaded
// weight words; t0 is the row address, t1 the index cursor, t2 the row counter.
// ft0..ft2 are left free so the kernel composes with a stage that arms streams.
// Loads issue as a block before the adds, so the dependency distance is
// ACC_WORDS. Register-resident accumulators are why cout is swept in NTILES
// passes, each re-reading the site's index list, and why ACC_WORDS wants to be
// as large as the register file allows.
//
// Empty sites emit zeros and must not enter the row loop: it is bottom-tested,
// so z = 0 wraps the counter to 2^32 iterations. datagen.py forces site 0 empty
// so the guard is exercised on every run.

// Zero one output tile, for a site with no active input channels.
static inline void sm_conv_zero_tile(double * const ot) {
    for (uint32_t k = 0; k < ACC_WORDS; ++k) ot[k] = 0.0;
}

static void __attribute__((noinline)) sm_conv1x1_fp64(
    const double * const   w,
    const uint32_t * const idx,     // byte offsets into w, not channel indices
    const uint32_t * const ptr,
    double * const         out,
    uint32_t const         sites
) {
    for (uint32_t s = 0; s < sites; ++s) {
        uint32_t const beg = ptr[s];
        uint32_t const z   = ptr[s + 1] - beg;

        for (uint32_t t = 0; t < NTILES; ++t) {
            double * const ot = out + s * COUT_WORDS + t * ACC_WORDS;
            if (!z) { sm_conv_zero_tile(ot); continue; }

            asm volatile (
                // fcvt.d.w from x0 is an all-zero word, +0.0 in every format
                "fcvt.d.w  fs0, zero            \n"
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
                "fadd.d    fs0, fs0, ft3        \n"
                "fadd.d    fs1, fs1, ft4        \n"
                "fadd.d    fs2, fs2, ft5        \n"
                "fadd.d    fs3, fs3, ft6        \n"
                "fadd.d    fs4, fs4, ft7        \n"
                "fadd.d    fs5, fs5, ft8        \n"
                "fadd.d    fs6, fs6, ft9        \n"
                "fadd.d    fs7, fs7, ft10       \n"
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

// Plain-C reference. It walks cout contiguously rather than tiling: tiling
// changes no element's summation order, so both must produce the identical
// golden and the difference is a free check on the tiling arithmetic.
static void __attribute__((noinline)) sm_conv1x1_c(
    const double * const   w,
    const uint32_t * const idx,
    const uint32_t * const ptr,
    double * const         out,
    uint32_t const         sites
) {
    for (uint32_t s = 0; s < sites; ++s) {
        double * const dst = out + s * COUT_WORDS;
        for (uint32_t c = 0; c < COUT; ++c) dst[c] = 0.0;
        for (uint32_t i = ptr[s]; i < ptr[s + 1]; ++i) {
            const double * const row = w + idx[i] / sizeof(double);
            for (uint32_t c = 0; c < COUT; ++c) dst[c] = dst[c] + row[c];
        }
    }
}
