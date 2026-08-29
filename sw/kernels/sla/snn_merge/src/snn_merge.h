// Copyright 2026 ETH Zurich and University of Bologna.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// The whole attention half-product in one header: K -> K^T -> CSR -> K^T @ V.
//
//     res = K^T V,   K, V binary [seq, hd],   res [hd, hd]
//
// fp64 and scalar throughout (one element per 64-bit word, no lane packing) so
// that every stage can be compared at atol = 0 and the dataflow is the only
// thing under test. Lane packing, alpha and the LIF belong to the kernels this
// one is a scaffold for -- see notes/kernels.md.
//
// Three kernels, in pipeline order:
//
//   sm_transpose   dense [rows, cols] -> dense [cols, rows]      (step B)
//   sm_to_csr      dense (strided) -> vals / idcs / ptrs         (step C)
//   sm_spmm        CSR @ dense -> dense                          (step D)
//
// Why the CSR lands on K^T and not on V: a CSR-times-dense kernel walks the
// sparse operand's *rows* and accumulates whole rows of the dense operand, so
// the sparse matrix has to be the left one. res = K^T V therefore wants K^T in
// CSR and V dense, which is exactly the a_vals/b_vals split sla/snn takes.
//
// sm_to_csr takes explicit row/column strides, so step B and step C can also be
// *fused*: reading K with row_stride = 1, col_stride = hd walks K^T without
// ever materialising it. That is the same "a permute is a configuration, not a
// kernel" point notes/shape-ops.md makes, and main.c runs both ways so the
// difference is a measured number rather than an assertion.

#pragma once

#include <stdint.h>
#include "runtime.h"
#include "snn.h"       // sla/snn/src, on the include path via app.mk

// Every frep here repeats a matrix dimension's worth of times, far below the
// 2^16 one frep can express (snitch_sequencer.sv, LoopIterBits = 16), so none
// of them needs to be issued in chunks the way a long copy does.

// ---------------------------------------------------------------------------
//  Step C -- dense -> CSR
// ---------------------------------------------------------------------------
// Emits the a_vals / a_idcs / a_ptrs triple sla/snn and sla/csrmv already read:
// scipy indptr of length rows+1 with a leading 0, uint16 column indices
// ascending within a row, fp64 values.
//
// `row_stride` / `col_stride` are in elements, so the source can be any 2D view:
//   row-major [rows, cols]     -> (cols, 1)
//   its transpose, unmaterialised -> (1, rows)
//
// The dense read streams, but the compaction itself cannot be frep'd: testing a
// value for zero writes the *integer* register file, and snitch_sequencer.sv
// excludes instructions that sync between the integer and float pipelines from
// FREP. So the body is a scalar loop with one fmv.d pop per element.
//
// Single-core by construction -- a_ptrs is a running total across rows, so
// splitting it needs a prefix sum over per-core counts.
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
    // The popped element needs a register the SSRs do not own. Left to pick for
    // itself the compiler may well choose ft0, and `fmv.d ft0, ft0` under an
    // enabled read stream pops one element and throws it away -- every
    // subsequent value would be off by one, silently.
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

// Plain-C reference, for the same reason: it isolates what streaming buys on a
// loop whose body cannot be frep'd anyway.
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
// Why only V and the result are packed, and K is not.
//
// K is [seq][hd] with hd innermost, so a packed word holds LANES adjacent
// *channels* -- and K^T's rows are channels. Transposing therefore moves the
// lane axis from innermost to outermost, which is a class-C repack
// (notes/shape-ops.md): not a stride change, so sm_to_csr cannot read K^T out
// of packed K the way it reads it out of fp64 K. K and stage 1 stay fp64.
//
// V and the result have no such problem. The product accumulates *whole rows*
// of V into whole rows of res --
//
//     res[r][:] += V[a_idcs[k]][:]
//
// -- and a row is a row whatever is packed inside it, so the same three streams
// carry LANES times as many elements per word. That is where the arithmetic is:
// stage 2 was 49% of the pipeline, and res goes from hd*hd doubles (73.7 kB at
// hd = 96) to a quarter of that in fp16x4, which is what buys the headroom for
// bigger shapes.
//
// The packed kernels are **fadd-only**. K^T comes from a LIF, so every nonzero
// is exactly 1.0 and the multiply is the identity -- the same reasoning that
// makes sla/snn's inner kernels fadd-only and leaves its a_vals unread.
// datagen.py asserts the values really are all 1.0. The fp64 kernel above keeps
// its fmadd and stays general; the asymmetry is deliberate and this is the note
// that says so.

// ---------------------------------------------------------------------------
//  fp64 -> 2x fp32
// ---------------------------------------------------------------------------
// `n` source doubles -> n/2 packed words. vfcpka.s.s builds one word from two
// fp32 sources, so the body is two converts, one pack and one push. All FP, so
// it freps: nothing here syncs to the integer pipeline.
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
// vfcpk*.h.s takes fp32 sources, so each lane is converted first. Two packs per
// word: vfcpka fills lanes 0-1, vfcpkb lanes 2-3 of the *same* register, which
// is why the word is assembled in ft3 and pushed separately -- writing ft1
// twice would push two words.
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
// One output row, `words` 64-bit words wide (= cols/2 lanes). Same three-stream
// shape as sm_spmm_row, one vfadd.s per word instead of one fmadd.d per lane.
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
// One lane per word, so there is nothing to pack -- but the pipeline still has
// a pack stage, and giving fp64 a real kernel here is what keeps main.c's call
// site unconditional. It also prices the stage honestly: the fp64 build pays a
// copy the packed builds pay a convert for.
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

// Plain-C pack, in whatever lane type data.h names. Converting through double
// is what the hardware does too (fcvt.s.d then vfcpk), so the rounding matches.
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
// The same fadd-only shape as the packed kernels so every variant shares one
// signature. K^T's nonzeros are all 1.0 (it is a LIF's output), so the multiply
// is the identity and fadd.d is the whole inner loop.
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
// lane -- which is what lets the goldens be compared at atol = 0.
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
// Everything above walks the sparse operand's nonzeros in the *outer* loop and
// freps over a row of B. sla/snn does the opposite -- it freps over the CSR
// row's nonzeros and gathers B through an indirect SSR -- and which one wins is
// set entirely by which of those two counts is larger (PLAN.md S-F3). Having
// both here, against the same goldens and in the same binary, is what turns
// that into a measurement instead of an argument.
//
//     row-accumulate  frep = words       arm 3 streams + drain, per nonzero
//     inner-product   frep = nnz/row     arm 1 stream, per call
//
// snn.h's `__sla_inl_issr_sm16_dv_innerp_d_fadd*` already multiply a CSR by a
// dense operand -- just a *one-word-wide* one. `dv` is the name for that: one
// 64-bit register holds the whole result of a row, i.e. SIMD_COLS columns. The
// `dm` kernels below sweep the full matrix by advancing the B base and the
// result base one word at a time, `b_cols_words` times.
//
// **The kernels themselves are not touched.** This is an outer loop and
// nothing else: each pass re-arms one SSR and re-walks the index list, which
// costs ~5 instructions per (row range, column word) against a frep of nnz.
// The alternative -- one arm and an affine dimension nested inside the
// indirect one -- is worth ~3% here and needs RTL semantics the runtime
// headers do not state, so it is PLAN.md S7 and not this.
//
// ---------------------------------------------------------------------------
//  Why the indices are pre-scaled instead of shifted
// ---------------------------------------------------------------------------
// The indirect SSR forms its address as `b_vals + (idx << b_shift)` in 64-bit
// words, so a B whose row is not a power-of-two number of words cannot be
// addressed by the shift at all. Ours never is: hd = 96 gives 96 / 48 / 24
// words at fp64 / fp32x2 / fp16x4.
//
// So `b_shift` stays 0 -- the exact configuration sla/snn runs and verifies --
// and the *index* carries the row stride instead: `a_idcs_b[k] = a_idcs[k] *
// words`. One O(nnz) integer pass, amortised over every column word and both
// operands, and it removes the power-of-two constraint entirely rather than
// forcing V to be padded. It costs a uint16 range check, which datagen.py
// enforces: `(cols - 1) * words` must fit 16 bits.
//
// a_idcs is kept as the true column index, because that is what stage 1's
// golden checks and what the CSR contract means. The scaled array is a second,
// separately verified view of it.

// Scale CSR column indices into B-row word offsets. Integer work, so no frep:
// snitch_sequencer.sv excludes anything that syncs to the integer pipeline.
static inline void sm_scale_idcs(
    const uint16_t * const src,
    uint16_t * const       dst,
    uint32_t const         nnz,
    uint32_t const         words
) {
    for (uint32_t k = 0; k < nnz; ++k)
        dst[k] = (uint16_t)((uint32_t)src[k] * words);
}

// -- the dense-matrix kernels, one per lane width ---------------------------
// Signature is snn.h's `dv` signature with `b_cols_words` inserted after
// b_shift, matching how `__sla_inl_issr_sm8_dm_bstatic` carries `res_maj_len`.
// `a_vals` is unused, as it is in the `dv` kernels: K^T is a LIF's output so
// every nonzero is exactly 1.0 and the product is fadd-only.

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
// `a_ptrs + r0` is what the dv kernels want: they read a_ptrs[0] as the
// pre-pointer of their first row, exactly as cluster_spmv.h hands them
// `info->rowptrs + (r_scoop - 1)`. `words` is both B's row stride (already
// baked into a_idcs_b) and the result's, so it is passed as res_stride too.
// The `r1 <= r0` guard matters: a zero-length row range would make the kernel
// read a_ptrs[0] and a_ptrs[0] as its own end pointer and fall through.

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
// sla/snn's fadd-only idiom before it. W is stored cin-major so one active
// channel selects one contiguous COUT-long row.
//
// **Why this is not conv1x1.h.** That kernel turns a channel index into a row
// address with a single `slli`, which needs a W row to be a power-of-two number
// of bytes; its datagen enforces it and refuses this shape. Here cout is
// head_dim = 96, so a row is 768 B in fp64 (384 in fp32x2, 192 in fp16x4) --
// never a power of two, in any lane width. Rather than pad the row to 1024 B
// and pay 33% on the buffer that already sets the cin ceiling, the index list
// arrives **pre-scaled to byte offsets** and the shift disappears: `add` alone
// forms the address. That is the same trick a_idcs_b plays for the product's
// indirect SSR above -- put the stride in the index, where it costs nothing,
// rather than in the address arithmetic, where it costs an instruction per
// nonzero. datagen.py's csr_rows() builds the offsets and ROW_BYTES is the
// scale, asserted against COUT_WORDS in main.c so the two cannot drift.
//
// Registers, as conv1x1.h documents them: fs0..fs7 are the ACC_WORDS
// accumulators, live across the whole row loop; ft3..ft10 take the loaded
// weight words; t0 is the row address, t1 the index cursor, t2 the row counter.
// ft0..ft2 are left alone -- this kernel arms no streams, but staying off the
// SSR-mapped registers keeps it composable with a stage that does. Loads issue
// as a block before the adds so the dependency distance is ACC_WORDS.
//
// The accumulators live in registers for the whole row loop, so cout is swept
// in NTILES passes and each pass re-reads the site's index list. That is the
// price of register accumulators, and it is why ACC_WORDS wants to be as large
// as the register file allows.
//
// Empty sites must still emit zeros and must not enter the row loop: it is
// bottom-tested, so z = 0 wraps the counter into 2^32 iterations. datagen.py
// forces site 0 empty precisely so that guard is exercised on every run.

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

// The plain-C reference. It does not tile -- it walks cout contiguously --
// because tiling changes no element's summation order, so both orders must
// produce the identical golden and the difference is a free check on the
// tiling arithmetic.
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
