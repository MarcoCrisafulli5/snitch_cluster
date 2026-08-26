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
    const uint32_t * const a_ptrs,
    const double * const   b,
    uint32_t const         words,
    uint32_t const         r0,
    uint32_t const         r1,
    double * const         res
) {
    for (uint32_t r = r0; r < r1; ++r)
        sm_spmm_row_fp32x2(b, words, a_idcs, a_ptrs[r], a_ptrs[r + 1],
                           res + r * words);
}

static inline void sm_spmm_fp16x4(
    const uint16_t * const a_idcs,
    const uint32_t * const a_ptrs,
    const double * const   b,
    uint32_t const         words,
    uint32_t const         r0,
    uint32_t const         r1,
    double * const         res
) {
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
    const uint32_t * const a_ptrs,
    const double * const   b,
    uint32_t const         words,
    uint32_t const         r0,
    uint32_t const         r1,
    double * const         res
) {
    for (uint32_t r = r0; r < r1; ++r)
        sm_spmm_row_fp64(b, words, a_idcs, a_ptrs[r], a_ptrs[r + 1],
                         res + r * words);
}

// Plain-C product, in lanes rather than words so it is dtype-agnostic. Same
// accumulation order as the streamed kernels -- nonzero by nonzero, lane by
// lane -- which is what lets the goldens be compared at atol = 0.
static void __attribute__((noinline)) sm_spmm_c_lanes(
    const uint16_t * const a_idcs,
    const uint32_t * const a_ptrs,
    const double * const   b,
    uint32_t const         words,
    uint32_t const         r0,
    uint32_t const         r1,
    double * const         res
) {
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
