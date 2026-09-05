// Copyright 2026 ETH Zurich and University of Bologna.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// The 1x1 "convolution" of MS_SSA_Conv (STAtten, arXiv 2409.19764).
//
//     out[site][cout] = sum over cin of x[site][cin] * W[cin][cout]
//
// x is a binary spike tensor, so the multiply vanishes and the kernel is a
// **sum of the weight rows selected by the active input channels**:
//
//     out[site] = sum over ci in active(site) of W[ci]
//


#pragma once

#include <stdint.h>
#include "runtime.h"
#include "snn.h"      // sla/snn/src, on the include path via app.mk

// Every kernel takes (w, idx, ptr, out, sites) with `out` already offset to
// this core's first site and `ptr` to its first row pointer. `w` is the whole
// weight matrix - rows are selected by index, so it cannot be sliced.

// Zero one output tile, for a site with no active input channels.
static inline void conv1x1_zero_tile(double * const ot) {
    for (uint32_t k = 0; k < ACC_WORDS; ++k) ot[k] = 0.0;
}

// ---------------------------------------------------------------------------
//  4x __fp16
// ---------------------------------------------------------------------------
static void __attribute__((noinline)) conv1x1_fp16x4(
    const double * const   w,
    const uint32_t * const idx,
    const uint32_t * const ptr,
    double * const         out,
    uint32_t const         sites
) {
    for (uint32_t s = 0; s < sites; ++s) {
        uint32_t const beg = ptr[s];
        uint32_t const z   = ptr[s + 1] - beg;

        for (uint32_t t = 0; t < NTILES; ++t) {
            double * const ot = out + s * COUT_WORDS + t * ACC_WORDS;
            if (!z) { conv1x1_zero_tile(ot); continue; }

            asm volatile (
                "fcvt.d.w  fs0, zero            \n"     // accumulators = +0.0
                "fcvt.d.w  fs1, zero            \n"
                "fcvt.d.w  fs2, zero            \n"
                "fcvt.d.w  fs3, zero            \n"
                "fcvt.d.w  fs4, zero            \n"
                "fcvt.d.w  fs5, zero            \n"
                "fcvt.d.w  fs6, zero            \n"
                "fcvt.d.w  fs7, zero            \n"
                "mv        t1, %[idx]           \n"
                "mv        t2, %[z]             \n"

            "1:  lw        t0, 0(t1)            \n"     // ci = idx[i]
                "addi      t1, t1, 4            \n"
                "slli      t0, t0, %[shift]     \n"     // ci * row bytes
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
                    [z]"r"(z), [ot]"r"(ot), [shift]"i"(ROW_SHIFT)
                :   "memory", "t0", "t1", "t2",
                    "ft3", "ft4", "ft5", "ft6", "ft7", "ft8", "ft9", "ft10",
                    "fs0", "fs1", "fs2", "fs3", "fs4", "fs5", "fs6", "fs7"
            );
        }
    }
}

// ---------------------------------------------------------------------------
//  2x float
// ---------------------------------------------------------------------------
static void __attribute__((noinline)) conv1x1_fp32x2(
    const double * const   w,
    const uint32_t * const idx,
    const uint32_t * const ptr,
    double * const         out,
    uint32_t const         sites
) {
    for (uint32_t s = 0; s < sites; ++s) {
        uint32_t const beg = ptr[s];
        uint32_t const z   = ptr[s + 1] - beg;

        for (uint32_t t = 0; t < NTILES; ++t) {
            double * const ot = out + s * COUT_WORDS + t * ACC_WORDS;
            if (!z) { conv1x1_zero_tile(ot); continue; }

            asm volatile (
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

            "1:  lw        t0, 0(t1)            \n"
                "addi      t1, t1, 4            \n"
                "slli      t0, t0, %[shift]     \n"
                "add       t0, %[w], t0         \n"
                "fld       ft3,  0(t0)          \n"
                "fld       ft4,  8(t0)          \n"
                "fld       ft5,  16(t0)         \n"
                "fld       ft6,  24(t0)         \n"
                "fld       ft7,  32(t0)         \n"
                "fld       ft8,  40(t0)         \n"
                "fld       ft9,  48(t0)         \n"
                "fld       ft10, 56(t0)         \n"
                "vfadd.s   fs0, fs0, ft3        \n"
                "vfadd.s   fs1, fs1, ft4        \n"
                "vfadd.s   fs2, fs2, ft5        \n"
                "vfadd.s   fs3, fs3, ft6        \n"
                "vfadd.s   fs4, fs4, ft7        \n"
                "vfadd.s   fs5, fs5, ft8        \n"
                "vfadd.s   fs6, fs6, ft9        \n"
                "vfadd.s   fs7, fs7, ft10       \n"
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
                    [z]"r"(z), [ot]"r"(ot), [shift]"i"(ROW_SHIFT)
                :   "memory", "t0", "t1", "t2",
                    "ft3", "ft4", "ft5", "ft6", "ft7", "ft8", "ft9", "ft10",
                    "fs0", "fs1", "fs2", "fs3", "fs4", "fs5", "fs6", "fs7"
            );
        }
    }
}

// ---------------------------------------------------------------------------
//  scalar double
// ---------------------------------------------------------------------------
// One lane per word: the control for the SIMD kernels, and the variant whose
// accumulation is exact enough that a disagreement with the fp16 kernels is a
// numerics result rather than a bug (PLAN.md C0.4).
static void __attribute__((noinline)) conv1x1_fp64(
    const double * const   w,
    const uint32_t * const idx,
    const uint32_t * const ptr,
    double * const         out,
    uint32_t const         sites
) {
    for (uint32_t s = 0; s < sites; ++s) {
        uint32_t const beg = ptr[s];
        uint32_t const z   = ptr[s + 1] - beg;

        for (uint32_t t = 0; t < NTILES; ++t) {
            double * const ot = out + s * COUT_WORDS + t * ACC_WORDS;
            if (!z) { conv1x1_zero_tile(ot); continue; }

            asm volatile (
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

            "1:  lw        t0, 0(t1)            \n"
                "addi      t1, t1, 4            \n"
                "slli      t0, t0, %[shift]     \n"
                "add       t0, %[w], t0         \n"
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
                    [z]"r"(z), [ot]"r"(ot), [shift]"i"(ROW_SHIFT)
                :   "memory", "t0", "t1", "t2",
                    "ft3", "ft4", "ft5", "ft6", "ft7", "ft8", "ft9", "ft10",
                    "fs0", "fs1", "fs2", "fs3", "fs4", "fs5", "fs6", "fs7"
            );
        }
    }
}

// ---------------------------------------------------------------------------
//  Plain C reference
// ---------------------------------------------------------------------------
// The same sum written the obvious way. DOes not use Tiling, Tiling changes no
// element's summation order, so both orders produce the identical golden, and
// that is worth having as an independent check on the tiling arithmetic.
static void __attribute__((noinline)) conv1x1_c(
    const double * const   w,
    const uint32_t * const idx,
    const uint32_t * const ptr,
    double * const         out,
    uint32_t const         sites
) {
    const LANE_T * const wl = (const LANE_T *)w;
    LANE_T * const       ol = (LANE_T *)out;

    for (uint32_t s = 0; s < sites; ++s) {
        LANE_T * const dst = ol + s * COUT_WORDS * SIMD_COLS;
        for (uint32_t c = 0; c < COUT; ++c) dst[c] = (LANE_T)0.0;
        for (uint32_t i = ptr[s]; i < ptr[s + 1]; ++i) {
            const LANE_T * const row = wl + (uint32_t)idx[i] * COUT;
            for (uint32_t c = 0; c < COUT; ++c)
                dst[c] = (LANE_T)(dst[c] + row[c]);
        }
    }
}

// ===========================================================================
//  The inner-product engine: sla/snn's fadd_simd kernels, unmodified
// ===========================================================================
//
// The conv is CSR(x) @ dense(W): x is [sites, cin] binary, W is [cin, cout]
// cin-major, out is [sites, cout]. Mapping onto __sla_inl_issr_sm16_dv_*:
//   a_rows     = sites          a_ptrs = ptr (absolute offsets into idx_b)
//   b_vals     = W              res    = out_dense, res_stride = COUT_WORDS
//   a_idcs     = idx_b          -- see conv_scale_idcs
//   a_vals     unused           -- x is binary, so every term is fadd-only,
//                                  exactly as in sla/snn (a_vals never read)

// -- column-word sweeps: snn_merge.h's _dm_ wrappers, local copies -----------
static inline void conv_dm_fp16x4(
    uint16_t * a_idcs, uint32_t * a_ptrs, uint32_t a_rows,
    double * b_vals, uint32_t b_cols_words, double * res, uint32_t res_stride
) {
    for (uint32_t w = 0; w < b_cols_words; ++w)
        __sla_inl_issr_sm16_dv_innerp_d_fadd_simd16(
            (double *)0, a_idcs, a_ptrs, a_rows,
            b_vals + w, 0, res + w, res_stride);
}
static inline void conv_dm_fp32x2(
    uint16_t * a_idcs, uint32_t * a_ptrs, uint32_t a_rows,
    double * b_vals, uint32_t b_cols_words, double * res, uint32_t res_stride
) {
    for (uint32_t w = 0; w < b_cols_words; ++w)
        __sla_inl_issr_sm16_dv_innerp_d_fadd_simd32(
            (double *)0, a_idcs, a_ptrs, a_rows,
            b_vals + w, 0, res + w, res_stride);
}
static inline void conv_dm_fp64(
    uint16_t * a_idcs, uint32_t * a_ptrs, uint32_t a_rows,
    double * b_vals, uint32_t b_cols_words, double * res, uint32_t res_stride
) {
    for (uint32_t w = 0; w < b_cols_words; ++w)
        __sla_inl_issr_sm16_dv_innerp_d_fadd(
            (double *)0, a_idcs, a_ptrs, a_rows,
            b_vals + w, 0, res + w, res_stride);
}

// -- the engine, one per lane width ----------------------------------------
// Signature mirrors the `indir` kernels except idx is the uint16 scaled array.
// out is this core's first output row; ptr this core's first row pointer;
// idx_b is the whole scaled array
static void __attribute__((noinline)) conv1x1_innerp_fp16x4(
    const double * const   w,
    const uint16_t * const idx_b,
    const uint32_t * const ptr,
    double * const         out,
    uint32_t const         sites
) {
    conv_dm_fp16x4((uint16_t *)idx_b, (uint32_t *)ptr, sites,
                   (double *)w, COUT_WORDS, out, COUT_WORDS);
}
static void __attribute__((noinline)) conv1x1_innerp_fp32x2(
    const double * const   w,
    const uint16_t * const idx_b,
    const uint32_t * const ptr,
    double * const         out,
    uint32_t const         sites
) {
    conv_dm_fp32x2((uint16_t *)idx_b, (uint32_t *)ptr, sites,
                   (double *)w, COUT_WORDS, out, COUT_WORDS);
}
static void __attribute__((noinline)) conv1x1_innerp_fp64(
    const double * const   w,
    const uint16_t * const idx_b,
    const uint32_t * const ptr,
    double * const         out,
    uint32_t const         sites
) {
    conv_dm_fp64((uint16_t *)idx_b, (uint32_t *)ptr, sites,
                 (double *)w, COUT_WORDS, out, COUT_WORDS);
}

// ===========================================================================
//  CSR-container output
// ===========================================================================
// The conv result is a dense sum of ~cin*density weight rows
// "CSR out" here is a row-sparse *container*: 
// a non-empty input site becomes one dense COUT-wide row (idcs 0..COUT-1); 
// an empty input site becomes an empty CSR row.
// It is a format bridge for a downstream fadd matmul that consumes CSR, and it
// exercises the empty-site path. Single core: out_ptrs is a running total.
static inline uint32_t conv_compact_csr(
    const double * const   dense,
    const uint32_t * const in_ptr,
    double * const         out_vals,   // [SITES * COUT] worst case
    uint16_t * const       out_idcs,
    uint32_t * const       out_ptrs,   // [SITES + 1]
    uint32_t const         sites
) {
    const LANE_T * const dl = (const LANE_T *)dense;
    LANE_T * const       vl = (LANE_T *)out_vals;
    uint32_t out = 0;
    out_ptrs[0] = 0;
    for (uint32_t s = 0; s < sites; ++s) {
        if (in_ptr[s + 1] != in_ptr[s]) {
            const LANE_T * const row = dl + (uint32_t)s * COUT_WORDS * SIMD_COLS;
            for (uint32_t c = 0; c < COUT; ++c) {
                vl[out]       = row[c];
                out_idcs[out] = (uint16_t)c;
                ++out;
            }
        }
        out_ptrs[s + 1] = out;
    }
    return out;
}
