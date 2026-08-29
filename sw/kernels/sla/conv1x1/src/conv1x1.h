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
// That is why W is stored cin-major -- one active channel selects one
// contiguous COUT-long row. The ancestor is sla/snn's fadd-only indirect form,
// not dnn/conv2d (which is a real 3x3 spatial convolution).
//
// ---------------------------------------------------------------------------
//  Why explicit indirection rather than an indirect SSR
// ---------------------------------------------------------------------------
// The address sequence this kernel wants is "for each index, ACC_WORDS
// *consecutive* words" -- an affine run nested inside an indirect dimension.
// Snitch's indirect SSR puts the indirection on dim0, and whether an affine
// dim0 can nest inside an indirect dim1 is not something the runtime headers
// state. Rather than guess at RTL semantics, this kernel does what snn.h's
// SLA_INDIR_* macros do: compute the row address with slli/add and load with
// fld. Correct and slow first (PLAN.md C2.1); the SSR form is C2.2 and should
// be measured against this, not assumed to beat it.
//
// The cost of that choice is visible and worth stating: the row body is
// ACC_WORDS loads + ACC_WORDS adds + 3 integer ops, so at ACC_WORDS = 8 the FPU
// issues on 8 of 19 instructions. Raising ACC_WORDS improves the ratio and
// costs registers; it is the first knob to turn.
//
// ---------------------------------------------------------------------------
//  Tiling
// ---------------------------------------------------------------------------
// The accumulators live in registers for the whole row loop, so the output tile
// is ACC_WORDS words wide and cout is swept in NTILES passes. Each pass re-reads
// the site's index list -- that is the price of keeping accumulators in
// registers, and it is why ACC_WORDS wants to be as large as the register file
// allows.
//
// A channel index becomes a row address with one shift, so a W row must be a
// power-of-two number of bytes; datagen.py enforces it and says which knob to
// turn if it is not.
//
// ---------------------------------------------------------------------------
//  Register budget (the three assembly kernels)
// ---------------------------------------------------------------------------
// fs0..fs7    the ACC_WORDS accumulators, live across the whole row loop
// ft3..ft10   the ACC_WORDS loaded weight words
// t0          row address    t1  index cursor    t2  row counter
// ft0..ft2 are left alone: they are the SSR-mapped registers, and although this
// kernel arms no streams, staying off them keeps it composable with one that
// does.
//
// Loads are issued as a block before the adds so the dependency distance is
// ACC_WORDS and the load latency is covered.
//
// ---------------------------------------------------------------------------
//  The empty site
// ---------------------------------------------------------------------------
// A site with no active channel must still emit zeros, and it must not enter
// the row loop: the loop is bottom-tested, so z = 0 would wrap the counter and
// run for 2^32 iterations. It is handled in C, before the assembly. At the
// measured 37% density an empty site is vanishingly unlikely, which is exactly
// why datagen.py forces `empty_sites` of them -- an untested guard is not a
// guard.

#pragma once

#include <stdint.h>
#include "runtime.h"

// Every kernel takes (w, idx, ptr, out, sites) with `out` already offset to
// this core's first site and `ptr` to its first row pointer. `w` is the whole
// weight matrix -- rows are selected by index, so it cannot be sliced.

// Zero one output tile, for a site with no active input channels.
static inline void conv1x1_zero_tile(double * const ot) {
    for (uint32_t k = 0; k < ACC_WORDS; ++k) ot[k] = 0.0;
}

// ---------------------------------------------------------------------------
//  4x __fp16
// ---------------------------------------------------------------------------
// fcvt.d.w from x0 gives an all-zero 64-bit word, which is +0.0 in every IEEE
// format -- so the same instruction zeroes the accumulators whatever the lane
// dtype. That is why the three kernels below differ only in the vfadd suffix.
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
// The same sum written the obvious way. Kept for debugging and to measure what
// the assembly buys. It accumulates one whole row at a time in ascending index
// order -- the same order as the assembly and as datagen.py's golden -- because
// fp16 addition is not associative and any other order disagrees in the last
// ULP.
//
// Note it does *not* tile: it walks cout contiguously. Tiling changes no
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
