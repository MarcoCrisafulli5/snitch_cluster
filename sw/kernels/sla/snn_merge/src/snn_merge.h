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
//  Step B -- dense transpose
// ---------------------------------------------------------------------------
// dst[c][r] = src[r][c], for src [rows, cols] row-major.
//
// The dnn/transpose idiom on the __rt_sssr_* API: two address generators that
// *are* the permutation, and one instruction per 64-bit word between them. The
// read stream walks a column (dim 0, the fast axis, stride cols) and then steps
// one element sideways (dim 1, stride 1); the write stream is a plain linear
// run. The 2D helper turns those into the delta encoding the hardware wants,
// including the negative wrap at the end of each column.
static inline void sm_transpose(
    const double * const src,
    double * const       dst,
    uint32_t const       rows,
    uint32_t const       cols
) {
    if (!rows || !cols) return;         // bound 0 arms 0xFFFFFFFF and hangs

    __rt_sssr_cfg_write(0, 0, __RT_SSSR_REG_REPEAT);
    __rt_sssr_cfg_write(0, 1, __RT_SSSR_REG_REPEAT);
    __rt_sssr_bound_stride_2d(0, rows, cols * sizeof(double),
                                 cols, sizeof(double));
    __rt_sssr_cfg_write_ptr((void *)src, 0, __RT_SSSR_REG_RPTR_1);
    __rt_sssr_bound_stride_1d(1, rows * cols, sizeof(double));
    __rt_sssr_cfg_write_ptr(dst, 1, __RT_SSSR_REG_WPTR_0);

    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        "frep.o  %[nm1], 1, 0, 0 \n"
        "fsgnj.d ft1, ft0, ft0   \n"    // read stream -> write stream
        :: [nm1]"r"(rows * cols - 1) : "memory"
    );
    __rt_sssr_wait_done(1);             // drain before the SSRs go away
    __RT_SSSR_BLOCK_END
}

// Plain-C reference, and the number the streamed version is quoted against.
static inline void sm_transpose_c(
    const double * const src,
    double * const       dst,
    uint32_t const       rows,
    uint32_t const       cols
) {
    for (uint32_t c = 0; c < cols; ++c)
        for (uint32_t r = 0; r < rows; ++r)
            dst[c * rows + r] = src[r * cols + c];
}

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

// ---------------------------------------------------------------------------
//  Step D -- CSR @ dense
// ---------------------------------------------------------------------------
// One output row: res_row[j] = sum_k a_vals[k] * b[a_idcs[k]][j], over the
// nonzeros [k0, k1) of one CSR row. b is [*, cols] row-major.
//
// Three streams, one instruction per element, no scalar address arithmetic in
// the inner loop:
//
//   ft0  b[a_idcs[k]][*]   ft1  res_row (read)   ft2  res_row (write)
//   ft3  a_vals[k], scalar, broadcast by the fmadd
//
// res_row is read and written by two streams over the same addresses. That is
// safe in this direction only: element j is read before the fmadd that writes
// it, and each element is written exactly once per pass, so a read stream that
// has run ahead can only be reading elements this pass has not touched yet.
//
// The streams' bounds and strides are identical for every nonzero -- only the
// b-row pointer moves -- so re-arming between nonzeros is three scfgwi, not a
// full reconfiguration. What it does cost is one full drain per nonzero
// (wait_done), because the next pass reads back what this one wrote. Folding
// several nonzeros into one frep needs an indirect read stream over a_idcs; see
// the note in main.c.
//
// K^T is spiking, so a_vals is all 1.0 and the fmadd could be an fadd -- as it
// is in sla/snn. It is kept general here at identical cost: one fmadd per
// element either way, and binary values make it exact.
static inline void sm_spmm_row(
    const double * const   b,
    uint32_t const         cols,
    const double * const   a_vals,
    const uint16_t * const a_idcs,
    uint32_t const         k0,
    uint32_t const         k1,
    double * const         res_row
) {
    for (uint32_t j = 0; j < cols; ++j) res_row[j] = 0.0;
    if (k1 == k0 || !cols) return;      // empty CSR row: all-zero output row

    __rt_sssr_cfg_write(0, 0, __RT_SSSR_REG_REPEAT);
    __rt_sssr_cfg_write(0, 1, __RT_SSSR_REG_REPEAT);
    __rt_sssr_cfg_write(0, 2, __RT_SSSR_REG_REPEAT);
    __rt_sssr_bound_stride_1d(0, cols, sizeof(double));
    __rt_sssr_bound_stride_1d(1, cols, sizeof(double));
    __rt_sssr_bound_stride_1d(2, cols, sizeof(double));

    // ft3 is not one of the three stream-mapped registers, so loading it under
    // an enabled SSR block is an ordinary fld. Naming it explicitly is what
    // stops the compiler from staging the value through ft0-ft2.
    register double av asm("ft3");

    __RT_SSSR_BLOCK_BEGIN
    for (uint32_t k = k0; k < k1; ++k) {
        av = a_vals[k];
        __rt_sssr_cfg_write_ptr((void *)(b + (uint32_t)a_idcs[k] * cols),
                                0, __RT_SSSR_REG_RPTR_0);
        __rt_sssr_cfg_write_ptr(res_row, 1, __RT_SSSR_REG_RPTR_0);
        __rt_sssr_cfg_write_ptr(res_row, 2, __RT_SSSR_REG_WPTR_0);
        asm volatile (
            "frep.o  %[nm1], 1, 0, 0            \n"
            "fmadd.d ft2, ft0, ft3, ft1         \n"   // res += a_vals[k] * b_row
            :: [nm1]"r"(cols - 1), [av]"f"(av) : "memory"
        );
        __rt_sssr_wait_done(2);         // next pass reads back what this wrote
    }
    __RT_SSSR_BLOCK_END
}

// Rows [r0, r1) of the product. Cores split on whole CSR rows, which is also
// what keeps the output slices disjoint.
static inline void sm_spmm(
    const double * const   a_vals,
    const uint16_t * const a_idcs,
    const uint32_t * const a_ptrs,
    const double * const   b,
    uint32_t const         cols,
    uint32_t const         r0,
    uint32_t const         r1,
    double * const         res
) {
    for (uint32_t r = r0; r < r1; ++r)
        sm_spmm_row(b, cols, a_vals, a_idcs, a_ptrs[r], a_ptrs[r + 1],
                    res + r * cols);
}

// Plain-C reference. Same operation order as the kernel -- row by row, nonzero
// by nonzero, column by column -- so the two agree bit for bit, and so does the
// golden datagen.py accumulates in that order.
static inline void sm_spmm_c(
    const double * const   a_vals,
    const uint16_t * const a_idcs,
    const uint32_t * const a_ptrs,
    const double * const   b,
    uint32_t const         cols,
    uint32_t const         r0,
    uint32_t const         r1,
    double * const         res
) {
    for (uint32_t r = r0; r < r1; ++r) {
        double * const row = res + r * cols;
        for (uint32_t j = 0; j < cols; ++j) row[j] = 0.0;
        for (uint32_t k = a_ptrs[r]; k < a_ptrs[r + 1]; ++k) {
            const double * const brow = b + (uint32_t)a_idcs[k] * cols;
            for (uint32_t j = 0; j < cols; ++j)
                row[j] = __builtin_fma(a_vals[k], brow[j], row[j]);
        }
    }
}
