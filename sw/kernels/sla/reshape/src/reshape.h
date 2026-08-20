// Copyright 2026 ETH Zurich and University of Bologna.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// The two materialising shape ops: the ports of PyTorch's
//
//     dst                    = src_view.contiguous()
//     (vals, idcs, ptrs)     = src_view.to_sparse_csr()
//
// where src_view is any permute/reshape expressed with sla_view.h. Both consume
// the view's SSR configuration, so the permute itself costs nothing; what these
// kernels pay for is the *copy*, which is the part PyTorch pays for too.
//
// Output formats are the ones the downstream sla kernels already read:
//
//   sla_contiguous       a dense buffer in the consumer's own layout -- the
//                        lane-interleaved b_vals of sla/snn, or the
//                        [timesteps, neurons] word array of sla/lif.
//   sla_to_sparse_csr    a_vals / a_idcs / a_ptrs exactly as sla/snn and
//                        sla/csrmv take them: scipy indptr of length rows+1
//                        with a leading 0 (main.c passes a_ptrs+1 to skip it),
//                        uint16 column indices ascending within a row, fp64
//                        values.
//
// Reach for these only when the consumer cannot take the view directly. A
// permute folded into the consumer's own SSR config is free; these are the
// fallback for when its streams are already spoken for, and the answer when the
// tensor has to cross a memory boundary anyway.

#pragma once

#include <stdint.h>
#include "runtime.h"
#include "sla_view.h"

// ---------------------------------------------------------------------------
//  dense -> dense
// ---------------------------------------------------------------------------
// Tensor.contiguous(): read `v` in its own (permuted) order, write row-major.
//
// This is the dnn/transpose idiom generalised past 2D and off the older
// snrt_ssr_* API: two SSRs whose address generators *are* the permutation, and
// one instruction per 64-bit word between them. The read stream carries the
// view's up-to-4D geometry; the write stream is a plain linear run.
//
// Returns the number of 64-bit words written, or 0 if the view could not be
// lowered (more than SLA_SSR_DIM axes after merging, or a class-C lane repack
// -- callers must have checked sla_view_repacks() and narrowed accordingly).
//
// `src` must already point at the view's base, including any offset returned by
// sla_view_narrow().
static inline uint32_t sla_contiguous(
    const sla_view_t * const v,
    const double * const     src,
    double * const           dst
) {
    sla_stream_t rd;
    if (sla_view_lower(&rd, v)) return 0;
    if (!rd.words) return 0;

    SLA_SSR_ARM(rd, 0, __RT_SSSR_REG_RPTR_0, src);
    __rt_sssr_cfg_write(0, 1, __RT_SSSR_REG_REPEAT);
    __rt_sssr_bound_stride_1d(1, rd.words, sizeof(double));
    __rt_sssr_cfg_write_ptr(dst, 1, __RT_SSSR_REG_WPTR_0);

    __RT_SSSR_BLOCK_BEGIN
    // frep repeats at most SLA_FREP_MAX times (LoopIterBits = 16); the streams
    // keep their place across the boundary, so a long copy is just more freps.
    for (uint32_t done = 0; done < rd.words; done += SLA_FREP_MAX) {
        uint32_t const left = rd.words - done;
        uint32_t const n    = (left > SLA_FREP_MAX) ? SLA_FREP_MAX : left;
        asm volatile (
            "frep.o  %[nm1], 1, 0, 0 \n"
            "fsgnj.d ft1, ft0, ft0   \n"    // read stream -> write stream
            :: [nm1]"r"(n - 1) : "memory"
        );
    }
    __rt_sssr_wait_done(1);                 // drain before the SSRs go away
    __RT_SSSR_BLOCK_END

    return rd.words;
}

// Plain-C reference for the same operation, and the number the SSR version is
// quoted against. Walks the view with an explicit odometer, which is what the
// address generators replace.
static inline uint32_t sla_contiguous_c(
    const sla_view_t * const v,
    const double * const     src,
    double * const           dst
) {
    sla_stream_t rd;
    if (sla_view_lower(&rd, v)) return 0;

    uint32_t idx[SLA_SSR_DIM] = {0, 0, 0, 0};
    uint32_t off = 0;                       // in 64-bit words
    for (uint32_t o = 0; o < rd.words; ++o) {
        dst[o] = src[off];
        for (uint32_t d = 0; d < rd.ndim; ++d) {
            off += rd.stride[d] / sizeof(double);
            if (++idx[d] < rd.bound[d]) break;
            off -= rd.stride[d] / sizeof(double) * rd.bound[d];
            idx[d] = 0;
        }
    }
    return rd.words;
}

// ---------------------------------------------------------------------------
//  dense -> CSR
// ---------------------------------------------------------------------------
// Tensor.to_sparse_csr(): the view's last axis is the column axis, everything
// outside it is flattened into rows, exactly as PyTorch requires a 2D tensor
// there. Emits the sla/snn + sla/csrmv CSR triple.
//
// The read still streams through an SSR, so no address arithmetic is spent on
// the dense side; the compaction itself cannot be frep'd. Testing a value for
// zero writes the *integer* register file, and snitch_sequencer.sv excludes
// instructions that sync between the integer and float pipelines from FREP --
// the same constraint that makes the LIF spike function compare-free. So the
// body is a scalar loop with one fmv.d pop per element.
//
// Single-core by construction: a_ptrs is a running total across rows, so
// splitting it needs a prefix sum over per-core counts. At the densities this
// pipeline actually sees (~2.8%) the whole pass is a few hundred cycles, which
// is why sla/lif_csr's compaction is single-core too.
//
// Returns nnz. `a_idcs` is uint16, so the column axis must be < 65536 long.
static inline uint32_t sla_to_sparse_csr(
    const sla_view_t * const v,
    const double * const     src,
    double * const           a_vals,
    uint16_t * const         a_idcs,
    uint32_t * const         a_ptrs
) {
    // The CSR side is always scalar fp64: a_vals holds one double per nonzero,
    // and a_idcs indexes the *dense* operand's word stream, whose lane packing
    // belongs to that operand, not to this one.
    if (v->lanes > 1) return 0;

    sla_stream_t rd;
    if (sla_view_lower(&rd, v)) return 0;

    uint32_t const cols = v->shape[v->ndim - 1];
    uint32_t const rows = rd.words / cols;

    uint32_t nnz = 0;
    a_ptrs[0] = 0;

    SLA_SSR_ARM(rd, 0, __RT_SSSR_REG_RPTR_0, src);

    __RT_SSSR_BLOCK_BEGIN
    // The popped element needs a register the SSRs do not own. Left to pick for
    // itself the compiler may well choose ft0, and `fmv.d ft0, ft0` under an
    // enabled read stream pops one element and throws it away -- every
    // subsequent value would be off by one, silently. A local register variable
    // is the only way to rule that out.
    register double x asm("ft3");
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t c = 0; c < cols; ++c) {
            // Reading ft0 pops the stream; fmv.d is the cheapest way to get one
            // element out of it and into the integer-side comparison below.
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

// Plain-C reference, for the same reason as sla_contiguous_c: it isolates what
// the streaming buys on a loop whose body cannot be frep'd anyway.
static inline uint32_t sla_to_sparse_csr_c(
    const sla_view_t * const v,
    const double * const     src,
    double * const           a_vals,
    uint16_t * const         a_idcs,
    uint32_t * const         a_ptrs
) {
    sla_stream_t rd;
    if (v->lanes > 1 || sla_view_lower(&rd, v)) return 0;

    uint32_t const cols = v->shape[v->ndim - 1];
    uint32_t const rows = rd.words / cols;

    uint32_t idx[SLA_SSR_DIM] = {0, 0, 0, 0};
    uint32_t off = 0, nnz = 0;
    a_ptrs[0] = 0;

    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t c = 0; c < cols; ++c) {
            double const x = src[off];
            if (x != 0.0) {
                a_vals[nnz] = x;
                a_idcs[nnz] = (uint16_t)c;
                ++nnz;
            }
            for (uint32_t d = 0; d < rd.ndim; ++d) {
                off += rd.stride[d] / sizeof(double);
                if (++idx[d] < rd.bound[d]) break;
                off -= rd.stride[d] / sizeof(double) * rd.bound[d];
                idx[d] = 0;
            }
        }
        a_ptrs[r + 1] = nnz;
    }
    return nnz;
}
