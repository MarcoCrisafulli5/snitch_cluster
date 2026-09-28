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
//   sla_to_spike_csr_fp16x4
//                        the same for a packed fp16x4 SPIKE tensor: indices
//                        only (every value is 1.0), uint32, pre-scaled to the
//                        consumer's offset, from a strided 2D window.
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

// The column axis is declared by the view's LOGICAL shape, not by its strides,
// so it cannot be read off the lowered stream: sla_view_lower() merges, and a
// contiguous [rows, cols] view merges to a single axis of rows*cols, which
// would give rows = 1 and throw the row structure away.
//
// Trailing size-1 axes are stripped first. They carry no addresses, but leaving
// them in makes shape[ndim-1] == 1, hence rows == numel -- which overruns
// a_ptrs by a factor of cols. That was the bug; merging is not the fix.
static inline uint32_t sla_view_cols(const sla_view_t * const v) {
    uint32_t last = v->ndim;
    while (last > 1 && v->shape[last - 1] == 1) --last;
    return v->shape[last - 1];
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
// Returns nnz, or 0 if the view could not be lowered, needs a lane repack, or
// has a zero extent. `a_idcs` is uint16, so the column axis must be < 65536.
//
// ---------------------------------------------------------------------------
//  The capacity argument, and why it is checked per ROW
// ---------------------------------------------------------------------------
// `cap` is the capacity of a_vals/a_idcs in elements. The container is sized by
// datagen from the MEASURED nnz plus ONE ROW of slack, not from the worst case
// rows*cols: worst case is 2.25x the dense operand and does not fit the heap at
// the bench large rung, which would have failed exactly the sparse cells the
// measurement is about.
//
// With that sizing the per-row test below never fires on data the header was
// generated from -- nnz_so_far <= nnz_total and cap == nnz_total + cols, so
// nnz_so_far + cols <= cap always. It fires only if the compiled-in k_src and
// the compiled-in CSR_CAP disagree, which `data.h` being emitted from one
// datagen run rules out. It is there so that a violation is loud instead of a
// silent write past the end of the buffer.
//
// Two things it must NOT be. It must not be a per-ELEMENT test: `x != 0.0 &&
// nnz < cap` measured 2300 cycles more at [96,8] with 18 nnz (11316 against
// 9016, 3.0 cyc/element over 768), because the short circuit does not keep the
// second compare off a hot loop that is only five instructions long. And it
// must not `return` from inside the loop: the read stream is armed, and a read
// stream that is armed and then abandoned stays busy forever -- the next scfgri
// to it never returns and the core hangs with no error of any kind. So the
// overflow path drains the rest of the stream before it leaves.
static inline uint32_t sla_to_sparse_csr(
    const sla_view_t * const v,
    const double * const     src,
    double * const           a_vals,
    uint16_t * const         a_idcs,
    uint32_t * const         a_ptrs,
    uint32_t const           cap
) {
    // The CSR side is always scalar fp64: a_vals holds one double per nonzero,
    // and a_idcs indexes the *dense* operand's word stream, whose lane packing
    // belongs to that operand, not to this one.
    if (v->lanes > 1) return 0;

    sla_stream_t rd;
    if (sla_view_lower(&rd, v)) return 0;

    // See sla_view_cols(): the column axis is logical, and trailing size-1 axes
    // have to be stripped or rows == numel and a_ptrs overruns.
    uint32_t const cols = sla_view_cols(v);
    if (!cols || !rd.words) return 0;   // a zero extent arms bound = 0xFFFFFFFF
                                        // and leaves an un-drained stream: the
                                        // documented hang, not a wrong answer.
    uint32_t const rows = rd.words / cols;

    uint32_t nnz = 0, overflow = 0, done = 0;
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
        if (nnz + cols > cap) { overflow = 1; break; }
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
        done = r + 1;
    }
    // Leave the stream empty whatever happened above: an armed read stream that
    // still holds elements never goes idle, and the next core to configure that
    // SSR blocks forever.
    for (uint32_t i = done * cols; i < rd.words; ++i)
        asm volatile ("fmv.d %[x], ft0" : [x]"=f"(x));
    __RT_SSSR_BLOCK_END

    return overflow ? 0 : nnz;
}

// Plain-C reference for the same operation, and the number the SSR version is
// quoted against. Same signature, so main.c's call site is unconditional.
// No stream to drain here, so the overflow path is a plain return.
static inline uint32_t sla_to_sparse_csr_c(
    const sla_view_t * const v,
    const double * const     src,
    double * const           a_vals,
    uint16_t * const         a_idcs,
    uint32_t * const         a_ptrs,
    uint32_t const           cap
) {
    sla_stream_t rd;
    if (v->lanes > 1 || sla_view_lower(&rd, v)) return 0;

    uint32_t const cols = sla_view_cols(v);
    if (!cols || !rd.words) return 0;
    uint32_t const rows = rd.words / cols;

    uint32_t idx[SLA_SSR_DIM] = {0, 0, 0, 0};
    uint32_t off = 0, nnz = 0;
    a_ptrs[0] = 0;

    for (uint32_t r = 0; r < rows; ++r) {
        if (nnz + cols > cap) return 0;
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

// ---------------------------------------------------------------------------
//  packed fp16x4 spikes -> index-only CSR
// ---------------------------------------------------------------------------
// The spike counterpart of sla_to_sparse_csr. A LIF lane is exactly +1.0 or
// +0.0, so there are no values to store and "fired" is "any bit set": the test
// is integer, on the packed word, and never unpacks a lane.
//
// Source: `rows` rows of `words` 64-bit words, `stride` words apart. Per set
// lane it emits (word*4 + lane) * scale, ascending within a row; ptr[0] = 0.
// A group of SLA_SPIKE_GROUP words is tested with one branch, then each word,
// then each lane. Every call starts its own ptr at 0, so cores can compact
// disjoint windows independently.
//
// Returns the nonzero count; past `cap` it counts but stops storing, so
// return > cap flags an overflow. A -0.0 lane would read as a spike.
#define SLA_SPIKE_LANES 4
#define SLA_SPIKE_GROUP 4

static inline uint32_t sla_spike_emit_word(
    uint32_t const lo, uint32_t const hi, uint32_t const base,
    uint32_t const scale, uint32_t * const idx, uint32_t n, uint32_t const cap
) {
    if (lo & 0xFFFFu) { if (n < cap) idx[n] = (base + 0) * scale; ++n; }
    if (lo >> 16)     { if (n < cap) idx[n] = (base + 1) * scale; ++n; }
    if (hi & 0xFFFFu) { if (n < cap) idx[n] = (base + 2) * scale; ++n; }
    if (hi >> 16)     { if (n < cap) idx[n] = (base + 3) * scale; ++n; }
    return n;
}

static uint32_t __attribute__((noinline)) sla_to_spike_csr_fp16x4(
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
    uint32_t const whole = words - words % SLA_SPIKE_GROUP;
    uint32_t n = 0;
    ptr[0] = 0;
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t * const row = s32 + 2 * r * stride;
        uint32_t w = 0;
        for (; w < whole; w += SLA_SPIKE_GROUP) {
            const uint32_t * const g = row + 2 * w;
            if (!(g[0] | g[1] | g[2] | g[3] | g[4] | g[5] | g[6] | g[7])) continue;
            for (uint32_t k = 0; k < SLA_SPIKE_GROUP; ++k) {
                uint32_t const lo = g[2 * k], hi = g[2 * k + 1];
                if (lo | hi)
                    n = sla_spike_emit_word(lo, hi, (w + k) * SLA_SPIKE_LANES,
                                            scale, idx, n, cap);
            }
        }
        for (; w < words; ++w) {
            uint32_t const lo = row[2 * w], hi = row[2 * w + 1];
            if (lo | hi)
                n = sla_spike_emit_word(lo, hi, w * SLA_SPIKE_LANES,
                                        scale, idx, n, cap);
        }
        ptr[r + 1] = n;
    }
    return n;
}
