// Copyright 2026 ETH Zurich and University of Bologna.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// A PyTorch-shaped view descriptor for Snitch.
//
// In PyTorch a permute never moves data -- it returns a view with reordered
// strides -- and a reshape is free whenever the result is stride-compatible.
// The Snitch equivalent of "a view with strides" is an SSR configuration, so
// the correct port of a permute is a different set of bound/stride registers
// in whichever kernel consumes the tensor, at zero cycles and zero TCDM.
//
// This header is that metadata layer. Nothing here touches data:
//
//     sla_view_init      torch.empty(shape)      contiguous strides
//     sla_view_permute   Tensor.permute(...)     reorder axes
//     sla_view_transpose Tensor.transpose(a, b)  swap two axes
//     sla_view_narrow    Tensor.narrow(...)      slice one axis (the work split)
//     sla_view_reshape   Tensor.view(...)        fails if not stride-compatible
//     sla_view_merge     TensorIterator coalesce  fold adjacent axes
//     sla_view_lower     --                      bounds/strides for an SSR
//
// reshape.h is the *materialising* layer on top: sla_contiguous() and
// sla_to_sparse_csr(), the ports of .contiguous() and .to_sparse_csr(). Reach
// for those only when the consumer cannot take the view directly -- lif_csr,
// for instance, already spends all three SSRs on its own streams.
//
// Strides are in elements, as in PyTorch. Bytes and 64-bit words only appear in
// sla_view_lower(), which is where the hardware's units start to matter.

#pragma once

#include <stdint.h>
#include "runtime.h"

// Axes in a view. Six is what a chunked transformer tensor needs
// ((nc,cs,B,h,N,d)); eight leaves room to split before merging.
#define SLA_MAX_DIM  8

// RPTR_3/WPTR_3 are the last pointer registers, so a stream is at most 4D.
#define SLA_SSR_DIM  4

// snitch_sequencer.sv: LoopIterBits = 16, so one frep repeats at most 2^16
// times. Copies longer than that are issued as several freps.
#define SLA_FREP_MAX 65536u

typedef struct {
    uint32_t ndim;
    uint32_t shape [SLA_MAX_DIM];
    uint32_t stride[SLA_MAX_DIM];   // in elements, as in PyTorch
    // Elements packed into one 64-bit word (1, 2 or 4 -- the SIMD_COLS of the
    // consumer). The lane axis is always the innermost one; a view that moves
    // it is class C and sla_view_repacks() says so.
    uint32_t lanes;
} sla_view_t;

// What sla_view_lower() hands the hardware: dimension 0 is the *innermost*
// (fastest) axis, the opposite of the view's own ordering, and both bounds and
// strides are in the units __rt_sssr_bound_stride_*d() wants.
typedef struct {
    uint32_t ndim;              // 1..SLA_SSR_DIM
    uint32_t bound [SLA_SSR_DIM];
    uint32_t stride[SLA_SSR_DIM];   // bytes
    uint32_t words;                 // 64-bit words the stream emits in total
} sla_stream_t;

// ---------------------------------------------------------------------------
//  Metadata operations -- none of these touch data
// ---------------------------------------------------------------------------

// torch.empty(shape): row-major (C-contiguous) strides.
static inline void sla_view_init(
    sla_view_t * const     v,
    uint32_t const         ndim,
    const uint32_t * const shape,
    uint32_t const         lanes
) {
    v->ndim  = ndim;
    v->lanes = lanes;
    uint32_t s = 1;
    for (uint32_t i = ndim; i-- > 0;) {
        v->shape[i]  = shape[i];
        v->stride[i] = s;
        s *= shape[i];
    }
}

static inline uint32_t sla_view_numel(const sla_view_t * const v) {
    uint32_t n = 1;
    for (uint32_t i = 0; i < v->ndim; ++i) n *= v->shape[i];
    return n;
}

// Tensor.permute(perm): out axis i takes in axis perm[i]. Metadata only.
static inline void sla_view_permute(sla_view_t * const v, const uint8_t * const perm) {
    uint32_t shape[SLA_MAX_DIM], stride[SLA_MAX_DIM];
    for (uint32_t i = 0; i < v->ndim; ++i) {
        shape [i] = v->shape [perm[i]];
        stride[i] = v->stride[perm[i]];
    }
    for (uint32_t i = 0; i < v->ndim; ++i) {
        v->shape [i] = shape [i];
        v->stride[i] = stride[i];
    }
}

// Tensor.transpose(a, b). The common special case of permute, and the one the
// STAtten block actually uses (`k_chunks.transpose(-2,-1)`).
static inline void sla_view_transpose(sla_view_t * const v, uint32_t const a, uint32_t const b) {
    uint32_t const sh = v->shape[a],  st = v->stride[a];
    v->shape[a]  = v->shape[b];   v->stride[a] = v->stride[b];
    v->shape[b]  = sh;            v->stride[b] = st;
}

// Tensor.narrow(dim, start, length). Returns the element offset to add to the
// base pointer -- PyTorch folds that into storage_offset, we have no storage
// object to fold it into. This is how a core takes its slice of the work, and
// how an outermost axis is peeled when a view does not fit in 4 SSR dimensions.
static inline uint32_t sla_view_narrow(
    sla_view_t * const v,
    uint32_t const     dim,
    uint32_t const     start,
    uint32_t const     length
) {
    v->shape[dim] = length;
    return start * v->stride[dim];
}

// TensorIterator's coalescing pass: axes i and i+1 describe the same address
// sequence as one axis whenever stride[i] == stride[i+1] * shape[i+1]. A 6D
// transformer view routinely collapses to 3 or 4 dims this way, which is the
// difference between fitting in one stream and not fitting at all.
//
// Size-1 axes are dropped first: they contribute no addresses, and leaving them
// in blocks merges that would otherwise apply.
static inline void sla_view_merge(sla_view_t * const v) {
    uint32_t n = 0;
    for (uint32_t i = 0; i < v->ndim; ++i)
        if (v->shape[i] != 1) {
            v->shape [n] = v->shape [i];
            v->stride[n] = v->stride[i];
            ++n;
        }
    if (!n) {                       // every axis was size 1
        v->ndim = 1; v->shape[0] = 1; v->stride[0] = 1;
        return;
    }

    uint32_t out = 0;
    for (uint32_t i = 1; i < n; ++i) {
        if (v->stride[out] == v->stride[i] * v->shape[i]) {
            v->shape[out] *= v->shape[i];
            v->stride[out] = v->stride[i];
        } else {
            ++out;
            v->shape [out] = v->shape [i];
            v->stride[out] = v->stride[i];
        }
    }
    v->ndim = out + 1;
}

static inline int sla_view_is_contiguous(const sla_view_t * const v) {
    uint32_t s = 1;
    for (uint32_t i = v->ndim; i-- > 0;) {
        if (v->shape[i] == 1) continue;
        if (v->stride[i] != s) return 0;
        s *= v->shape[i];
    }
    return 1;
}

// Tensor.view(shape): succeeds iff the new shape is stride-compatible, i.e. iff
// PyTorch's `view` would succeed rather than throwing "use .reshape()". Returns
// 0 on success, -1 if the view would have to copy -- in which case the caller
// must run sla_contiguous() first, exactly as .reshape() does internally.
//
// This is a port of ATen's computeStride_impl (TensorUtils.cpp), not a
// rederivation: walk the old shape from the inside out, cut it at every break
// in contiguity, and require each contiguous chunk to be spanned exactly by a
// whole run of new axes.
static inline int sla_view_reshape(
    sla_view_t * const     v,
    uint32_t const         nd,
    const uint32_t * const shape
) {
    if (nd == 0 || nd > SLA_MAX_DIM) return -1;

    uint32_t nstride[SLA_MAX_DIM];
    uint32_t chunk_base_stride = v->stride[v->ndim - 1];
    uint32_t tensor_numel = 1, view_numel = 1;
    int      view_d = (int)nd - 1;

    for (int td = (int)v->ndim - 1; td >= 0; --td) {
        tensor_numel *= v->shape[td];
        // End of a contiguous chunk?
        int const chunk_end = (td == 0) ||
            (v->shape[td - 1] != 1 &&
             v->stride[td - 1] != tensor_numel * chunk_base_stride);
        if (!chunk_end) continue;

        while (view_d >= 0 && (view_numel < tensor_numel || shape[view_d] == 1)) {
            nstride[view_d] = view_numel * chunk_base_stride;
            view_numel     *= shape[view_d];
            --view_d;
        }
        if (view_numel != tensor_numel) return -1;
        if (td > 0) {
            chunk_base_stride = v->stride[td - 1];
            tensor_numel = 1;
            view_numel   = 1;
        }
    }
    if (view_d != -1) return -1;

    v->ndim = nd;
    for (uint32_t i = 0; i < nd; ++i) {
        v->shape [i] = shape[i];
        v->stride[i] = nstride[i];
    }
    return 0;
}

// Class-C detector: does this view move or split the packed SIMD axis?
//
// With lanes > 1 a 64-bit word holds `lanes` adjacent elements of the innermost
// axis, so the SSRs can only express the view if that axis is still innermost,
// still unit-stride, and still whole words -- and if every outer stride is a
// whole number of words. Anything else needs vfcpka/vfcpkb per word rather than
// a stride change, several instructions per element instead of one.
//
// Call this before lowering and *assert* on it. A class-C permute that slips
// through as a silent slow path is exactly the kind of thing that costs 10x
// without anyone noticing.
static inline int sla_view_repacks(const sla_view_t * const v) {
    if (v->lanes <= 1) return 0;

    sla_view_t m = *v;
    sla_view_merge(&m);

    uint32_t const last = m.ndim - 1;
    if (m.stride[last] != 1)          return 1;   // lane axis is not innermost
    if (m.shape[last] % m.lanes)      return 1;   // partial words
    for (uint32_t i = 0; i < last; ++i)
        if (m.stride[i] % m.lanes)    return 1;   // outer axis splits a word
    return 0;
}

// Bounds and strides for one SSR stream. Returns 0 on success, -1 if the view
// needs a lane repack (see sla_view_repacks) or still has more than SLA_SSR_DIM
// axes after merging -- narrow() the outermost axis and loop in C for that.
//
// Reverses the axis order on the way out: the SSR's dimension 0 is the fastest,
// the view's last axis is.
static inline int sla_view_lower(sla_stream_t * const st, const sla_view_t * const v) {
    sla_view_t m = *v;
    sla_view_merge(&m);

    uint32_t const lanes = m.lanes ? m.lanes : 1;
    if (lanes > 1) {
        uint32_t const last = m.ndim - 1;
        if (m.stride[last] != 1 || m.shape[last] % lanes) return -1;
        // Fold the lane axis away: from here on everything counts 64-bit words.
        m.shape[last] /= lanes;
        for (uint32_t i = 0; i < last; ++i) {
            if (m.stride[i] % lanes) return -1;
            m.stride[i] /= lanes;
        }
        if (m.shape[last] == 1 && m.ndim > 1) {
            m.lanes = 1;
            sla_view_merge(&m);         // the folded axis may now merge away
        }
    }

    if (m.ndim > SLA_SSR_DIM) return -1;

    st->ndim  = m.ndim;
    st->words = 1;
    for (uint32_t i = 0; i < m.ndim; ++i) {
        uint32_t const src = m.ndim - 1 - i;        // reverse: innermost first
        st->bound [i] = m.shape [src];
        st->stride[i] = m.stride[src] * sizeof(double);
        st->words    *= m.shape[src];
    }
    return 0;
}

// ---------------------------------------------------------------------------
//  Arming an SSR from a lowered stream
// ---------------------------------------------------------------------------
// A macro rather than a function because __rt_sssr_cfg_write() takes both the
// SSR index and the register index as `"i"` operands: they must survive to the
// assembler as immediates, so neither can be a runtime value. Everything that
// can be computed at runtime lives in sla_view_lower() above; this only writes
// registers.
//
//   SSR   literal stream index, 0..2
//   PTR0  __RT_SSSR_REG_RPTR_0 to read, __RT_SSSR_REG_WPTR_0 to write --
//         writing the pointer to RPTR_n/WPTR_n is what arms the stream *and*
//         selects its dimension count, hence the + (ndim-1).
#define SLA_SSR_ARM(st_, SSR, PTR0, base_)                                      \
    do {                                                                        \
        const sla_stream_t * const _s = &(st_);                                 \
        __rt_sssr_cfg_write(0, SSR, __RT_SSSR_REG_REPEAT);                      \
        switch (_s->ndim) {                                                     \
        case 1:                                                                 \
            __rt_sssr_bound_stride_1d(SSR, _s->bound[0], _s->stride[0]);        \
            __rt_sssr_cfg_write_ptr((void *)(base_), SSR, (PTR0) + 0);          \
            break;                                                              \
        case 2:                                                                 \
            __rt_sssr_bound_stride_2d(SSR, _s->bound[0], _s->stride[0],         \
                                           _s->bound[1], _s->stride[1]);        \
            __rt_sssr_cfg_write_ptr((void *)(base_), SSR, (PTR0) + 1);          \
            break;                                                              \
        case 3:                                                                 \
            __rt_sssr_bound_stride_3d(SSR, _s->bound[0], _s->stride[0],         \
                                           _s->bound[1], _s->stride[1],         \
                                           _s->bound[2], _s->stride[2]);        \
            __rt_sssr_cfg_write_ptr((void *)(base_), SSR, (PTR0) + 2);          \
            break;                                                              \
        default:                                                                \
            __rt_sssr_bound_stride_4d(SSR, _s->bound[0], _s->stride[0],         \
                                           _s->bound[1], _s->stride[1],         \
                                           _s->bound[2], _s->stride[2],         \
                                           _s->bound[3], _s->stride[3]);        \
            __rt_sssr_cfg_write_ptr((void *)(base_), SSR, (PTR0) + 3);          \
            break;                                                              \
        }                                                                       \
    } while (0)
