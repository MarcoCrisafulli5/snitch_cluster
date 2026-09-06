// Copyright 2026 ETH Zurich and University of Bologna.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Sparse (CSR) LIF: one flat sweep over the nonzeros, 4 interleaved chains.
//
// A LIF neuron can only spike where its input is nonzero -- between inputs the
// membrane only decays (K1 = 1 - 1/tau < 1), so a sub-threshold membrane stays
// sub-threshold and one that just fired sits at zero. Skipped timesteps still
// have to decay it, so a run of them collapses into one multiply:
//
//   H = V*K1^gap + X*K2,  S = (H >= V_th),  V = H*(1 - S)
//
// Compare-free Heaviside (SIMD compares break frep, see snitch-platform.md):
//   D = H - V_th
//   S = max(+sign(D), 0)       1 when D >= 0, else 0
//   M = max(-sign(D), 0)       the complement (1 - S)
// IEEE: H - V_th = +0.0 when equal (sign bit clear), so exact equality fires.
//
// Two data-format choices remove the per-neuron loop, which at 3% density is
// pure overhead (0.5 nonzeros per row). Both are free for whoever emits the CSR:
//
//   x_gaps[i]   index array as deltas, so the body never needs the row start
//   leak[0]     = 0.0 instead of K1^0, used as the gap of a row's first entry.
//               H = V*0 + X*K2 is then correct whatever V holds, so the membrane
//               resets itself and rows need no boundary handling at all.
//
// What remains is a single V -> H -> V chain, 5 FP ops per nonzero, which is the
// limit rather than the instruction count. So the core's slice is cut into
// UNROLL equal pieces interleaved instruction by instruction (as sla/lif does
// across neurons), with a 2D SSR supplying the interleaved order.
//
// Equal pieces cut mid-row, so each chain but the first starts with V = 0
// instead of its inherited membrane. Only its *first* row is affected -- the
// next gap-0 marker resets V regardless -- so lif_csr_update_ssr() recomputes
// those UNROLL-1 rows scalar afterwards.
//
// Both kernels share the signature
//   (x_vals, x_gaps, leak, x_leak, s_vals, lo, hi)
// so main.c's call site is unconditional. Only lif_csr_update_ssr() reads or
// writes x_leak; the plain-C reference indexes leak[] directly and ignores it.
//
// Cycles on worker 0, 384 neurons x 16 timesteps, 3.12% dense, 8 workers:
// 1603 nested-loop C (the original, since removed), 876 flat C
// (lif_csr_update_c), 552 this -- the last two re-measured 2026-09-06.
// At 4096 neurons: 8249 flat C vs 2874. Marginal cost is ~11 cycles/nonzero;
// below a few hundred nonzeros per core the SSR setup dominates. For scale,
// dense sla/lif at the same shape and dtype (fp64) is 6701, so the sparse
// kernel is 12.1x up on a 32x reduction in elements visited.

#pragma once

#include <stdint.h>
#include "runtime.h"

// Register budget for the 4-chain kernel:
// ft0  leak stream (SSR0)   ft3 ONES   fs0-fs3   V, membrane
// ft1  X stream    (SSR1)   ft4 ZERO   fs4-fs7   H, charged membrane
// ft2  S stream    (SSR2)   ft5 K2     fs8-fs11  D, H - V_th then sign(D)
//                           ft6 VTH    fa0-fa3   M, reset mask (1 - S)
//
// Instructions are interleaved by row across the 4 chains so consecutive
// instructions are independent and the dependency distance is UNROLL. Row order
// also fixes the order the streams are popped in and must match the 2D geometry
// configured in lif_csr_chains().

// One scalar nonzero, for the tail, the chain-boundary fixup and the plain-C
// kernel. __builtin_fma is required, not an optimisation: it has to match the
// fmadd.d the assembly issues, and datagen.py rounds the golden the same way.
// Returns the new membrane and writes the spike through s_out.
static inline double lif_csr_step(
    double const   v,
    double const   l,
    double const   x,
    double * const s_out
) {
    double const h = __builtin_fma(v, l, x * LIF_K2);
    double const s = (h >= LIF_VTH) ? 1.0 : 0.0;
    *s_out = s;
    return h * (1.0 - s);
}

// First row start at or after nonzero i. Rows average 1.3 entries, so this is a
// couple of iterations; the binary search over x_ptrs it replaces was nine
// dependent TCDM loads deep and cost ~460 of the kernel's then 1152 cycles.
// Cores must split on whole rows -- sharing a row means sharing a membrane.
static inline uint32_t lif_csr_row_start(
    const uint8_t * const gaps,
    uint32_t              i,
    uint32_t const        nnz
) {
    while (i < nnz && gaps[i]) ++i;
    return i;
}

// x_leak[i] = leak[gaps[i]] for n nonzeros. Materialised because the main loop
// reads it through a 2D stream and SSR indirection is 1D only (in indirect mode
// the dims field selects intersection instead, snitch_ssr_addr_gen.sv).
//
// Under 2 cycles/nonzero, against 6 for the same gather in C. Three gotchas:
//   - shift 0, not 3: the indirector already scales by the 8-byte data width
//     (mem_pointer_o, snitch_ssr_indirector.sv)
//   - `gaps` need not be word-aligned; the low bits of RPTR_INDIR are taken as
//     a byte offset into the first index word (first_idx_byteoffs)
//   - `leak` must be this core's private copy. One shared table costs ~5
//     cycles/nonzero here: most gaps are 0, so all 8 cores hit one TCDM bank.
static inline void lif_csr_expand(
    const double * const  leak,
    const uint8_t * const gaps,
    double * const        x_leak,
    uint32_t const        n
) {
    if (!n) return;

    __rt_sssr_cfg_write(0, 0, __RT_SSSR_REG_REPEAT);
    __rt_sssr_cfg_write(0, 1, __RT_SSSR_REG_REPEAT);
    __rt_sssr_cfg_write(__RT_SSSR_IDX_CFG(__RT_SSSR_IDXSIZE_U8, 0, 0), 0,
                        __RT_SSSR_REG_IDX_CFG);
    __rt_sssr_cfg_write(n - 1, 0, __RT_SSSR_REG_BOUND_0);
    __rt_sssr_bound_stride_1d(1, n, 8);
    __rt_sssr_cfg_write_ptr((void *)leak, 0, __RT_SSSR_REG_IDX_BASE);
    __rt_sssr_cfg_write_ptr((void *)gaps, 0, __RT_SSSR_REG_RPTR_INDIR);
    __rt_sssr_cfg_write_ptr(x_leak,       1, __RT_SSSR_REG_WPTR_0);

    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        "frep.o  %[nm1], 1, 0, 0  \n"
        "fsgnj.d ft1, ft0, ft0    \n"   // gathered leak -> output stream
        :: [nm1]"r"(n - 1) : "memory"
    );
    __rt_sssr_wait_done(1);
    __RT_SSSR_BLOCK_END
}

// UNROLL interleaved chains of `len` nonzeros over the block at the given
// pointers. Returns the last chain's final membrane: chain UNROLL-1 ends exactly
// where the scalar tail begins, so the tail continues from it.
// `len` must be nonzero.
static inline double lif_csr_chains(
    const double * const x_leak,
    const double * const x_vals,
    double * const       s_vals,
    uint32_t const       len
) {
    uint32_t steps = len;
    double   v_last;

    // dim0 = chain (len*8 apart), dim1 = position. Chain is the fast axis
    // because each instruction row steps chain 0..3 before advancing.
    // Configured per SSR despite identical geometry: the broadcast index 31 was
    // measured 11 cycles slower, so it costs ~1 cycle per SSR it reaches.
    __rt_sssr_cfg_write(0, 0, __RT_SSSR_REG_REPEAT);
    __rt_sssr_cfg_write(0, 1, __RT_SSSR_REG_REPEAT);
    __rt_sssr_cfg_write(0, 2, __RT_SSSR_REG_REPEAT);
    __rt_sssr_bound_stride_2d(0, UNROLL, len * 8, len, 8);
    __rt_sssr_bound_stride_2d(1, UNROLL, len * 8, len, 8);
    __rt_sssr_bound_stride_2d(2, UNROLL, len * 8, len, 8);
    __rt_sssr_cfg_write_ptr((void *)x_leak, 0, __RT_SSSR_REG_RPTR_1);
    __rt_sssr_cfg_write_ptr((void *)x_vals, 1, __RT_SSSR_REG_RPTR_1);
    __rt_sssr_cfg_write_ptr(s_vals,         2, __RT_SSSR_REG_WPTR_1);

    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        // ---- constants and the four membranes ----
        "fmv.d     ft3, %[one]          \n"     // ONES
        "fmv.d     ft4, %[zero]         \n"     // ZERO
        "fmv.d     ft5, %[k2]           \n"     // K2
        "fmv.d     ft6, %[vth]          \n"     // V_th
        "fmv.d     fs0, ft4             \n"     // V0 = 0
        "fmv.d     fs1, ft4             \n"     // V1 = 0
        "fmv.d     fs2, ft4             \n"     // V2 = 0
        "fmv.d     fs3, ft4             \n"     // V3 = 0

        // ---- nonzero loop: 8 rows x 4 chains ----
        // X*K2 first: independent of V, so the fmadd is the chain's only wait.
    "1:  fmul.d    fs4, ft1, ft5        \n"     // H = X*K2          (pops SSR1)
        "fmul.d    fs5, ft1, ft5        \n"
        "fmul.d    fs6, ft1, ft5        \n"
        "fmul.d    fs7, ft1, ft5        \n"
        "fmadd.d   fs4, fs0, ft0, fs4   \n"     // H += V*leak[gap]  (pops SSR0)
        "fmadd.d   fs5, fs1, ft0, fs5   \n"
        "fmadd.d   fs6, fs2, ft0, fs6   \n"
        "fmadd.d   fs7, fs3, ft0, fs7   \n"
        "fsub.d    fs8,  fs4, ft6       \n"     // D = H - V_th
        "fsub.d    fs9,  fs5, ft6       \n"
        "fsub.d    fs10, fs6, ft6       \n"
        "fsub.d    fs11, fs7, ft6       \n"
        "fsgnjn.d  fa0, ft3, fs8        \n"     // M = -sign(D)
        "fsgnjn.d  fa1, ft3, fs9        \n"
        "fsgnjn.d  fa2, ft3, fs10       \n"
        "fsgnjn.d  fa3, ft3, fs11       \n"
        "fsgnj.d   fs8,  ft3, fs8       \n"     // D = +sign(D)
        "fsgnj.d   fs9,  ft3, fs9       \n"
        "fsgnj.d   fs10, ft3, fs10      \n"
        "fsgnj.d   fs11, ft3, fs11      \n"
        "fmax.d    ft2, fs8,  ft4       \n"     // S = max(+sign,0) (pushes SSR2)
        "fmax.d    ft2, fs9,  ft4       \n"
        "fmax.d    ft2, fs10, ft4       \n"
        "fmax.d    ft2, fs11, ft4       \n"
        "fmax.d    fa0, fa0, ft4        \n"     // M = 1 - S
        "fmax.d    fa1, fa1, ft4        \n"
        "fmax.d    fa2, fa2, ft4        \n"
        "fmax.d    fa3, fa3, ft4        \n"
        "fmul.d    fs0, fs4, fa0        \n"     // V = H*M   (hard reset)
        "fmul.d    fs1, fs5, fa1        \n"
        "fmul.d    fs2, fs6, fa2        \n"
        "fmul.d    fs3, fs7, fa3        \n"
        "addi      %[steps], %[steps], -1 \n"
        "bnez      %[steps], 1b         \n"

        "fmv.d     %[vlast], fs3        \n"
        :   [steps]"+&r"(steps), [vlast]"=&f"(v_last)
        :   [one]"f"(1.0), [zero]"f"(0.0),
            [k2]"f"((double)LIF_K2), [vth]"f"((double)LIF_VTH)
        :   "memory",
            "ft3", "ft4", "ft5", "ft6",
            "fs0", "fs1", "fs2",  "fs3",  "fs4", "fs5", "fs6", "fs7",
            "fs8", "fs9", "fs10", "fs11",
            "fa0", "fa1", "fa2",  "fa3"
    );
    __rt_sssr_wait_done(2);          // drain before the SSRs are torn down
    __RT_SSSR_BLOCK_END

    return v_last;
}

// SSR + assembly kernel over nonzeros [lo, hi), which must start and end on row
// boundaries. Expands this slice's leak factors into x_leak first; that gather
// is part of the kernel's cost and is timed with it.
static inline void lif_csr_update_ssr(
    const double * const  x_vals,
    const uint8_t * const x_gaps,
    const double * const  leak,
    double * const        x_leak,
    double * const        s_vals,
    uint32_t const        lo,
    uint32_t const        hi
) {
    lif_csr_expand(leak, x_gaps + lo, x_leak + lo, hi - lo);

    uint32_t const n   = hi - lo;
    uint32_t const len = n / UNROLL;
    double         v   = 0.0;
    uint32_t       i   = lo;

    if (len) {
        v = lif_csr_chains(x_leak + lo, x_vals + lo, s_vals + lo, len);
        i = lo + len * UNROLL;
    }

    // Tail: < UNROLL nonzeros, continuing the last chain's membrane.
    for (; i < hi; ++i)
        v = lif_csr_step(v, x_leak[i], x_vals[i], &s_vals[i]);

    if (!len) return;

    // Recompute the row each chain started in the middle of. Bracketed by
    // walking out to the nearest gap-0 markers, a couple of iterations either
    // way. Starts from V = 0 with no special case: the row's first entry has
    // gap 0, so its leak factor is 0 and whatever V holds is multiplied away.
    //
    // Must run after the tail -- a row straddling the last cut reaches into it.
    // Sentinel is `hi`, not `lo`: lo is itself a row start, and a row long
    // enough to span the whole first chain does need fixing at the first cut.
    uint32_t done = hi;
    for (uint32_t k = 1; k < UNROLL; ++k) {
        uint32_t const cut = lo + k * len;
        uint32_t       beg = cut;
        while (beg > lo && x_gaps[beg]) --beg;
        if (beg == cut || beg == done) continue;   // cut fell on a row start
        uint32_t end = cut + 1;
        while (end < hi && x_gaps[end]) ++end;
        double vr = 0.0;
        for (uint32_t j = beg; j < end; ++j)
            vr = lif_csr_step(vr, x_leak[j], x_vals[j], &s_vals[j]);
        done = beg;
    }
}

// Plain-C reference, and the number the assembly is quoted against. Already the
// flat formulation -- the gap encoding and leak[0] marker are independent of the
// assembly -- so the comparison isolates streaming and interleaving.
// Indexes leak[] directly, so x_leak is unused; the argument is present only to
// keep the signature shared with lif_csr_update_ssr().
static inline void lif_csr_update_c(
    const double * const  x_vals,
    const uint8_t * const x_gaps,
    const double * const  leak,
    double * const        x_leak,
    double * const        s_vals,
    uint32_t const        lo,
    uint32_t const        hi
) {
    (void)x_leak;                               // gather is folded into the loop

    double v = 0.0;
    for (uint32_t i = lo; i < hi; ++i)
        v = lif_csr_step(v, leak[x_gaps[i]], x_vals[i], &s_vals[i]);
}

// Drop the non-firing entries: the compacted spike CSR a downstream sparse
// kernel can consume directly. Single-threaded -- the output offsets are a
// running total across rows, so parallelising needs a prefix sum.
static inline uint32_t lif_csr_compact(
    const double * const   s_vals,
    const uint16_t * const x_idcs,
    const uint32_t * const x_ptrs,
    uint16_t * const       out_idcs,
    uint32_t * const       out_ptrs,
    uint32_t const         neurons
) {
    uint32_t out = 0;
    out_ptrs[0] = 0;
    for (uint32_t n = 0; n < neurons; ++n) {
        for (uint32_t i = x_ptrs[n]; i < x_ptrs[n + 1]; ++i)
            if (s_vals[i] != 0.0) out_idcs[out++] = x_idcs[i];
        out_ptrs[n + 1] = out;
    }
    return out;
}
