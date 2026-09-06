// Copyright 2026 ETH Zurich and University of Bologna.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Leaky Integrate-and-Fire neuron update, SIMD and SSR-streamed.
//
// Per neuron, per timestep (SpikingJelly LIFNode, hard reset to 0):
//     H = V*K1 + X*K2
//     S = (H >= V_th) ? 1 : 0
//     V = H * (1 - S)
//
// Compare-free Heaviside (SIMD compares break frep, see snitch-platform.md):
//     D = H - V_th
//     S = max(+sign(D), 0)       1 when D >= 0, else 0
//     M = max(-sign(D), 0)       the complement (1 - S)
// IEEE: H - V_th = +0.0 when equal (sign bit clear), so exact equality fires.
//
// All seven variants share the signature (x, s, words, k). Only the two
// `packed` kernels read k; the rest splat constants in-body and ignore it.
//
// Register budget (4-chain kernels):
// ft0  X (SSR0)     ft3 ONES   fs0-fs3 V    fs4-fs7 H
// ft1  S (SSR1)     ft4 ZEROS  fs8-fs11 D   fa0-fa3 M
// ft2  (reserved)   ft5 K1  ft6 K2  ft7 VTH
//
// Instructions interleaved by row across 4 chains so consecutive instructions
// are independent and FPU latency is covered. Row order matches stream order.
//
// 3D SSR stream (same for input and output, all dtypes):
//   dim0: chain within block     UNROLL words, 8 B stride
//   dim1: timestep               WORDS words stride
//   dim2: block                  UNROLL words stride

#pragma once

#include <stdint.h>
#include "runtime.h"

// ---------------------------------------------------------------------------
//  4x __fp16, 4 interleaved chains
// ---------------------------------------------------------------------------
// vfcpk*.h.s takes single-precision sources, hence the float constants.
static inline void lif_update_fp16x4(
    const double * const x,
    double * const       s,
    uint32_t const       words,
    const double * const k
) {
    uint32_t const nblocks = words / 4;         // 4 chains per block
    if (!nblocks) return;
    uint32_t blk = nblocks;
    (void)k;                                    // constants are splat in-body

    __rt_sssr_cfg_write(0, 0, __RT_SSSR_REG_REPEAT);
    __rt_sssr_cfg_write(0, 1, __RT_SSSR_REG_REPEAT);
    __rt_sssr_bound_stride_3d(0, UNROLL, 8, TIMESTEPS, WORDS * 8, nblocks, UNROLL * 8);
    __rt_sssr_bound_stride_3d(1, UNROLL, 8, TIMESTEPS, WORDS * 8, nblocks, UNROLL * 8);
    __rt_sssr_cfg_write_ptr((void *)x, 0, __RT_SSSR_REG_RPTR_2);
    __rt_sssr_cfg_write_ptr(s,         1, __RT_SSSR_REG_WPTR_2);

    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        // ---- constants, packed once for the whole call ----
        "vfcpka.h.s ft3, %[one], %[one]     \n"     // ONES
        "vfcpkb.h.s ft3, %[one], %[one]     \n"
        "vfcpka.h.s ft4, %[zero], %[zero]   \n"     // ZEROS
        "vfcpkb.h.s ft4, %[zero], %[zero]   \n"
        "vfcpka.h.s ft5, %[k1], %[k1]       \n"     // K1
        "vfcpkb.h.s ft5, %[k1], %[k1]       \n"
        "vfcpka.h.s ft6, %[k2], %[k2]       \n"     // K2
        "vfcpkb.h.s ft6, %[k2], %[k2]       \n"
        "vfcpka.h.s ft7, %[vth], %[vth]     \n"     // V_th
        "vfcpkb.h.s ft7, %[vth], %[vth]     \n"

        // ---- block loop: reset the four membranes ----
    "1:  fmv.d     ft8, ft4             \n"     // scratch copy of the zero word
        "fmv.d     fs0, ft4             \n"     // V0 = 0
        "fmv.d     fs1, ft4             \n"     // V1 = 0
        "fmv.d     fs2, ft4             \n"     // V2 = 0
        "fmv.d     fs3, ft4             \n"     // V3 = 0
        "mv        t1, %[nsteps]        \n"

        // ---- timestep loop: 8 rows x 4 chains ----
    "2:  vfmul.h   fs4, fs0, ft5        \n"     // H = V*K1
        "vfmul.h   fs5, fs1, ft5        \n"
        "vfmul.h   fs6, fs2, ft5        \n"
        "vfmul.h   fs7, fs3, ft5        \n"
        "vfmac.h   fs4, ft0, ft6        \n"     // H += X*K2   (pops SSR0)
        "vfmac.h   fs5, ft0, ft6        \n"
        "vfmac.h   fs6, ft0, ft6        \n"
        "vfmac.h   fs7, ft0, ft6        \n"
        "vfsub.h   fs8,  fs4, ft7       \n"     // D = H - V_th
        "vfsub.h   fs9,  fs5, ft7       \n"
        "vfsub.h   fs10, fs6, ft7       \n"
        "vfsub.h   fs11, fs7, ft7       \n"
        "vfsgnjn.h fa0, ft3, fs8        \n"     // M = -sign(D)
        "vfsgnjn.h fa1, ft3, fs9        \n"
        "vfsgnjn.h fa2, ft3, fs10       \n"
        "vfsgnjn.h fa3, ft3, fs11       \n"
        "vfsgnj.h  fs8,  ft3, fs8       \n"     // D = +sign(D)
        "vfsgnj.h  fs9,  ft3, fs9       \n"
        "vfsgnj.h  fs10, ft3, fs10      \n"
        "vfsgnj.h  fs11, ft3, fs11      \n"
        "vfmax.h   ft1, fs8,  ft4       \n"     // S = max(+sign,0)  (pushes SSR1)
        "vfmax.h   ft1, fs9,  ft4       \n"
        "vfmax.h   ft1, fs10, ft4       \n"
        "vfmax.h   ft1, fs11, ft4       \n"
        "vfmax.h   fa0, fa0, ft4        \n"     // M = 1 - S
        "vfmax.h   fa1, fa1, ft4        \n"
        "vfmax.h   fa2, fa2, ft4        \n"
        "vfmax.h   fa3, fa3, ft4        \n"
        "vfmul.h   fs0, fs4, fa0        \n"     // V = H*M   (hard reset)
        "vfmul.h   fs1, fs5, fa1        \n"
        "vfmul.h   fs2, fs6, fa2        \n"
        "vfmul.h   fs3, fs7, fa3        \n"
        "addi      t1, t1, -1           \n"
        "bnez      t1, 2b               \n"

        "addi      %[nblk], %[nblk], -1 \n"
        "bnez      %[nblk], 1b          \n"
        :   [nblk]"+&r"(blk)
        :   [nsteps]"r"(TIMESTEPS),
            [one]"f"((float)1.0),   [zero]"f"((float)0.0),
            [k1]"f"((float)LIF_K1), [k2]"f"((float)LIF_K2),
            [vth]"f"((float)LIF_VTH)
        :   "memory", "t1",
            "ft3", "ft4", "ft5", "ft6", "ft7", "ft8",
            "fs0", "fs1", "fs2",  "fs3",  "fs4", "fs5", "fs6", "fs7",
            "fs8", "fs9", "fs10", "fs11",
            "fa0", "fa1", "fa2",  "fa3"
    );
    __rt_sssr_wait_done(1);         // drain before the SSRs are torn down
    __RT_SSSR_BLOCK_END
}

// ---------------------------------------------------------------------------
//  2x float, 4 interleaved chains
// ---------------------------------------------------------------------------
// Same body with .s suffix; vfcpka.s.s fills a whole word (one instruction).
static inline void lif_update_fp32x2(
    const double * const x,
    double * const       s,
    uint32_t const       words,
    const double * const k
) {
    uint32_t const nblocks = words / 4;         // 4 chains per block
    if (!nblocks) return;
    uint32_t blk = nblocks;
    (void)k;                                    // constants are splat in-body

    __rt_sssr_cfg_write(0, 0, __RT_SSSR_REG_REPEAT);
    __rt_sssr_cfg_write(0, 1, __RT_SSSR_REG_REPEAT);
    __rt_sssr_bound_stride_3d(0, UNROLL, 8, TIMESTEPS, WORDS * 8, nblocks, UNROLL * 8);
    __rt_sssr_bound_stride_3d(1, UNROLL, 8, TIMESTEPS, WORDS * 8, nblocks, UNROLL * 8);
    __rt_sssr_cfg_write_ptr((void *)x, 0, __RT_SSSR_REG_RPTR_2);
    __rt_sssr_cfg_write_ptr(s,         1, __RT_SSSR_REG_WPTR_2);

    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        // ---- constants, packed once for the whole call ----
        "vfcpka.s.s ft3, %[one], %[one]     \n"     // ONES
        "vfcpka.s.s ft4, %[zero], %[zero]   \n"     // ZEROS
        "vfcpka.s.s ft5, %[k1], %[k1]       \n"     // K1
        "vfcpka.s.s ft6, %[k2], %[k2]       \n"     // K2
        "vfcpka.s.s ft7, %[vth], %[vth]     \n"     // V_th

        // ---- block loop: reset the four membranes ----
    "1:  fmv.d     ft8, ft4             \n"     // scratch copy of the zero word
        "fmv.d     fs0, ft4             \n"     // V0 = 0
        "fmv.d     fs1, ft4             \n"     // V1 = 0
        "fmv.d     fs2, ft4             \n"     // V2 = 0
        "fmv.d     fs3, ft4             \n"     // V3 = 0
        "mv        t1, %[nsteps]        \n"

        // ---- timestep loop: 8 rows x 4 chains ----
    "2:  vfmul.s   fs4, fs0, ft5        \n"     // H = V*K1
        "vfmul.s   fs5, fs1, ft5        \n"
        "vfmul.s   fs6, fs2, ft5        \n"
        "vfmul.s   fs7, fs3, ft5        \n"
        "vfmac.s   fs4, ft0, ft6        \n"     // H += X*K2   (pops SSR0)
        "vfmac.s   fs5, ft0, ft6        \n"
        "vfmac.s   fs6, ft0, ft6        \n"
        "vfmac.s   fs7, ft0, ft6        \n"
        "vfsub.s   fs8,  fs4, ft7       \n"     // D = H - V_th
        "vfsub.s   fs9,  fs5, ft7       \n"
        "vfsub.s   fs10, fs6, ft7       \n"
        "vfsub.s   fs11, fs7, ft7       \n"
        "vfsgnjn.s fa0, ft3, fs8        \n"     // M = -sign(D)
        "vfsgnjn.s fa1, ft3, fs9        \n"
        "vfsgnjn.s fa2, ft3, fs10       \n"
        "vfsgnjn.s fa3, ft3, fs11       \n"
        "vfsgnj.s  fs8,  ft3, fs8       \n"     // D = +sign(D)
        "vfsgnj.s  fs9,  ft3, fs9       \n"
        "vfsgnj.s  fs10, ft3, fs10      \n"
        "vfsgnj.s  fs11, ft3, fs11      \n"
        "vfmax.s   ft1, fs8,  ft4       \n"     // S = max(+sign,0)  (pushes SSR1)
        "vfmax.s   ft1, fs9,  ft4       \n"
        "vfmax.s   ft1, fs10, ft4       \n"
        "vfmax.s   ft1, fs11, ft4       \n"
        "vfmax.s   fa0, fa0, ft4        \n"     // M = 1 - S
        "vfmax.s   fa1, fa1, ft4        \n"
        "vfmax.s   fa2, fa2, ft4        \n"
        "vfmax.s   fa3, fa3, ft4        \n"
        "vfmul.s   fs0, fs4, fa0        \n"     // V = H*M   (hard reset)
        "vfmul.s   fs1, fs5, fa1        \n"
        "vfmul.s   fs2, fs6, fa2        \n"
        "vfmul.s   fs3, fs7, fa3        \n"
        "addi      t1, t1, -1           \n"
        "bnez      t1, 2b               \n"

        "addi      %[nblk], %[nblk], -1 \n"
        "bnez      %[nblk], 1b          \n"
        :   [nblk]"+&r"(blk)
        :   [nsteps]"r"(TIMESTEPS),
            [one]"f"((float)1.0),   [zero]"f"((float)0.0),
            [k1]"f"((float)LIF_K1), [k2]"f"((float)LIF_K2),
            [vth]"f"((float)LIF_VTH)
        :   "memory", "t1",
            "ft3", "ft4", "ft5", "ft6", "ft7", "ft8",
            "fs0", "fs1", "fs2",  "fs3",  "fs4", "fs5", "fs6", "fs7",
            "fs8", "fs9", "fs10", "fs11",
            "fa0", "fa1", "fa2",  "fa3"
    );
    __rt_sssr_wait_done(1);
    __RT_SSSR_BLOCK_END
}

// ---------------------------------------------------------------------------
//  scalar double, 4 interleaved chains
// ---------------------------------------------------------------------------
// Control for the interleave effect: same width as lif_update_scalar, 4 chains
// instead of 1. fmv.d for constants (copies all 64 bits), fmadd.d in place of
// the SIMD vfmac (no fmac.d exists).
static inline void lif_update_fp64(
    const double * const x,
    double * const       s,
    uint32_t const       words,
    const double * const k
) {
    uint32_t const nblocks = words / 4;         // 4 chains per block
    if (!nblocks) return;
    uint32_t blk = nblocks;
    (void)k;                                    // constants are splat in-body

    __rt_sssr_cfg_write(0, 0, __RT_SSSR_REG_REPEAT);
    __rt_sssr_cfg_write(0, 1, __RT_SSSR_REG_REPEAT);
    __rt_sssr_bound_stride_3d(0, UNROLL, 8, TIMESTEPS, WORDS * 8, nblocks, UNROLL * 8);
    __rt_sssr_bound_stride_3d(1, UNROLL, 8, TIMESTEPS, WORDS * 8, nblocks, UNROLL * 8);
    __rt_sssr_cfg_write_ptr((void *)x, 0, __RT_SSSR_REG_RPTR_2);
    __rt_sssr_cfg_write_ptr(s,         1, __RT_SSSR_REG_WPTR_2);

    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        // ---- constants, one word each ----
        "fmv.d     ft3, %[one]          \n"     // ONES
        "fmv.d     ft4, %[zero]         \n"     // ZEROS
        "fmv.d     ft5, %[k1]           \n"     // K1
        "fmv.d     ft6, %[k2]           \n"     // K2
        "fmv.d     ft7, %[vth]          \n"     // V_th

        // ---- block loop: reset the four membranes ----
    "1:  fmv.d     ft8, ft4             \n"     // scratch copy of the zero word
        "fmv.d     fs0, ft4             \n"     // V0 = 0
        "fmv.d     fs1, ft4             \n"     // V1 = 0
        "fmv.d     fs2, ft4             \n"     // V2 = 0
        "fmv.d     fs3, ft4             \n"     // V3 = 0
        "mv        t1, %[nsteps]        \n"

        // ---- timestep loop: 8 rows x 4 chains ----
    "2:  fmul.d    fs4, fs0, ft5        \n"     // H = V*K1
        "fmul.d    fs5, fs1, ft5        \n"
        "fmul.d    fs6, fs2, ft5        \n"
        "fmul.d    fs7, fs3, ft5        \n"
        "fmadd.d   fs4, ft0, ft6, fs4   \n"     // H += X*K2   (pops SSR0)
        "fmadd.d   fs5, ft0, ft6, fs5   \n"
        "fmadd.d   fs6, ft0, ft6, fs6   \n"
        "fmadd.d   fs7, ft0, ft6, fs7   \n"
        "fsub.d    fs8,  fs4, ft7       \n"     // D = H - V_th
        "fsub.d    fs9,  fs5, ft7       \n"
        "fsub.d    fs10, fs6, ft7       \n"
        "fsub.d    fs11, fs7, ft7       \n"
        "fsgnjn.d  fa0, ft3, fs8        \n"     // M = -sign(D)
        "fsgnjn.d  fa1, ft3, fs9        \n"
        "fsgnjn.d  fa2, ft3, fs10       \n"
        "fsgnjn.d  fa3, ft3, fs11       \n"
        "fsgnj.d   fs8,  ft3, fs8       \n"     // D = +sign(D)
        "fsgnj.d   fs9,  ft3, fs9       \n"
        "fsgnj.d   fs10, ft3, fs10      \n"
        "fsgnj.d   fs11, ft3, fs11      \n"
        "fmax.d    ft1, fs8,  ft4       \n"     // S = max(+sign,0)  (pushes SSR1)
        "fmax.d    ft1, fs9,  ft4       \n"
        "fmax.d    ft1, fs10, ft4       \n"
        "fmax.d    ft1, fs11, ft4       \n"
        "fmax.d    fa0, fa0, ft4        \n"     // M = 1 - S
        "fmax.d    fa1, fa1, ft4        \n"
        "fmax.d    fa2, fa2, ft4        \n"
        "fmax.d    fa3, fa3, ft4        \n"
        "fmul.d    fs0, fs4, fa0        \n"     // V = H*M   (hard reset)
        "fmul.d    fs1, fs5, fa1        \n"
        "fmul.d    fs2, fs6, fa2        \n"
        "fmul.d    fs3, fs7, fa3        \n"
        "addi      t1, t1, -1           \n"
        "bnez      t1, 2b               \n"

        "addi      %[nblk], %[nblk], -1 \n"
        "bnez      %[nblk], 1b          \n"
        :   [nblk]"+&r"(blk)
        :   [nsteps]"r"(TIMESTEPS),
            [one]"f"((double)1.0),   [zero]"f"((double)0.0),
            [k1]"f"((double)LIF_K1), [k2]"f"((double)LIF_K2),
            [vth]"f"((double)LIF_VTH)
        :   "memory", "t1",
            "ft3", "ft4", "ft5", "ft6", "ft7", "ft8",
            "fs0", "fs1", "fs2",  "fs3",  "fs4", "fs5", "fs6", "fs7",
            "fs8", "fs9", "fs10", "fs11",
            "fa0", "fa1", "fa2",  "fa3"
    );
    __rt_sssr_wait_done(1);
    __RT_SSSR_BLOCK_END
}

// ---------------------------------------------------------------------------
//  scalar double, 1 chain, frep'd
// ---------------------------------------------------------------------------
// fp64 only, one neuron at a time, frep repeats the 8-instruction body
// TIMESTEPS times. The V->V dependency stalls because there is only one chain,
// which is what the 4-chain kernels above remove.
// 2D stream (timestep fastest, then neuron): RPTR_1/WPTR_1.
static inline void lif_update_scalar(
    const double * const x,
    double * const       s,
    uint32_t const       words,
    const double * const k
) {
    if (!words) return;
    uint32_t n = words;
    (void)k;                                    // constants are splat in-body

    __rt_sssr_cfg_write(0, 0, __RT_SSSR_REG_REPEAT);
    __rt_sssr_cfg_write(0, 1, __RT_SSSR_REG_REPEAT);
    __rt_sssr_bound_stride_2d(0, TIMESTEPS, WORDS * 8, words, 8);
    __rt_sssr_bound_stride_2d(1, TIMESTEPS, WORDS * 8, words, 8);
    __rt_sssr_cfg_write_ptr((void *)x, 0, __RT_SSSR_REG_RPTR_1);
    __rt_sssr_cfg_write_ptr(s,         1, __RT_SSSR_REG_WPTR_1);

    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        // ---- constants, one word each ----
        "fmv.d     ft3, %[one]          \n"     // ONES
        "fmv.d     ft4, %[zero]         \n"     // ZEROS
        "fmv.d     ft5, %[k1]           \n"     // K1
        "fmv.d     ft6, %[k2]           \n"     // K2
        "fmv.d     ft7, %[vth]          \n"     // V_th

        // ---- neuron loop ----
    "1:  fmv.d     ft9, ft4             \n"     // V = 0 for this neuron
        "frep.o    %[tm1], 8, 0, 0      \n"     // the 8 below, TIMESTEPS times
        "fmul.d    ft8,  ft9, ft5       \n"     // H = V*K1
        "fmadd.d   ft8,  ft0, ft6, ft8  \n"     // H = X*K2 + H      (pops SSR0)
        "fsub.d    ft10, ft8, ft7       \n"     // D = H - V_th
        "fsgnjn.d  ft11, ft3, ft10      \n"     // M = -sign(D)
        "fsgnj.d   ft10, ft3, ft10      \n"     // D = +sign(D)
        "fmax.d    ft1,  ft10, ft4      \n"     // S = max(sign,0)  (pushes SSR1)
        "fmax.d    ft11, ft11, ft4      \n"     // M = 1 - S
        "fmul.d    ft9,  ft8, ft11      \n"     // V = H*M   (hard reset)
        "addi      %[n], %[n], -1       \n"
        "bnez      %[n], 1b             \n"
        :   [n]"+&r"(n)
        :   [tm1]"r"(TIMESTEPS - 1),
            [one]"f"((double)1.0),   [zero]"f"((double)0.0),
            [k1]"f"((double)LIF_K1), [k2]"f"((double)LIF_K2),
            [vth]"f"((double)LIF_VTH)
        :   "memory",
            "ft3", "ft4", "ft5", "ft6", "ft7", "ft8", "ft9", "ft10", "ft11"
    );
    __rt_sssr_wait_done(1);
    __RT_SSSR_BLOCK_END
}

// ===========================================================================
//  Pre-packed constants + frep'd timestep loop
// ===========================================================================
// Constants arrive as fp64 words whose bit pattern is the SIMD word (datagen
// packs them), eliminating the vfcpka/vfcpkb prologue. The timestep loop is
// frep'd: the body is exactly 32 FP instructions, filling the sequencer buffer
// with zero headroom (BufferDepth = 32, max_inst field = 5 bits = 31).
// The block loop stays a branch because it would be 36 instructions with an
// integer mv, both over budget.
//
// k points at this core's private copy of the 5 packed words (replicated per
// worker to avoid TCDM bank conflicts, see snitch-platform.md):
//   k[0] ONES   k[1] ZEROS   k[2] K1   k[3] K2   k[4] V_th

// ---------------------------------------------------------------------------
//  4x __fp16, 4 interleaved chains, pre-packed constants, frep'd timesteps
// ---------------------------------------------------------------------------
static inline void lif_update_packed_fp16x4(
    const double * const x,
    double * const       s,
    uint32_t const       words,
    const double * const k
) {
    uint32_t const nblocks = words / 4;         // 4 chains per block
    if (!nblocks) return;
    uint32_t blk = nblocks;

    __rt_sssr_cfg_write(0, 0, __RT_SSSR_REG_REPEAT);
    __rt_sssr_cfg_write(0, 1, __RT_SSSR_REG_REPEAT);
    __rt_sssr_bound_stride_3d(0, UNROLL, 8, TIMESTEPS, WORDS * 8, nblocks, UNROLL * 8);
    __rt_sssr_bound_stride_3d(1, UNROLL, 8, TIMESTEPS, WORDS * 8, nblocks, UNROLL * 8);
    __rt_sssr_cfg_write_ptr((void *)x, 0, __RT_SSSR_REG_RPTR_2);
    __rt_sssr_cfg_write_ptr(s,         1, __RT_SSSR_REG_WPTR_2);

    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        // ---- constants: already packed, one load each ----
        "fld       ft3, 0(%[k])         \n"     // ONES
        "fld       ft4, 8(%[k])         \n"     // ZEROS
        "fld       ft5, 16(%[k])        \n"     // K1
        "fld       ft6, 24(%[k])        \n"     // K2
        "fld       ft7, 32(%[k])        \n"     // V_th

        // ---- block loop: reset the four membranes ----
    "1:  fmv.d     fs0, ft4             \n"     // V0 = 0
        "fmv.d     fs1, ft4             \n"     // V1 = 0
        "fmv.d     fs2, ft4             \n"     // V2 = 0
        "fmv.d     fs3, ft4             \n"     // V3 = 0

        // ---- timestep loop: 8 rows x 4 chains, replayed by the sequencer ----
        "frep.o    %[tm1], 32, 0, 0     \n"     // the 32 below, TIMESTEPS times
        "vfmul.h   fs4, fs0, ft5        \n"     // H = V*K1
        "vfmul.h   fs5, fs1, ft5        \n"
        "vfmul.h   fs6, fs2, ft5        \n"
        "vfmul.h   fs7, fs3, ft5        \n"
        "vfmac.h   fs4, ft0, ft6        \n"     // H += X*K2   (pops SSR0)
        "vfmac.h   fs5, ft0, ft6        \n"
        "vfmac.h   fs6, ft0, ft6        \n"
        "vfmac.h   fs7, ft0, ft6        \n"
        "vfsub.h   fs8,  fs4, ft7       \n"     // D = H - V_th
        "vfsub.h   fs9,  fs5, ft7       \n"
        "vfsub.h   fs10, fs6, ft7       \n"
        "vfsub.h   fs11, fs7, ft7       \n"
        "vfsgnjn.h fa0, ft3, fs8        \n"     // M = -sign(D)
        "vfsgnjn.h fa1, ft3, fs9        \n"
        "vfsgnjn.h fa2, ft3, fs10       \n"
        "vfsgnjn.h fa3, ft3, fs11       \n"
        "vfsgnj.h  fs8,  ft3, fs8       \n"     // D = +sign(D)
        "vfsgnj.h  fs9,  ft3, fs9       \n"
        "vfsgnj.h  fs10, ft3, fs10      \n"
        "vfsgnj.h  fs11, ft3, fs11      \n"
        "vfmax.h   ft1, fs8,  ft4       \n"     // S = max(+sign,0)  (pushes SSR1)
        "vfmax.h   ft1, fs9,  ft4       \n"
        "vfmax.h   ft1, fs10, ft4       \n"
        "vfmax.h   ft1, fs11, ft4       \n"
        "vfmax.h   fa0, fa0, ft4        \n"     // M = 1 - S
        "vfmax.h   fa1, fa1, ft4        \n"
        "vfmax.h   fa2, fa2, ft4        \n"
        "vfmax.h   fa3, fa3, ft4        \n"
        "vfmul.h   fs0, fs4, fa0        \n"     // V = H*M   (hard reset)
        "vfmul.h   fs1, fs5, fa1        \n"
        "vfmul.h   fs2, fs6, fa2        \n"
        "vfmul.h   fs3, fs7, fa3        \n"

        "addi      %[nblk], %[nblk], -1 \n"
        "bnez      %[nblk], 1b          \n"
        :   [nblk]"+&r"(blk)
        :   [tm1]"r"(TIMESTEPS - 1), [k]"r"(k)
        :   "memory",
            "ft3", "ft4", "ft5", "ft6", "ft7",
            "fs0", "fs1", "fs2",  "fs3",  "fs4", "fs5", "fs6", "fs7",
            "fs8", "fs9", "fs10", "fs11",
            "fa0", "fa1", "fa2",  "fa3"
    );
    __rt_sssr_wait_done(1);         // drain before the SSRs are torn down
    __RT_SSSR_BLOCK_END
}

// ---------------------------------------------------------------------------
//  2x float, 4 interleaved chains, pre-packed constants, frep'd timesteps
// ---------------------------------------------------------------------------
// Same body with .s suffix. Drops a smaller prologue than fp16x4 (5 vs 10
// instructions), so this variant isolates the frep effect from the packing.
static inline void lif_update_packed_fp32x2(
    const double * const x,
    double * const       s,
    uint32_t const       words,
    const double * const k
) {
    uint32_t const nblocks = words / 4;         // 4 chains per block
    if (!nblocks) return;
    uint32_t blk = nblocks;

    __rt_sssr_cfg_write(0, 0, __RT_SSSR_REG_REPEAT);
    __rt_sssr_cfg_write(0, 1, __RT_SSSR_REG_REPEAT);
    __rt_sssr_bound_stride_3d(0, UNROLL, 8, TIMESTEPS, WORDS * 8, nblocks, UNROLL * 8);
    __rt_sssr_bound_stride_3d(1, UNROLL, 8, TIMESTEPS, WORDS * 8, nblocks, UNROLL * 8);
    __rt_sssr_cfg_write_ptr((void *)x, 0, __RT_SSSR_REG_RPTR_2);
    __rt_sssr_cfg_write_ptr(s,         1, __RT_SSSR_REG_WPTR_2);

    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        // ---- constants: already packed, one load each ----
        "fld       ft3, 0(%[k])         \n"     // ONES
        "fld       ft4, 8(%[k])         \n"     // ZEROS
        "fld       ft5, 16(%[k])        \n"     // K1
        "fld       ft6, 24(%[k])        \n"     // K2
        "fld       ft7, 32(%[k])        \n"     // V_th

        // ---- block loop: reset the four membranes ----
    "1:  fmv.d     fs0, ft4             \n"     // V0 = 0
        "fmv.d     fs1, ft4             \n"     // V1 = 0
        "fmv.d     fs2, ft4             \n"     // V2 = 0
        "fmv.d     fs3, ft4             \n"     // V3 = 0

        // ---- timestep loop: 8 rows x 4 chains, replayed by the sequencer ----
        "frep.o    %[tm1], 32, 0, 0     \n"     // the 32 below, TIMESTEPS times
        "vfmul.s   fs4, fs0, ft5        \n"     // H = V*K1
        "vfmul.s   fs5, fs1, ft5        \n"
        "vfmul.s   fs6, fs2, ft5        \n"
        "vfmul.s   fs7, fs3, ft5        \n"
        "vfmac.s   fs4, ft0, ft6        \n"     // H += X*K2   (pops SSR0)
        "vfmac.s   fs5, ft0, ft6        \n"
        "vfmac.s   fs6, ft0, ft6        \n"
        "vfmac.s   fs7, ft0, ft6        \n"
        "vfsub.s   fs8,  fs4, ft7       \n"     // D = H - V_th
        "vfsub.s   fs9,  fs5, ft7       \n"
        "vfsub.s   fs10, fs6, ft7       \n"
        "vfsub.s   fs11, fs7, ft7       \n"
        "vfsgnjn.s fa0, ft3, fs8        \n"     // M = -sign(D)
        "vfsgnjn.s fa1, ft3, fs9        \n"
        "vfsgnjn.s fa2, ft3, fs10       \n"
        "vfsgnjn.s fa3, ft3, fs11       \n"
        "vfsgnj.s  fs8,  ft3, fs8       \n"     // D = +sign(D)
        "vfsgnj.s  fs9,  ft3, fs9       \n"
        "vfsgnj.s  fs10, ft3, fs10      \n"
        "vfsgnj.s  fs11, ft3, fs11      \n"
        "vfmax.s   ft1, fs8,  ft4       \n"     // S = max(+sign,0)  (pushes SSR1)
        "vfmax.s   ft1, fs9,  ft4       \n"
        "vfmax.s   ft1, fs10, ft4       \n"
        "vfmax.s   ft1, fs11, ft4       \n"
        "vfmax.s   fa0, fa0, ft4        \n"     // M = 1 - S
        "vfmax.s   fa1, fa1, ft4        \n"
        "vfmax.s   fa2, fa2, ft4        \n"
        "vfmax.s   fa3, fa3, ft4        \n"
        "vfmul.s   fs0, fs4, fa0        \n"     // V = H*M   (hard reset)
        "vfmul.s   fs1, fs5, fa1        \n"
        "vfmul.s   fs2, fs6, fa2        \n"
        "vfmul.s   fs3, fs7, fa3        \n"

        "addi      %[nblk], %[nblk], -1 \n"
        "bnez      %[nblk], 1b          \n"
        :   [nblk]"+&r"(blk)
        :   [tm1]"r"(TIMESTEPS - 1), [k]"r"(k)
        :   "memory",
            "ft3", "ft4", "ft5", "ft6", "ft7",
            "fs0", "fs1", "fs2",  "fs3",  "fs4", "fs5", "fs6", "fs7",
            "fs8", "fs9", "fs10", "fs11",
            "fa0", "fa1", "fa2",  "fa3"
    );
    __rt_sssr_wait_done(1);
    __RT_SSSR_BLOCK_END
}

// ---------------------------------------------------------------------------
//  Plain C reference (any dtype via LANE_T)
// ---------------------------------------------------------------------------
// Timestep stride is the whole row (NEURONS lanes), not the slice.
static void __attribute__((noinline)) lif_update_c(
    const double * const x,
    double * const       s,
    uint32_t const       words,
    const double * const k
) {
    const LANE_T * const xl = (const LANE_T *)x;
    LANE_T * const       sl = (LANE_T *)s;
    uint32_t const       n  = words * SIMD_COLS;   // lanes this core owns
    (void)k;                                       // constants are literals here

    for (uint32_t i = 0; i < n; ++i) {
        LANE_T v = (LANE_T)0.0;
        for (uint32_t t = 0; t < TIMESTEPS; ++t) {
            LANE_T h  = (LANE_T)(v * (LANE_T)LIF_K1);
            h         = (LANE_T)(h + xl[t * NEURONS + i] * (LANE_T)LIF_K2);
            LANE_T sp = (h >= (LANE_T)LIF_VTH) ? (LANE_T)1.0 : (LANE_T)0.0;
            sl[t * NEURONS + i] = sp;
            v = (LANE_T)(h * (LANE_T)((LANE_T)1.0 - sp));
        }
    }
}
