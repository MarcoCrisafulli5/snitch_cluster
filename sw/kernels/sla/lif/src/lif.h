// Copyright 2026 ETH Zurich and University of Bologna.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Leaky Integrate-and-Fire neuron update, SIMD and SSR-streamed.
//
// Per neuron, per timestep (SpikingJelly LIFNode semantics, hard reset to 0):
//     H = V*K1 + X*K2
//     S = (H >= V_th) ? 1 : 0
//     V = H * (1 - S)
//
// The spike function is deliberately compare-free. The Xfvec comparisons
// (vfge.h and friends) decode with rd_is_fp = 0 -- they write a lane mask to
// the *integer* regfile -- and snitch_sequencer.sv excludes them from FREP:
// "Instructions which explicitly sync between int and float pipeline are not
// supported within an FREP". Using them would forfeit any hope of an frep'd
// inner loop. Instead the sign bit does the work:
//
//     D = H - V_th
//     S = max(+sign(D), 0)   -> 1 when D >= 0, else 0
//     M = max(-sign(D), 0)   -> the complement, i.e. 1 - S
//
// IEEE gives H - V_th = +0.0 with a clear sign bit when H == V_th, so a
// membrane resting exactly on the threshold fires. That matches SpikingJelly's
// heaviside(x) = (x >= 0); the STAtten paper's prose writes a strict '>'.
//
// Everything stays in the FP register file: 8 instructions per 64-bit word,
// no integer round-trip, no branches in the neuron body.
//
// ---------------------------------------------------------------------------
//  Five kernels, one signature
// ---------------------------------------------------------------------------
// Per CLAUDE.md's variant-selection rule there is no preprocessor ladder here:
// each variant is a complete function, written out the way snn.h writes its
// three, and data.h says which one main.c binds to KTYPE. They all take
//
//     (x, s, words)   x, s already offset to this core's slice
//                     words = 64-bit words of neurons this core owns
//
// so the call site never branches. Each kernel converts `words` into whatever
// it counts in.
//
//   lif_update_c          plain C, one neuron at a time, in the lane dtype
//   lif_update_scalar     fp64, 1 chain, frep over the timestep loop
//   lif_update_fp64       fp64,   4 interleaved chains
//   lif_update_fp32x2     2x fp32, 4 interleaved chains
//   lif_update_fp16x4     4x fp16, 4 interleaved chains
//
// The three 4-chain kernels are the same 32-instruction body in three dtypes,
// spelled out rather than folded behind macros. Read one and you have read the
// algorithm; diff two and the only differences are the mnemonic suffix and the
// width of the constants.
//
// ---------------------------------------------------------------------------
//  Register budget (the three 4-chain kernels)
// ---------------------------------------------------------------------------
// ft0  X stream (SSR0)     ft3 ONES   fs0-fs3   V, membrane potentials
// ft1  S stream (SSR1)     ft4 ZEROS  fs4-fs7   H, charged potentials
// ft2  unused (reserved)   ft5 K1     fs8-fs11  D, H - V_th then sign(D)
//                          ft6 K2     fa0-fa3   M, the reset mask (1 - S)
//                          ft7 VTH
// 24 of 32 FP registers, for 4 chains in flight.
//
// Instructions are emitted **interleaved by row across the four chains**, not
// chain by chain: consecutive instructions belong to different chains, so the
// dependency distance is 4 and the FPU latency is covered without frep. The row
// order is also the order the two streams are popped and pushed in -- reorder
// it and the streams silently desynchronise.
//
// Stream geometry, identical for input and output and for every dtype (the
// streams move 64-bit words; how many lanes sit inside one is the FPU's
// business, not the address generator's):
//   dim0  chain j within a block   UNROLL words, 8 B apart
//   dim1  timestep                 one timestep is WORDS words
//   dim2  block                    UNROLL words further along
// Writing the pointer to RPTR_2 / WPTR_2 is what selects a 3D stream:
// config word 26 = {no_indir=1, write=0, dims=2}, 30 = {1, write=1, 2}.

#pragma once

#include <stdint.h>
#include "runtime.h"

// ---------------------------------------------------------------------------
//  4x __fp16, 4 interleaved chains
// ---------------------------------------------------------------------------
// The membrane potential never leaves a register: it is zeroed at the top of
// each block and dies with it, so there is no membrane array in TCDM and no
// traffic beyond the two streams.
//
// vfcpk*.h.s takes single-precision sources, hence the float constants.
static inline void lif_update_fp16x4(
    const double * const x,
    double * const       s,
    uint32_t const       words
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
// Same body as lif_update_fp16x4 with the .s suffix; one vfcpka.s.s fills a
// whole 64-bit word, so the constants take one instruction each instead of two.
static inline void lif_update_fp32x2(
    const double * const x,
    double * const       s,
    uint32_t const       words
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
// One lane per word, so this is the control for the interleave on its own: same
// width as lif_update_scalar below, four chains instead of one.
//
// Two spellings differ from the SIMD kernels beyond the suffix. Constants move
// with fmv.d, which copies all 64 bits, where vfcpk*.?.s reads the low 32 as
// fp32 -- so the constants are doubles here. And there is no fmac.d: the
// four-operand fmadd.d does the same job with the accumulator named twice.
static inline void lif_update_fp64(
    const double * const x,
    double * const       s,
    uint32_t const       words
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
//  scalar double, 1 chain -- the readable baseline
// ---------------------------------------------------------------------------
// No SIMD, no interleaving, no register blocking: the entire neuron fits in
// ft8..ft11 and the whole kernel lives in ft0..ft11, so it touches no
// callee-saved registers.
//
// This is the one kernel that uses frep: it repeats the 8-instruction body
// TIMESTEPS times with no loop control in between. The V -> V dependency is
// carried in ft9 across frep iterations; the FPU scoreboard resolves it, at the
// cost of stalling on the chain -- which is exactly the stall the four-chain
// kernels above remove.
//
// fp64 only: one lane per word, so `words` is also the neuron count. The stream
// is 2D here, not 3D -- timestep fastest, then neuron. RPTR_1 / WPTR_1 select
// two dimensions, same encoding rule as RPTR_2 above.
static inline void lif_update_scalar(
    const double * const x,
    double * const       s,
    uint32_t const       words
) {
    if (!words) return;
    uint32_t n = words;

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

// ---------------------------------------------------------------------------
//  Plain C reference
// ---------------------------------------------------------------------------
// The same neuron written the obvious way, one neuron at a time. Kept for
// debugging and to measure what the assembly actually buys -- it is the honest
// baseline. Works in every dtype: LANE_T comes from data.h.
//
// `x` and `s` are already offset to this core's slice, and the stride between
// timesteps is the *whole* row (NEURONS lanes), not the slice.
static void __attribute__((noinline)) lif_update_c(
    const double * const x,
    double * const       s,
    uint32_t const       words
) {
    const LANE_T * const xl = (const LANE_T *)x;
    LANE_T * const       sl = (LANE_T *)s;
    uint32_t const       n  = words * SIMD_COLS;   // lanes this core owns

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
