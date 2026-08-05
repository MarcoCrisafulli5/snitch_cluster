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

#pragma once

#include <stdint.h>
#include "runtime.h"

// ============
//   Mode ops
// ============
// One 64-bit word holds SIMD_COLS lanes. Only the mnemonics change between
// modes; the instruction sequence below is identical for all three.

#if SIMD_COLS == 4          // 4x __fp16
    #define LIF_MUL(rd, a, b)   "vfmul.h   " rd ", " a ", " b "\n"
    #define LIF_MAC(rd, a, b)   "vfmac.h   " rd ", " a ", " b "\n"
    #define LIF_SUB(rd, a, b)   "vfsub.h   " rd ", " a ", " b "\n"
    #define LIF_SGNJ(rd, a, b)  "vfsgnj.h  " rd ", " a ", " b "\n"
    #define LIF_SGNJN(rd, a, b) "vfsgnjn.h " rd ", " a ", " b "\n"
    #define LIF_MAX(rd, a, b)   "vfmax.h   " rd ", " a ", " b "\n"
    // vfcpk*.h.s takes single-precision sources, hence the float constants.
    #define LIF_SPLAT(rd, c)    "vfcpka.h.s " rd ", " c ", " c "\n" \
                                "vfcpkb.h.s " rd ", " c ", " c "\n"
#elif SIMD_COLS == 2        // 2x float
    #define LIF_MUL(rd, a, b)   "vfmul.s   " rd ", " a ", " b "\n"
    #define LIF_MAC(rd, a, b)   "vfmac.s   " rd ", " a ", " b "\n"
    #define LIF_SUB(rd, a, b)   "vfsub.s   " rd ", " a ", " b "\n"
    #define LIF_SGNJ(rd, a, b)  "vfsgnj.s  " rd ", " a ", " b "\n"
    #define LIF_SGNJN(rd, a, b) "vfsgnjn.s " rd ", " a ", " b "\n"
    #define LIF_MAX(rd, a, b)   "vfmax.s   " rd ", " a ", " b "\n"
    #define LIF_SPLAT(rd, c)    "vfcpka.s.s " rd ", " c ", " c "\n"
#elif SIMD_COLS == 1        // scalar double
    #define LIF_MUL(rd, a, b)   "fmul.d    " rd ", " a ", " b "\n"
    // fmadd.d is the 4-operand form; fold the accumulator in to match vfmac.
    #define LIF_MAC(rd, a, b)   "fmadd.d   " rd ", " a ", " b ", " rd "\n"
    #define LIF_SUB(rd, a, b)   "fsub.d    " rd ", " a ", " b "\n"
    #define LIF_SGNJ(rd, a, b)  "fsgnj.d   " rd ", " a ", " b "\n"
    #define LIF_SGNJN(rd, a, b) "fsgnjn.d  " rd ", " a ", " b "\n"
    #define LIF_MAX(rd, a, b)   "fmax.d    " rd ", " a ", " b "\n"
    #define LIF_SPLAT(rd, c)    "fmv.d " rd ", " c "\n"
#else
    #error "SIMD_COLS must be 1, 2 or 4 -- check mode in data/params.json"
#endif

#if SIMD_COLS == 1
typedef double lif_const_t;   // fmv.d moves all 64 bits
#else
typedef float lif_const_t;    // vfcpk*.?.s reads the low 32 bits as fp32
#endif

// ==================
//   Register budget
// ==================
// ft0  X stream (SSR0)     ft3 ONES   fs0-fs3   V, membrane potentials
// ft1  S stream (SSR1)     ft4 ZEROS  fs4-fs7   H, charged potentials
// ft2  unused (reserved)   ft5 K1     fs8-fs11  D, H - V_th then sign(D)
//                          ft6 K2     fa0-fa3   M, the reset mask (1 - S)
//                          ft7 VTH
// 24 of 32 FP registers, for UNROLL = 4 chains in flight.

// One instruction row across all four chains. Rows are emitted in order, so
// consecutive instructions belong to *different* chains and the dependency
// distance is UNROLL -- enough to cover FPU latency without frep staggering.
#define LIF_ROW(OP, d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, b2, b3) \
    OP(d0, a0, b0) OP(d1, a1, b1) OP(d2, a2, b2) OP(d3, a3, b3)

#define LIF_ROW_1SRC(OP, d0, d1, d2, d3, a, b0, b1, b2, b3) \
    OP(d0, a, b0) OP(d1, a, b1) OP(d2, a, b2) OP(d3, a, b3)

#define LIF_ROW_2ND(OP, d0, d1, d2, d3, a0, a1, a2, a3, b) \
    OP(d0, a0, b) OP(d1, a1, b) OP(d2, a2, b) OP(d3, a3, b)

#if SIMD_COLS == 1
// ---------------------------------------------------------------------------
// Scalar reference kernel: one neuron at a time, frep over the timestep loop.
//
// This is the simple version. No SIMD, no interleaving, no register blocking --
// the entire neuron fits in ft8..ft11 and the whole kernel lives in ft0..ft11,
// so it touches no callee-saved registers. Kept as the readable baseline the
// SIMD kernel is measured against.
//
// frep repeats the 8-instruction body TIMESTEPS times with no loop control in
// between. The V -> V dependency is carried in ft9 across frep iterations; the
// FPU scoreboard resolves it, at the cost of stalling on the chain.
static inline void lif_update_scalar(
    const double * const x,
    double * const       s,
    uint32_t const       nneurons
) {
    uint32_t n = nneurons;

    // 2D stream: timestep fastest (one timestep is WORDS words), then neuron.
    // RPTR_1 / WPTR_1 select 2 dimensions, same encoding rule as RPTR_2 above.
    __rt_sssr_cfg_write(0, 0, __RT_SSSR_REG_REPEAT);
    __rt_sssr_cfg_write(0, 1, __RT_SSSR_REG_REPEAT);
    __rt_sssr_bound_stride_2d(0, TIMESTEPS, WORDS * 8, nneurons, 8);
    __rt_sssr_bound_stride_2d(1, TIMESTEPS, WORDS * 8, nneurons, 8);
    __rt_sssr_cfg_write_ptr((void *)x, 0, __RT_SSSR_REG_RPTR_1);
    __rt_sssr_cfg_write_ptr((void *)s, 1, __RT_SSSR_REG_WPTR_1);

    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        LIF_SPLAT("ft3", "%[one]")
        LIF_SPLAT("ft4", "%[zero]")
        LIF_SPLAT("ft5", "%[k1]")
        LIF_SPLAT("ft6", "%[k2]")
        LIF_SPLAT("ft7", "%[vth]")

        // ---- neuron loop ----
    "1:  fmv.d   ft9, ft4             \n"   // V = 0 for this neuron
        "frep.o  %[tm1], 8, 0, 0      \n"   // the 8 below, TIMESTEPS times
        "fmul.d  ft8,  ft9, ft5       \n"   // H = V*K1
        "fmadd.d ft8,  ft0, ft6, ft8  \n"   // H = X*K2 + H      (reads stream)
        "fsub.d  ft10, ft8, ft7       \n"   // D = H - V_th
        "fsgnjn.d ft11, ft3, ft10     \n"   // M = -sign(D)
        "fsgnj.d ft10, ft3, ft10      \n"   // D = +sign(D)
        "fmax.d  ft1,  ft10, ft4      \n"   // S = max(sign,0)   (writes stream)
        "fmax.d  ft11, ft11, ft4      \n"   // M = 1 - S
        "fmul.d  ft9,  ft8, ft11      \n"   // V = H*M   (hard reset)
        "addi    %[n], %[n], -1       \n"
        "bnez    %[n], 1b             \n"
        :   [n]"+&r"(n)
        :   [tm1]"r"(TIMESTEPS - 1),
            [one]"f"((lif_const_t)1.0),  [zero]"f"((lif_const_t)0.0),
            [k1]"f"((lif_const_t)LIF_K1), [k2]"f"((lif_const_t)LIF_K2),
            [vth]"f"((lif_const_t)LIF_VTH)
        :   "memory",
            "ft3", "ft4", "ft5", "ft6", "ft7", "ft8", "ft9", "ft10", "ft11"
    );
    __rt_sssr_wait_done(1);
    __RT_SSSR_BLOCK_END
}
#endif  // SIMD_COLS == 1

// Update `nblocks` blocks of UNROLL words, TIMESTEPS steps each, streaming the
// stimulus from `x` and the spikes to `s`. Both pointers must already be offset
// to this core's slice; the SSRs supply every address from there on.
//
// The membrane potential never leaves a register: it is zeroed at the top of
// each block and dies with it, so there is no membrane array in TCDM and no
// traffic beyond the two streams.
static inline void lif_update(
    const double * const x,
    double * const       s,
    uint32_t const       nblocks
) {
    uint32_t blk = nblocks;   // the asm counts this down

    // Stream geometry, identical for input and output:
    //   dim0  chain j within a block   UNROLL words, 8 B apart
    //   dim1  timestep                 one timestep is WORDS words
    //   dim2  block                    UNROLL words further along
    __rt_sssr_cfg_write(0, 0, __RT_SSSR_REG_REPEAT);
    __rt_sssr_cfg_write(0, 1, __RT_SSSR_REG_REPEAT);
    __rt_sssr_bound_stride_3d(0, UNROLL, 8, TIMESTEPS, WORDS * 8, nblocks, UNROLL * 8);
    __rt_sssr_bound_stride_3d(1, UNROLL, 8, TIMESTEPS, WORDS * 8, nblocks, UNROLL * 8);
    // Writing the pointer to RPTR_2 / WPTR_2 is what selects a 3D stream:
    // config word 26 = {no_indir=1, write=0, dims=2}, 30 = {1, write=1, 2}.
    __rt_sssr_cfg_write_ptr((void *)x, 0, __RT_SSSR_REG_RPTR_2);
    __rt_sssr_cfg_write_ptr((void *)s, 1, __RT_SSSR_REG_WPTR_2);

    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        // ---- constants, packed once for the whole call ----
        LIF_SPLAT("ft3", "%[one]")
        LIF_SPLAT("ft4", "%[zero]")
        LIF_SPLAT("ft5", "%[k1]")
        LIF_SPLAT("ft6", "%[k2]")
        LIF_SPLAT("ft7", "%[vth]")

        // ---- block loop ----
    "1:  fmv.d ft8, ft4               \n"   // scratch copy of the zero word,
        "fmv.d fs0, ft4               \n"   // reused to reset the membranes
        "fmv.d fs1, ft4               \n"
        "fmv.d fs2, ft4               \n"
        "fmv.d fs3, ft4               \n"
        "mv    t1, %[nsteps]          \n"

        // ---- timestep loop: 8 rows x UNROLL chains ----
    "2:"
        LIF_ROW_2ND(LIF_MUL,   "fs4","fs5","fs6","fs7",  "fs0","fs1","fs2","fs3", "ft5")
        LIF_ROW_2ND(LIF_MAC,   "fs4","fs5","fs6","fs7",  "ft0","ft0","ft0","ft0", "ft6")
        LIF_ROW_2ND(LIF_SUB,   "fs8","fs9","fs10","fs11","fs4","fs5","fs6","fs7", "ft7")
        LIF_ROW_1SRC(LIF_SGNJN,"fa0","fa1","fa2","fa3",  "ft3", "fs8","fs9","fs10","fs11")
        LIF_ROW_1SRC(LIF_SGNJ, "fs8","fs9","fs10","fs11","ft3", "fs8","fs9","fs10","fs11")
        LIF_ROW_2ND(LIF_MAX,   "ft1","ft1","ft1","ft1",  "fs8","fs9","fs10","fs11","ft4")
        LIF_ROW_2ND(LIF_MAX,   "fa0","fa1","fa2","fa3",  "fa0","fa1","fa2","fa3", "ft4")
        LIF_ROW(LIF_MUL,       "fs0","fs1","fs2","fs3",  "fs4","fs5","fs6","fs7",
                                                         "fa0","fa1","fa2","fa3")
        "addi  t1, t1, -1             \n"
        "bnez  t1, 2b                 \n"

        "addi  %[nblk], %[nblk], -1   \n"
        "bnez  %[nblk], 1b            \n"
        :   [nblk]"+&r"(blk)
        :   [nsteps]"r"(TIMESTEPS),
            [one]"f"((lif_const_t)1.0),  [zero]"f"((lif_const_t)0.0),
            [k1]"f"((lif_const_t)LIF_K1), [k2]"f"((lif_const_t)LIF_K2),
            [vth]"f"((lif_const_t)LIF_VTH)
        :   "memory", "t1",
            "ft3", "ft4", "ft5", "ft6", "ft7", "ft8",
            "fs0", "fs1", "fs2",  "fs3",  "fs4", "fs5", "fs6", "fs7",
            "fs8", "fs9", "fs10", "fs11",
            "fa0", "fa1", "fa2",  "fa3"
    );
    // Drain the write stream before the SSRs are torn down.
    __rt_sssr_wait_done(1);
    __RT_SSSR_BLOCK_END
}
