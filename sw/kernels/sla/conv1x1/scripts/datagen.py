#!/usr/bin/env python3
# Copyright 2026 ETH Zurich and University of Bologna.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0
#
# Generates data.h for the 1x1 convolution of MS_SSA_Conv (STAtten,
# arXiv 2409.19764).
#
# ---------------------------------------------------------------------------
#  It is not a convolution
# ---------------------------------------------------------------------------
# Every conv in MS_SSA_Conv is kernel_size=1, stride=1, padding=0, groups=1, so
# it is a pointwise matmul over channels. Transposed, it is
#
#     out[site][cout] = sum over cin of x[site][cin] * W[cin][cout]
#
# and because x is a *binary spike tensor* the multiply vanishes -- the kernel
# is a sum of the weight rows selected by the active input channels:
#
#     out[site] = sum over ci in active(site) of W[ci]
#
# This is why W is stored cin-major: one active channel selects one contiguous
# row of COUT values. Do not crib from dnn/conv2d, which is a real 3x3 spatial
# convolution; the ancestor here is sla/snn's fadd-only indirect form.
#
# ---------------------------------------------------------------------------
#  Shape: what may be scaled down, and what may not
# ---------------------------------------------------------------------------
# The deployment shape is cin=768, cout=768, sites=T*B*N=784 at 224px. That is
# 5.36 M cycles for one conv, which at this container's ~600 cyc/s is 2.5 hours
# of Verilator -- so it is never simulated (notes/build-run-measure.md). The
# kernel is measured on a *tile* and extrapolated. Accordingly:
#
#   cin    NEVER scale down. It sets z = cin*density = 285, the accumulation
#          chain depth -- which is both the inner trip count and the fp16
#          precision risk. A smaller cin measures a different kernel.
#   cout   scale freely. It is the lane axis and the real kernel tiles it
#          anyway; cout here is one or more whole tiles of the full 768.
#   sites  scale freely. Pure outer loop, one core per site at the default.
#
# ---------------------------------------------------------------------------
#  Accumulation order is part of the contract
# ---------------------------------------------------------------------------
# fp16 addition is not associative, so a golden that sums the rows in a
# different order than the kernel disagrees in the last ULP and fails at
# atol = 0. The golden below accumulates in increasing index order, one row at a
# time, in the lane dtype -- exactly what the assembly does. If the kernel ever
# grows a reduction tree, this must change with it.
#
# Usage:
#   datagen.py -c data/params.json --section=".data" build/data.h
#
# ---------------------------------------------------------------------------
#  The knobs in data/params.json, which carries no comments of its own
# ---------------------------------------------------------------------------
#   kernel        which kernel main.c binds to KTYPE: "simd" (explicit
#                 indirection, any mode) or "plain_c" (the C reference).
#                 Emitted as CONV_KERNEL -- there is no -D flag, on purpose:
#                 data.h depends on params.json so `make` always rebuilds,
#                 where it does not track *_DEFS.
#   mode          lanes per 64-bit word: fp64 / fp32x2 / fp16x4.
#   cin, cout     conv shape. See the scaling note above.
#   sites         T*B*N rows of the input.
#   density       fraction of input channels active per site. 0.3711 is the
#                 MEASURED density of x_for_qkv (the real conv input) at 224px
#                 -- sparsity 0.6301 from the reference model's own print. The
#                 2.8% figure that appears in older notes is q/k/v, which are
#                 these convs' *outputs*, not their input.
#   empty_sites   how many sites to force to zero active channels. Exercises
#                 the guard: a site with no rows must emit zeros, and arming a
#                 stream at bound 0 is a documented hang.
#   num_workers   work split, over sites. Needs sites % num_workers == 0.
#   seed          RNG seed.
#   section       dead knob; see notes/build-run-measure.md.

import argparse
import pathlib

import json5
import numpy as np
from snitch.util.sim.data_utils_SNN import (
    DataGen,
    emit_license,
    format_array_definition,
    validate_tcdm_footprint,
)

MODES = {
    'fp64':   (1, np.float64, 'double'),
    'fp32x2': (2, np.float32, 'float'),
    'fp16x4': (4, np.float16, '__fp16'),
}

KERNELS = {
    ('plain_c', 'fp64'):   ('CONV_KERNEL_PLAIN_C', ),
    ('plain_c', 'fp32x2'): ('CONV_KERNEL_PLAIN_C', ),
    ('plain_c', 'fp16x4'): ('CONV_KERNEL_PLAIN_C', ),
    ('simd',    'fp64'):   ('CONV_KERNEL_FP64',    ),
    ('simd',    'fp32x2'): ('CONV_KERNEL_FP32X2',  ),
    ('simd',    'fp16x4'): ('CONV_KERNEL_FP16X4',  ),
}

KERNEL_IDS = [
    'CONV_KERNEL_PLAIN_C',
    'CONV_KERNEL_FP64',
    'CONV_KERNEL_FP32X2',
    'CONV_KERNEL_FP16X4',
]

# Accumulator registers held live across the row loop. One 64-bit word each, so
# the output tile is ACC_WORDS*lanes channels wide. Eight is what fits alongside
# eight load registers without touching the SSR-mapped ft0..ft2.
ACC_WORDS = 8


def csr_from_dense(x):
    """Binary [sites, cin] -> (ptr, idx), indices ascending within a site.

    Ascending order is not cosmetic: it is the accumulation order the golden and
    the kernel must agree on.
    """
    ptr = np.zeros(x.shape[0] + 1, dtype=np.uint32)
    idx = []
    for s in range(x.shape[0]):
        active = np.flatnonzero(x[s]).astype(np.uint32)
        idx.append(active)
        ptr[s + 1] = ptr[s] + active.size
    return ptr, (np.concatenate(idx) if idx else np.zeros(0, np.uint32))


def conv_golden(w, ptr, idx, sites, cout, dt):
    """out[s] = sum of the selected rows of W, accumulated in the lane dtype.

    One row at a time, in ascending index order -- the kernel's order. Each
    output channel accumulates independently, so tiling cout does not change
    any element's summation order and the golden needs no notion of tiles.
    """
    out = np.zeros((sites, cout), dtype=dt)
    for s in range(sites):
        acc = np.zeros(cout, dtype=dt)
        for i in range(int(ptr[s]), int(ptr[s + 1])):
            acc = dt(acc + w[int(idx[i])])
        out[s] = acc
    return out


class Conv1x1DataGen(DataGen):

    def parser(self):
        p = argparse.ArgumentParser(
            description='Generate data.h for the 1x1 spike conv on Snitch')
        p.add_argument('-c', '--cfg', type=pathlib.Path, required=True)
        p.add_argument('--mode', choices=list(MODES))
        p.add_argument('--kernel', choices=sorted({k for k, _ in KERNELS}))
        p.add_argument('--section', type=str)
        p.add_argument('--cin', type=int)
        p.add_argument('--cout', type=int)
        p.add_argument('--sites', type=int)
        p.add_argument('output', type=pathlib.Path)
        return p

    def emit_header(self, **p):
        mode = p.get('mode', 'fp16x4')
        if mode not in MODES:
            raise ValueError(f"unknown mode '{mode}', pick one of {list(MODES)}")
        lanes, dt, ctype = MODES[mode]

        kernel = p.get('kernel', 'simd')
        if (kernel, mode) not in KERNELS:
            raise ValueError(
                f"kernel={kernel!r} with mode={mode!r} is not a kernel that "
                f"exists; kernels are {sorted({k for k, _ in KERNELS})}")
        (kernel_id,) = KERNELS[(kernel, mode)]

        cin     = int(p['cin'])
        cout    = int(p['cout'])
        sites   = int(p['sites'])
        density = float(p['density'])
        workers = int(p['num_workers'])
        empty   = int(p.get('empty_sites', 0))
        section = p.get('section')
        itemsize = np.dtype(dt).itemsize

        # -- shape constraints ---------------------------------------------
        if cout % lanes:
            raise ValueError(f"cout={cout} must be divisible by lanes={lanes}")
        cout_words = cout // lanes
        if cout_words % ACC_WORDS:
            raise ValueError(
                f"cout/lanes = {cout_words} words must be a multiple of "
                f"ACC_WORDS = {ACC_WORDS}; pick cout as a multiple of "
                f"{ACC_WORDS*lanes}")
        ntiles = cout_words // ACC_WORDS

        # The kernel turns a channel index into a row address with a single
        # shift, so the row must be a power-of-two number of bytes. A multiply
        # would lift this, at one extra instruction in the hottest loop.
        row_bytes = cout_words * 8
        if row_bytes & (row_bytes - 1):
            raise ValueError(
                f"W row is {row_bytes} B (cout={cout}, {lanes} lanes/word) and "
                f"must be a power of two so the kernel can index it with a "
                f"shift; pick cout so that cout*{itemsize} is a power of two")
        row_shift = row_bytes.bit_length() - 1

        if sites % workers:
            raise ValueError(
                f"sites={sites} must be divisible by num_workers={workers}")
        if empty > sites:
            raise ValueError(f"empty_sites={empty} exceeds sites={sites}")

        # -- input spikes ---------------------------------------------------
        rng = np.random.default_rng(int(p.get('seed', 0)))
        x = (rng.random((sites, cin)) < density).astype(np.uint8)
        # Force the documented empty sites. The last ones, so the interesting
        # dense sites stay at index 0 where a partial run still covers them.
        for s in range(sites - empty, sites):
            x[s, :] = 0

        ptr, idx = csr_from_dense(x)
        nnz = int(ptr[-1])
        if nnz == 0:
            raise ValueError("every site is empty; nothing would be measured")

        # -- weights --------------------------------------------------------
        # Scaled so a z-deep sum stays inside fp16's range with headroom: a real
        # trained conv is followed by a BN that renormalises, so the absolute
        # scale here is arbitrary, but overflowing to inf would make the golden
        # meaningless rather than merely different.
        z_max = int(np.diff(ptr).max())
        w = rng.normal(0.0, 1.0 / np.sqrt(max(z_max, 1)), (cin, cout)).astype(dt)

        golden = conv_golden(w, ptr, idx, sites, cout, dt)

        zs = np.diff(ptr)
        print(f"mode = {mode}  ({lanes} x {np.dtype(dt).name} per 64-bit word)")
        print(f"cin = {cin}  cout = {cout}  sites = {sites}")
        print(f"cout words = {cout_words}  ACC_WORDS = {ACC_WORDS}  "
              f"tiles = {ntiles}  row = {row_bytes} B (shift {row_shift})")
        print(f"density = {density:.4f} (measured x_for_qkv)  nnz = {nnz}  "
              f"z per site: min {zs.min()} mean {zs.mean():.1f} max {zs.max()}")
        print(f"work split: {workers} workers x {sites//workers} site(s) each")
        print(f"empty sites = {empty} (guard: must emit zeros, and a bound-0 "
              f"stream is a documented hang)")

        # What this shape says about the deployment shape it stands in for.
        full_sites, full_cout = 784, 768
        scale = (full_sites / sites) * (full_cout / cout)
        print(f"extrapolation to one 224px conv (784 sites x 768 cout): x{scale:.0f}")

        # Diagnostic only: how far the lane dtype strays from exact summation.
        ideal = np.zeros((sites, cout))
        for s in range(sites):
            for i in range(int(ptr[s]), int(ptr[s + 1])):
                ideal[s] += w[int(idx[i])].astype(np.float64)
        mism = int(np.count_nonzero(ideal.astype(dt) != golden))
        worst = float(np.max(np.abs(ideal - golden.astype(np.float64))))
        print(f"lane-dtype vs float64 mismatches = {mism}/{golden.size}, "
              f"max abs deviation {worst:.3e}")
        print("  (expected nonzero for fp16 at z~285: the golden follows the "
              "hardware. This is the number PLAN.md C0.4 is about.)")

        footprint = (w.size + golden.size) * itemsize + nnz * 4 + (sites + 1) * 4
        validate_tcdm_footprint(footprint, silent=True)

        h  = emit_license() + "\n"
        h += f"// Mode: {mode}  ({lanes}x {ctype} per 64-bit word)\n"
        h += f"// 1x1 spike conv: out[site] = sum of W rows selected by active channels\n"
        h += f"// cin={cin} cout={cout} sites={sites} density={density:.4f}\n"
        h += f"// Golden accumulated in {np.dtype(dt).name}, one row at a time,\n"
        h += f"// in ascending index order -- the kernel's order.\n\n"

        h += f"#define CIN            {cin}\n"
        h += f"#define COUT           {cout}\n"
        h += f"#define SITES          {sites}\n"
        h += f"#define SIMD_COLS      {lanes}\n"
        h += f"#define LANE_T         {ctype}\n"
        h += f"#define COUT_WORDS     {cout_words}\n"
        h += f"#define ACC_WORDS      {ACC_WORDS}\n"
        h += f"#define NTILES         {ntiles}\n"
        h += f"#define ROW_SHIFT      {row_shift}\n"
        h += f"#define NUM_WORKERS    {workers}\n"
        h += f"#define SITES_PER_CORE {sites // workers}\n"
        h += f"#define NNZ            {nnz}\n"
        h += f"#define W_WORDS        {cin * cout_words}\n"
        h += f"#define RES_WORDS      {sites * cout_words}\n"
        h += f"#define TOTAL          {sites * cout}\n\n"

        h += "// Kernel selection: `kernel` x `mode` in params.json. main.c binds\n"
        h += "// exactly one of these to KTYPE and has no other conditional.\n"
        for i, name in enumerate(KERNEL_IDS):
            h += f"#define {name:<23s} {i}\n"
        h += f"#define CONV_KERNEL             {kernel_id}\n\n"

        h += f"// w_vals:     [{cin} cin][{cout} cout], row-major (cin-major)\n"
        h += f"// idx_vals:   [{nnz}] active input channels, ascending within a site\n"
        h += f"// ptr_vals:   [{sites+1}] CSR row pointers into idx_vals\n"
        h += f"// golden_out: [{sites} sites][{cout} cout], row-major\n\n"

        h += format_array_definition(ctype, 'w_vals', w.flatten(),
                                     section=section) + "\n\n"
        h += format_array_definition('uint32_t', 'idx_vals', idx,
                                     section=section) + "\n\n"
        h += format_array_definition('uint32_t', 'ptr_vals', ptr,
                                     section=section) + "\n\n"
        h += format_array_definition(ctype, 'golden_out', golden.flatten(),
                                     section=section) + "\n\n"
        return h

    def main(self):
        args = self.parser().parse_args()
        with args.cfg.open() as f:
            param = json5.loads(f.read())
        for key in ('kernel', 'mode', 'section', 'cin', 'cout', 'sites'):
            if getattr(args, key) is not None:
                param[key] = getattr(args, key)
        with open(args.output, 'w') as f:
            f.write(self.emit_header(**param))
        print(f"\nWrote {args.output}  ({args.output.stat().st_size} bytes)")


if __name__ == '__main__':
    Conv1x1DataGen().main()
