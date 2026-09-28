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
# and because x is a *binary spike tensor* the multiply vanishes, the kernel
# is a sum of the weight rows selected by the active input channels:
#
#     out[site] = sum over ci in active(site) of W[ci]
#
# This is why W is stored cin-major: one active channel selects one contiguous
# row of COUT values. 
# Usage:
#   datagen.py -c data/params.json --section=".data" build/data.h
#
# ---------------------------------------------------------------------------
#  The knobs in data/params.json, which carries no comments of its own
# ---------------------------------------------------------------------------
#   kernel        "simd" (the asm kernels) or "plain_c" (the C reference).
#                 Emitted as CONV_KERNEL, no -D flag, on purpose: data.h
#                 depends on params.json so `make` always rebuilds, where it
#                 does not track *_DEFS.
#   engine        "indir"  -- explicit slli/add/fld, one row address per shift
#                              (needs a power-of-two W row); the original body.
#                 "innerp" -- sla/snn's fadd_simd inner-product kernel
#                              (conv1x1.h), swept over every column word of W.
#                              The W-row stride rides in a uint16 index, so no
#                              power-of-two constraint, but (cin-1)*cout_words
#                              must fit uint16 -- real cout=768 is PLAN.md S3.
#   layout        "linear" -- out[site][cout] packed words (default).
#                 "csr"    -- a row-sparse container: one dense COUT-wide CSR row
#                            per non-empty input site, empty sites dropped. A
#                            format bridge for the all-CSR path. innerp only.
#                 The *input* is always CSR - it is a spike conv - so this
#                 names the output form only. Same knob name and values as
#                 sla/bn's, which gates both its input and output.
#   fuse_bn       apply the pattern-preserving CSR BatchNorm (sla/bn's
#                 bn_csr_apply_c) to the compacted output, in place. Requires
#                 out_format="csr". Emits kappa_vals/lambda_vals from a random
#                 BN fold; conv_bias selects the lambda formula.
#   conv_bias     whether the (mock) conv carries a bias -- selects the BN
#                 lambda fold. Only read when fuse_bn.
#   mode          lanes per 64-bit word: fp64 / fp32x2 / fp16x4.
#   cin, cout     conv shape. See the scaling note above.
#   sites         T*B*N rows of the input.
#   density       fraction of input channels active per site. 0.3711 is the
#                 MEASURED density of x_for_qkv (the real conv input) at 224px
#                 -- sparsity 0.6301 from the reference model's own print.
#   empty_sites   how many sites to force to zero active channels. Exercises
#                 the guard: a site with no rows must emit zeros, and arming a
#                 stream at bound 0 is a documented hang.
#   density_battery  optional list of ints: force the leading non-empty sites to
#                 exactly these CSR row lengths, so the inner-product kernel's
#                 0 / 1-3 / 4 / >=5 paths (the 5-accumulator frep epilogue,
#                 PLAN.md S0/S1) are all exercised on one run.
#   num_workers   work split, over sites. Needs sites % num_workers == 0.
#   seed          RNG seed.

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

# (kernel, mode) -> CONV_KERNEL enum. `engine` (below) is orthogonal: it picks
# whether main.c binds the `indir` kernels (explicit slli/add/fld, this table's
# FP64/FP32X2/FP16X4) or the `innerp` kernels (sla/snn's fadd_simd inner-product
# kernel, INNERP_*). plain_c is the C reference for either engine.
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
    'CONV_KERNEL_INNERP_FP64',
    'CONV_KERNEL_INNERP_FP32X2',
    'CONV_KERNEL_INNERP_FP16X4',
]

# engine -> the CONV_KERNEL enum a `simd` kernel resolves to, per mode.
ENGINES = {
    'indir':  {'fp64': 'CONV_KERNEL_FP64',
               'fp32x2': 'CONV_KERNEL_FP32X2',
               'fp16x4': 'CONV_KERNEL_FP16X4'},
    'innerp': {'fp64': 'CONV_KERNEL_INNERP_FP64',
               'fp32x2': 'CONV_KERNEL_INNERP_FP32X2',
               'fp16x4': 'CONV_KERNEL_INNERP_FP16X4'},
}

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

    One row at a time, in ascending index order -- the `indir` kernel's order.
    Each output channel accumulates independently, so tiling cout does not
    change any element's summation order and the golden needs no notion of
    tiles.
    """
    out = np.zeros((sites, cout), dtype=dt)
    for s in range(sites):
        acc = np.zeros(cout, dtype=dt)
        for i in range(int(ptr[s]), int(ptr[s + 1])):
            acc = dt(acc + w[int(idx[i])])
        out[s] = acc
    return out


def innerp_reduce(e, dt, mode):
    """Sum `e` in the exact order sla/snn's __sla_inl_issr_sm16_dv_innerp_d_fadd*
    kernel does -- vectorised over the leading axis (output channels), so `e` is
    [z, cout] with z the CSR-row length.

    The kernel is NOT a left fold: it fills five rotating accumulators and then
    reduces them with a fixed tree. fp16 addition is not associative, so a
    left-fold golden disagrees by a few ULP and fails at atol = 0 (PLAN.md S1).
    Structure, from the assembly:

      z == 0            -> 0
      1 <= z <= 3       -> left fold  (the "<4" fall-through path: commutative,
                                       so ((e0+e1)+e2) is exact-equal to it)
      z == 4            -> (e0+e1) + (e2+e3)           [all three modes]
      z >= 5            -> A = [0, e0, e1, e2, e3]; for k in 4..z-1:
                             A[(k-4) % 5] += e[k]
                           fp16x4 : ((A1+A2) + (A3+A4)) + A0
                           else   : (A2+A3) + (A4 + (A0+A1))
    """
    z = e.shape[0]
    cout = e.shape[1]
    if z == 0:
        return np.zeros(cout, dtype=dt)
    if z <= 3:
        acc = e[0].astype(dt)
        for k in range(1, z):
            acc = dt(acc + e[k])
        return acc
    if z == 4:
        return dt(dt(e[0] + e[1]) + dt(e[2] + e[3]))
    A = [np.zeros(cout, dtype=dt), e[0].astype(dt), e[1].astype(dt),
         e[2].astype(dt), e[3].astype(dt)]
    for k in range(4, z):
        b = (k - 4) % 5
        A[b] = dt(A[b] + e[k])
    if mode == 'fp16x4':
        return dt(dt(dt(A[1] + A[2]) + dt(A[3] + A[4])) + A[0])
    return dt(dt(A[2] + A[3]) + dt(A[4] + dt(A[0] + A[1])))


def innerp_golden(w, ptr, idx, sites, cout, dt, mode):
    """conv_golden's result, but summed in the inner-product kernel's order."""
    out = np.zeros((sites, cout), dtype=dt)
    for s in range(sites):
        rows = [w[int(idx[i])] for i in range(int(ptr[s]), int(ptr[s + 1]))]
        e = (np.stack(rows).astype(dt) if rows
             else np.zeros((0, cout), dtype=dt))
        out[s] = innerp_reduce(e, dt, mode)
    return out


def bn_fold(cout, dt, rng, use_bias):
    """The BN inference fold, in float64 (kappa = gamma/sqrt(var+eps)), then
    rounded to the lane dtype -- exactly sla/bn's datagen. Returns (kappa_l,
    lambda_l) as [cout] lane-dtype arrays."""
    eps = 1e-5
    gamma = rng.normal(1.0, 0.25, cout)
    beta  = rng.normal(0.0, 0.25, cout)
    mean  = rng.normal(0.0, 0.50, cout)
    var   = rng.gamma(2.0, 0.5, cout) + 1e-3
    kappa = gamma / np.sqrt(var + eps)
    if use_bias:
        bias = rng.normal(0.0, 0.10, cout)
        lam = beta + kappa * (bias - mean)
    else:
        lam = beta - mean * kappa
    return dt(kappa), dt(lam)


def bn_fold_apply_csr(vals, idcs, kappa_l, lam_l, dt):
    """y_vals[k] = dt(dt(x_vals[k]*kappa[idcs[k]]) + lambda[idcs[k]]) -- the two
    roundings sla/bn's bn_csr_apply performs, op-for-op."""
    t = dt(vals * kappa_l[idcs])
    return dt(t + lam_l[idcs])


class Conv1x1DataGen(DataGen):

    def parser(self):
        p = argparse.ArgumentParser(
            description='Generate data.h for the 1x1 spike conv on Snitch')
        p.add_argument('-c', '--cfg', type=pathlib.Path, required=True)
        p.add_argument('--mode', choices=list(MODES))
        p.add_argument('--kernel', choices=sorted({k for k, _ in KERNELS}))
        p.add_argument('--engine', choices=list(ENGINES))
        p.add_argument('--layout', choices=('linear', 'csr'))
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

        engine = p.get('engine', 'indir')
        if engine not in ENGINES:
            raise ValueError(f"unknown engine '{engine}', pick {list(ENGINES)}")
        layout = p.get('layout', 'linear')
        if layout not in ('linear', 'csr'):
            raise ValueError("layout must be 'linear' or 'csr'")
        out_csr = (layout == 'csr')
        fuse_bn = bool(p.get('fuse_bn', False))
        if fuse_bn and not out_csr:
            raise ValueError("fuse_bn requires layout='csr' (the BN runs on "
                             "the compacted CSR, pattern-preserving)")
        if (out_csr or fuse_bn) and engine != 'innerp':
            raise ValueError("layout='csr' / fuse_bn are only wired for "
                             "engine='innerp'")
        # plain_c is the C reference for either engine; `simd` resolves through
        # the engine table so `indir` and `innerp` never need a call-site #if.
        if kernel == 'plain_c':
            kernel_id = 'CONV_KERNEL_PLAIN_C'
        else:
            kernel_id = ENGINES[engine][mode]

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
        row_bytes = cout_words * 8

        if engine == 'indir':
            # The `indir` kernel tiles cout in ACC_WORDS-word passes and turns a
            # channel index into a row address with a single shift, so the row
            # must be a power-of-two number of bytes and cout_words a multiple
            # of ACC_WORDS.
            if cout_words % ACC_WORDS:
                raise ValueError(
                    f"cout/lanes = {cout_words} words must be a multiple of "
                    f"ACC_WORDS = {ACC_WORDS}; pick cout as a multiple of "
                    f"{ACC_WORDS*lanes}")
            if row_bytes & (row_bytes - 1):
                raise ValueError(
                    f"W row is {row_bytes} B (cout={cout}, {lanes} lanes/word) "
                    f"and must be a power of two so the `indir` kernel can index "
                    f"it with a shift; pick cout so cout*{itemsize} is a power "
                    f"of two, or use engine='innerp'")
            ntiles = cout_words // ACC_WORDS
            row_shift = row_bytes.bit_length() - 1
        else:
            # `innerp` carries the W-row stride in a uint16 index word offset
            # (idx_b[k] = channel*cout_words, conv1x1.h / snn_merge.h), so the
            # row need not be a power of two -- but the offset must fit uint16.
            if (cin - 1) * cout_words > 0xFFFF:
                raise ValueError(
                    f"engine='innerp': (cin-1)*cout_words = "
                    f"{(cin-1)*cout_words} exceeds 65535, so the scaled index "
                    f"overflows uint16. This is the streamed-W regime "
                    f"(PLAN.md S3); scale cout down or cin (but see the cin "
                    f"note above).")
            ntiles = max(cout_words // ACC_WORDS, 1)
            row_shift = row_bytes.bit_length() - 1 if not (
                row_bytes & (row_bytes - 1)) else 0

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

        # Row-length battery: the inner-product kernel takes a different path
        # for CSR rows of 0, 1-3, 4 and >=5 nonzeros (the 5-rotating-accumulator
        # frep + tree, PLAN.md S0/S1). density_battery forces the leading sites
        # to exactly these lengths so every path is exercised on one run.
        battery = [int(z) for z in p.get('density_battery', [])]
        if battery:
            if len(battery) > sites - empty:
                raise ValueError(
                    f"density_battery has {len(battery)} entries but only "
                    f"{sites - empty} non-empty sites")
            for s, z in enumerate(battery):
                if z > cin:
                    raise ValueError(f"battery[{s}] = {z} exceeds cin = {cin}")
                x[s, :] = 0
                x[s, :z] = 1          # channels 0..z-1 active, ascending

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

        # BN fold for the fused conv+BN path (pattern-preserving CSR BN, sla/bn).
        kappa_l = lam_l = np.zeros(cout, dtype=dt)
        if fuse_bn:
            kappa_l, lam_l = bn_fold(cout, dt, rng,
                                     bool(p.get('conv_bias', False)))

        # The two engines sum a CSR row in different orders, and fp16 addition
        # is not associative, so the golden must follow the chosen engine. The
        # plain-C reference is always a left fold regardless of `engine`.
        if engine == 'innerp' and kernel != 'plain_c':
            golden = innerp_golden(w, ptr, idx, sites, cout, dt, mode)
        else:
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
        if battery:
            got = [int(zs[s]) for s in range(len(battery))]
            if got != battery:
                raise AssertionError(f"battery not planted: asked {battery}, "
                                     f"got row lengths {got}")
            paths = {0: '0', **{z: '1-3' for z in (1, 2, 3)}, 4: '4'}
            cov = sorted({paths.get(z, '>=5') for z in battery})
            print(f"density_battery: row lengths {battery} -> "
                  f"inner-product paths {cov} exercised on this run")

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

        # -- CSR-container output ------------------------------------------
        # No element sparsity in the conv result, so "CSR out" keeps one dense
        # COUT-wide row per non-empty input site and drops the empty ones. It is
        # a format bridge for a downstream fadd matmul (conv1x1.h). fuse_bn
        # applies the pattern-preserving CSR BatchNorm to those values.
        out_nnz = 0
        csr_vals = csr_idcs = np.zeros(0, dtype=dt)
        csr_ptrs = np.zeros(sites + 1, dtype=np.uint32)
        if out_csr:
            nonempty = [s for s in range(sites)
                        if int(ptr[s + 1]) > int(ptr[s])]
            for s in range(sites):
                csr_ptrs[s + 1] = csr_ptrs[s] + (
                    cout if int(ptr[s + 1]) > int(ptr[s]) else 0)
            out_nnz = int(csr_ptrs[-1])
            csr_vals = (golden[nonempty].reshape(-1).astype(dt) if nonempty
                        else np.zeros(0, dtype=dt))
            csr_idcs = np.tile(np.arange(cout, dtype=np.uint16),
                               len(nonempty)).astype(np.uint16)
            if fuse_bn:
                csr_vals = bn_fold_apply_csr(csr_vals, csr_idcs, kappa_l,
                                             lam_l, dt)
                # The compacted container's indices are 0..COUT-1 on every
                # non-empty row, so its kappa/lambda stream is fully determined
                # here -- no on-chip gather, and the fused BN is the plain
                # 8-way SIMD bn_csr_apply_* rather than a single-core loop.
                # Same interleave bn.h documents: per group of `lanes`
                # nonzeros, `lanes` kappa lanes then `lanes` lambda lanes.
                if out_nnz % (lanes * workers):
                    raise ValueError(
                        f"fuse_bn: out_nnz = {out_nnz} must be divisible by "
                        f"lanes*num_workers = {lanes*workers}; it is "
                        f"(sites - empty_sites)*cout, so adjust cout, sites or "
                        f"empty_sites")
                kl_csr = np.stack(
                    [kappa_l[csr_idcs].reshape(-1, lanes),
                     lam_l[csr_idcs].reshape(-1, lanes)], axis=1).reshape(-1)
                assert kl_csr.size == 2 * out_nnz
            print(f"CSR out: {len(nonempty)}/{sites} non-empty rows, "
                  f"out_nnz = {out_nnz}" + ("  (+fused CSR BN)" if fuse_bn else ""))

        # Mirror main.c's tcdm_t, so this estimate is comparable to the
        # static_assert rather than a fraction of it.
        footprint = (cin * cout_words) * 8            # W
        footprint += (sites * cout_words) * 8         # dense out
        footprint += nnz * (2 if engine == 'innerp' else 4)   # idx_b or idx
        footprint += (sites + 1) * 4                  # ptr
        footprint += 2 * workers * 4                  # cycles + wide windows
        if fuse_bn:
            footprint += 2 * out_nnz * itemsize       # kl, per stored value
            footprint += workers * 4                  # per-worker BN windows
        if out_csr:
            csr_words = (sites * cout + lanes - 1) // lanes
            footprint += csr_words * 8 + (sites * cout) * 2 + (sites + 1) * 4
        print(f"TCDM footprint (mirrors tcdm_t): {footprint} B of 114688 B "
              f"({100.0*footprint/114688:.1f}%)")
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
        h += f"#define TOTAL          {sites * cout}\n"
        h += f"#define OUT_NNZ        {out_nnz}\n"
        # The CSR container holds at most TOTAL *lanes*, i.e. TOTAL/lanes
        # 64-bit words. Sizing its buffer TOTAL doubles instead (as the first
        # cut did) is 4x too big at fp16x4 and was what pushed cout off the
        # shape the indir baseline was measured at.
        h += f"#define CSR_WORDS      {(sites * cout + lanes - 1) // lanes}\n"
        if fuse_bn:
            h += f"#define OUT_WORDS      {out_nnz // lanes}\n"
            h += f"#define OUT_WORDS_PER_CORE {out_nnz // lanes // workers}\n"
            bn_id = {1: 'CONV_BN_FP64', 2: 'CONV_BN_FP32X2',
                     4: 'CONV_BN_FP16X4'}[lanes]
            h += f"#define CONV_BN_FP64       0\n"
            h += f"#define CONV_BN_FP32X2     1\n"
            h += f"#define CONV_BN_FP16X4     2\n"
            h += f"#define CONV_BN            {bn_id}\n"
        h += "\n"

        h += "// Kernel selection: `kernel` x `mode` x `engine` in params.json.\n"
        h += "// main.c binds exactly one of these to KTYPE and has no other\n"
        h += "// conditional. `indir` = explicit slli/add/fld; `innerp` =\n"
        h += "// sla/snn's fadd_simd inner-product kernel (conv1x1.h).\n"
        for i, name in enumerate(KERNEL_IDS):
            h += f"#define {name:<27s} {i}\n"
        h += f"#define CONV_KERNEL                 {kernel_id}\n"
        h += f"#define CONV_ENGINE_INDIR           0\n"
        h += f"#define CONV_ENGINE_INNERP          1\n"
        h += f"#define CONV_ENGINE                 " \
             f"{'CONV_ENGINE_INNERP' if engine == 'innerp' else 'CONV_ENGINE_INDIR'}\n"
        h += f"#define CONV_OUT_CSR                {1 if out_csr else 0}\n"
        h += f"#define CONV_FUSE_BN                {1 if fuse_bn else 0}\n\n"

        h += f"// w_vals:     [{cin} cin][{cout} cout], row-major (cin-major)\n"
        h += f"// idx_vals:   [{nnz}] active input channels, ascending within a site\n"
        h += f"// ptr_vals:   [{sites+1}] CSR row pointers into the index array\n"
        h += f"// golden_out: [{sites} sites][{cout} cout], row-major\n\n"

        h += format_array_definition(ctype, 'w_vals', w.flatten(),
                                     section=section) + "\n\n"
        if engine == 'innerp':
            # The indirect SSR forms its address as b_vals + (idx << b_shift) in
            # 64-bit words, so the W-row stride rides in the index and b_shift
            # stays 0 (conv1x1.h). That scaling is a pure function of the CSR
            # structure, which this script already owns -- so it is emitted here
            # rather than recomputed on-chip. Doing it on-chip cost an O(nnz)
            # single-core pass with all eight workers parked at a barrier, and
            # at ~12 cyc/nonzero (sla/snn_merge's measured sm_scale_idcs rate)
            # that pass was larger than the kernel it preceded.
            idx_b = (idx.astype(np.uint32) * cout_words)
            if idx_b.size and int(idx_b.max()) > 0xFFFF:
                raise ValueError(
                    f"scaled index max {int(idx_b.max())} exceeds uint16")
            h += f"// idx_b_vals: [{nnz}] the same indices scaled to W-row word\n"
            h += f"//             offsets (channel*{cout_words}) -- the innerp\n"
            h += f"//             engine's indirect-SSR index, uint16\n\n"
            h += format_array_definition('uint16_t', 'idx_b_vals',
                                         idx_b.astype(np.uint16),
                                         section=section) + "\n\n"
        else:
            h += format_array_definition('uint32_t', 'idx_vals', idx,
                                         section=section) + "\n\n"
        h += format_array_definition('uint32_t', 'ptr_vals', ptr,
                                     section=section) + "\n\n"
        h += format_array_definition(ctype, 'golden_out', golden.flatten(),
                                     section=section) + "\n\n"

        if out_csr:
            h += f"// golden_csr_vals: [{out_nnz}] non-empty rows, COUT values each"
            h += (", after fused CSR BN" if fuse_bn else "") + "\n"
            h += f"// golden_csr_idcs: [{out_nnz}] = 0..COUT-1 repeated per row\n"
            h += f"// golden_csr_ptrs: [{sites+1}] step 0 (empty site) or COUT\n\n"
            h += format_array_definition(ctype, 'golden_csr_vals',
                                         csr_vals.flatten(), section=section) + "\n\n"
            h += format_array_definition('uint16_t', 'golden_csr_idcs',
                                         csr_idcs, section=section) + "\n\n"
            h += format_array_definition('uint32_t', 'golden_csr_ptrs',
                                         csr_ptrs, section=section) + "\n\n"
            if fuse_bn:
                h += f"// kl_vals: [{2*out_nnz}] the compacted container's\n"
                h += f"//          kappa/lambda stream, per group of {lanes}\n"
                h += f"//          nonzeros {lanes} kappa lanes then {lanes}\n"
                h += f"//          lambda lanes -- bn.h's pop order\n\n"
                h += format_array_definition(ctype, 'kl_vals', kl_csr,
                                             section=section) + "\n\n"
        return h

    def main(self):
        args = self.parser().parse_args()
        with args.cfg.open() as f:
            param = json5.loads(f.read())
        for key in ('kernel', 'mode', 'engine', 'layout', 'section',
                    'cin', 'cout', 'sites'):
            if getattr(args, key) is not None:
                param[key] = getattr(args, key)
        with open(args.output, 'w') as f:
            f.write(self.emit_header(**param))
        print(f"\nWrote {args.output}  ({args.output.stat().st_size} bytes)")


if __name__ == '__main__':
    Conv1x1DataGen().main()
