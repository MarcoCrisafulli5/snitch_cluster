#!/usr/bin/env python3
# Copyright 2026 ETH Zurich and University of Bologna.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0
#
# Generates data.h for the standalone BatchNorm-at-inference kernel.
#
# At inference BN is affine per channel, so the five trained tensors collapse to
# two:
#     kappa[c]  = gamma[c] / sqrt(var[c] + eps)
#     lambda[c] = beta[c]  - mean[c]*kappa[c]              (bias-free conv)
#     lambda[c] = beta[c]  + kappa[c]*(bias[c] - mean[c])  (conv carries a bias)
# and the kernel evaluates y = kappa*x + lambda. The fold is done here, on the
# host, in float64 -- only the *result* is rounded to the lane dtype, because
# that is what a real deployment would ship. `dnn/fusedconv` folds the same way.
#
# The conv_bias branch matters: in MS_SSA_Conv, q/k/v_conv are bias=False but
# proj_conv is not (nn.Conv2d(dim, dim, 1, 1) defaults bias=True), and so are
# the MLP's fc1/fc2. Dropping the bias term measures ~5e-2 of error against
# ~3e-8 for the correct fold -- far above the ULP distance to v_threshold, i.e.
# enough to flip spikes. See notes/statten-reference.md.
#
# The golden is evaluated in the lane dtype, operation for operation, in the
# order the assembly executes:
#     vfmul t, x, kappa      (rounds once)
#     vfadd y, t, lambda     (rounds once)
# A float64 golden rounded at the end would disagree in the last ULP for fp16
# and produce spurious failures at atol = 0.
#
# Usage:
#   datagen.py -c data/params.json --section=".data" build/data.h
#
# ---------------------------------------------------------------------------
#  The knobs in data/params.json, which carries no comments of its own
# ---------------------------------------------------------------------------
#   kernel        which kernel main.c binds to KTYPE: "simd" (4 interleaved
#                 chains, any mode) or "plain_c" (the C reference, any mode).
#                 Validated against `mode` and `unroll` by the KERNELS table
#                 below and emitted as BN_KERNEL -- there is no -D flag for
#                 this, on purpose: data.h depends on params.json so `make`
#                 always rebuilds, where it does not track *_DEFS
#                 (notes/build-run-measure.md).
#   layout        "dense" -- y[site][channel] over a [sites, channels] grid,
#                            work split over channels (the original).
#                 "csr"   -- pattern-preserving: the affine map over the
#                            nonzeros a CSR carries, ptr/idcs unchanged. For the
#                            all-CSR conv/BN/LIF path. Adds `density` (fraction
#                            of channels nonzero per row). bn.h's dense block is
#                            #ifdef CWORDS, so a csr build never compiles it.
#   density       csr layout only, mask="bernoulli": fraction of nonzeros in the
#                 [sites, channels] mask that becomes the input CSR.
#   mask          csr layout only. "bernoulli" - each element independently
#                 nonzero with probability `density`.
#                 "conv_out"  - the container sla/conv1x1 actually emits: one
#                 dense C-wide row per non-empty site, `empty_sites` rows
#                 dropped. density becomes (sites-empty_sites)/sites and idcs is
#                 0..C-1 repeated, so the kappa/lambda gather is sequential.
#                 Use this when the run is meant to represent a BN fed by a conv.
#   empty_sites   csr layout only, mask="conv_out": how many of the `sites` rows
#                 carry no nonzeros -- conv1x1's knob of the same name.
#   mode          lanes packed per 64-bit word: fp64 = 1x double,
#                 fp32x2 = 2x float, fp16x4 = 4x __fp16.
#   channels      C, the BN axis. 768 is the real MS_SSA_Conv width.
#   sites         T*B*N rows of C values each. The deployment figure is 784
#                 (T=4, N=196 at 224px); 16 keeps RTL simulation short and
#                 exercises the identical code path -- BN is elementwise, so
#                 `sites` changes only the trip count.
#   eps           BN epsilon. 1e-5 is torch's default and is what every BN in
#                 the reference model uses.
#   conv_bias     whether the conv feeding this BN carries a bias, which
#                 selects the lambda formula above.
#   num_workers   work split, over *channels* rather than sites: each core owns
#   unroll        a disjoint slice of kappa/lambda, so no two cores read the
#                 same table entry and the TCDM bank conflict that a shared
#                 table would cause never arises (notes/snitch-platform.md).
#                 `unroll` independent chains hide the FPU latency of the
#                 2-instruction body. Needs channels/lanes % (workers*unroll).
#   stimulus      "random" - x uniform over a symmetric range.
#                 "edge"   - additionally overwrites the leading channels with
#                            the deterministic (kappa, lambda) battery below and
#                            the leading sites of channel 0 with extreme x, so
#                            it is strictly more coverage at the same shape.
#   input_scale   magnitude of the random x.
#   seed          RNG seed.
#   section       dead knob. datagen.mk always passes --section="$(SECTION)"
#                 and SECTION defaults to empty, and the CLI override wins over
#                 the config, so this never reaches the emitted arrays.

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

# mode -> (lanes per 64-bit word, numpy dtype, C type)
MODES = {
    'fp64':   (1, np.float64, 'double'),
    'fp32x2': (2, np.float32, 'float'),
    'fp16x4': (4, np.float16, '__fp16'),
}

# (kernel, mode) -> (data.h enum name, required unroll or None for "any").
#
# This is the KTYPE table: main.c binds one kernel from the BN_KERNEL value
# emitted below and has no other conditional in it (CLAUDE.md). Adding a kernel
# means adding a row here, an enum value, and one arm in main.c.
KERNELS = {
    ('plain_c', 'fp64'):   ('BN_KERNEL_PLAIN_C', None),
    ('plain_c', 'fp32x2'): ('BN_KERNEL_PLAIN_C', None),
    ('plain_c', 'fp16x4'): ('BN_KERNEL_PLAIN_C', None),
    ('simd',    'fp64'):   ('BN_KERNEL_FP64',    4),
    ('simd',    'fp32x2'): ('BN_KERNEL_FP32X2',  4),
    ('simd',    'fp16x4'): ('BN_KERNEL_FP16X4',  4),
}

KERNEL_IDS = [
    'BN_KERNEL_PLAIN_C',
    'BN_KERNEL_FP64',
    'BN_KERNEL_FP32X2',
    'BN_KERNEL_FP16X4',
]


def fold(gamma, beta, mean, var, eps, bias=None):
    """The inference fold, in float64. Returns (kappa, lambda).

    Folding in the lane dtype instead would be a different -- and worse --
    deployment choice: gamma/sqrt(var+eps) can lose most of its precision in
    fp16 when var is small, and nothing forces that loss on us because the fold
    happens once, on the host.
    """
    kappa = gamma / np.sqrt(var + eps)
    if bias is None:
        lam = beta - mean * kappa
    else:
        lam = beta + kappa * (bias - mean)
    return kappa, lam


def bn_apply(x, kappa, lam, dt):
    """y = kappa*x + lambda, rounded exactly where the assembly rounds.

    Two roundings, matching
        vfmul t, x, kappa
        vfadd y, t, lambda
    and *not* fused -- there is no vfmac here because the accumulator would have
    to be preloaded with lambda, costing a move per word. See bn.h.
    """
    t = dt(x * kappa)
    return dt(t + lam)


def edge_channels(dt, eps):
    """Deterministic (gamma, beta, mean, var) tuples for the leading channels.

    Each entry is (name, gamma, beta, mean, var, what it probes). Channels are
    independent and kappa/lambda vary along exactly this axis, so one channel is
    one test case and the whole battery rides inside the ordinary kernel launch.
    """
    fin = np.finfo(dt)
    big = float(np.sqrt(fin.max))       # squared stays finite
    return [
        ('identity',      1.0,  0.0,  0.0,  1.0 - eps, 'kappa=1 lambda=0: y must equal x exactly'),
        ('zero-gamma',    0.0,  0.5,  0.3,  2.0,       'kappa=0: y must be lambda for every x'),
        ('negative-gamma', -1.0, 0.0, 0.0,  1.0 - eps, 'kappa=-1: y must be -x, sign handling'),
        ('pure-shift',    1.0,  2.0,  0.0,  1.0 - eps, 'y = x + 2 exactly'),
        ('pure-scale',    4.0,  0.0,  0.0,  1.0 - eps, 'y = 4x exactly, no rounding at power of two'),
        ('tiny-var',      1.0,  0.0,  0.0,  0.0,       'var=0: kappa = 1/sqrt(eps), the largest kappa eps allows'),
        ('huge-var',      1.0,  0.0,  0.0,  big,       'kappa ~ 0 without being 0; must not flush to a wrong sign'),
        ('big-mean',      1.0,  0.0,  big,  1.0 - eps, 'lambda dominated by -mean*kappa'),
        ('all-negative',  -2.0, -1.5, -0.5, 4.0,       'every term negative'),
    ]


def edge_x(dt, n):
    """Extreme x values for the leading sites of channel 0 (an identity channel).

    Channel 0 is 'identity' (kappa=1, lambda=0), so y must reproduce x bit for
    bit -- which makes these a direct test that the stream moves values
    untouched, independent of the arithmetic.
    """
    fin = np.finfo(dt)
    vals = [0.0, -0.0, 1.0, -1.0, fin.tiny, -fin.tiny, fin.max, -fin.max,
            fin.eps, 1.0 + fin.eps]
    return np.asarray(vals[:n], dtype=dt)


def report_edge_cases(cases, kappa, lam, x, golden, dt, eps):
    """Re-derive each case's intent from the emitted golden rather than trust it.

    A corner that silently stops being a corner -- because a parameter change
    moved it out of the lane dtype -- is worse than no corner at all, since it
    still passes. Anything that no longer bites is reported as SLACK; a genuine
    contradiction raises.
    """
    inv = {
        'identity':       lambda c: np.array_equal(golden[:, c], x[:, c]),
        'zero-gamma':     lambda c: np.all(golden[:, c] == dt(lam[c])),
        'negative-gamma': lambda c: np.array_equal(golden[:, c], dt(-x[:, c])),
        'pure-shift':     lambda c: np.array_equal(golden[:, c], dt(x[:, c] + dt(2.0))),
        'pure-scale':     lambda c: np.array_equal(golden[:, c], dt(x[:, c] * dt(4.0))),
    }
    print(f"\nedge-case battery: {len(cases)} deterministic channels")
    bad, slack = [], []
    for c, (name, *_rest, what) in enumerate(cases):
        k, l = float(kappa[c]), float(lam[c])
        mark = ' '
        if name in inv:
            if not inv[name](c):
                # kappa/lambda must survive the round to the lane dtype for the
                # exact-equality invariants to mean anything.
                if dt(k) != k or dt(l) != l:
                    slack.append(f"{name}: kappa/lambda not exact in {np.dtype(dt).name}")
                    mark = '~'
                else:
                    bad.append(f"{name}: {what}")
                    mark = 'X'
        print(f"  {mark} c={c:<3} {name:<16} kappa={k: .6g}  lambda={l: .6g}   {what}")
    if slack:
        print("  SLACK (case no longer probes its corner, not a failure):")
        for m in slack:
            print(f"    ~ {m}")
    if bad:
        raise AssertionError("edge-case golden contradicts the documented BN "
                             "semantics:\n  " + "\n  ".join(bad))
    print(f"  all {len(cases)} cases consistent with the documented semantics")


class BNDataGen(DataGen):

    def parser(self):
        p = argparse.ArgumentParser(
            description='Generate data.h for the standalone BN kernel on Snitch')
        p.add_argument('-c', '--cfg', type=pathlib.Path, required=True,
                       help='JSON5 config file (mode, channels, sites, ...)')
        p.add_argument('--mode', choices=list(MODES),
                       help='lanes packed per 64-bit word')
        p.add_argument('--kernel', choices=sorted({k for k, _ in KERNELS}),
                       help='which kernel main.c binds to KTYPE')
        p.add_argument('--section', type=str, help='Memory section for arrays')
        p.add_argument('--channels', type=int)
        p.add_argument('--sites', type=int)
        p.add_argument('--layout', choices=('dense', 'csr'))
        p.add_argument('output', type=pathlib.Path, help='Output header file path')
        return p

    def emit_header(self, **p):
        mode = p.get('mode', 'fp16x4')
        if mode not in MODES:
            raise ValueError(f"unknown mode '{mode}', pick one of {list(MODES)}")
        lanes, dt, ctype = MODES[mode]

        kernel = p.get('kernel', 'simd')
        if (kernel, mode) not in KERNELS:
            valid = sorted({k for k, _ in KERNELS})
            raise ValueError(
                f"kernel={kernel!r} with mode={mode!r} is not a kernel that "
                f"exists; kernels are {valid}")
        kernel_id, need_unroll = KERNELS[(kernel, mode)]

        layout = p.get('layout', 'dense')
        if layout not in ('dense', 'csr'):
            raise ValueError("layout must be 'dense' or 'csr'")
        if layout == 'csr':
            return self.emit_csr(lanes, dt, ctype, kernel_id, **p)

        C       = int(p['channels'])
        sites   = int(p['sites'])
        eps     = float(p.get('eps', 1e-5))
        workers = int(p['num_workers'])
        unroll  = int(p['unroll'])
        section = p.get('section')
        use_bias = bool(p.get('conv_bias', False))

        # -- shape / work-split constraints --------------------------------
        # The kernel addresses x, y and the kappa/lambda table through 2D SSR
        # streams with no remainder handling, so the work must tile the cores
        # exactly. Caught here so the message names the knob to turn.
        if C % lanes:
            raise ValueError(f"channels={C} must be divisible by lanes={lanes}")
        cwords = C // lanes
        if need_unroll is not None and unroll != need_unroll:
            raise ValueError(
                f"kernel={kernel!r} implements exactly {need_unroll} chain(s), "
                f"so unroll must be {need_unroll}, not {unroll}")
        tile = workers * unroll
        if cwords % tile:
            raise ValueError(
                f"channels/lanes = {cwords} words must be divisible by "
                f"num_workers*unroll = {workers}*{unroll} = {tile}; "
                f"pick channels as a multiple of {tile*lanes}")

        # -- trained BN tensors -------------------------------------------
        rng = np.random.default_rng(int(p.get('seed', 0)))
        gamma = rng.normal(1.0, 0.25, C)
        beta  = rng.normal(0.0, 0.25, C)
        mean  = rng.normal(0.0, 0.50, C)
        var   = rng.gamma(2.0, 0.5, C) + 1e-3     # positive, torch-like spread
        bias  = rng.normal(0.0, 0.10, C) if use_bias else None

        stimulus = p.get('stimulus', 'random')
        if stimulus not in ('random', 'edge'):
            raise ValueError(f"unknown stimulus '{stimulus}', pick 'random' or 'edge'")

        cases = []
        if stimulus == 'edge':
            cases = edge_channels(dt, eps)
            if len(cases) > C:
                raise ValueError(f"{len(cases)} edge channels need channels >= {len(cases)}")
            for c, (_n, g, b, m, v, _w) in enumerate(cases):
                gamma[c], beta[c], mean[c], var[c] = g, b, m, v
                if bias is not None:
                    bias[c] = 0.0          # keep the documented kappa/lambda exact

        kappa, lam = fold(gamma, beta, mean, var, eps, bias)

        # -- stimulus ------------------------------------------------------
        scale = float(p.get('input_scale', 1.0))
        x = (rng.normal(0.0, scale, (sites, C))).astype(dt)
        if stimulus == 'edge':
            ex = edge_x(dt, sites)
            x[:len(ex), 0] = ex

        kap_l, lam_l = dt(kappa), dt(lam)
        golden = bn_apply(x, kap_l, lam_l, dt)

        # -- kappa/lambda stream layout ------------------------------------
        # One SSR carries both tables, because x, y and (kappa, lambda) are four
        # operands against three SSRs. The kernel pops kappa then lambda for
        # each of `unroll` chains in turn, so the table is laid out in exactly
        # that order: per group of `unroll` words, the unroll kappa words first,
        # then the unroll lambda words. Reordering this silently desynchronises
        # the stream from the arithmetic -- it does not fail loudly.
        groups = cwords // unroll
        kl = np.concatenate([kap_l.reshape(groups, unroll, lanes),
                             lam_l.reshape(groups, unroll, lanes)],
                            axis=1).reshape(-1)
        assert kl.size == 2 * C

        cwpc   = cwords // workers            # channel words per core
        blocks = cwpc * sites // unroll       # frep trip count per core

        print(f"mode = {mode}  ({lanes} x {np.dtype(dt).name} per 64-bit word)")
        print(f"channels = {C}  sites = {sites}  channel words = {cwords}")
        print(f"conv_bias = {use_bias}  ->  lambda = "
              f"{'beta + kappa*(bias - mean)' if use_bias else 'beta - mean*kappa'}")
        print(f"eps = {eps:g}   kappa range [{kappa.min():.4g}, {kappa.max():.4g}]"
              f"   lambda range [{lam.min():.4g}, {lam.max():.4g}]")
        print(f"work split: {workers} workers x {unroll} chains, "
              f"{cwpc} channel words/core, {blocks} frep blocks/core")

        # How far the lane dtype strays from an exact evaluation -- diagnostic
        # only. The golden follows the hardware, so a nonzero count is expected
        # for fp16 and is not an error.
        ideal = (x.astype(np.float64) * kappa + lam).astype(dt)
        print(f"lane-dtype vs float64 mismatches = "
              f"{int(np.count_nonzero(ideal != golden))}/{golden.size}"
              "  (expected nonzero for fp16: golden follows the hardware)")

        if cases:
            report_edge_cases(cases, kap_l, lam_l, x, golden, dt, eps)

        itemsize = np.dtype(dt).itemsize
        validate_tcdm_footprint((2 * x.size + kl.size) * itemsize, silent=True)

        h  = emit_license() + "\n"
        h += f"// Mode: {mode}  ({lanes}x {ctype} per 64-bit word)\n"
        h += f"// BatchNorm at inference: y = kappa*x + lambda, per channel.\n"
        h += f"// eps={eps:g}  conv_bias={use_bias}\n"
        h += f"// Golden evaluated in {np.dtype(dt).name}, op-for-op (mul then add)\n\n"

        h += f"#define CHANNELS       {C}\n"
        h += f"#define SITES          {sites}\n"
        h += f"#define SIMD_COLS      {lanes}\n"
        h += f"#define LANE_T         {ctype}\n"
        h += f"#define CWORDS         {cwords}\n"
        h += f"#define NUM_WORKERS    {workers}\n"
        h += f"#define UNROLL         {unroll}\n"
        h += f"#define CWORDS_PER_CORE {cwpc}\n"
        h += f"#define BLOCKS_PER_CORE {blocks}\n"
        h += f"#define TOTAL          {sites * C}\n"
        h += f"#define RES_WORDS      {sites * cwords}\n"
        h += f"#define KL_WORDS       {2 * cwords}\n\n"

        h += "// Kernel selection: `kernel` x `mode` in params.json. main.c binds\n"
        h += "// exactly one of these to KTYPE and has no other conditional.\n"
        for i, name in enumerate(KERNEL_IDS):
            h += f"#define {name:<21s} {i}\n"
        h += f"#define BN_KERNEL             {kernel_id}\n"
        h += f"#define BN_KERNEL_UNROLL      {unroll if need_unroll is None else need_unroll}\n"
        h += f"#define BN_LAYOUT_DENSE       0\n"
        h += f"#define BN_LAYOUT_CSR         1\n"
        h += f"#define BN_LAYOUT             BN_LAYOUT_DENSE\n\n"

        h += f"// x_vals / golden_y: [{sites} sites][{C} channels], row-major\n"
        h += f"// kl_vals: per group of {unroll} words, {unroll} kappa words then\n"
        h += f"//          {unroll} lambda words -- the kernel's pop order\n\n"

        h += format_array_definition(ctype, 'x_vals', x.flatten(),
                                     section=section) + "\n\n"
        h += format_array_definition(ctype, 'kl_vals', kl,
                                     section=section) + "\n\n"
        h += format_array_definition(ctype, 'golden_y', golden.flatten(),
                                     section=section) + "\n\n"
        return h

    # -----------------------------------------------------------------------
    #  CSR -> CSR: pattern-preserving BatchNorm over the stored nonzeros
    # -----------------------------------------------------------------------
    def emit_csr(self, lanes, dt, ctype, kernel_id, **p):
        mode     = p.get('mode', 'fp16x4')
        C        = int(p['channels'])
        sites    = int(p['sites'])
        eps      = float(p.get('eps', 1e-5))
        workers  = int(p['num_workers'])
        section  = p.get('section')
        use_bias = bool(p.get('conv_bias', False))
        density  = float(p.get('density', 0.4))
        scale    = float(p.get('input_scale', 1.0))
        rng      = np.random.default_rng(int(p.get('seed', 0)))

        kl_source = p.get('kl_source', 'expand')
        if kl_source not in ('host', 'expand'):
            raise ValueError("kl_source must be 'host' or 'expand'")

        # -- trained BN tensors -> the inference fold --------------------------
        gamma = rng.normal(1.0, 0.25, C)
        beta  = rng.normal(0.0, 0.25, C)
        mean  = rng.normal(0.0, 0.50, C)
        var   = rng.gamma(2.0, 0.5, C) + 1e-3
        bias  = rng.normal(0.0, 0.10, C) if use_bias else None
        kappa, lam = fold(gamma, beta, mean, var, eps, bias)
        kap_l, lam_l = dt(kappa), dt(lam)

        # -- a binary [sites, C] mask -> CSR, values with distinct magnitudes -
        # `mask` picks where the nonzeros are. BN is elementwise over the stored
        # entries, so only nnz drives the cost -- but the *indices* drive the
        # kappa/lambda gather, so the pattern is not cosmetic.
        mask = p.get('mask', 'bernoulli')
        if mask not in ('bernoulli', 'conv_out'):
            raise ValueError("mask must be 'bernoulli' or 'conv_out'")
        if mask == 'conv_out':
            # Exactly the container sla/conv1x1 emits: a 1x1 conv over a sparse
            # input has no element sparsity in its result, so its CSR keeps one
            # *dense* COUT-wide row per non-empty input site and drops the empty
            # ones (conv1x1/scripts/datagen.py, the "CSR-container output"
            # block). density is therefore not a free knob here -- it is
            # (sites - empty_sites)/sites -- and idcs is 0..C-1 repeated, a
            # sequential gather rather than a scattered one.
            empty = int(p.get('empty_sites', 0))
            if not 0 <= empty < sites:
                raise ValueError(f"empty_sites={empty} must be in [0, {sites})")
            m = np.zeros((sites, C), dtype=bool)
            m[:sites - empty] = True
            density = (sites - empty) / sites
        else:
            m = (rng.random((sites, C)) < density)
        ptr = np.zeros(sites + 1, dtype=np.uint32)
        idcs = []
        for s in range(sites):
            a = np.flatnonzero(m[s]).astype(np.uint16)
            idcs.append(a)
            ptr[s + 1] = ptr[s] + a.size
        idcs = (np.concatenate(idcs) if len(idcs) else np.zeros(0, np.uint16))
        nnz = int(ptr[-1])
        if nnz == 0:
            raise ValueError("every row empty; nothing to measure")
        x = rng.normal(0.0, scale, nnz).astype(dt)

        # golden: two roundings, op-for-op, in the lane dtype
        gy = bn_apply(x, kap_l[idcs], lam_l[idcs], dt)

        # -- pad the nonzeros so packed words tile the workers --------------
        tile = lanes * workers
        nnz_pad = ((nnz + tile - 1) // tile) * tile
        x_pad = np.zeros(nnz_pad, dtype=dt); x_pad[:nnz] = x
        idcs_pad = np.zeros(nnz_pad, dtype=np.uint16); idcs_pad[:nnz] = idcs
        nnz_words = nnz_pad // lanes
        wpc = nnz_words // workers

        print(f"mode = {mode}  layout = csr  ({lanes} x {np.dtype(dt).name})")
        print(f"channels = {C}  sites = {sites}  density = {density:.3f}")
        print(f"conv_bias = {use_bias}  nnz = {nnz}  padded to {nnz_pad} "
              f"({nnz_words} words, {wpc}/core over {workers} workers)")
        print(f"kl_source = {kl_source}  -- "
              + ("kappa/lambda gathered host-side (2*nnz lane values shipped): "
                 "measures the arithmetic alone"
                 if kl_source == 'host' else
                 f"built on-chip by bn_csr_expand_* from two [{C}] fp64 tables, "
                 f"timed as its own stage"))
        print(f"kappa range [{kappa.min():.4g}, {kappa.max():.4g}]  "
              f"lambda range [{lam.min():.4g}, {lam.max():.4g}]")
        ideal = (x.astype(np.float64) * kappa[idcs] + lam[idcs]).astype(dt)
        print(f"lane-dtype vs float64 mismatches = "
              f"{int(np.count_nonzero(ideal != gy))}/{nnz}"
              "  (expected nonzero for fp16: golden follows the hardware)")

        itemsize = np.dtype(dt).itemsize
        validate_tcdm_footprint(
            (2 * nnz_words + 2 * C // lanes) * 8 + nnz_pad * 2 + 2 * nnz_words * 8,
            silent=True)

        h  = emit_license() + "\n"
        h += f"// Mode: {mode}  layout: csr  ({lanes}x {ctype} per 64-bit word)\n"
        h += f"// Pattern-preserving BatchNorm: y_vals[k] = kappa[idcs[k]]*x_vals[k]\n"
        h += f"//   + lambda[idcs[k]], ptr/idcs unchanged. eps={eps:g} "
        h += f"conv_bias={use_bias}\n"
        h += f"// Golden in {np.dtype(dt).name}, op-for-op (mul then add).\n\n"

        h += f"#define CHANNELS       {C}\n"
        h += f"#define SITES          {sites}\n"
        h += f"#define SIMD_COLS      {lanes}\n"
        h += f"#define LANE_T         {ctype}\n"
        h += f"#define NUM_WORKERS    {workers}\n"
        h += f"#define UNROLL         1\n"
        h += f"#define NNZ            {nnz}\n"
        h += f"#define NNZ_PAD        {nnz_pad}\n"
        h += f"#define NNZ_WORDS      {nnz_words}\n"
        h += f"#define WORDS_PER_CORE {wpc}\n"
        h += f"#define RES_WORDS      {nnz_words}\n"
        h += f"#define TOTAL          {nnz}\n\n"

        for i, name in enumerate(KERNEL_IDS):
            h += f"#define {name:<21s} {i}\n"
        h += f"#define BN_KERNEL             {kernel_id}\n"
        h += f"#define BN_KERNEL_UNROLL      1\n"
        h += f"#define BN_LAYOUT_DENSE       0\n"
        h += f"#define BN_LAYOUT_CSR         1\n"
        h += f"#define BN_LAYOUT             BN_LAYOUT_CSR\n"
        h += f"#define BN_KL_HOST            0\n"
        h += f"#define BN_KL_EXPAND          1\n"
        h += f"#define BN_KL_SOURCE          " \
             f"{'BN_KL_EXPAND' if kl_source == 'expand' else 'BN_KL_HOST'}\n"
        # The expand packs `lanes` gathered values per word, so it is selected
        # by mode alone -- not by `kernel`. That is what lets the plain-C apply
        # pair with the same expand its SIMD sibling uses.
        h += f"#define BN_EXPAND_FP64        0\n"
        h += f"#define BN_EXPAND_FP32X2      1\n"
        h += f"#define BN_EXPAND_FP16X4      2\n"
        expand_id = {1: 'BN_EXPAND_FP64', 2: 'BN_EXPAND_FP32X2',
                     4: 'BN_EXPAND_FP16X4'}[lanes]
        h += f"#define BN_EXPAND             {expand_id}\n\n"

        h += f"// x_vals: [{nnz_pad}] flat lane values, padded with 0\n"
        h += f"// golden_y_vals: [{nnz}] BN over the real nonzeros\n"
        h += f"// golden_idcs / golden_ptrs: unchanged CSR structure\n\n"

        h += format_array_definition(ctype, 'x_vals', x_pad, section=section) + "\n\n"

        # -- the kappa/lambda stream, per kl_source -------------------------
        # Both sources must yield the SAME interleaved stream, bit for bit, so
        # one golden serves both. That is why the expand tables are the
        # *already lane-rounded* fold widened back to double: fp64 -> fp32 ->
        # fp16 through the kernel's fcvt/vfcpk is then exact, and no
        # double-rounding gap opens between the two paths.
        groups = nnz_pad // lanes
        kl = np.concatenate([
            np.stack([kap_l[idcs_pad].reshape(groups, lanes),
                      lam_l[idcs_pad].reshape(groups, lanes)], axis=1)
        ]).reshape(-1).astype(dt)
        assert kl.size == 2 * nnz_pad

        if kl_source == 'host':
            h += f"// kl_vals: [{2*nnz_pad}] per group of {lanes} nonzeros,\n"
            h += f"//          {lanes} kappa lanes then {lanes} lambda lanes --\n"
            h += f"//          gathered here, so the kernel is arithmetic only\n\n"
            h += format_array_definition(ctype, 'kl_vals', kl,
                                         section=section) + "\n\n"
        else:
            h += f"// idcs_vals:  [{nnz_pad}] channel of each nonzero, padded with 0\n"
            h += f"// kappa_d_vals / lambda_d_vals: [{C}] the folded affine, lane-\n"
            h += f"//          rounded then widened to fp64 -- the indirect SSR\n"
            h += f"//          addresses 8-byte words only (bn.h)\n"
            h += f"// golden_kl: [{2*nnz_pad}] what bn_csr_expand_* must produce\n\n"
            h += format_array_definition('uint16_t', 'idcs_vals', idcs_pad,
                                         section=section) + "\n\n"
            h += format_array_definition('double', 'kappa_d_vals',
                                         kap_l.astype(np.float64),
                                         section=section) + "\n\n"
            h += format_array_definition('double', 'lambda_d_vals',
                                         lam_l.astype(np.float64),
                                         section=section) + "\n\n"
            h += format_array_definition(ctype, 'golden_kl', kl,
                                         section=section) + "\n\n"

        h += format_array_definition(ctype, 'golden_y_vals', gy, section=section) + "\n\n"
        h += format_array_definition('uint16_t', 'golden_idcs', idcs,
                                     section=section) + "\n\n"
        h += format_array_definition('uint32_t', 'golden_ptrs', ptr,
                                     section=section) + "\n\n"
        return h

    def main(self):
        args = self.parser().parse_args()
        with args.cfg.open() as f:
            param = json5.loads(f.read())
        for key in ('kernel', 'mode', 'section', 'channels', 'sites', 'layout'):
            if getattr(args, key) is not None:
                param[key] = getattr(args, key)
        with open(args.output, 'w') as f:
            f.write(self.emit_header(**param))
        print(f"\nWrote {args.output}  ({args.output.stat().st_size} bytes)")


if __name__ == '__main__':
    BNDataGen().main()
