#!/usr/bin/env python3
# Copyright 2026 ETH Zurich and University of Bologna.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0
#
# Generates data.h for the standalone LIF (Leaky Integrate-and-Fire) kernel.
#
# The golden spike train is produced by simulating the neuron *in the lane
# dtype*, operation for operation, in the same order the assembly executes --
# including the fused multiply-accumulate. fp16 membrane potentials drift
# enough that a float64 reference disagrees on roughly 1 in 6000 spike trains,
# so a float64 golden would produce spurious failures. See lif_step() below.
#
# Usage:
#   datagen.py -c data/params.json --section=".data" build/data.h
#
# ---------------------------------------------------------------------------
#  The knobs in data/params.json, which carries no comments of its own
# ---------------------------------------------------------------------------
#   kernel        which kernel main.c binds to KTYPE. "simd" (4 interleaved
#                 chains, any mode), "scalar" (1 chain, fp64 only) or
#                 "plain_c" (the C reference, any mode). Validated against
#                 `mode` and `unroll` by the KERNELS table below and emitted as
#                 LIF_KERNEL -- there is no -D flag for this, on purpose:
#                 data.h depends on params.json so `make` always rebuilds,
#                 where it does not track *_DEFS (notes/build-run-measure.md).
#   mode          result layout: how many lanes share one 64-bit word.
#                 fp64 = 1x double, fp32x2 = 2x float, fp16x4 = 4x __fp16.
#   timesteps     LIF steps. neurons is N*D flattened: one independent state
#   neurons       per neuron. The STAtten default slice is N=4 x D=96 = 384;
#                 128 is the smallest size that still tiles the default work
#                 split (neurons/lanes must be a multiple of
#                 num_workers*unroll = 32), which keeps RTL simulation short.
#   tau           LIF hyperparameters, SpikingJelly LIFNode semantics:
#   v_threshold     decay_input=true :  H[t] = V[t-1] + (X[t] - V[t-1])/tau
#   v_reset         decay_input=false:  H[t] = V[t-1] - V[t-1]/tau + X[t]
#   decay_input     S[t] = (H[t] >= v_threshold)     <-- note >=, not >
#                   V[t] = H[t]*(1 - S[t])           (hard reset)
#                 Both charge variants collapse to H = V*k1 + X*k2 on the
#                 kernel side, so datagen emits K1/K2 and the assembly never
#                 branches on decay_input. Only v_reset = 0.0 is implemented.
#   num_workers   work split; `unroll` independent membrane chains are kept in
#   unroll        flight to hide the FPU latency of the 8-instruction body.
#                 Must satisfy neurons/lanes % (num_workers*unroll) == 0.
#   stimulus      synthetic, standing in for Q(K^T V)*alpha until that exists.
#   input_max       "random" - every neuron uniform random.
#   input_scale     "edge"   - the leading neurons are the deterministic edge
#   seed                       battery below (exact threshold, +-1 ULP, hard
#                              reset, fused MAC, saturation, denormals); the
#                              rest stay random, so it is strictly more
#                              coverage at the same shape and work split.
#                 report_edge_cases() re-derives each case from the golden and
#                 fails the build if one contradicts the documented semantics.
#   section       dead knob. datagen.mk always passes --section="0 0SECTION)"
#                 and SECTION defaults to empty, and the CLI override wins over
#                 the config, so this never reaches the emitted arrays.

import argparse
import json5
import pathlib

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
# This is the KTYPE table: main.c binds one kernel from the LIF_KERNEL value
# emitted below, and has no other conditional in it (CLAUDE.md). Adding a
# kernel means adding a row here, an enum value, and one arm in main.c.
KERNELS = {
    ('plain_c', 'fp64'):   ('LIF_KERNEL_PLAIN_C', None),
    ('plain_c', 'fp32x2'): ('LIF_KERNEL_PLAIN_C', None),
    ('plain_c', 'fp16x4'): ('LIF_KERNEL_PLAIN_C', None),
    ('scalar',  'fp64'):   ('LIF_KERNEL_SCALAR',  1),
    ('simd',    'fp64'):   ('LIF_KERNEL_FP64',    4),
    ('simd',    'fp32x2'): ('LIF_KERNEL_FP32X2',  4),
    ('simd',    'fp16x4'): ('LIF_KERNEL_FP16X4',  4),
}

# The numeric values main.c compares against. Order is arbitrary but must match
# nothing else -- the names are the interface.
KERNEL_IDS = [
    'LIF_KERNEL_PLAIN_C',
    'LIF_KERNEL_SCALAR',
    'LIF_KERNEL_FP64',
    'LIF_KERNEL_FP32X2',
    'LIF_KERNEL_FP16X4',
]


def lif_step(V, X, k1, k2, vth, dt):
    """One timestep for a whole neuron vector, mirroring the assembly exactly.

    The kernel emits, per 64-bit word:
        vfmul   H, V, K1        H = V*k1                     (rounds once)
        vfmac   H, X, K2        H = X*k2 + H     FUSED       (rounds once)
        vfsub   D, H, VTH
        vfsgnjn M, ONES, D      M = -sign(D)
        vfsgnj  D, ONES, D      D = +sign(D)
        vfmax   S, D, ZEROS     S = max(sign(D), 0)   -> {0,1}
        vfmax   M, M, ZEROS     M = 1 - S
        vfmul   V, H, M         hard reset to zero

    float64 is used only as the *exact* intermediate for the fused
    multiply-accumulate; every value that the hardware would hold in a register
    is rounded back to `dt` here.
    """
    H = dt(V * k1)                                  # vfmul: single rounding
    H = dt(np.float64(X) * np.float64(k2) + np.float64(H))   # vfmac: fused
    D = dt(H - vth)
    # sign(D) with IEEE semantics: D == +0.0 has a clear sign bit, so a
    # membrane sitting exactly on the threshold fires -- matching SpikingJelly's
    # heaviside(x) = (x >= 0). The paper's text writes a strict '>'.
    S = dt(np.maximum(np.copysign(dt(1.0), D), dt(0.0)))
    M = dt(np.maximum(-np.copysign(dt(1.0), D), dt(0.0)))
    return dt(H * M), S


def simulate(X, k1, k2, vth, dt):
    """X is [timesteps, neurons]; returns the spike train, same shape."""
    V = np.zeros(X.shape[1], dtype=dt)
    S = np.empty_like(X)
    for t in range(X.shape[0]):
        V, S[t] = lif_step(V, X[t], k1, k2, vth, dt)
    return S


def edge_cases(T, k1, k2, vth, dt):
    """Deterministic single-neuron stimuli that probe the corners of the body.

    Neurons are independent, so one neuron == one test case and a whole battery
    fits inside the ordinary kernel launch -- no separate harness. Each entry is
    (name, stimulus[T], what the kernel must do).

    The interesting corners are all in the compare-free Heaviside: the spike is
    max(sign(H - vth), 0), so behaviour hinges on the *sign bit* of H - vth.
    IEEE gives x - x = +0.0 with the sign bit clear, hence exact equality must
    fire -- that is SpikingJelly's heaviside(x) = (x >= 0), whereas the STAtten
    paper's text writes a strict '>'. One ULP either side of the threshold is
    what separates the two readings, so both are pinned here.
    """
    one, zero = dt(1.0), dt(0.0)
    fin = np.finfo(dt)
    cases = []

    def add(name, vals, expect):
        v = np.zeros(T, dtype=dt)
        v[:min(len(vals), T)] = np.asarray(vals[:T], dtype=dt)
        cases.append((name, v, expect))

    # x that drives H exactly onto the threshold from rest: V=0 so H = dt(x*k2).
    # Exact whenever k2 is a power of two (tau=2 -> k2=0.5), which is the common
    # case; the caller's diagnostic reports it if the landing is not exact.
    x_at = dt(np.float64(vth) / np.float64(k2))
    x_lo = np.nextafter(x_at, dt(-np.inf), dtype=dt)
    x_hi = np.nextafter(x_at, dt(np.inf), dtype=dt)

    add('exact-threshold', [x_at], 'spike at t0 (>= semantics; +0.0 sign bit clear)')
    add('one-ulp-below',   [x_lo], 'no spike -- the strict-> reading would also stay silent')
    add('one-ulp-above',   [x_hi], 'spike at t0')
    add('all-zero',        [],     'never spikes; membrane stays 0')
    add('negative',        [-x_at], 'no spike; H-vth < 0')
    add('negative-large',  [dt(-fin.max)] * T, 'never spikes; no NaN from -inf paths')
    add('max-representable', [fin.max], 'spike at t0; must not produce NaN')
    add('tiny',            [fin.tiny], 'no spike; smallest normal must not round up to fire')
    add('tiny-negative',   [-fin.tiny], 'no spike')
    add('spike-every-step', [x_hi] * T, 'spikes at every t; reset must fire every step')
    add('reset-then-idle', [x_hi] + [0.0] * (T - 1),
        'spike at t0 only -- V must be reset to 0, not left at H')
    add('alternating',     [x_hi if t % 2 == 0 else dt(0.0) for t in range(T)],
        'spikes on even t only')

    # Sub-threshold input that only crosses once the membrane has integrated:
    # steady state is x*k2/(1-k1) = x*k2*tau, so pick x below vth/k2 but with
    # x*k2*tau above vth. This is the only case that fails if the V->V carry
    # across frep iterations is broken.
    x_slow = dt(np.float64(x_at) * 0.75)
    add('subthreshold-accum', [x_slow] * T,
        'silent at t0, fires later once V has integrated')

    # Land on the threshold through the *fused* multiply-accumulate, with both
    # terms nonzero: H = dt(V*k1) + x*k2 rounded once. An unfused reference
    # rounds twice and can miss the threshold by an ULP, so this is the case
    # that catches a golden model that forgets vfmac is fused.
    v0 = dt(x_slow * k2)                       # H after t0 (sub-threshold, no spike)
    x_fused = dt((np.float64(vth) - np.float64(dt(v0 * k1))) / np.float64(k2))
    add('fused-mac-exact', [x_slow, x_fused],
        'silent at t0, exact-threshold spike at t1 through the fused MAC')

    return cases


def edge_stimulus(T, neurons, k1, k2, vth, dt, rng, input_max, input_scale):
    """[T, neurons] stimulus whose leading neurons are the edge-case battery.

    The remaining neurons keep the ordinary random stimulus, so switching this
    on adds coverage rather than trading it away -- and the shape, and therefore
    the work split, is untouched.
    """
    cases = edge_cases(T, k1, k2, vth, dt)
    if len(cases) > neurons:
        raise ValueError(
            f"{len(cases)} edge cases need at least that many neurons, got {neurons}")
    X = (rng.integers(0, input_max + 1, size=(T, neurons)) * input_scale).astype(dt)
    for i, (_, v, _) in enumerate(cases):
        X[:, i] = v
    return X, cases


def report_edge_cases(cases, golden, k1, k2, vth, dt):
    """Print the battery and check each case actually probes what it claims.

    A corner case that silently stops being a corner -- because a parameter
    change moved the threshold out of the lane dtype, say -- is worse than no
    case at all, since it still passes. So the intent is re-derived here from
    the golden rather than trusted, and anything that no longer bites is called
    out as SLACK. Raises on a genuine contradiction.
    """
    # Does the exact-threshold case really land on the threshold? Only true when
    # vth/k2 is representable and k2 is a power of two; otherwise the ULP triple
    # below straddles the wrong point and those three cases go slack.
    x_at = dt(np.float64(vth) / np.float64(k2))
    landed = dt(x_at * k2) == vth

    # name -> (predicate on the [T] spike train, description of the invariant)
    T = golden.shape[0]
    inv = {
        'exact-threshold':   (lambda s: s[0] == 1, 'must fire at t0'),
        'one-ulp-below':     (lambda s: s[0] == 0, 'must stay silent at t0'),
        'one-ulp-above':     (lambda s: s[0] == 1, 'must fire at t0'),
        'all-zero':          (lambda s: not s.any(), 'must never fire'),
        'negative':          (lambda s: not s.any(), 'must never fire'),
        'negative-large':    (lambda s: not s.any(), 'must never fire'),
        'max-representable': (lambda s: s[0] == 1, 'must fire at t0'),
        'tiny':              (lambda s: not s.any(), 'must never fire'),
        'tiny-negative':     (lambda s: not s.any(), 'must never fire'),
        'spike-every-step':  (lambda s: s.all(), 'must fire at every t'),
        'reset-then-idle':   (lambda s: s[0] == 1 and not s[1:].any(),
                              'must fire at t0 only -- proves the hard reset'),
        'subthreshold-accum': (lambda s: s[0] == 0 and s.any(),
                               'must be silent at t0 then fire -- proves the V carry'),
        'fused-mac-exact':   (lambda s: s[0] == 0 and (T < 2 or s[1] == 1),
                              'must fire at t1 -- proves the MAC is fused'),
    }
    # These three only mean anything if the threshold is exactly representable.
    ulp_dependent = {'exact-threshold', 'one-ulp-below', 'one-ulp-above',
                     'fused-mac-exact'}

    print(f"\nedge-case battery: {len(cases)} deterministic neurons "
          f"(threshold {'lands exactly' if landed else 'NOT exactly representable'})")
    slack, bad = [], []
    for i, (name, stim, expect) in enumerate(cases):
        s = golden[:, i]
        train = ''.join('1' if v else '0' for v in s)
        mark = ' '
        if name in inv:
            ok, what = inv[name]
            if not ok(s):
                if name in ulp_dependent and not landed:
                    slack.append(f"{name}: {what} (threshold not representable)")
                    mark = '~'
                else:
                    bad.append(f"{name}: {what}, got spikes '{train}'")
                    mark = 'X'
        print(f"  {mark} n={i:<3} {name:<20} x={np.array2string(stim.astype(np.float64), precision=4, max_line_width=200):<44} spikes={train}")

    if slack:
        print("  SLACK (case no longer probes its corner, not a failure):")
        for m in slack:
            print(f"    ~ {m}")
    if bad:
        raise AssertionError(
            "edge-case golden contradicts the documented LIF semantics:\n  " +
            "\n  ".join(bad))
    print(f"  all {len(cases)} cases consistent with the documented semantics")


class LIFDataGen(DataGen):

    def parser(self):
        p = argparse.ArgumentParser(
            description='Generate data.h for the standalone LIF kernel on Snitch')
        p.add_argument('-c', '--cfg', type=pathlib.Path, required=True,
                       help='JSON5 config file (mode, tau, v_threshold, ...)')
        p.add_argument('--mode', choices=list(MODES),
                       help='result layout: lanes packed per 64-bit word')
        p.add_argument('--kernel', choices=sorted({k for k, _ in KERNELS}),
                       help='which kernel main.c binds to KTYPE')
        p.add_argument('--section', type=str, help='Memory section for arrays (e.g. ".l1")')
        p.add_argument('--timesteps', type=int)
        p.add_argument('--neurons', type=int)
        p.add_argument('output', type=pathlib.Path, help='Output header file path')
        return p

    def emit_header(self, **p):
        mode = p.get('mode', 'fp16x4')
        if mode not in MODES:
            raise ValueError(f"unknown mode '{mode}', pick one of {list(MODES)}")
        lanes, dt, ctype = MODES[mode]

        # -- which kernel ---------------------------------------------------
        # The variant lives in params.json, not in a -D flag, so data.h and the
        # binary cannot disagree and `make` always rebuilds on a change
        # (CLAUDE.md, "one KTYPE binding").
        kernel = p.get('kernel', 'simd')
        if (kernel, mode) not in KERNELS:
            valid = sorted({k for k, _ in KERNELS})
            raise ValueError(
                f"kernel={kernel!r} with mode={mode!r} is not a kernel that "
                f"exists; kernels are {valid} and 'scalar' is fp64 only")
        kernel_id, need_unroll = KERNELS[(kernel, mode)]

        T       = int(p['timesteps'])
        neurons = int(p['neurons'])
        tau     = float(p['tau'])
        vth     = float(p['v_threshold'])
        vreset  = float(p['v_reset'])
        workers = int(p['num_workers'])
        unroll  = int(p['unroll'])
        section = p.get('section')

        # -- shape / work-split constraints -------------------------------
        # The kernel addresses the input purely through a 3D SSR stream
        # (lane word -> timestep -> block) with no remainder handling, so the
        # work must tile the cores exactly. Caught here rather than in C so the
        # message names the knob to turn.
        if neurons % lanes:
            raise ValueError(f"neurons={neurons} must be divisible by lanes={lanes}")
        words = neurons // lanes
        if need_unroll is not None and unroll != need_unroll:
            raise ValueError(
                f"kernel={kernel!r} implements exactly {need_unroll} chain(s), "
                f"so unroll must be {need_unroll}, not {unroll}")

        tile = workers * unroll
        if words % tile:
            raise ValueError(
                f"neurons/lanes = {words} words must be divisible by "
                f"num_workers*unroll = {workers}*{unroll} = {tile}; "
                f"pick neurons as a multiple of {tile*lanes}")
        if vreset != 0.0:
            # V = H*(1-S) + v_reset*S needs one extra vfmac per neuron per step.
            raise NotImplementedError(
                "only v_reset = 0.0 (hard reset to zero) is implemented; "
                "a nonzero reset needs an extra vfmac in the kernel body")

        # -- charge coefficients ------------------------------------------
        # decay_input=True :  H = V + (X - V)/tau  = V*(1-1/tau) + X*(1/tau)
        # decay_input=False:  H = V - V/tau + X    = V*(1-1/tau) + X*1
        # (both with v_reset = 0)
        k1 = 1.0 - 1.0 / tau
        k2 = (1.0 / tau) if p.get('decay_input', True) else 1.0

        # -- stimulus ------------------------------------------------------
        # "random" is the uniform synthetic drive; "edge" overwrites the leading
        # neurons with the deterministic battery from edge_cases() and leaves the
        # rest random, so it is strictly more coverage at the same shape.
        stimulus = p.get('stimulus', 'random')
        if stimulus not in ('random', 'edge'):
            raise ValueError(f"unknown stimulus '{stimulus}', pick 'random' or 'edge'")
        rng = np.random.default_rng(int(p.get('seed', 0)))
        input_max   = int(p.get('input_max', 4))
        input_scale = float(p.get('input_scale', 1.0))

        cases = []
        if stimulus == 'edge':
            X, cases = edge_stimulus(T, neurons, dt(k1), dt(k2), dt(vth), dt,
                                     rng, input_max, input_scale)
        else:
            X = (rng.integers(0, input_max + 1, size=(T, neurons))
                 * input_scale).astype(dt)

        golden = simulate(X, dt(k1), dt(k2), dt(vth), dt)

        # Diagnostic only: how far the lane dtype strays from an ideal neuron.
        ideal = simulate(X.astype(np.float64), k1, k2, vth, np.float64)
        drift = int(np.count_nonzero(ideal.astype(dt) != golden))
        rate = np.count_nonzero(golden) / golden.size

        print(f"mode = {mode}  ({lanes} x {np.dtype(dt).name} per 64-bit word)")
        print(f"timesteps = {T}  neurons = {neurons}  words/step = {words}")
        print(f"tau = {tau}  ->  K1 = {k1:.17g}  K2 = {k2:.17g}   v_th = {vth}")
        print(f"work split: {workers} workers x {unroll} chains, "
              f"{words // tile} blocks/worker")
        print(f"spike rate = {rate:.4f}")
        print(f"lane-dtype vs float64 spike mismatches = {drift}/{golden.size}"
              "  (expected nonzero for fp16: golden follows the hardware)")

        if cases:
            report_edge_cases(cases, golden, dt(k1), dt(k2), dt(vth), dt)

        validate_tcdm_footprint(2 * X.size * np.dtype(dt).itemsize, silent=True)

        h  = emit_license() + "\n"
        h += f"// Mode: {mode}  ({lanes}x {ctype} per 64-bit word)\n"
        h += f"// LIF: tau={tau} v_threshold={vth} v_reset={vreset} " \
             f"decay_input={p.get('decay_input', True)}\n"
        h += f"// Golden simulated in {np.dtype(dt).name} (op-for-op, fused MAC)\n\n"

        h += f"#define TIMESTEPS      {T}\n"
        h += f"#define NEURONS        {neurons}\n"
        h += f"#define SIMD_COLS      {lanes}\n"
        h += f"#define LANE_T         {ctype}\n"
        h += f"#define WORDS          {words}\n"
        h += f"#define NUM_WORKERS    {workers}\n"
        h += f"#define UNROLL         {unroll}\n"
        h += f"#define LIF_K1         {k1:.17g}\n"
        h += f"#define LIF_K2         {k2:.17g}\n"
        h += f"#define LIF_VTH        {vth:.17g}\n"
        h += f"#define TOTAL          {T * neurons}\n"
        h += f"#define RES_WORDS      {T * words}\n\n"

        # The KTYPE enum. Every value is emitted, not just the chosen one, so
        # main.c's selection block can name them all and its #else can fail on
        # anything unhandled.
        h += "// Kernel selection: `kernel` x `mode` in params.json. main.c binds\n"
        h += "// exactly one of these to KTYPE and has no other conditional.\n"
        for i, name in enumerate(KERNEL_IDS):
            h += f"#define {name:<22s} {i}\n"
        h += f"#define LIF_KERNEL             {kernel_id}\n"
        h += f"#define LIF_KERNEL_UNROLL      {unroll if need_unroll is None else need_unroll}\n\n"
        h += f"// x_vals / golden_spikes: [{T} timesteps][{neurons} neurons], row-major\n\n"

        h += format_array_definition(ctype, 'x_vals', X.flatten(),
                                     section=section) + "\n\n"
        h += format_array_definition(ctype, 'golden_spikes', golden.flatten(),
                                     section=section) + "\n\n"
        return h

    def main(self):
        args = self.parser().parse_args()
        with args.cfg.open() as f:
            param = json5.loads(f.read())
        for key in ('kernel', 'mode', 'section', 'timesteps', 'neurons'):
            if getattr(args, key) is not None:
                param[key] = getattr(args, key)
        with open(args.output, 'w') as f:
            f.write(self.emit_header(**param))
        print(f"\nWrote {args.output}  ({args.output.stat().st_size} bytes)")


if __name__ == '__main__':
    LIFDataGen().main()
