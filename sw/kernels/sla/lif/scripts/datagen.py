#!/usr/bin/env python3
# Copyright 2026 ETH Zurich and University of Bologna.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0
#
# Generates data.h for the standalone LIF kernel. The golden is simulated in
# the lane dtype op-for-op (including fused MAC) so comparison is exact.
#
# Usage:  datagen.py -c data/params.json --section=".data" build/data.h
#
# ---------------------------------------------------------------------------
#  params.json knobs (the JSON file carries no comments)
# ---------------------------------------------------------------------------
#   kernel        "simd" | "scalar" (fp64 only) | "plain_c" | "packed"
#                 (fp32x2/fp16x4 only). Emitted as LIF_KERNEL via data.h.
#   mode          fp64 | fp32x2 | fp16x4 (lanes per 64-bit word).
#   timesteps     LIF steps.
#   neurons       independent neurons (N*D flattened). Must tile
#                 lanes * num_workers * unroll.
#   tau           LIF hyperparameters (SpikingJelly LIFNode):
#   v_threshold     H = V*K1 + X*K2, S = (H >= V_th), V = H*(1-S).
#   v_reset         Only v_reset = 0.0 implemented.
#   decay_input     true: K2 = 1/tau. false: K2 = 1.
#   num_workers   work split. unroll = chains in flight (must match kernel).
#   unroll
#   layout        "dense" | "compact" (drop all-zero neurons, exact).
#   density       fraction of [T, neurons] grid that is nonzero. Edge battery
#                 is exempt from masking.
#   work_split    "pad" (keep all workers, zero-pad) | "drop_workers"
#                 (minimise per-core work).
#   stimulus      "random" | "edge" (leading neurons are deterministic battery
#   input_max     probing threshold, reset, fused MAC, etc.).
#   input_scale   report_edge_cases() fails the build on contradictions.
#   seed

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
KERNELS = {
    ('plain_c', 'fp64'):   ('LIF_KERNEL_PLAIN_C', None),
    ('plain_c', 'fp32x2'): ('LIF_KERNEL_PLAIN_C', None),
    ('plain_c', 'fp16x4'): ('LIF_KERNEL_PLAIN_C', None),
    ('scalar',  'fp64'):   ('LIF_KERNEL_SCALAR',  1),
    ('simd',    'fp64'):   ('LIF_KERNEL_FP64',    4),
    ('simd',    'fp32x2'): ('LIF_KERNEL_FP32X2',  4),
    ('simd',    'fp16x4'): ('LIF_KERNEL_FP16X4',  4),
    ('packed',  'fp32x2'): ('LIF_KERNEL_PACKED_FP32X2', 4),
    ('packed',  'fp16x4'): ('LIF_KERNEL_PACKED_FP16X4', 4),
}

# Enum values for main.c; names are the interface, order is arbitrary.
KERNEL_IDS = [
    'LIF_KERNEL_PLAIN_C',
    'LIF_KERNEL_SCALAR',
    'LIF_KERNEL_FP64',
    'LIF_KERNEL_FP32X2',
    'LIF_KERNEL_FP16X4',
    'LIF_KERNEL_PACKED_FP32X2',
    'LIF_KERNEL_PACKED_FP16X4',
]


def lif_step(V, X, k1, k2, vth, dt):
    """One timestep mirroring the assembly op-for-op in dtype `dt`."""
    H = dt(V * k1)                                  # vfmul: single rounding
    H = dt(np.float64(X) * np.float64(k2) + np.float64(H))   # vfmac: fused
    D = dt(H - vth)
    # sign(D) with IEEE semantics: D == +0.0 has a clear sign bit, so a
    # membrane sitting exactly on the threshold fires, matching SpikingJelly's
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
    """Deterministic single-neuron stimuli probing the Heaviside corners.

    Returns (name, stimulus[T], expected behaviour) per case. IEEE +0.0 at
    exact equality means >= semantics; one ULP either side pins it.
    """
    one, zero = dt(1.0), dt(0.0)
    fin = np.finfo(dt)
    cases = []

    def add(name, vals, expect):
        v = np.zeros(T, dtype=dt)
        v[:min(len(vals), T)] = np.asarray(vals[:T], dtype=dt)
        cases.append((name, v, expect))

    # x that drives H exactly onto V_th from rest. Exact when k2 is a power of 2.
    x_at = dt(np.float64(vth) / np.float64(k2))
    x_lo = np.nextafter(x_at, dt(-np.inf), dtype=dt)
    x_hi = np.nextafter(x_at, dt(np.inf), dtype=dt)

    add('exact-threshold', [x_at], 'spike at t0 (>= semantics; +0.0 sign bit clear)')
    add('one-ulp-below',   [x_lo], 'no spike (the strict > reading would also stay silent)')
    add('one-ulp-above',   [x_hi], 'spike at t0')
    add('all-zero',        [],     'never spikes; membrane stays 0')
    add('negative',        [-x_at], 'no spike; H-vth < 0')
    add('negative-large',  [dt(-fin.max)] * T, 'never spikes; no NaN from -inf paths')
    add('max-representable', [fin.max], 'spike at t0; must not produce NaN')
    add('tiny',            [fin.tiny], 'no spike; smallest normal must not round up to fire')
    add('tiny-negative',   [-fin.tiny], 'no spike')
    add('spike-every-step', [x_hi] * T, 'spikes at every t; reset must fire every step')
    add('reset-then-idle', [x_hi] + [0.0] * (T - 1),
        'spike at t0 only, V must be reset to 0, not left at H')
    add('alternating',     [x_hi if t % 2 == 0 else dt(0.0) for t in range(T)],
        'spikes on even t only')

    # Sub-threshold per step, fires after integration. Catches broken V->V carry.
    x_slow = dt(np.float64(x_at) * 0.75)
    add('subthreshold-accum', [x_slow] * T,
        'silent at t0, fires later once V has integrated')

    # Exact threshold via the fused MAC with both terms nonzero. Catches a
    # golden that forgets vfmac rounds once.
    v0 = dt(x_slow * k2)                       # H after t0 (sub-threshold, no spike)
    x_fused = dt((np.float64(vth) - np.float64(dt(v0 * k1))) / np.float64(k2))
    add('fused-mac-exact', [x_slow, x_fused],
        'silent at t0, exact-threshold spike at t1 through the fused MAC')

    return cases


def edge_stimulus(T, neurons, k1, k2, vth, dt, rng, input_max, input_scale):
    """[T, neurons] stimulus with the edge battery in the leading neurons."""
    cases = edge_cases(T, k1, k2, vth, dt)
    if len(cases) > neurons:
        raise ValueError(
            f"{len(cases)} edge cases need at least that many neurons, got {neurons}")
    X = (rng.integers(0, input_max + 1, size=(T, neurons)) * input_scale).astype(dt)
    for i, (_, v, _) in enumerate(cases):
        X[:, i] = v
    return X, cases


def report_edge_cases(cases, golden, k1, k2, vth, dt):
    """Re-derive each case's intent from the golden; raise on contradictions.

    Cases that no longer probe their corner (e.g. threshold not representable)
    are reported as SLACK rather than silently passing.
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
                              'must fire at t0 only (proves the hard reset)'),
        'subthreshold-accum': (lambda s: s[0] == 0 and s.any(),
                               'must be silent at t0 then fire (proves the V carry)'),
        'fused-mac-exact':   (lambda s: s[0] == 0 and (T < 2 or s[1] == 1),
                              'must fire at t1 (proves the MAC is fused)'),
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
        p.add_argument('--layout', choices=('dense', 'compact'))
        p.add_argument('--density', type=float)
        p.add_argument('--work-split', dest='work_split',
                       choices=('pad', 'drop_workers'))
        p.add_argument('output', type=pathlib.Path, help='Output header file path')
        return p

    def emit_header(self, **p):
        mode = p.get('mode', 'fp16x4')
        if mode not in MODES:
            raise ValueError(f"unknown mode '{mode}', pick one of {list(MODES)}")
        lanes, dt, ctype = MODES[mode]

        # -- which kernel ---------------------------------------------------
        kernel = p.get('kernel', 'simd')
        if (kernel, mode) not in KERNELS:
            valid = sorted({k for k, _ in KERNELS})
            raise ValueError(
                f"kernel={kernel!r} with mode={mode!r} is not a kernel that "
                f"exists; kernels are {valid}, 'scalar' is fp64 only and "
                f"'packed' is fp32x2/fp16x4 only")
        kernel_id, need_unroll = KERNELS[(kernel, mode)]

        T       = int(p['timesteps'])
        neurons = int(p['neurons'])
        tau     = float(p['tau'])
        vth     = float(p['v_threshold'])
        vreset  = float(p['v_reset'])
        workers = int(p['num_workers'])
        unroll  = int(p['unroll'])
        section = p.get('section')

        layout     = p.get('layout', 'dense')
        density    = float(p.get('density', 1.0))
        work_split = p.get('work_split', 'pad')
        if layout not in ('dense', 'compact'):
            raise ValueError(f"unknown layout '{layout}', pick 'dense' or 'compact'")
        if work_split not in ('pad', 'drop_workers'):
            raise ValueError(
                f"unknown work_split '{work_split}', pick 'pad' or 'drop_workers'")
        if not 0.0 < density <= 1.0:
            raise ValueError(f"density={density} must be in (0, 1]")

        if neurons % lanes:
            raise ValueError(f"neurons={neurons} must be divisible by lanes={lanes}")
        if need_unroll is not None and unroll != need_unroll:
            raise ValueError(
                f"kernel={kernel!r} implements exactly {need_unroll} chain(s), "
                f"so unroll must be {need_unroll}, not {unroll}")
        if vreset != 0.0:
            # V = H*(1-S) + v_reset*S needs one extra vfmac per neuron per step.
            raise NotImplementedError(
                "only v_reset = 0.0 (hard reset to zero) is implemented; "
                "a nonzero reset needs an extra vfmac in the kernel body")

        # -- charge coefficients ------------------------------------------
        k1 = 1.0 - 1.0 / tau
        k2 = (1.0 / tau) if p.get('decay_input', True) else 1.0

        # -- stimulus ------------------------------------------------------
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

        # -- element density (Bernoulli over the [T, neurons] grid) --------
        # Edge battery is exempt from masking.
        if density < 1.0:
            keep = rng.random((T, neurons)) < density
            keep[:, :len(cases)] = True
            X = np.where(keep, X, dt(0.0)).astype(dt)

        golden = simulate(X, dt(k1), dt(k2), dt(vth), dt)

        # Diagnostic: lane-dtype vs float64 drift.
        ideal = simulate(X.astype(np.float64), k1, k2, vth, np.float64)
        drift = int(np.count_nonzero(ideal.astype(dt) != golden))
        rate = np.count_nonzero(golden) / golden.size
        nnz_elem = int(np.count_nonzero(X))

        # Check battery before compaction ('all-zero' is itself an edge case).
        if cases:
            report_edge_cases(cases, golden, dt(k1), dt(k2), dt(vth), dt)

        # -- dead-neuron compaction ---------------------------------------
        # Neurons with all-zero input can never spike (membrane only decays).
        # Dropping them is exact; the survivors run the same dense kernel.
        neurons_dense = neurons
        n_live = int(np.count_nonzero(X.any(axis=0)))
        busy = workers
        if layout == 'compact':
            live = np.flatnonzero(X.any(axis=0))
            X, golden = X[:, live], golden[:, live]

            # Emitted count must tile lanes*busy*unroll exactly. "pad" keeps
            # all workers and pads to the widest mode's granularity; "drop_workers"
            # minimises per-core work instead. Pad columns are all-zero (dead).
            if work_split == 'pad':
                gran = 4 * workers * unroll         # 4 = widest mode's lanes
                n_emit = -(-max(n_live, 1) // gran) * gran
            else:
                best = None
                for w in range(1, workers + 1):
                    g = lanes * w * unroll
                    n = -(-max(n_live, 1) // g) * g
                    key = (n // w, w)               # per-core work, then fewest
                    if best is None or key < best[0]:
                        best = (key, n, w)
                _, n_emit, busy = best

            pad = n_emit - X.shape[1]
            if pad < 0:
                raise ValueError(
                    f"compacted to {X.shape[1]} neurons but only {n_emit} slots")
            if pad:
                X = np.concatenate(
                    [X, np.zeros((T, pad), dtype=dt)], axis=1)
                golden = np.concatenate(
                    [golden, np.zeros((T, pad), dtype=dt)], axis=1)
            neurons = n_emit

        # -- shape / work-split constraints -------------------------------
        words = neurons // lanes
        tile = busy * unroll
        if words % tile:
            raise ValueError(
                f"neurons/lanes = {words} words must be divisible by "
                f"busy_workers*unroll = {busy}*{unroll} = {tile}; "
                f"pick neurons as a multiple of {tile*lanes}")

        print(f"mode = {mode}  ({lanes} x {np.dtype(dt).name} per 64-bit word)")
        print(f"timesteps = {T}  neurons = {neurons}  words/step = {words}")
        print(f"tau = {tau}  ->  K1 = {k1:.17g}  K2 = {k2:.17g}   v_th = {vth}")
        print(f"work split: {busy} workers x {unroll} chains, "
              f"{words // tile} blocks/worker")
        print(f"spike rate = {rate:.4f}")
        print(f"lane-dtype vs float64 spike mismatches = {drift}/{golden.size}"
              "  (expected nonzero for fp16: golden follows the hardware)")
        # Machine-readable lines for bench/ sweep scraping.
        print(f"STAT layout={layout} work_split={work_split} "
              f"density={density:.6g} kernel={kernel}")
        print(f"STAT neurons_dense={neurons_dense} neurons_emitted={neurons} "
              f"n_live={n_live} busy_workers={busy} timesteps={T}")
        print(f"STAT nnz_elements={nnz_elem} "
              f"elements_dense={T*neurons_dense} elements_emitted={T*neurons}")

        validate_tcdm_footprint(2 * X.size * np.dtype(dt).itemsize, silent=True)

        # -- pre-packed constants, replicated per worker ---------------------
        # Each word's bit pattern is the SIMD word (lanes copies of the value
        # viewed as fp64). Replicated to avoid TCDM bank conflicts.
        def packed(v):
            return np.full(lanes, dt(v), dtype=dt).view(np.float64)[0]

        consts = np.array([[packed(1.0), packed(0.0), packed(k1),
                            packed(k2), packed(vth)]] * busy, dtype=np.float64)

        h  = emit_license() + "\n"
        h += f"// Mode: {mode}  ({lanes}x {ctype} per 64-bit word)\n"
        h += f"// LIF: tau={tau} v_threshold={vth} v_reset={vreset} " \
             f"decay_input={p.get('decay_input', True)}\n"
        h += f"// Golden simulated in {np.dtype(dt).name} (op-for-op, fused MAC)\n"
        h += f"// Layout: {layout} (density {density:g}, {n_live} live of " \
             f"{neurons_dense} neurons -> {neurons} emitted, " \
             f"work_split={work_split}, {busy} busy workers)\n\n"

        h += f"#define TIMESTEPS      {T}\n"
        h += f"#define NEURONS        {neurons}\n"
        h += f"#define NEURONS_DENSE  {neurons_dense}\n"
        h += f"#define NEURONS_LIVE   {n_live}\n"
        h += f"#define SIMD_COLS      {lanes}\n"
        h += f"#define LANE_T         {ctype}\n"
        h += f"#define WORDS          {words}\n"
        h += f"#define NUM_WORKERS    {busy}\n"
        # DMA core is past the configured workers, not the busy ones.
        h += f"#define NUM_WORKERS_CFG {workers}\n"
        h += f"#define UNROLL         {unroll}\n"
        h += f"#define LIF_K1         {k1:.17g}\n"
        h += f"#define LIF_K2         {k2:.17g}\n"
        h += f"#define LIF_VTH        {vth:.17g}\n"
        h += f"#define LIF_CONST_WORDS {consts.shape[1]}\n"
        h += f"#define TOTAL          {T * neurons}\n"
        h += f"#define RES_WORDS      {T * words}\n\n"

        # KTYPE enum (all values emitted so main.c's #else catches unknowns).
        h += "// Kernel selection: `kernel` x `mode` in params.json.\n"
        for i, name in enumerate(KERNEL_IDS):
            h += f"#define {name:<26s} {i}\n"
        h += f"#define LIF_KERNEL                 {kernel_id}\n"
        h += f"#define LIF_KERNEL_UNROLL          {unroll if need_unroll is None else need_unroll}\n\n"
        h += f"// x_vals / golden_spikes: [{T} timesteps][{neurons} neurons], row-major\n"
        h += f"// lif_consts: [{busy} workers][{consts.shape[1]}] pre-packed "
        h += "ONES/ZEROS/K1/K2/VTH\n\n"

        h += format_array_definition(ctype, 'x_vals', X.flatten(),
                                     section=section) + "\n\n"
        h += format_array_definition(ctype, 'golden_spikes', golden.flatten(),
                                     section=section) + "\n\n"
        h += format_array_definition('double', 'lif_consts', consts.flatten(),
                                     section=section) + "\n\n"
        return h

    def main(self):
        args = self.parser().parse_args()
        with args.cfg.open() as f:
            param = json5.loads(f.read())
        for key in ('kernel', 'mode', 'section', 'timesteps', 'neurons',
                    'layout', 'density', 'work_split'):
            if getattr(args, key) is not None:
                param[key] = getattr(args, key)
        with open(args.output, 'w') as f:
            f.write(self.emit_header(**param))
        print(f"\nWrote {args.output}  ({args.output.stat().st_size} bytes)")


if __name__ == '__main__':
    LIFDataGen().main()
