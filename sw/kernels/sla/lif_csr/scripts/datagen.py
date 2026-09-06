#!/usr/bin/env python3
# Copyright 2026 ETH Zurich and University of Bologna.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0
#
# Generates data.h for the sparse (CSR) LIF kernel.
#
# The stimulus is neuron-major and CSR-compressed along time, the direction the
# LIF recurrence runs:
#
#   x_ptrs[n] .. x_ptrs[n+1]   the nonzeros belonging to neuron n
#   x_idcs[i]                  the timestep at which nonzero i arrives
#   x_vals[i]                  its value
#   x_gaps[i]                  the same index array as *deltas*: timesteps since
#                              this neuron's previous nonzero, 0 at a row start
#
# x_gaps and the leak[0] = 0.0 marker are what let the kernel be a flat loop with
# no per-neuron control flow -- see lif_csr.h. Both are free for whoever emits
# the CSR (it knows t_prev as it goes); recovering them afterwards would cost a
# pass over x_ptrs, i.e. exactly the loop being removed.
#
# The dense and CSR goldens are both computed and checked against each other, so
# the sparse formulation is validated here rather than assumed.
#
# Knobs in params.json (json5 is parsed, but .json carries no comments):
#   kernel        'ssr'     the SSR + assembly kernel, 4 interleaved chains
#                 'plain_c' the flat-C reference it is quoted against
#                 Selected here and emitted as LIF_CSR_KERNEL; main.c binds it
#                 to one KTYPE. There is no -D build flag.
#   unroll        chains the assembly interleaves; must be 4. plain_c ignores it
#                 at runtime, but main.c static_asserts it for both kernels.
#   timesteps     <= 255, the uint8 gap encoding's limit.
#   density       fraction of the dense [timesteps, neurons] grid that is nonzero.
#   input_max     stimulus values are integers in [1, input_max], times input_scale.

import argparse
import json5
import pathlib
from fractions import Fraction

import numpy as np
from snitch.util.sim.data_utils_SNN import (
    DataGen,
    emit_license,
    format_array_definition,
    validate_tcdm_footprint,
)


# `kernel` in params.json -> data.h enum name. The SSR kernel is the assembly
# one; plain_c is the flat-C reference it is quoted against. Both take the same
# arguments, so main.c binds one KTYPE and the call site is unconditional.
KERNELS = {
    'ssr':     'LIF_CSR_KERNEL_SSR',
    'plain_c': 'LIF_CSR_KERNEL_PLAIN_C',
}

# Enum values for main.c; names are the interface, order is arbitrary.
KERNEL_IDS = [
    'LIF_CSR_KERNEL_SSR',
    'LIF_CSR_KERNEL_PLAIN_C',
]


def fma(a, b, c):
    """Correctly-rounded double-precision a*b + c, i.e. what fmadd.d does.

    The kernel fuses the multiply-add, so the golden has to as well or the two
    disagree in the last bit and the exact comparison in main.c fails. Python
    3.11 has no math.fma, but an exact rational product rounded once by
    Fraction.__float__ is the same thing.
    """
    return float(Fraction(a) * Fraction(b) + Fraction(c))


def lif_dense(X, k1, k2, vth):
    """Reference LIF over the dense [timesteps, neurons] stimulus."""
    V = np.zeros(X.shape[1])
    S = np.zeros_like(X)
    for t in range(X.shape[0]):
        H = V * k1 + X[t] * k2
        S[t] = (H >= vth).astype(np.float64)
        V = H * (1.0 - S[t])
    return S


def lif_csr(x_vals, x_gaps, leak, k2, vth):
    """The sparse formulation, op-for-op as the kernel implements it.

    One flat pass over every nonzero -- no neuron loop and no membrane reset,
    because leak[0] = 0 zeroes out the carried V at each neuron's first entry.
    """
    s = np.zeros_like(x_vals)
    v = 0.0
    for i in range(len(x_vals)):
        h = fma(v, leak[x_gaps[i]], x_vals[i] * k2)
        s[i] = 1.0 if h >= vth else 0.0
        v = h * (1.0 - s[i])
    return s


def to_csr_by_neuron(X):
    """X is [timesteps, neurons]; compress each neuron's time series."""
    XT = X.T                                   # [neurons, timesteps]
    nz_t = [np.nonzero(row)[0] for row in XT]  # timesteps are already ascending
    x_ptrs = np.concatenate([[0], np.cumsum([len(t) for t in nz_t])]).astype(np.uint32)
    x_idcs = np.concatenate(nz_t).astype(np.uint16) if len(x_ptrs) > 1 else np.array([], np.uint16)
    x_vals = np.concatenate([row[t] for row, t in zip(XT, nz_t)]).astype(np.float64)
    # Deltas within a neuron; 0 marks a neuron's first nonzero. Every neuron
    # restarts the count, so gaps never span a row and stay in [1, T].
    gaps = [np.concatenate([[0], np.diff(t)]) for t in nz_t if len(t)]
    x_gaps = np.concatenate(gaps).astype(np.uint8) if gaps else np.array([], np.uint8)
    return x_vals, x_idcs, x_gaps, x_ptrs


def compact(s_vals, x_idcs, x_ptrs, neurons):
    """Drop the non-firing entries: the proper spike CSR."""
    idcs, ptrs = [], [0]
    for n in range(neurons):
        for i in range(x_ptrs[n], x_ptrs[n + 1]):
            if s_vals[i] != 0.0:
                idcs.append(x_idcs[i])
        ptrs.append(len(idcs))
    return np.array(idcs, np.uint16), np.array(ptrs, np.uint32)


class LIFCSRDataGen(DataGen):

    def parser(self):
        p = argparse.ArgumentParser(description='Generate data.h for the sparse LIF kernel')
        p.add_argument('-c', '--cfg', type=pathlib.Path, required=True)
        p.add_argument('--section', type=str)
        p.add_argument('--timesteps', type=int)
        p.add_argument('--neurons', type=int)
        p.add_argument('output', type=pathlib.Path)
        return p

    def emit_header(self, **p):
        kernel = p.get('kernel', 'ssr')
        if kernel not in KERNELS:
            raise ValueError(
                f"kernel={kernel!r} is not a kernel that exists; "
                f"pick one of {sorted(KERNELS)}")
        kernel_id = KERNELS[kernel]

        T       = int(p['timesteps'])
        neurons = int(p['neurons'])
        tau     = float(p['tau'])
        vth     = float(p['v_threshold'])
        workers = int(p['num_workers'])
        unroll  = int(p.get('unroll', 4))
        section = p.get('section')

        if float(p.get('v_reset', 0.0)) != 0.0:
            raise NotImplementedError("only v_reset = 0.0 (hard reset to zero) is implemented")
        # plain_c is a single flat loop and does not itself care what unroll says,
        # but UNROLL is emitted unconditionally and main.c static_asserts it for
        # both kernels, so accepting anything else here would only move the
        # failure to the compiler.
        if unroll != 4:
            raise NotImplementedError(
                f"the assembly kernel implements exactly 4 chains, got unroll={unroll}")
        if T > 255:
            raise ValueError(f"timesteps={T} does not fit the uint8 gap encoding")

        k1 = 1.0 - 1.0 / tau
        k2 = (1.0 / tau) if p.get('decay_input', True) else 1.0

        # LEAK[g] = K1^g for a real gap g in [1, T]. Slot 0 is unreachable as a
        # gap and is repurposed as the neuron-start marker, see the header.
        leak = np.array([0.0] + [k1 ** g for g in range(1, T + 1)], dtype=np.float64)

        # -- stimulus -----------------------------------------------------
        rng = np.random.default_rng(int(p.get('seed', 0)))
        mask = rng.random((T, neurons)) < float(p.get('density', 0.03))
        vals = rng.integers(1, int(p.get('input_max', 4)) + 1, size=(T, neurons))
        X = (mask * vals * float(p.get('input_scale', 1.0))).astype(np.float64)

        x_vals, x_idcs, x_gaps, x_ptrs = to_csr_by_neuron(X)
        nnz = len(x_vals)

        # -- goldens, cross-checked against each other --------------------
        S_dense = lif_dense(X, k1, k2, vth)
        golden  = lif_csr(x_vals, x_gaps, leak, k2, vth)

        # The sparse kernel must reproduce the dense semantics exactly at the
        # positions it visits, and the dense result must be zero everywhere it
        # does not visit. Both are checked here, not assumed.
        dense_at_nz = np.concatenate(
            [S_dense[:, n][np.nonzero(X[:, n])[0]] for n in range(neurons)]) if nnz else golden
        if not np.array_equal(dense_at_nz, golden):
            raise AssertionError("sparse LIF disagrees with the dense reference")
        if np.count_nonzero(S_dense[X == 0]):
            raise AssertionError("dense LIF fired where the input was zero -- "
                                 "the sparsity argument is broken")

        s_idcs, s_ptrs = compact(golden, x_idcs, x_ptrs, neurons)

        # -- work split ---------------------------------------------------
        # Cores take contiguous, neuron-aligned slices of the nonzero array, cut
        # as close to an equal share of the *nonzeros* as whole neurons allow.
        # An equal share of the neurons would not do: row lengths are Poisson,
        # so at this density the busiest core would carry roughly twice the
        # nonzeros of the average one. The kernel recomputes these bounds itself
        # by binary search; they are reported here to show the imbalance left.
        cuts = [int(np.searchsorted(x_ptrs, (c * nnz) // workers, side='left'))
                for c in range(workers + 1)]
        cuts[workers] = neurons
        share = [int(x_ptrs[cuts[c + 1]] - x_ptrs[cuts[c]]) for c in range(workers)]

        dense_work = T * neurons
        print(f"kernel = {kernel}  ->  {kernel_id}")
        print(f"timesteps = {T}  neurons = {neurons}")
        print(f"tau = {tau}  ->  K1 = {k1:.17g}  K2 = {k2:.17g}   v_th = {vth}")
        print(f"nnz = {nnz}/{dense_work}  ({nnz / dense_work:.4f} dense) "
              f"-> {dense_work / max(nnz, 1):.1f}x less work than the dense kernel")
        print(f"spikes = {int(golden.sum())} ({golden.sum() / max(nnz, 1):.4f} of visited nonzeros)")
        print(f"nonzeros per worker: min {min(share)}  max {max(share)}  "
              f"mean {nnz / workers:.1f}   (busiest core sets the runtime)")
        print("sparse formulation matches the dense reference exactly")

        # x_vals, s_vals and the expanded leak factors are 8 B/nonzero each,
        # x_idcs 2 B and x_gaps 1 B, plus the row pointers.
        validate_tcdm_footprint(nnz * (8 + 8 + 8 + 2 + 1) + (neurons + 1) * 4, silent=True)

        h  = emit_license() + "\n"
        h += f"// Sparse LIF: tau={tau} v_threshold={vth} decay_input={p.get('decay_input', True)}\n"
        h += f"// CSR is neuron-major, compressed along time; index = timestep.\n\n"
        h += f"#define TIMESTEPS      {T}\n"
        h += f"#define NEURONS        {neurons}\n"
        h += f"#define NNZ            {nnz}\n"
        h += f"#define SPIKE_NNZ      {len(s_idcs)}\n"
        h += f"#define NUM_WORKERS    {workers}\n"
        h += f"#define UNROLL         {unroll}\n"
        # KTYPE enum; all values are emitted so main.c's #else catches unknowns.
        for i, name in enumerate(KERNEL_IDS):
            h += f"#define {name:<22s} {i}\n"
        h += f"#define LIF_CSR_KERNEL         {kernel_id}\n"
        h += f"#define LIF_K2         {k2:.17g}\n"
        h += f"#define LIF_VTH        {vth:.17g}\n\n"

        h += format_array_definition('double',   'leak',       leak,   section=section) + "\n\n"
        h += format_array_definition('double',   'x_vals',     x_vals, section=section) + "\n\n"
        h += format_array_definition('uint16_t', 'x_idcs',     x_idcs, section=section) + "\n\n"
        h += format_array_definition('uint8_t',  'x_gaps',     x_gaps, section=section) + "\n\n"
        h += format_array_definition('uint32_t', 'x_ptrs',     x_ptrs, section=section) + "\n\n"
        h += format_array_definition('double',   'golden_s',   golden, section=section) + "\n\n"
        h += format_array_definition('uint16_t', 'golden_idcs', s_idcs, section=section) + "\n\n"
        h += format_array_definition('uint32_t', 'golden_ptrs', s_ptrs, section=section) + "\n\n"
        return h

    def main(self):
        args = self.parser().parse_args()
        with args.cfg.open() as f:
            param = json5.loads(f.read())
        for key in ('section', 'timesteps', 'neurons'):
            if getattr(args, key) is not None:
                param[key] = getattr(args, key)
        with open(args.output, 'w') as f:
            f.write(self.emit_header(**param))
        print(f"\nWrote {args.output}  ({args.output.stat().st_size} bytes)")


if __name__ == '__main__':
    LIFCSRDataGen().main()
