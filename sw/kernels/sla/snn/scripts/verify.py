#!/usr/bin/env python3
# Copyright 2023 ETH Zurich and University of Bologna.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0
#
# Out-of-simulation SNN verification. Reads res_vals as lane_t (from mode in
# params.json), applies SCALING_FACTOR, and compares against the golden.

import sys
from pathlib import Path

import json5
import numpy as np

from snitch.util.sim.verif_utils import Verifier

# Import MODES from datagen.py so the checker cannot drift from the generator.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from datagen import MODES  # noqa: E402

CFG = Path(__file__).resolve().parent.parent / 'data' / 'params.json'

# Per-lane-dtype tolerance (kernel accumulates in lane type, golden in float64).
ATOL = {
    np.float64: 1e-10,
    np.float32: 1e-6,
    np.float16: 1e-2,
}


class csrmvVerfier(Verifier):

    OUTPUT_UIDS = ['res_vals', 'cycle_count', 'cycle_unpack', 'cycle_unpack_core']

    def __init__(self):
        super().__init__()
        with CFG.open() as f:
            cfg = json5.loads(f.read())
        mode = cfg.get('mode', 'fp64')
        if mode not in MODES:
            raise ValueError(f"unknown mode '{mode}' in {CFG}, pick one of {list(MODES)}")
        self.lanes, self.dtype, self.ctype = MODES[mode]
        self.out_mode = cfg.get('output_mode', 'interleaved')
        self.scaling_factor = cfg.get('scaling_factor', 1.0)
        print(f"mode = {mode}  ({self.lanes}x {self.ctype} per 64-bit word), "
              f"output_mode = {self.out_mode}, "
              f"scaling_factor = {self.scaling_factor}")

    def get_actual_results(self):
        lanes = self.get_output_from_symbol('res_vals', self.ctype)
        return np.asarray(lanes, dtype=np.float64) * self.scaling_factor

    def get_expected_results(self):
        return self.get_input_from_symbol('golden_res', 'double')

    def check_results(self, actual, expected, *args):
        atol = ATOL[np.dtype(self.dtype).type]
        actual, expected = np.asarray(actual), np.asarray(expected)
        if actual.shape != expected.shape:
            raise ValueError(
                f"res_vals unpacked to {actual.shape} lanes but golden_res is "
                f"{expected.shape}; mode in {CFG} does not match the binary")
        print(f"max abs error = {np.max(np.abs(expected - actual)):.3e}  (atol {atol:g})")

        # Flag vacuous goldens (all zeros pass any kernel that writes zeros).
        nz = int(np.count_nonzero(expected))
        print(f"golden: {nz}/{expected.size} non-zero"
              + ("   *** VACUOUS: nothing to check ***" if nz == 0 else ""))

        # Report per-stage cycle counts.
        spmv = int(self.get_output_from_symbol('cycle_count', 'uint32_t')[0])
        print(f"stage cycles: spmv (worker 0) = {spmv}")
        if self.out_mode == 'unpacked':
            unp = int(self.get_output_from_symbol('cycle_unpack', 'uint32_t')[0])
            core = int(self.get_output_from_symbol('cycle_unpack_core', 'uint32_t')[0])
            lanes_total = expected.size
            print(f"              un-interleave, permute only = {core}")
            print(f"              un-interleave, with staging DMAs = {unp}")
            print(f"un-interleave = {core / lanes_total:.3f} cyc/lane (permute), "
                  f"{unp / lanes_total:.3f} cyc/lane (standalone); "
                  f"{100.0 * core / spmv:.1f}% / {100.0 * unp / spmv:.1f}% of the spmv")

        return super().check_results(actual, expected, atol=atol)


if __name__ == "__main__":
    sys.exit(csrmvVerfier().main())
