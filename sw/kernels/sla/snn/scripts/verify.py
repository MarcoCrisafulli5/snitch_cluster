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

# Import from datagen.py so the checker cannot drift from the generator.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from datagen import MODES, ENGINES, verify_atol  # noqa: E402

CFG = Path(__file__).resolve().parent.parent / 'data' / 'params.json'


class csrmvVerfier(Verifier):

    OUTPUT_UIDS = ['res_vals', 'cycle_count', 'cycle_unpack', 'cycle_unpack_core',
                   'cycle_kernel_max', 'cycle_kernel_min',
                   'cycle_wide_max', 'cycle_wide_min']

    def __init__(self):
        super().__init__()
        with CFG.open() as f:
            cfg = json5.loads(f.read())
        mode = cfg.get('mode', 'fp64')
        if mode not in MODES:
            raise ValueError(f"unknown mode '{mode}' in {CFG}, pick one of {list(MODES)}")
        self.lanes, self.dtype, self.ctype = MODES[mode]
        engine = cfg.get('engine', 'issr_fadd')
        if engine not in ENGINES:
            raise ValueError(f"unknown engine '{engine}' in {CFG}")
        self.engine = engine
        self.arch = ENGINES[engine][2]
        self.workers = int(cfg.get('num_workers', 8))
        self.out_mode = cfg.get('output_mode', 'interleaved')
        self.scaling_factor = cfg.get('scaling_factor', 1.0)
        self.atol = verify_atol(cfg)
        print(f"mode = {mode}  ({self.lanes}x {self.ctype} per 64-bit word), "
              f"output_mode = {self.out_mode}, "
              f"scaling_factor = {self.scaling_factor}")
        print(f"engine = {engine}  (arch_class = {self.arch}), "
              f"num_workers = {self.workers}")

    def get_actual_results(self):
        lanes = self.get_output_from_symbol('res_vals', self.ctype)
        return np.asarray(lanes, dtype=np.float64) * self.scaling_factor

    def get_expected_results(self):
        return self.get_input_from_symbol('golden_res', 'double')

    def check_results(self, actual, expected, *args):
        atol = self.atol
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

        # Report per-stage cycle counts. Wording is grepped by bench/: keep it.
        u32 = lambda n: int(self.get_output_from_symbol(n, 'uint32_t')[0])
        # `slowest worker =` must stay on the kernel line: ingest.py takes the
        # first match.
        spmv = u32('cycle_count')
        slow, fast = u32('cycle_kernel_max'), u32('cycle_kernel_min')
        wide, wide_min = u32('cycle_wide_max'), u32('cycle_wide_min')
        print(f"stage cycles: spmv kernel (worker 0) = {spmv}")
        print(f"kernel, slowest worker = {slow}")
        print(f"kernel, fastest worker = {fast}")
        print(f"wide window (DMA pipeline + barriers + kernel): max = {wide}, "
              f"min = {wide_min}, wide - kernel = {wide - slow}")
        if slow:
            print(f"work imbalance = {100.0 * (slow - fast) / slow:.1f}% of the "
                  f"slowest kernel; outside the kernel = "
                  f"{100.0 * (wide - slow) / wide:.1f}% of the wide window")
        kernel_ok = fast <= spmv <= slow <= wide and wide_min >= fast
        if not kernel_ok:
            print(f"FAIL: windows inconsistent -- kernel [{fast}, {slow}], "
                  f"worker 0 {spmv}, wide [{wide_min}, {wide}]")
        if self.out_mode == 'unpacked':
            unp = int(self.get_output_from_symbol('cycle_unpack', 'uint32_t')[0])
            core = int(self.get_output_from_symbol('cycle_unpack_core', 'uint32_t')[0])
            lanes_total = expected.size
            print(f"              un-interleave, permute only = {core}")
            print(f"              un-interleave, with staging DMAs = {unp}")
            print(f"un-interleave = {core / lanes_total:.3f} cyc/lane (permute), "
                  f"{unp / lanes_total:.3f} cyc/lane (standalone); "
                  f"{100.0 * core / spmv:.1f}% / {100.0 * unp / spmv:.1f}% of the spmv")

        ret = super().check_results(actual, expected, atol=atol)
        return ret if kernel_ok else 1


if __name__ == "__main__":
    sys.exit(csrmvVerfier().main())
