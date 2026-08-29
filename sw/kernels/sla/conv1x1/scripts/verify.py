#!/usr/bin/env python3
# Copyright 2026 ETH Zurich and University of Bologna.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0
#
# Out-of-simulation check of the 1x1 convolution kernel. main.c already verifies
# in-binary and returns the error count, so this is the belt-and-braces path:
#   uv run --project /repo scripts/verify.py snitch_cluster.vlt build/conv1x1.elf
#
# The comparison is exact (atol = 0). The kernel is a pure sum of weight rows --
# the input is binary, so there is no multiply at all -- and datagen.py sums the
# same rows in the same order, in the lane dtype. Any disagreement is a real
# bug. Order matters here in a way it does not for a dense GEMM: fp16 addition
# is not associative, so the golden must accumulate in the kernel's order.

import pathlib
import sys

import json5
from snitch.util.sim.verif_utils import Verifier

MODE_DTYPE = {'fp64': 'double', 'fp32x2': 'float', 'fp16x4': '__fp16'}
PARAMS = pathlib.Path(__file__).resolve().parent.parent / 'data' / 'params.json'


class Conv1x1Verifier(Verifier):

    # cycle_count is not compared against anything -- it is listed so the
    # kernel-only cycle count worker 0 stored is read back out of simulation
    # memory and printed. There is no printf on this branch, so this is the only
    # way the number escapes.
    OUTPUT_UIDS = ['res_vals', 'cycle_count']

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        with PARAMS.open() as f:
            cfg = json5.loads(f.read())
        mode = cfg.get('mode', 'fp16x4')
        if mode not in MODE_DTYPE:
            raise ValueError(f"unknown mode '{mode}' in {PARAMS}")
        self.dtype = MODE_DTYPE[mode]
        self.cfg = cfg

    def get_actual_results(self):
        return self.get_output_from_symbol('res_vals', self.dtype)

    def get_expected_results(self):
        return self.get_input_from_symbol('golden_out', self.dtype)

    def check_results(self, *args):
        cycles = self.get_output_from_symbol('cycle_count', 'uint32_t')[0]
        sites = int(self.cfg['sites'])
        cout = int(self.cfg['cout'])
        print(f"cycle_count (worker 0, kernel only) = {cycles}")
        # Report the rate, not just the total: the deployment shape is 784 sites
        # x 768 cout and cannot be simulated (61 h for the eight blocks'
        # convs, notes/build-run-measure.md), so the number that extrapolates is
        # cycles per output element. See PLAN.md C2.
        print(f"  = {cycles / (sites * cout):.4f} cycles per output element "
              f"({sites} sites x {cout} cout)")
        return super().check_results(*args, atol=0)


if __name__ == "__main__":
    sys.exit(Conv1x1Verifier().main())
