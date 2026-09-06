#!/usr/bin/env python3
# Copyright 2026 ETH Zurich and University of Bologna.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0
#
# Out-of-simulation LIF verification. main.c checks in-binary; this is the
# external path:
#   scripts/verify.py snitch_cluster.vlt build/lif.elf

import pathlib
import sys

import json5
from snitch.util.sim.verif_utils import Verifier

# res_vals is packed 64-bit words; read as lanes, not doubles. Lane type
# comes from "mode" in params.json (same source of truth as datagen.py).
MODE_DTYPE = {'fp64': 'double', 'fp32x2': 'float', 'fp16x4': '__fp16'}
PARAMS = pathlib.Path(__file__).resolve().parent.parent / 'data' / 'params.json'


class LIFVerifier(Verifier):

    # cycle_count is listed to read it back from simulation memory and print
    # it (there is no printf on this branch).
    OUTPUT_UIDS = ['res_vals', 'cycle_count']

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        with PARAMS.open() as f:
            mode = json5.loads(f.read()).get('mode', 'fp16x4')
        if mode not in MODE_DTYPE:
            raise ValueError(f"unknown mode '{mode}' in {PARAMS}")
        self.dtype = MODE_DTYPE[mode]

    def get_actual_results(self):
        return self.get_output_from_symbol('res_vals', self.dtype)

    def get_expected_results(self):
        return self.get_input_from_symbol('golden_spikes', self.dtype)

    def check_results(self, *args):
        cycles = self.get_output_from_symbol('cycle_count', 'uint32_t')[0]
        print(f"cycle_count (worker 0, kernel only) = {cycles}")
        # Golden is simulated in the lane dtype op-for-op; comparison is exact.
        return super().check_results(*args, atol=0)


if __name__ == "__main__":
    sys.exit(LIFVerifier().main())
