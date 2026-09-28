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

    # Cycle symbols are listed to read them back and print them (no printf).
    OUTPUT_UIDS = ['res_vals', 'cycle_count', 'cycle_max', 'cycle_min']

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
        cycles = int(self.get_output_from_symbol('cycle_count', 'uint32_t')[0])
        cmax = int(self.get_output_from_symbol('cycle_max', 'uint32_t')[0])
        cmin = int(self.get_output_from_symbol('cycle_min', 'uint32_t')[0])

        # Worker 0 is one sample; cycle_max is the kernel's cost.
        if not (cmin <= cycles <= cmax):
            print(f"FAIL: cycle_count = {cycles} outside [{cmin}, {cmax}] -- "
                  f"the per-core reduction is not reading per-core state")
            return 1

        # Phrases grepped by bench/ingest.py: do not reword.
        print(f"stage cycles: lif (worker 0) = {cycles}")
        print(f"              lif, slowest worker = {cmax}, "
              f"fastest worker = {cmin}, imbalance = {cmax - cmin}")
        print(f"total (sum of stage maxima) = {cmax}")

        # Golden is simulated in the lane dtype op-for-op; comparison is exact.
        return super().check_results(*args, atol=0)


if __name__ == "__main__":
    sys.exit(LIFVerifier().main())
