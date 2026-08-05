#!/usr/bin/env python3
# Copyright 2026 ETH Zurich and University of Bologna.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0
#
# Out-of-simulation check of the LIF kernel. main.c already verifies in-binary
# and returns the error count, so this is the belt-and-braces path used by
#   scripts/verify.py snitch_cluster.vlt build/lif.elf

import pathlib
import sys

import json5
from snitch.util.sim.verif_utils import Verifier

# res_vals is a packed word buffer, so it has to be read as lanes rather than
# as doubles. The lane type follows "mode", which lives in params.json -- the
# same single source of truth datagen.py reads, since SIMD_COLS is a #define in
# the generated header and never becomes an ELF symbol.
MODE_DTYPE = {'fp64': 'double', 'fp32x2': 'float', 'fp16x4': '__fp16'}
PARAMS = pathlib.Path(__file__).resolve().parent.parent / 'data' / 'params.json'


class LIFVerifier(Verifier):

    # cycle_count is not compared against anything -- it is listed so that the
    # kernel-only cycle count worker 0 stored is read back out of simulation
    # memory and printed. There is no printf on this branch (the linker script
    # defines no __periph_putc), so this is the only way the number escapes.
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
        # Spikes are exactly 0 or 1, and datagen simulates the golden in the
        # lane dtype op-for-op, so this is equality, not a tolerance check.
        return super().check_results(*args, atol=0)


if __name__ == "__main__":
    sys.exit(LIFVerifier().main())
