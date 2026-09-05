#!/usr/bin/env python3
# Copyright 2023 ETH Zurich and University of Bologna.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0
#
# Luca Colagrande <colluca@iis.ee.ethz.ch>
#
# Checks the packed result words of the SNN attention kernel against the
# golden emitted by datagen.py.
#
# res_vals is declared `double[A_ROWS]` in main.c, but that is a storage type,
# not the data type: in a SIMD mode one 64-bit word carries SIMD_COLS lanes of
# the mode's lane type. Reading it as 'double' therefore yields A_ROWS values
# where the golden has A_ROWS*SIMD_COLS -- so the lane type has to come from
# the same place the kernel got it, i.e. "mode" in data/params.json.
#
# The kernel also leaves SCALING_FACTOR out of its accumulation (see the TODO
# in main.c's verify_dd), so it is applied here, exactly as main.c does.
#
# data.h's #defines never become ELF symbols, so none of this can be read back
# out of the binary -- params.json is the only source.

import sys
from pathlib import Path

import json5
import numpy as np

from snitch.util.sim.verif_utils import Verifier

# The mode -> (lanes, dtype, ctype) table lives in datagen.py; import it rather
# than copying it, so the checker cannot drift from the generator.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from datagen import MODES  # noqa: E402

CFG = Path(__file__).resolve().parent.parent / 'data' / 'params.json'

# Per-lane-dtype tolerance. The kernel accumulates in the lane type in CSR
# order while the golden is computed in float64 and rounded once, so the two
# differ by the accumulated rounding of the lane format, not by float64 eps.
ATOL = {
    np.float64: 1e-10,
    np.float32: 1e-6,
    np.float16: 1e-2,
}


class csrmvVerfier(Verifier):

    OUTPUT_UIDS = ['res_vals']

    def __init__(self):
        super().__init__()
        with CFG.open() as f:
            cfg = json5.loads(f.read())
        mode = cfg.get('mode', 'fp64')
        if mode not in MODES:
            raise ValueError(f"unknown mode '{mode}' in {CFG}, pick one of {list(MODES)}")
        self.lanes, self.dtype, self.ctype = MODES[mode]
        self.scaling_factor = cfg.get('scaling_factor', 1.0)
        print(f"mode = {mode}  ({self.lanes}x {self.ctype} per 64-bit word), "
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
        return super().check_results(actual, expected, atol=atol)


if __name__ == "__main__":
    sys.exit(csrmvVerfier().main())
