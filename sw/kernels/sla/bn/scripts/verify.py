#!/usr/bin/env python3
# Copyright 2026 ETH Zurich and University of Bologna.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0
#
# Out-of-simulation BN verification. main.c already checks in-binary; this is
# the external path:
#   uv run --project /repo scripts/verify.py snitch_cluster.vlt build/bn.elf
#
# Comparison is exact (atol = 0) because the golden matches the assembly's
# rounding (two ops in the lane dtype). Any disagreement is a real bug.

import pathlib
import sys

import json5
from snitch.util.sim.verif_utils import Verifier

# res_vals is packed 64-bit words; read as lanes, not doubles. The lane type
# comes from "mode" in params.json (same source of truth as datagen.py).
MODE_DTYPE = {'fp64': 'double', 'fp32x2': 'float', 'fp16x4': '__fp16'}
PARAMS = pathlib.Path(__file__).resolve().parent.parent / 'data' / 'params.json'


class BNVerifier(Verifier):

    # cycle_count is listed to read it back from simulation memory and print
    # it (there is no printf on this branch).
    OUTPUT_UIDS = ['res_vals', 'cycle_count']

    def __init__(self, *args, **kwargs):
        with PARAMS.open() as f:
            cfg = json5.loads(f.read())
        self.cfg = cfg
        mode = cfg.get('mode', 'fp16x4')
        if mode not in MODE_DTYPE:
            raise ValueError(f"unknown mode '{mode}' in {PARAMS}")
        self.dtype = MODE_DTYPE[mode]
        self.layout = cfg.get('layout', 'dense')
        if self.layout == 'csr':
            self.OUTPUT_UIDS = ['res_vals', 'cycle_count', 'cycle_expand']
        super().__init__(*args, **kwargs)

    def get_actual_results(self):
        return self.get_output_from_symbol('res_vals', self.dtype)

    def get_expected_results(self):
        uid = 'golden_y_vals' if self.layout == 'csr' else 'golden_y'
        return self.get_input_from_symbol(uid, self.dtype)

    def check_results(self, *args):
        cycles = int(self.get_output_from_symbol('cycle_count', 'uint32_t')[0])
        if self.layout == 'csr':
            exp = int(self.get_output_from_symbol('cycle_expand', 'uint32_t')[0])
            src = self.cfg.get('kl_source', 'expand')
            print(f"stage cycles: kappa/lambda expand = {exp}"
                  f"{'  (host-sourced, not built)' if src == 'host' else ''}")
            print(f"              affine map            = {cycles}")
            print(f"              total                 = {cycles + exp}"
                  f"   (layout=csr, kl_source={src})")
        else:
            print(f"cycle_count (worker 0, kernel only) = {cycles}  "
                  f"(layout={self.layout})")
        # CSR: compare only real nonzeros, not the padding.
        if self.layout == 'csr':
            actual, expected = args[0], args[1]
            args = (actual[:len(expected)], expected) + args[2:]
        return super().check_results(*args, atol=0)


if __name__ == "__main__":
    sys.exit(BNVerifier().main())
