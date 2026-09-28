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

    # Cycle symbols are listed to read them back and print them (no printf).
    # cycle_count is worker 0; cycle_max/min reduce over the busy workers.
    OUTPUT_UIDS = ['res_vals', 'cycle_count', 'cycle_max', 'cycle_min',
                   'cycle_dma_in', 'cycle_dma_kl', 'cycle_dma_out',
                   'cycle_wide_max', 'cycle_wide_min']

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
            self.OUTPUT_UIDS = self.OUTPUT_UIDS + [
                'cycle_expand', 'expand_max', 'expand_min']
        super().__init__(*args, **kwargs)

    def get_actual_results(self):
        return self.get_output_from_symbol('res_vals', self.dtype)

    def get_expected_results(self):
        uid = 'golden_y_vals' if self.layout == 'csr' else 'golden_y'
        return self.get_input_from_symbol(uid, self.dtype)

    def u32(self, uid):
        return int(self.get_output_from_symbol(uid, 'uint32_t')[0])

    def check_results(self, *args):
        cycles = self.u32('cycle_count')
        cmax, cmin = self.u32('cycle_max'), self.u32('cycle_min')
        if self.layout == 'csr':
            exp = self.u32('cycle_expand')
            emax, emin = self.u32('expand_max'), self.u32('expand_min')
            src = self.cfg.get('kl_source', 'expand')
            print(f"stage cycles: kappa/lambda expand = {exp}"
                  f"{'  (host-sourced, not built)' if src == 'host' else ''}")
            print(f"              affine map            = {cycles}")
            print(f"              total                 = {cycles + exp}"
                  f"   (layout=csr, kl_source={src})")
            # Not phrased "slowest worker": bench/ingest.py takes the first match.
            print(f"expand: max over workers = {emax}  min = {emin}")
        else:
            print(f"cycle_count (worker 0, kernel only) = {cycles}  "
                  f"(layout={self.layout})")
        print(f"apply:  slowest worker = {cmax}  fastest worker = {cmin}")

        # All three transfers always happen: a zero is an untimed stage.
        d_in, d_kl = self.u32('cycle_dma_in'), self.u32('cycle_dma_kl')
        d_out, wmax = self.u32('cycle_dma_out'), self.u32('cycle_wide_max')
        dma_ok = d_in > 0 and d_kl > 0 and d_out > 0
        # Barriers serialise the stages, so the wide window holds them all.
        staged = d_in + d_kl + cmax + d_out + (
            self.u32('expand_max') if self.layout == 'csr' else 0)
        print(f"dma cycles: in (x) = {d_in}  kl = {d_kl}  out (y) = {d_out}")
        print(f"pipeline (wide max) = {wmax}, sum of stages = {staged}, "
              f"sync = {wmax - staged}")
        if not dma_ok:
            print("FAIL: a DMA window reads 0 -- an untimed transfer")
        if wmax < staged:
            print(f"FAIL: pipeline window {wmax} < sum of its stages {staged}")
        # CSR: compare only real nonzeros, not the padding.
        if self.layout == 'csr':
            actual, expected = args[0], args[1]
            args = (actual[:len(expected)], expected) + args[2:]
        retcode = super().check_results(*args, atol=0)
        return 1 if (not dma_ok or wmax < staged) else retcode


if __name__ == "__main__":
    sys.exit(BNVerifier().main())
