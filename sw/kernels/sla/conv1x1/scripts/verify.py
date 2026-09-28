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
# same rows in the same order (see innerp_reduce for the `innerp` engine). Any
# disagreement is a real bug. Order matters: fp16 addition is not associative.
#
# out_format = "csr" adds the row-sparse container output (res_csr_vals /
# res_csr_idcs / res_csr_ptrs), checked here the same way sla/lif_csr's
# verify.py checks its compacted spike CSR.

import pathlib
import sys

import json5
import numpy as np
from snitch.util.sim.Elf import Elf
from snitch.util.sim.verif_utils import Verifier

MODE_DTYPE = {'fp64': 'double', 'fp32x2': 'float', 'fp16x4': '__fp16'}
PARAMS = pathlib.Path(__file__).resolve().parent.parent / 'data' / 'params.json'


class Conv1x1Verifier(Verifier):

    OUTPUT_UIDS = ['res_vals', 'cycle_count', 'cycle_max', 'cycle_min',
                   'cycle_wide_max', 'cycle_wide_min',
                   'cycle_dma_in', 'cycle_dma_kl', 'cycle_dma_out']

    def __init__(self, *args, **kwargs):
        with PARAMS.open() as f:
            cfg = json5.loads(f.read())
        self.cfg = cfg
        mode = cfg.get('mode', 'fp16x4')
        if mode not in MODE_DTYPE:
            raise ValueError(f"unknown mode '{mode}' in {PARAMS}")
        self.dtype = MODE_DTYPE[mode]
        self.out_csr = cfg.get('layout', 'linear') == 'csr'
        self.fuse_bn = bool(cfg.get('fuse_bn', False))
        if self.out_csr:
            self.OUTPUT_UIDS = ['res_vals', 'res_csr_vals', 'res_csr_idcs',
                                'res_csr_ptrs', 'res_csr_nnz',
                                'cycle_count', 'cycle_compact', 'cycle_bn',
                                'cycle_max', 'cycle_min',
                                'cycle_wide_max', 'cycle_wide_min',
                                'cycle_dma_in', 'cycle_dma_kl',
                                'cycle_dma_out']
        super().__init__(*args, **kwargs)

    def u16_output(self, uid):
        return np.frombuffer(self.raw_outputs[uid], np.uint16)

    def u16_input(self, uid):
        elf = Elf(self.args.symbols_bin or self.args.snitch_bin)
        return np.frombuffer(elf.get_raw_symbol_contents(uid), np.uint16)

    def get_actual_results(self):
        return self.get_output_from_symbol('res_vals', self.dtype)

    def get_expected_results(self):
        return self.get_input_from_symbol('golden_out', self.dtype)

    def check_results(self, *args):
        retcode = super().check_results(*args, atol=0)

        if self.out_csr:
            nnz = int(self.get_output_from_symbol('res_csr_nnz', 'uint32_t')[0])
            g_vals = self.get_input_from_symbol('golden_csr_vals', self.dtype)
            g_idcs = self.u16_input('golden_csr_idcs')
            g_ptrs = self.get_input_from_symbol('golden_csr_ptrs', 'uint32_t')
            a_vals = self.get_output_from_symbol('res_csr_vals', self.dtype)[:len(g_vals)]
            a_idcs = self.u16_output('res_csr_idcs')[:len(g_idcs)]
            a_ptrs = self.get_output_from_symbol('res_csr_ptrs', 'uint32_t')

            if nnz != len(g_vals):
                print(f"FAIL: res_csr_nnz = {nnz}, expected {len(g_vals)}")
                retcode = 1
            if not np.array_equal(a_vals, g_vals):
                print(f"FAIL: CSR values differ "
                      f"({int(np.count_nonzero(a_vals != g_vals))} of {len(g_vals)})")
                retcode = 1
            if not np.array_equal(a_idcs, g_idcs):
                print("FAIL: CSR column indices differ")
                retcode = 1
            if not np.array_equal(a_ptrs, g_ptrs):
                print("FAIL: CSR row pointers differ")
                retcode = 1
            print(f"CSR out: nnz = {nnz}, {int(np.count_nonzero(np.diff(g_ptrs)))}"
                  f"/{len(g_ptrs)-1} non-empty rows")

        cycles = int(self.get_output_from_symbol('cycle_count', 'uint32_t')[0])
        cmax = int(self.get_output_from_symbol('cycle_max', 'uint32_t')[0])
        cmin = int(self.get_output_from_symbol('cycle_min', 'uint32_t')[0])
        sites = int(self.cfg['sites'])
        cout = int(self.cfg['cout'])
        elems = sites * cout

        # The conv splits over sites and CSR rows have unequal length, so worker
        # 0's window is one sample of the kernel's cost, not the cost. cycle_max
        # is. Both are printed: the rates recorded in notes/kernels.md before
        # 2026-09-04 are worker-0 numbers and stay comparable, while `total` --
        # the number bench/ ingests -- is built on the slowest worker, which is
        # what bench/README.md defines cycles_total to be.
        if not (cmin <= cycles <= cmax):
            print(f"FAIL: cycle_count = {cycles} outside [{cmin}, {cmax}] -- "
                  f"the per-core reduction is not reading per-core state")
            retcode = 1

        # Every stage that costs cycles is reported. A stage missing from this
        # list is a stage being quoted as free.
        total = cmax
        # The wide window must contain the kernel window. Never phrased
        # "slowest worker =": ingest.py takes the first match.
        wmax = int(self.get_output_from_symbol('cycle_wide_max', 'uint32_t')[0])
        wmin = int(self.get_output_from_symbol('cycle_wide_min', 'uint32_t')[0])
        if not (wmin >= cmin and wmax >= cmax):
            print(f"FAIL: wide window [{wmin}, {wmax}] does not contain the "
                  f"kernel window [{cmin}, {cmax}]")
            retcode = 1

        print(f"stage cycles: conv (worker 0) = {cycles}")
        print(f"              conv, slowest worker = {cmax}, "
              f"fastest worker = {cmin}, imbalance = {cmax - cmin}")
        print(f"wide window (DMA in + ... + DMA out): max = {wmax}, "
              f"min = {wmin}, wide - kernel = {wmax - cmax}")
        comp = bn = 0
        if self.out_csr:
            comp = int(self.get_output_from_symbol('cycle_compact', 'uint32_t')[0])
            total += comp
            print(f"              CSR compaction (core 0, single) = {comp}")
            if self.fuse_bn:
                bn = int(self.get_output_from_symbol('cycle_bn', 'uint32_t')[0])
                total += bn
                print(f"              fused CSR BN (max over workers) = {bn}")

        # A zero where a transfer happens is an untimed stage.
        d_in = int(self.get_output_from_symbol('cycle_dma_in', 'uint32_t')[0])
        d_kl = int(self.get_output_from_symbol('cycle_dma_kl', 'uint32_t')[0])
        d_out = int(self.get_output_from_symbol('cycle_dma_out', 'uint32_t')[0])
        if d_in == 0 or d_out == 0 or (d_kl == 0) == self.fuse_bn:
            print(f"FAIL: DMA windows in={d_in} kl={d_kl} out={d_out} do not "
                  f"match the pipeline (fuse_bn={self.fuse_bn})")
            retcode = 1
        # Barriers serialise the stages: less than their sum is a misplaced window.
        staged = d_in + d_kl + cmax + comp + bn + d_out
        if wmax < staged:
            print(f"FAIL: pipeline window {wmax} < sum of its stages {staged}")
            retcode = 1
        print(f"dma cycles: in (W+idx+ptr) = {d_in}  kl = {d_kl}  "
              f"out = {d_out}")
        print(f"pipeline (wide max) = {wmax}, sum of stages = {staged}, "
              f"sync = {wmax - staged}")

        # `total (sum of stage maxima) = N` is the phrase bench/ingest.py's
        # CYCLE_PATTERNS greps for cycles_total, and `slowest worker = N` the
        # one it greps for cycles_slowest_core (matched on the stage line
        # above). Do not reword either without updating that table -- and note
        # the bare phrase "worker 0 = N" is ingest's *fallback* cycles_total
        # pattern, which is why the slowest worker never shares a line with it
        # and why "conv (worker 0) = N" keeps its bracket.
        print(f"total (sum of stage maxima) = {total}")

        print(f"conv = {cycles / elems:.4f} cycles per output element, worker 0 "
              f"({sites} sites x {cout} cout, engine="
              f"{self.cfg.get('engine','indir')}, layout="
              f"{self.cfg.get('layout','linear')})")
        print(f"total = {total / elems:.4f} cycles per output element, "
              f"slowest worker")
        return retcode


if __name__ == "__main__":
    sys.exit(Conv1x1Verifier().main())
