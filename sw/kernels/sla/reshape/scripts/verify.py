#!/usr/bin/env python3
# Copyright 2026 ETH Zurich and University of Bologna.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0
#
# Out-of-simulation check of the reshape/permute kernels, and the only place
# their cycle counts are reported. main.c already verifies in-binary and returns
# the error count, so the checks here are belt-and-braces; the useful part is
# the per-case cycles.
#
#   uv run --project /repo sw/kernels/sla/reshape/scripts/verify.py \
#       snitch_cluster.vlt sw/kernels/sla/reshape/build/reshape.elf
#
# Run it from a scratch directory -- the simulator drops logs/ where it stands.

import sys

import numpy as np
from snitch.util.sim.Elf import Elf
from snitch.util.sim.verif_utils import Verifier


class ReshapeVerifier(Verifier):

    OUTPUT_UIDS = ['res_chunk', 'res_bridge', 'res_bvals',
                   'res_a_vals', 'res_a_idcs', 'res_a_ptrs', 'res_nnz',
                   'cycle_chunk', 'cycle_chunk_max', 'cycle_chunk_copy',
                   'cycle_bridge', 'cycle_bridge_max', 'cycle_bridge_copy',
                   'cycle_bvals', 'cycle_bvals_max', 'cycle_bvals_copy',
                   'cycle_csr', 'cycle_csr_c',
                   'busy_chunk', 'busy_bridge', 'busy_bvals',
                   'selftest_errs']

    # from_buffer() knows only uint32_t/float/double/__fp16 and silently returns
    # None for anything else, so uint16 arrays go through numpy directly.
    def u16_output(self, uid):
        return np.frombuffer(self.raw_outputs[uid], np.uint16)

    def u16_input(self, uid):
        elf = Elf(self.args.symbols_bin or self.args.snitch_bin)
        return np.frombuffer(elf.get_raw_symbol_contents(uid), np.uint16)

    def u32(self, uid):
        return int(self.get_output_from_symbol(uid, 'uint32_t')[0])

    def get_actual_results(self):
        return self.get_output_from_symbol('res_chunk', 'double')

    def get_expected_results(self):
        return self.get_input_from_symbol('golden_chunk', 'double')

    def check_results(self, *args):
        # Pure data movement: no arithmetic, no rounding, so equality is the
        # only defensible comparison.
        retcode = super().check_results(*args, atol=0)

        def cmp(name, got, want):
            nonlocal retcode
            if len(got) != len(want) or not np.array_equal(got, want):
                print(f"FAIL: {name} differs")
                retcode = 1

        cmp('res_bridge',
            self.get_output_from_symbol('res_bridge', 'double'),
            self.get_input_from_symbol('golden_bridge', 'double'))
        # b_vals is __fp16 and this is a pure permutation of exact values, so
        # the bit patterns must match; compare them as raw uint16.
        cmp('res_bvals', self.u16_output('res_bvals'), self.u16_input('golden_bvals'))

        nnz = self.u32('res_nnz')
        g_vals = self.get_input_from_symbol('golden_a_vals', 'double')
        cmp('res_a_vals', self.get_output_from_symbol('res_a_vals', 'double')[:nnz], g_vals)
        cmp('res_a_idcs', self.u16_output('res_a_idcs')[:nnz], self.u16_input('golden_a_idcs'))
        cmp('res_a_ptrs',
            self.get_output_from_symbol('res_a_ptrs', 'uint32_t'),
            self.get_input_from_symbol('golden_a_ptrs', 'uint32_t'))
        if nnz != len(g_vals):
            print(f"FAIL: res_nnz = {nnz}, expected {len(g_vals)}")
            retcode = 1

        st = self.u32('selftest_errs')
        if st:
            print(f"FAIL: view descriptor selftest reported {st} mismatches "
                  f"against the hand-written SSR configs")
            retcode = 1

        print()
        print(f"view selftest: {'clean' if not st else str(st) + ' MISMATCHES'} "
              f"(lif.h 3D, lif_csr.h 2D, dnn/transpose write, class-C detector)")
        print(f"CSR: nnz = {nnz}")
        print()
        # "copy" is sla_contiguous() alone on the slowest worker; "slowest" adds
        # building and lowering the view, which is fixed per call and therefore
        # dominates at these sizes. A pipeline that builds its views once pays
        # the first number, not the second.
        print(f"{'case':8s} {'worker 0':>9s} {'slowest':>9s} {'copy only':>10s} "
              f"{'cores busy':>11s}")
        for name in ('chunk', 'bridge', 'bvals'):
            print(f"{name:8s} {self.u32('cycle_' + name):9d} "
                  f"{self.u32('cycle_' + name + '_max'):9d} "
                  f"{self.u32('cycle_' + name + '_copy'):10d} "
                  f"{self.u32('busy_' + name):11d}")
        c_ssr, c_c = self.u32('cycle_csr'), self.u32('cycle_csr_c')
        speedup = f"{c_c / c_ssr:.2f}x" if c_ssr else "n/a"
        print(f"{'csr':8s} {c_ssr:9d} {'(1 core)':>9s}   "
              f"plain C {c_c}, streamed is {speedup}")
        return retcode


if __name__ == "__main__":
    sys.exit(ReshapeVerifier().main())
