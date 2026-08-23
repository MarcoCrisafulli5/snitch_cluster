#!/usr/bin/env python3
# Copyright 2026 ETH Zurich and University of Bologna.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0
#
# Out-of-simulation check of the K -> K^T -> CSR -> K^T @ V pipeline, and the
# only place its cycle counts are reported. main.c already verifies in-binary
# and returns the error count, so the checks here are belt-and-braces; the
# useful part is the per-stage cycles.
#
#   uv run --project /repo sw/kernels/sla/snn_merge/scripts/verify.py \
#       snitch_cluster.vlt sw/kernels/sla/snn_merge/build/snn_merge.elf
#
# Run it from a scratch directory -- the simulator drops logs/ where it stands.

import sys

import numpy as np
from snitch.util.sim.Elf import Elf
from snitch.util.sim.verif_utils import Verifier


class SnnMergeVerifier(Verifier):

    OUTPUT_UIDS = ['res_kt', 'res_a_vals', 'res_a_idcs', 'res_a_ptrs', 'res_out',
                   'res_nnz', 'res_nnz_fused', 'res_nnz_c',
                   'cycle_transpose', 'cycle_transpose_c',
                   'cycle_csr', 'cycle_csr_fused', 'cycle_csr_c',
                   'cycle_spmm', 'cycle_spmm_max', 'cycle_spmm_c', 'busy_spmm']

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
        return self.get_output_from_symbol('res_out', 'double')

    def get_expected_results(self):
        return self.get_input_from_symbol('golden_res', 'double')

    def check_results(self, *args):
        # A transpose and a compaction are pure moves; the product is a sum of
        # 0/1 values, exact in fp64. Equality is the only defensible comparison.
        retcode = super().check_results(*args, atol=0)

        def cmp(name, got, want):
            nonlocal retcode
            if len(got) != len(want) or not np.array_equal(got, want):
                print(f"FAIL: {name} differs")
                retcode = 1

        cmp('res_kt',
            self.get_output_from_symbol('res_kt', 'double'),
            self.get_input_from_symbol('golden_kt', 'double'))

        nnz = self.u32('res_nnz')
        g_vals = self.get_input_from_symbol('golden_a_vals', 'double')
        cmp('res_a_vals', self.get_output_from_symbol('res_a_vals', 'double')[:nnz], g_vals)
        cmp('res_a_idcs', self.u16_output('res_a_idcs')[:nnz], self.u16_input('golden_a_idcs'))
        cmp('res_a_ptrs',
            self.get_output_from_symbol('res_a_ptrs', 'uint32_t'),
            self.get_input_from_symbol('golden_a_ptrs', 'uint32_t'))
        # res_nnz_c is 0 when the binary was built with -DSM_PLAIN_C=0, which is
        # how the real head_dim = 96 shape fits in TCDM. Absent, not wrong.
        plain_c = self.u32('res_nnz_c') != 0
        uids = ('res_nnz', 'res_nnz_fused') + (('res_nnz_c',) if plain_c else ())
        for uid in uids:
            if self.u32(uid) != len(g_vals):
                print(f"FAIL: {uid} = {self.u32(uid)}, expected {len(g_vals)}")
                retcode = 1

        ptrs = self.get_output_from_symbol('res_a_ptrs', 'uint32_t')
        rowlen = np.diff(ptrs)

        print()
        print(f"CSR: nnz = {nnz}, rows {len(rowlen)}, "
              f"row nonzeros min {rowlen.min()} max {rowlen.max()} "
              f"mean {rowlen.mean():.2f}, {(rowlen == 0).sum()} empty")
        print()
        # Same core count and same rows on both sides of every row, so the
        # ratio is what the streams bought and nothing else.
        if not plain_c:
            print("built with -DSM_PLAIN_C=0: no plain-C baseline in this binary")
        print(f"{'stage':30s} {'streamed':>9s} {'plain C':>9s} {'speedup':>8s}")
        for label, ssr, ref in (
            ('B  transpose (1 core)',        'cycle_transpose', 'cycle_transpose_c'),
            ('C  dense->CSR (1 core)',       'cycle_csr',       'cycle_csr_c'),
            ('D  K^T @ V, slowest worker',   'cycle_spmm_max',  'cycle_spmm_c'),
        ):
            a, b = self.u32(ssr), self.u32(ref)
            if b:
                print(f"{label:30s} {a:9d} {b:9d} {(b / a if a else 0):7.2f}x")
            else:
                print(f"{label:30s} {a:9d} {'n/a':>9s} {'n/a':>8s}")
        print(f"{'D  K^T @ V, worker 0':30s} {self.u32('cycle_spmm'):9d} "
              f"{'':9s} {'':8s} ({self.u32('busy_spmm')} workers busy over "
              f"{len(rowlen)} CSR rows)")
        print()
        # The transpose exists only to give the compaction a contiguous source.
        # Folding it into the compaction's read strides removes the whole of
        # stage B, so this pair is what that fusion is worth.
        mat = self.u32('cycle_transpose') + self.u32('cycle_csr')
        fused = self.u32('cycle_csr_fused')
        print(f"B+C materialised: {mat} cycles   "
              f"C with the transpose fused into its strides: {fused} cycles "
              f"({(mat / fused if fused else 0):.2f}x)")
        return retcode


if __name__ == "__main__":
    sys.exit(SnnMergeVerifier().main())
