#!/usr/bin/env python3
# Copyright 2026 ETH Zurich and University of Bologna.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0
#
# Out-of-simulation check of the conv -> BN -> LIF -> K^T CSR -> K^T V pipeline,
# and the only place its per-stage cycles are reported. main.c already verifies in-binary and
# returns the error count, so the checks here are belt-and-braces.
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

    # Every symbol checked below has to be listed here: get_output_from_symbol()
    # reads only what was captured, so a missing uid silently checks nothing
    # (sla/lif measured nothing for weeks that way).
    OUTPUT_UIDS = ['res_conv_k', 'res_conv_v', 'res_bn_k', 'res_bn_v',
                   'res_k', 'res_v', 'res_a_vals', 'res_a_idcs', 'res_a_ptrs',
                   'res_out', 'res_nnz', 'res_a_idcs_b',
                   'res_vpacked',
                   'cycle_conv', 'cycle_conv_max', 'cycle_bn', 'cycle_bn_max',
                   'cycle_lif', 'cycle_lif_max', 'cycle_csr', 'cycle_scale',
                   'cycle_pack', 'cycle_pack_max',
                   'cycle_spmm', 'cycle_spmm_max', 'busy_lif', 'busy_spmm',
                   'err_conv', 'err_bn', 'err_lif', 'err_csr', 'err_idcs',
                   'err_idcs_b', 'err_ptrs', 'err_vpacked', 'err_res']

    # from_buffer() knows only uint32_t/float/double/__fp16 and silently returns
    # None for anything else, so uint16 arrays go through numpy directly.
    def u16_output(self, uid):
        return np.frombuffer(self.raw_outputs[uid], np.uint16)

    def u16_input(self, uid):
        elf = Elf(self.args.symbols_bin or self.args.snitch_bin)
        return np.frombuffer(elf.get_raw_symbol_contents(uid), np.uint16)

    def u32(self, uid):
        return int(self.get_output_from_symbol(uid, 'uint32_t')[0])

    # res_out holds packed lanes, so compare the raw bytes rather than asking
    # from_buffer() for a dtype it may not know.
    def get_actual_results(self):
        return np.frombuffer(self.raw_outputs['res_out'], np.uint8)

    def get_expected_results(self):
        elf = Elf(self.args.symbols_bin or self.args.snitch_bin)
        want = np.frombuffer(elf.get_raw_symbol_contents('golden_res_packed'), np.uint8)
        return want[:len(self.get_actual_results())]

    def check_results(self, *args):
        # The whole front-end is dyadic and small -- datagen.py proves it in
        # exact rationals -- so the conv sums, the BN's multiply-add and the
        # LIF's recurrence are all exact, spikes are exactly 0.0 or 1.0, and the
        # product sums them. Equality throughout.
        retcode = super().check_results(*args, atol=0)

        def cmp(name, got, want):
            nonlocal retcode
            if len(got) != len(want) or not np.array_equal(got, want):
                print(f"FAIL: {name} differs")
                retcode = 1

        for nm, uid, gold in (('conv K', 'res_conv_k', 'golden_conv_k'),
                              ('conv V', 'res_conv_v', 'golden_conv_v'),
                              ('BN K',   'res_bn_k',   'golden_bn_k'),
                              ('BN V',   'res_bn_v',   'golden_bn_v')):
            cmp(f'{uid} ({nm})', self.get_output_from_symbol(uid, 'double'),
                self.get_input_from_symbol(gold, 'double'))

        k = self.get_output_from_symbol('res_k', 'double')
        v = self.get_output_from_symbol('res_v', 'double')
        cmp('res_k (LIF spikes)', k, self.get_input_from_symbol('golden_k', 'double'))
        cmp('res_v (LIF spikes)', v, self.get_input_from_symbol('golden_v', 'double'))

        nnz = self.u32('res_nnz')
        g_vals = self.get_input_from_symbol('golden_a_vals', 'double')
        cmp('res_a_vals', self.get_output_from_symbol('res_a_vals', 'double')[:nnz], g_vals)
        cmp('res_a_idcs', self.u16_output('res_a_idcs')[:nnz], self.u16_input('golden_a_idcs'))
        cmp('res_a_idcs_b (scaled index view)',
            self.u16_output('res_a_idcs_b')[:nnz], self.u16_input('golden_a_idcs_b'))
        cmp('res_a_ptrs',
            self.get_output_from_symbol('res_a_ptrs', 'uint32_t'),
            self.get_input_from_symbol('golden_a_ptrs', 'uint32_t'))
        if nnz != len(g_vals):
            print(f"FAIL: res_nnz = {nnz}, expected {len(g_vals)}")
            retcode = 1

        # The in-binary check clamps its return to 255, so the exit code says only
        # that something failed. These say which stage, and they are the first
        # thing to read when the simulator exits nonzero.
        counts = [(n, self.u32(n)) for n in
                  ('err_conv', 'err_bn', 'err_lif', 'err_csr', 'err_idcs',
                   'err_idcs_b', 'err_ptrs', 'err_vpacked', 'err_res')]
        if any(c for _, c in counts):
            print('in-binary mismatches: '
                  + ', '.join(f'{n}={c}' for n, c in counts if c))
            retcode = 1

        ptrs = self.get_output_from_symbol('res_a_ptrs', 'uint32_t')
        rowlen = np.diff(ptrs)
        conv, bn = self.u32('cycle_conv_max'), self.u32('cycle_bn_max')
        lif, csr = self.u32('cycle_lif_max'), self.u32('cycle_csr')
        scale = self.u32('cycle_scale')
        pack, spmm = self.u32('cycle_pack_max'), self.u32('cycle_spmm_max')
        total = conv + bn + lif + csr + scale + pack + spmm

        print()
        print(f"LIF:  spike rate k {np.count_nonzero(k) / k.size:.4f}, "
              f"v {np.count_nonzero(v) / v.size:.4f}")
        print(f"CSR:  nnz = {nnz}, rows {len(rowlen)}, "
              f"row nonzeros min {rowlen.min()} max {rowlen.max()} "
              f"mean {rowlen.mean():.2f}, {(rowlen == 0).sum()} empty")
        print()
        print(f"{'stage':34s} {'cycles':>8s} {'% total':>8s}")
        for label, c, extra in (
            ('A      conv x2, slowest worker', conv, 'sites split 8 ways'),
            ('B      BN x2, slowest worker',   bn,   'channels split 8 ways'),
            ('0a+0b  LIF x2, slowest worker', lif,  f"{self.u32('busy_lif')} workers"),
            ('1      K^T -> CSR, 1 core',     csr,  'single-core, fp64 (K cannot pack)'),
            ('1a     scale idcs by row words', scale, 'single-core, O(nnz) integer'),
            ('1b     lane-pack V',            pack, 'slowest worker'),
            ('2      K^T @ V, slowest worker', spmm, f"{self.u32('busy_spmm')} workers"),
        ):
            print(f"{label:34s} {c:8d} {100.0 * c / total:7.1f}%   {extra}")
        print(f"{'total (sum of stage maxima)':34s} {total:8d}")
        print()
        print("Data movement: one load (W x2, kappa/lambda x2, and a single copy")
        print("of x_for_qkv, which both convs read), one store. conv -> BN -> LIF")
        print("-> K all share one buffer per branch: the joins move nothing.")
        return retcode


if __name__ == "__main__":
    sys.exit(SnnMergeVerifier().main())
