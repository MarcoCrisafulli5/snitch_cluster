#!/usr/bin/env python3
# Copyright 2026 ETH Zurich and University of Bologna.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0
#
# Out-of-simulation check of the sparse LIF kernel, and the only place the
# cycle count is reported. main.c already verifies in-binary and returns the
# error count, so the checks here are belt-and-braces; the useful part is that
# this prints the measured cycles:
#
#   uv run --project /repo sw/kernels/sla/lif_csr/scripts/verify.py \
#       snitch_cluster.vlt sw/kernels/sla/lif_csr/build/lif_csr.elf
#
# Run it from a scratch directory -- the simulator drops logs/ where it stands.

import sys

import numpy as np
from snitch.util.sim.Elf import Elf
from snitch.util.sim.verif_utils import Verifier


class LIFCSRVerifier(Verifier):

    # res_vals is the spike mask over the input's nonzeros; res_idcs/res_ptrs
    # are the compacted spike CSR; cycle_count is worker 0's kernel time.
    OUTPUT_UIDS = ['res_vals', 'res_idcs', 'res_ptrs', 'res_nnz',
                   'cycle_count', 'cycle_max']

    # from_buffer() only knows uint32_t/float/double/__fp16, and the CSR index
    # arrays are uint16_t, so those two go through numpy directly.
    def u16_output(self, uid):
        return np.frombuffer(self.raw_outputs[uid], np.uint16)

    def u16_input(self, uid):
        elf = Elf(self.args.symbols_bin or self.args.snitch_bin)
        return np.frombuffer(elf.get_raw_symbol_contents(uid), np.uint16)

    def get_actual_results(self):
        return self.get_output_from_symbol('res_vals', 'double')

    def get_expected_results(self):
        return self.get_input_from_symbol('golden_s', 'double')

    def check_results(self, *args):
        # Spikes are exactly 0.0 or 1.0 and datagen models the kernel's
        # arithmetic op-for-op, so this is equality, not a tolerance check.
        retcode = super().check_results(*args, atol=0)

        nnz = int(self.get_output_from_symbol('res_nnz', 'uint32_t')[0])
        idcs = self.u16_output('res_idcs')[:nnz]
        ptrs = self.get_output_from_symbol('res_ptrs', 'uint32_t')
        g_idcs = self.u16_input('golden_idcs')
        g_ptrs = self.get_input_from_symbol('golden_ptrs', 'uint32_t')

        if nnz != len(g_idcs):
            print(f"FAIL: res_nnz = {nnz}, expected {len(g_idcs)}")
            retcode = 1
        elif not np.array_equal(idcs, g_idcs):
            print("FAIL: compacted spike indices differ")
            retcode = 1
        if not np.array_equal(ptrs, g_ptrs):
            print("FAIL: compacted spike row pointers differ")
            retcode = 1

        c0 = int(self.get_output_from_symbol('cycle_count', 'uint32_t')[0])
        cm = int(self.get_output_from_symbol('cycle_max', 'uint32_t')[0])
        print(f"spikes = {nnz}   kernel cycles: worker 0 = {c0}, slowest worker = {cm}")
        return retcode


if __name__ == "__main__":
    sys.exit(LIFCSRVerifier().main())
