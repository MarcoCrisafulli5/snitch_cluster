#!/usr/bin/env python3
# Copyright 2023 ETH Zurich and University of Bologna.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0
#
# Luca Colagrande <colluca@iis.ee.ethz.ch>

import sys

from snitch.util.sim.verif_utils import Verifier
from snitch.util.sim.data_utils_SNN import DataGen

class SmXdmVerifier(Verifier):

    OUTPUT_UIDS = ['res']

    def get_actual_results(self):
        return self.get_output_from_symbol('res', 'double')

    def get_expected_results(self):
        # a_vals = self.get_input_from_symbol('a_vals', 'double')
        # a_idcs = self.get_input_from_symbol('a_idcs', 'uint16_t')
        # a_ptrs = self.get_input_from_symbol('a_ptrs', 'uint32_t')
        # b_vals = self.get_input_from_symbol('b_vals', 'double')
        # return DataGen().compute_golden_model(a_vals, a_idcs, a_ptrs, b_vals)
        golden_res = self.get_input_from_symbol('golden_res', 'double')
        return golden_res

    def check_results(self, *args):
        return super().check_results(*args, atol=1e-10)


if __name__ == "__main__":
    sys.exit(SmXdmVerifier().main())