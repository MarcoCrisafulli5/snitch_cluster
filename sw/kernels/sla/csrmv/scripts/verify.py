#!/usr/bin/env python3
# Copyright 2023 ETH Zurich and University of Bologna.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0
#
# Luca Colagrande <colluca@iis.ee.ethz.ch>

import sys

from snitch.util.sim.verif_utils import Verifier

class csrmvVerfier(Verifier):

    OUTPUT_UIDS = ['res_vals']

    def get_actual_results(self):
        return self.get_output_from_symbol('res_vals', 'double')

    def get_expected_results(self):
        golden_res = self.get_input_from_symbol('golden_res', 'double')
        return golden_res

    def check_results(self, *args):
        return super().check_results(*args, atol=1e-10)


if __name__ == "__main__":
    sys.exit(csrmvVerfier().main())