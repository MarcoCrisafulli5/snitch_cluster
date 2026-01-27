#!/usr/bin/env python3

from snitch.util.sim.data_utils_SNN import DataGen  #import da data_utils personalizzato
import sys

class SNNDataGen(DataGen):
    #metodi già definiti nel file data_utils importato: generate_sparse_binary_csr, generate_dense_weights, compute_golden_model, emit_header
    pass

if __name__ == "__main__":
    gen = SNNDataGen()
    gen.main()