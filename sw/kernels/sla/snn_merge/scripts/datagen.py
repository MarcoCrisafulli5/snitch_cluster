#!/usr/bin/env python3
# Copyright 2026 ETH Zurich and University of Bologna.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0
#
# Data and goldens for sla/snn_merge: the K -> K^T -> CSR -> K^T @ V pipeline,
# fp64 and binary, at a size small enough to read by hand.
#
#   k, v            [seq, hd] binary, fp64
#   golden_kt       k.T                                   (step B)
#   golden_a_*      k.T.to_sparse_csr()                   (step C)
#   golden_res      k.T @ v                               (step D)
#
# The product golden is accumulated in the kernel's own order -- row by row of
# the CSR, nonzero by nonzero, column by column -- rather than by np.matmul.
# Here the two agree trivially (binary values, small integer sums, all exactly
# representable), but the discipline is the one PLAN.md's test-first workflow
# asks for and the thing that breaks first when this moves to fp16.
#
# Edge battery, planted in the same tensors as the random data so no separate
# harness is needed (PLAN.md's lif model):
#
#   k[:, 0] = 0     -> K^T row 0 is empty      -> res row 0 must be all zeros
#   k[:, 1] = 1     -> K^T row 1 is full       -> res row 1 must be v.sum(0)
#   v[0, :] = 0     -> a zero row of V that a nonzero column index points at
#   v[1, :] = 1
#
# check_edge_cases() re-derives each of those from the goldens and raises, so a
# corner case cannot quietly stop being a corner case.
#
# The knobs in data/params.json, which carries no comments of its own:
#
#   n_tokens     seq -- rows of K and V. Real STAtten value is cs*N = 32.
#   head_dim     hd  -- columns of K and V, and both axes of the result.
#                Real value is 96. n_tokens != head_dim is the sharper test: a
#                square K hides a transpose that swapped its axes.
#   density      0.25, not the ~2.8% measured on the real dumps. At 16x16, 2.8%
#                is seven nonzeros in the whole matrix and most CSR rows would
#                be empty, which tests nothing about the accumulation.
#   seed         part of the measurement conditions, not a detail: it sets nnz,
#                and every cycle count downstream of C moves with it. See the
#                table in notes/kernels.md.
#   num_workers  cores the product's CSR rows are split over.
#   section      dead knob for every sla kernel -- datagen.mk always passes
#                --section="" and that beats whatever is set here
#                (notes/build-run-measure.md).

import argparse
import json5
import pathlib

import numpy as np
from scipy.sparse import csr_matrix
from snitch.util.sim.data_utils_SNN import (
    TCDM_HEAP_SIZE,
    DataGen,
    emit_license,
    format_array_definition,
    validate_tcdm_footprint,
)


def spmm_in_kernel_order(a_vals, a_idcs, a_ptrs, b, cols):
    """res = A @ b, accumulated exactly as sm_spmm() accumulates it."""
    rows = len(a_ptrs) - 1
    res = np.zeros((rows, cols), dtype=np.float64)
    for r in range(rows):
        for k in range(a_ptrs[r], a_ptrs[r + 1]):
            res[r] += np.float64(a_vals[k]) * b[a_idcs[k]]
    return res


def check_edge_cases(k, v, a_ptrs, res):
    """Re-derive the planted cases from the goldens; raise if any has lapsed."""
    seq = k.shape[0]
    if a_ptrs[1] - a_ptrs[0] != 0:
        raise AssertionError("edge case lost: K^T row 0 is no longer empty")
    if np.any(res[0] != 0.0):
        raise AssertionError("empty CSR row 0 must give an all-zero result row")
    if a_ptrs[2] - a_ptrs[1] != seq:
        raise AssertionError("edge case lost: K^T row 1 is no longer full")
    if not np.array_equal(res[1], v.sum(axis=0)):
        raise AssertionError("full CSR row 1 must give the column sums of V")
    if np.any(v[0] != 0.0):
        raise AssertionError("edge case lost: V row 0 is no longer all-zero")
    if np.any(v[1] != 1.0):
        raise AssertionError("edge case lost: V row 1 is no longer all-one")


class SnnMergeDataGen(DataGen):

    def parser(self):
        p = argparse.ArgumentParser(description='Generate data.h for sla/snn_merge')
        p.add_argument('-c', '--cfg', type=pathlib.Path, required=True)
        p.add_argument('--section', type=str)
        p.add_argument('output', type=pathlib.Path)
        return p

    def emit_header(self, **p):
        seq     = int(p['n_tokens'])
        hd      = int(p['head_dim'])
        density = float(p.get('density', 0.25))
        workers = int(p['num_workers'])
        section = p.get('section')

        if seq >= 65536:
            raise ValueError(f"n_tokens={seq} must fit a uint16 column index")

        rng = np.random.default_rng(int(p.get('seed', 0)))

        # -- the two operands, both spiking ----------------------------------
        k = (rng.random((seq, hd)) < density).astype(np.float64)
        v = (rng.random((seq, hd)) < density).astype(np.float64)
        k[:, 0] = 0.0           # -> K^T row 0 empty
        k[:, 1] = 1.0           # -> K^T row 1 full
        v[0, :] = 0.0
        v[1, :] = 1.0

        # -- step B: K^T ------------------------------------------------------
        g_kt = k.T.copy()                       # [hd, seq]

        # -- step C: K^T in CSR ----------------------------------------------
        sp = csr_matrix(g_kt)
        a_vals = sp.data.astype(np.float64)
        a_idcs = sp.indices.astype(np.uint16)   # uint16, as the spmv kernels want
        a_ptrs = sp.indptr.astype(np.uint32)    # length rows+1, leading 0
        nnz = int(sp.nnz)

        # -- step D: res = K^T @ V -------------------------------------------
        g_res = spmm_in_kernel_order(a_vals, a_idcs, a_ptrs, v, hd)
        if not np.array_equal(g_res, g_kt @ v):
            raise AssertionError("kernel-order accumulation disagrees with matmul")

        check_edge_cases(k, v, a_ptrs, g_res)

        print(f"K, V: [{seq}, {hd}] binary fp64, density {density}")
        print(f"K^T:  [{hd}, {seq}], nnz = {nnz}/{hd * seq} "
              f"({nnz / (hd * seq):.3f} dense)")
        print(f"res:  [{hd}, {hd}] = K^T @ V, max element {g_res.max():.0f}")
        rl = np.diff(a_ptrs)
        print(f"CSR rows: min {rl.min()}, max {rl.max()}, mean {rl.mean():.2f} "
              f"nonzeros; {(rl == 0).sum()} empty")
        print(f"work split: {hd} output rows over {workers} workers -> "
              f"{min(hd, workers)} of {workers} cores get work")

        # TCDM footprint, counted off main.c's buffer list rather than guessed.
        # The CSR triples are sized worst-case (every element nonzero), as they
        # are in the binary. The result is the buffer that matters: K^T V is
        # [hd, hd], so it grows as hd^2 while the operands grow as seq*hd.
        csr_triple = hd * seq * 8 + hd * seq * 2 + (hd + 1) * 4
        base = (2 * seq * hd + hd * seq) * 8 + 2 * csr_triple + hd * hd * 8 + workers * 4
        # Each plain-C twin doubles its output: kt_c, a third CSR triple, res_c.
        with_c = base + hd * seq * 8 + csr_triple + hd * hd * 8 + workers * 4

        print(f"TCDM: {base / 1024:.1f} KiB with -DSM_PLAIN_C=0, "
              f"{with_c / 1024:.1f} KiB with the plain-C references "
              f"(limit {TCDM_HEAP_SIZE / 1024:.0f} KiB)")
        if with_c >= TCDM_HEAP_SIZE:
            print(f"  -> the plain-C references do not fit at this shape; build with "
                  f"SNN_MERGE_DEFS=-DSM_PLAIN_C=0")
        # Assert on the smaller of the two: it is the one that decides whether
        # the shape is runnable at all.
        validate_tcdm_footprint(base, silent=True)

        hh  = emit_license() + "\n"
        hh += "// sla/snn_merge goldens: K -> K^T -> CSR -> K^T @ V, fp64 binary.\n"
        hh += "// See scripts/datagen.py for the expressions that produced them.\n\n"
        hh += f"#define SEQ_LEN     {seq}\n"
        hh += f"#define HEAD_DIM    {hd}\n"
        hh += f"#define CSR_ROWS    {hd}\n"
        hh += f"#define CSR_COLS    {seq}\n"
        hh += f"#define CSR_NNZ     {nnz}\n"
        hh += f"#define RES_LEN     {hd * hd}\n"
        hh += f"#define NUM_WORKERS {workers}\n\n"

        for ctype, name, arr in (
            ('double',   'k_src',         k.reshape(-1)),
            ('double',   'v_src',         v.reshape(-1)),
            ('double',   'golden_kt',     g_kt.reshape(-1)),
            ('double',   'golden_a_vals', a_vals),
            ('uint16_t', 'golden_a_idcs', a_idcs),
            ('uint32_t', 'golden_a_ptrs', a_ptrs),
            ('double',   'golden_res',    g_res.reshape(-1)),
        ):
            hh += format_array_definition(ctype, name, arr, section=section) + "\n\n"
        return hh

    def main(self):
        args = self.parser().parse_args()
        with args.cfg.open() as f:
            param = json5.loads(f.read())
        if args.section is not None:
            param['section'] = args.section
        with open(args.output, 'w') as f:
            f.write(self.emit_header(**param))
        print(f"\nWrote {args.output}  ({args.output.stat().st_size} bytes)")


if __name__ == '__main__':
    SnnMergeDataGen().main()
