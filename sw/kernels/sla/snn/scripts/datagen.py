#!/usr/bin/env python3
# Copyright 2025 ETH Zurich and University of Bologna.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0
#
# Converts k_chunks / v_chunks JSON tensor dumps into data.h for the Snitch
# cluster SNN attention kernel, which computes  res = (K_T @ V) * scaling_factor
# for one (chunk, batch, head) slice.
#
# Tensor shapes expected in JSON (k already transposed):
#   k_chunks: [num_chunks, B, num_heads, head_dim, seq]       e.g. [2, 1, 8, 96, 8]
#   v_chunks: [num_chunks, B, num_heads, seq,      head_dim]  e.g. [2, 1, 8,  8, 96]
#
# The mode names the result layout: how many output columns share one 64-bit
# word. It picks the b_vals element type and, on the C side, the kernel — see
# the SIMD_COLS ladder in src/main.c.
#
# Usage:
#   datagen.py -c data/params.json --section=".data" build/data.h
#
# Everything is taken from the config; the CLI flags below only override it for
# one-off runs.

import argparse
import json
import json5
import math
import pathlib

import numpy as np
from scipy.sparse import csr_matrix
from snitch.util.sim.data_utils_SNN import (
    DataGen,
    emit_license,
    format_array_definition,
    validate_tcdm_footprint,
)


# mode -> (lanes per 64-bit word, numpy dtype, C type) for b_vals and results
MODES = {
    'fp64':   (1, np.float64, 'double'),
    'fp32x2': (2, np.float32, 'float'),
    'fp16x4': (4, np.float16, '__fp16'),
}


# ---------------------------------------------------------------------------
# Tensor loading
# ---------------------------------------------------------------------------

def load_tensor(path: str) -> np.ndarray:
    with open(path) as f:
        raw = json.load(f)
    if isinstance(raw, dict):
        data = np.array(raw['data'], dtype=np.float64)
        if 'shape' in raw:
            data = data.reshape(raw['shape'])
    else:
        data = np.array(raw, dtype=np.float64)

    # Remove leading singleton dims until we reach 5D
    # e.g. (1,1,1,2,1,8,96,8) -> (2,1,8,96,8)
    while data.ndim > 5 and data.shape[0] == 1:
        data = data.squeeze(0)

    print(f"  shape after squeeze: {data.shape}")
    return data


# ---------------------------------------------------------------------------
# CSR conversion
#
# NO sentinel prepended — a_ptrs is standard scipy indptr of length rows+1:
#   a_ptrs[0] = 0  (start of row 0)
#   a_ptrs[rows] = nnz
#
# main.c calls fs_spmv_slice(..., a_ptrs+1, ...) which skips index 0,
# so the kernel sees [end_row0, end_row1, ...] as expected by cluster_spmv.h.
# ---------------------------------------------------------------------------

def to_csr(matrix: np.ndarray):
    """Convert a 2D numpy array to CSR arrays matching data_utils_SNN conventions.

    Returns:
        a_vals : np.ndarray float64  — non-zero values
        a_idcs : np.ndarray uint16   — column indices  (uint16 as in data_utils_SNN)
        a_ptrs : np.ndarray uint32   — row pointers, length rows+1, no sentinel
        nrows  : int
        ncols  : int
    """
    assert matrix.ndim == 2, f"Expected 2D matrix, got shape {matrix.shape}"
    sp = csr_matrix(matrix)
    nnz   = sp.nnz
    total = matrix.size
    sparsity = 1.0 - nnz / total if total > 0 else 1.0
    print(f"  Matrix {matrix.shape}  nnz={nnz}  sparsity={sparsity:.4f}")

    a_vals = sp.data.astype(np.float64)
    a_idcs = sp.indices.astype(np.uint16)   # uint16 matches cluster_spmv.h
    a_ptrs = sp.indptr.astype(np.uint32)    # length rows+1, no sentinel

    size = a_vals.nbytes + a_idcs.nbytes + a_ptrs.nbytes
    validate_tcdm_footprint(size, silent=True)

    return a_vals, a_idcs, a_ptrs, sp.shape[0], sp.shape[1]


def compute_golden(k_t: np.ndarray, v_col: np.ndarray, scaling_factor: float) -> np.ndarray:
    """Compute K_T @ v_col * scaling_factor  ->  [head_dim]."""
    return (k_t @ v_col) * scaling_factor


# ---------------------------------------------------------------------------
# SNN attention DataGen subclass
# ---------------------------------------------------------------------------

class SNNAttentionDataGen(DataGen):

    def parser(self):
        p = argparse.ArgumentParser(
            description='Generate data.h for the SNN attention kernel on Snitch')
        p.add_argument('-c', '--cfg', type=pathlib.Path, required=True,
                       help='JSON5 config file (mode, scaling_factor, section, ...)')
        p.add_argument('--k', type=pathlib.Path,
                       help='k_chunks JSON  [num_chunks, B, heads, head_dim, seq]')
        p.add_argument('--v', type=pathlib.Path,
                       help='v_chunks JSON  [num_chunks, B, heads, seq, head_dim]')
        p.add_argument('--mode', choices=list(MODES),
                       help='result layout: lanes packed per 64-bit word')
        p.add_argument('--section', type=str, help='Memory section for arrays (e.g. ".l1")')
        # Slice selectors. Default None, not 0 — 0 is a valid slice index and
        # must not shadow the config value.
        p.add_argument('--chunk', type=int)
        p.add_argument('--batch', type=int)
        p.add_argument('--head', type=int)
        p.add_argument('--debug', action='store_true',
                       help='Use identity K_T and V instead of the tensors')
        p.add_argument('--debug-size', type=int, dest='debug_size',
                       help='Side length of the debug identity matrices (default 64)')
        p.add_argument('output', type=pathlib.Path, help='Output header file path')
        return p

    def emit_header(self, **param):
        mode = param.get('mode', 'fp64')
        if mode not in MODES:
            raise ValueError(f"unknown mode '{mode}', pick one of {list(MODES)}")
        lanes, dtype, ctype = MODES[mode]
        section = param.get('section')
        debug   = param.get('debug', False)

        print(f"mode = {mode}  ({lanes} x {np.dtype(dtype).name} per 64-bit word)")

        if debug:
            n = param.get('debug_size', 64)
            print(f"DEBUG mode: {n}x{n} identity K_T and V, tensors not loaded")
            k_t = v_mat = np.eye(n, dtype=np.float64)
            src = f"identity {n}x{n}"
        else:
            chunk, batch, head = (param.get(k, 0) for k in ('chunk', 'batch', 'head'))
            k_chunks = load_tensor(str(param['k']))
            v_chunks = load_tensor(str(param['v']))
            print(f"k_chunks: {k_chunks.shape}  dtype={k_chunks.dtype}")
            print(f"v_chunks: {v_chunks.shape}  dtype={v_chunks.dtype}")

            assert k_chunks.ndim == 5, "k_chunks must be 5D [num_chunks,B,heads,head_dim,seq]"
            nc, B, nh, hd, seq = k_chunks.shape
            assert v_chunks.shape == (nc, B, nh, seq, hd), (
                f"Shape mismatch: k={k_chunks.shape} expects v=({nc},{B},{nh},{seq},{hd}), "
                f"got {v_chunks.shape}")

            k_t   = k_chunks[chunk, batch, head]   # [head_dim, seq]
            v_mat = v_chunks[chunk, batch, head]   # [seq, head_dim]
            src = f"chunk={chunk} batch={batch} head={head}"

        sf = param.get('scaling_factor', 1.0 / math.sqrt(k_t.shape[0]))
        print(f"scaling_factor = {sf:.8f}")

        header  = emit_license() + "\n"
        header += f"// Mode: {mode}  ({lanes}x {ctype} per 64-bit word)\n"
        header += f"// Source: {src}\n"
        header += f"// scaling_factor: {sf:.17g}\n\n"
        return header + self._emit(k_t, v_mat, lanes, dtype, ctype, sf, section)

    def _emit(self, k_t, v_mat, lanes, dtype, ctype, scaling_factor, section):
        head_dim, seq = k_t.shape
        if head_dim % lanes:
            raise ValueError(f"head_dim={head_dim} must be divisible by lanes={lanes}")

        a_vals, a_idcs, a_ptrs, a_rows, _ = to_csr(k_t)

        # b_vals: lane-interleaved over blocks of `lanes` adjacent V columns,
        #   b_vals[blk*seq*lanes + i*lanes + l] = v_mat[i, blk*lanes + l]
        # so one 64-bit word holds `lanes` output columns of the same seq
        # position. A raw index from a_idcs then steps exactly one word and
        # drives every lane at once (SSR b_shift=0, no remap). With lanes=1
        # this degenerates to plain column-major.
        b_vals = (v_mat.reshape(seq, head_dim // lanes, lanes)
                       .transpose(1, 0, 2).flatten().astype(dtype))

        # Golden for the first block, [head_dim, lanes] row-major, so index
        # r*lanes+l lines up with result word r lane l. Rounded to the lane
        # dtype so verification compares like with like, stored as double.
        golden = np.stack(
            [compute_golden(k_t, v_mat[:, l], scaling_factor).astype(dtype)
             for l in range(lanes)], axis=1).flatten().astype(np.float64)

        s  = f"#define A_ROWS         {a_rows}\n"
        s += f"#define SEQ_LEN        {seq}\n"
        s += f"#define HEAD_DIM       {head_dim}\n"
        s += f"#define B_LEN          {len(b_vals)}\n"
        s += f"#define GOLD_LEN       {len(golden)}\n"
        s += f"#define SCALING_FACTOR {scaling_factor:.17g}\n"
        s += f"#define SIMD_COLS      {lanes}\n\n"
        s += f"// b_vals: V [{seq},{head_dim}] interleaved {lanes}x {ctype}, block stride {seq*lanes}\n"
        s += f"// golden_res: (K_T @ V[:, 0:{lanes}]) * scaling_factor, row-major\n\n"

        s += format_array_definition('double',   'a_vals',     a_vals, section=section) + "\n\n"
        s += format_array_definition('uint16_t', 'a_idcs',     a_idcs, section=section) + "\n\n"
        s += format_array_definition('uint32_t', 'a_ptrs',     a_ptrs, section=section) + "\n\n"
        s += format_array_definition(ctype,      'b_vals',     b_vals, section=section) + "\n\n"
        s += format_array_definition('double',   'golden_res', golden, section=section) + "\n\n"
        return s

    def main(self):
        args = self.parser().parse_args()

        with args.cfg.open() as f:
            param = json5.loads(f.read())

        # CLI overrides the config. `is not None` so that --chunk 0 is honoured.
        for key in ('k', 'v', 'mode', 'section', 'chunk', 'batch', 'head', 'debug_size'):
            if getattr(args, key) is not None:
                param[key] = getattr(args, key)
        param['debug'] = args.debug or param.get('debug', False)

        with open(args.output, 'w') as f:
            f.write(self.emit_header(**param))

        print(f"\nWrote {args.output}  ({args.output.stat().st_size} bytes)")


if __name__ == '__main__':
    SNNAttentionDataGen().main()
