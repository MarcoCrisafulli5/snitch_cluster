#!/usr/bin/env python3
# Copyright 2025 ETH Zurich and University of Bologna.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0
#
# Generate data.h for the SNN attention kernel: res = (K_T @ V) * scaling_factor.
#
# JSON knobs (params.json):
#   mode        fp64 | fp32x2 | fp16x4, lanes per 64-bit result word
#   output_mode interleaved | unpacked, golden order and unpack stage
#   stimulus    real | synthetic, data source
#   density     float, synthetic K^T nonzero fraction
#   seed        int, synthetic RNG seed
#   k / v       paths to k_chunks / v_chunks JSON dumps
#   chunk/batch/head  slice selectors for real data
#   scaling_factor    default 1/sqrt(head_dim)
#   debug       bool, replace tensors with identity matrices
#   debug_size  int, side length of debug identity (default 64)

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

# mode -> (lanes per word, numpy dtype, C type)
MODES = {
    'fp64':   (1, np.float64, 'double'),
    'fp32x2': (2, np.float32, 'float'),
    'fp16x4': (4, np.float16, '__fp16'),
}

# output_mode: 'interleaved' (kernel-native) or 'unpacked' (columns contiguous).
# Golden order follows output_mode so verification bites.
OUT_MODES = ('interleaved', 'unpacked')
OUT_MODE_ENUM = {'interleaved': 0, 'unpacked': 1}

# (output_mode, lanes) -> numeric selector for main.c's UTYPE binding.
UNPACK_ENUM = {
    ('interleaved', 1): 0, ('interleaved', 2): 0, ('interleaved', 4): 0,
    ('unpacked',    1): 0,
    ('unpacked',    2): 2,
    ('unpacked',    4): 4,
}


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


# Standard scipy indptr (no sentinel). main.c passes a_ptrs+1 to cluster_spmv.h.
def to_csr(matrix: np.ndarray):
    """Convert 2D array to CSR (a_vals, a_idcs uint16, a_ptrs uint32, nrows, ncols)."""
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


# Synthetic K^T (spiking: all nonzeros 1.0) and V (multiples of 0.5 in [-2,2],
# exact in fp16 so accumulation order does not affect the golden).
def synth_operands(head_dim: int, seq: int, density: float, seed: int):
    rng = np.random.default_rng(seed)
    total = head_dim * seq
    nnz = int(round(density * total))
    nnz = max(0, min(total, nnz))
    k_t = np.zeros(total, dtype=np.float64)
    k_t[rng.choice(total, size=nnz, replace=False)] = 1.0
    k_t = k_t.reshape(head_dim, seq)
    v_mat = rng.choice(np.array([-2.0, -1.5, -1.0, -0.5, 0.5, 1.0, 1.5, 2.0]),
                       size=(seq, head_dim))
    print(f"  synthetic: K^T {k_t.shape} density {nnz/total:.4f} ({nnz} nnz), "
          f"V {v_mat.shape} dense, seed {seed}")
    return k_t, v_mat


def compute_golden(k_t: np.ndarray, v_col: np.ndarray, scaling_factor: float) -> np.ndarray:
    """Compute K_T @ v_col * scaling_factor  ->  [head_dim]."""
    return (k_t @ v_col) * scaling_factor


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
        p.add_argument('--output-mode', choices=list(OUT_MODES), dest='output_mode',
                       help='result order: interleaved (kernel-native) or unpacked')
        p.add_argument('--section', type=str, help='Memory section for arrays (e.g. ".l1")')
        # Default None so that 0 is a valid config value.
        p.add_argument('--chunk', type=int)
        p.add_argument('--batch', type=int)
        p.add_argument('--head', type=int)
        p.add_argument('--stimulus', choices=('real', 'synthetic'),
                       help='real: the JSON dumps; synthetic: generated at --density')
        p.add_argument('--density', type=float,
                       help='synthetic only: fraction of K^T that is nonzero')
        p.add_argument('--seed', type=int, help='synthetic only: RNG seed')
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
        out_mode = param.get('output_mode', 'interleaved')
        if out_mode not in OUT_MODES:
            raise ValueError(
                f"unknown output_mode '{out_mode}', pick one of {list(OUT_MODES)}")
        section = param.get('section')
        debug   = param.get('debug', False)

        print(f"mode = {mode}  ({lanes} x {np.dtype(dtype).name} per 64-bit word)")
        print(f"output_mode = {out_mode}  "
              f"(SNN_UNPACK = {UNPACK_ENUM[(out_mode, lanes)]})")
        if out_mode == 'unpacked' and lanes == 1:
            print("  note: one lane per word, nothing to un-interleave (the "
                  "unpack stage is a no-op and measures the zero control)")

        stimulus = param.get('stimulus', 'real')
        if stimulus == 'synthetic' and not debug:
            k_t, v_mat = synth_operands(
                param.get('synth_head_dim', 48), param.get('synth_seq', 64),
                param.get('density', 0.4), param.get('seed', 0))
            src = (f"synthetic density={param.get('density', 0.4)} "
                   f"seed={param.get('seed', 0)}")
        elif debug:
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
        header += f"// scaling_factor: {sf:.17g}\n"
        header += f"// Output mode: {out_mode}\n\n"
        return header + self._emit(k_t, v_mat, lanes, dtype, ctype, sf, section,
                                   out_mode)

    def _emit(self, k_t, v_mat, lanes, dtype, ctype, scaling_factor, section,
              out_mode):
        head_dim, seq = k_t.shape
        if head_dim % lanes:
            raise ValueError(f"head_dim={head_dim} must be divisible by lanes={lanes}")

        a_vals, a_idcs, a_ptrs, a_rows, _ = to_csr(k_t)

        # b_vals: V lane-interleaved so one word holds `lanes` columns at
        # the same seq position. With lanes=1 this is plain column-major.
        b_vals = (v_mat.reshape(seq, head_dim // lanes, lanes)
                       .transpose(1, 0, 2).flatten().astype(dtype))

        # Golden rounded to lane dtype, stored as double. Stack axis selects
        # interleaved (axis=1) vs unpacked (axis=0) order.
        golden = np.stack(
            [compute_golden(k_t, v_mat[:, l], scaling_factor).astype(dtype)
             for l in range(lanes)],
            axis=1 if out_mode == 'interleaved' else 0
        ).flatten().astype(np.float64)

        s  = f"#define A_ROWS         {a_rows}\n"
        s += f"#define SEQ_LEN        {seq}\n"
        s += f"#define HEAD_DIM       {head_dim}\n"
        s += f"#define B_LEN          {len(b_vals)}\n"
        s += f"#define GOLD_LEN       {len(golden)}\n"
        s += f"#define SCALING_FACTOR {scaling_factor:.17g}\n"
        s += f"#define SIMD_COLS      {lanes}\n\n"

        # Variant selection enums for main.c's UTYPE binding.
        s += "#define SNN_OUT_INTERLEAVED 0\n"
        s += "#define SNN_OUT_UNPACKED    1\n"
        s += f"#define SNN_OUT_MODE        {OUT_MODE_ENUM[out_mode]}\n\n"
        s += "#define SNN_UNPACK_NONE     0\n"
        s += "#define SNN_UNPACK_FP32X2   2\n"
        s += "#define SNN_UNPACK_FP16X4   4\n"
        s += f"#define SNN_UNPACK          {UNPACK_ENUM[(out_mode, lanes)]}\n\n"

        order = ("row-major [rows, lanes], lane axis innermost"
                 if out_mode == 'interleaved' else
                 f"[lanes, rows], {lanes} contiguous column vectors of {a_rows}")
        s += f"// b_vals: V [{seq},{head_dim}] interleaved {lanes}x {ctype}, block stride {seq*lanes}\n"
        s += f"// golden_res: (K_T @ V[:, 0:{lanes}]) * scaling_factor, {order}\n\n"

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

        # CLI overrides config (`is not None` so --chunk 0 is honoured).
        for key in ('k', 'v', 'mode', 'output_mode', 'section', 'chunk', 'batch',
                    'head', 'debug_size', 'stimulus', 'density', 'seed'):
            if getattr(args, key) is not None:
                param[key] = getattr(args, key)
        param['debug'] = args.debug or param.get('debug', False)

        with open(args.output, 'w') as f:
            f.write(self.emit_header(**param))

        print(f"\nWrote {args.output}  ({args.output.stat().st_size} bytes)")


if __name__ == '__main__':
    SNNAttentionDataGen().main()
