#!/usr/bin/env python3
# Copyright 2025 ETH Zurich and University of Bologna.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0
#
# gen_data_h.py
# Converts k_chunks / v_chunks JSON tensor dumps into data.h for the
# Snitch cluster SNN attention outer-loop benchmark.
#
# Inherits from DataGen (data_utils_SNN.py) and uses its formatting
# utilities to stay consistent with the rest of the SNN kernel datagen.
#
# Tensor shapes expected in JSON (post-transpose of k):
#   k_chunks: [num_chunks, B, num_heads, head_dim, seq]   e.g. [2, 1, 8, 96, 8]
#   v_chunks: [num_chunks, B, num_heads, seq,      head_dim]  e.g. [2, 1, 8,  8, 96]
#
# Modes:
#   single  – one (chunk, batch, head, col) slice, drop-in data.h for kernel
#             verification in isolation (matches original main.c exactly)
#   full    – all slices with slice_meta_t array for the outer loop in
#             outer_loop.c
#
# Usage (single):
#   python gen_data_h.py -c cfg.json5 \
#       --k k_chunks.json --v v_chunks.json \
#       --mode single --chunk 0 --batch 0 --head 0 --col 0 \
#       data.h
#
# Usage (full):
#   python gen_data_h.py -c cfg.json5 \
#       --k k_chunks.json --v v_chunks.json \
#       --mode full \
#       data.h
#
# cfg.json5 example:
# {
#     "scaling_factor": 0.102062,   // 1/sqrt(head_dim), optional
#     "section": null               // e.g. ".l1" or null
# }

import argparse
import json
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
            description='Generate data.h for SNN attention outer-loop on Snitch')
        p.add_argument('-c', '--cfg', type=pathlib.Path, required=True,
                       help='JSON5 config file (scaling_factor, section, ...)')
        p.add_argument('--k', type=pathlib.Path, required=False,
                       help='k_chunks JSON  [num_chunks, B, heads, head_dim, seq]')
        p.add_argument('--v', type=pathlib.Path, required=False,
                       help='v_chunks JSON  [num_chunks, B, heads, seq, head_dim]')
        p.add_argument('--mode', choices=['single', 'full'], default='single',
                       help='single: one (chunk,batch,head,col); full: outer loop')
        p.add_argument('--section', type=str, default=None,
                       help='Memory section for arrays (e.g. ".l1")')
        # single-mode selectors
        p.add_argument('--chunk', type=int, default=0)
        p.add_argument('--batch', type=int, default=0)
        p.add_argument('--head',  type=int, default=0)
        p.add_argument('--col',   type=int, default=0,
                       help='V column index j for single mode')
        p.add_argument('output', type=pathlib.Path,
                       help='Output header file path')
        return p

    # ------------------------------------------------------------------
    # Top-level emit_header dispatcher
    # ------------------------------------------------------------------

    def emit_header(self, **param):
        mode    = param['mode']
        section = param.get('section')

        k_chunks = load_tensor(str(param['k']))
        v_chunks = load_tensor(str(param['v']))

        print(f"k_chunks: {k_chunks.shape}  dtype={k_chunks.dtype}")
        print(f"v_chunks: {v_chunks.shape}  dtype={v_chunks.dtype}")

        assert k_chunks.ndim == 5, "k_chunks must be 5D [num_chunks,B,heads,head_dim,seq]"
        assert v_chunks.ndim == 5, "v_chunks must be 5D [num_chunks,B,heads,seq,head_dim]"
        nc, B, nh, hd, seq = k_chunks.shape
        assert v_chunks.shape == (nc, B, nh, seq, hd), (
            f"Shape mismatch: k={k_chunks.shape} expects v=({nc},{B},{nh},{seq},{hd}), "
            f"got {v_chunks.shape}")

        # Scaling factor: from config or default 1/sqrt(head_dim)
        sf = param.get('scaling_factor', 1.0 / math.sqrt(hd))
        print(f"scaling_factor = {sf:.8f}")

        header  = emit_license() + "\n"
        header += f"// Mode: {mode}\n"
        header += f"// k_chunks: {list(k_chunks.shape)}\n"
        header += f"// v_chunks: {list(v_chunks.shape)}\n"
        header += f"// scaling_factor: {sf:.17g}\n\n"

        if mode == 'single':
            header += self._emit_single(
                k_chunks, v_chunks,
                param['chunk'], param['batch'], param['head'], param['col'],
                sf, section)
        else:
            header += self._emit_full(k_chunks, v_chunks, sf, section)

        return header

    # ------------------------------------------------------------------
    # Single-slice mode
    # ------------------------------------------------------------------

    def _emit_single(self, k_chunks, v_chunks,
                     chunk, batch, head, col,
                     scaling_factor, section):
        """Emit data.h for one (chunk, batch, head, col) — drop-in for main.c."""

        k_t   = k_chunks[chunk, batch, head]   # [head_dim, seq]
        v_mat = v_chunks[chunk, batch, head]   # [seq, head_dim]
        head_dim, seq = k_t.shape

        # CSR arrays for K_T
        a_vals, a_idcs, a_ptrs, a_rows, _ = to_csr(k_t)

        # b_vals: V matrix in col-major so column j is contiguous at j*seq
        # C side: const double *v_col_j = b_vals + j * SEQ_LEN
        b_vals = v_mat.flatten(order='F').astype(np.float64)
        b_len  = len(b_vals)   # = seq * head_dim

        # Golden: K_T @ v_col[:, 0] * sf  ->  [head_dim] (always start from first index of b_vals)
        v_col  = v_mat[:, 0].astype(np.float64) #change to col if needed, but main.c uses column 0. We pass b_vals without stride 
        golden = compute_golden(k_t, v_col, scaling_factor)

        s  = f"#define A_ROWS         {a_rows}\n"
        s += f"#define SEQ_LEN        {seq}\n"
        s += f"#define HEAD_DIM       {head_dim}\n"
        s += f"#define B_LEN          {b_len}\n"
        s += f"#define GOLD_LEN       {len(golden)}\n"
        s += f"#define SCALING_FACTOR {scaling_factor:.17g}\n\n"
        s += f"// chunk={chunk} batch={batch} head={head} col={col}\n"
        s += f"// b_vals: V[{seq},{head_dim}] col-major; column j at offset j*SEQ_LEN\n\n"

        s += format_array_definition('double',   'a_vals',     a_vals,  section=section) + "\n\n"
        s += format_array_definition('uint16_t', 'a_idcs',     a_idcs,  section=section) + "\n\n"
        s += format_array_definition('uint32_t', 'a_ptrs',     a_ptrs,  section=section) + "\n\n"
        s += format_array_definition('double',   'b_vals',     b_vals,  section=section) + "\n\n"
        s += format_array_definition('double',   'golden_res', golden,  section=section) + "\n\n"

        # Empty result buffer — filled by kernel, verified against golden_res
        res_empty = np.zeros(len(golden), dtype=np.float64)
        s += format_array_definition('double', 'res', res_empty, section=section) + "\n\n"

        return s

    # ------------------------------------------------------------------
    # Full outer-loop mode
    # ------------------------------------------------------------------

    def _emit_full(self, k_chunks, v_chunks, scaling_factor, section):
        """Emit data.h for all slices with slice_meta_t for the outer loop."""

        nc, B, nh, hd, seq = k_chunks.shape
        num_slices   = nc * B * nh
        ptrs_stride  = hd + 1          # indptr length per slice

        all_a_vals      = []
        all_a_idcs      = []
        all_a_ptrs_list = []           # list of per-slice indptr arrays
        all_b_vals      = []           # col-major V per slice, concatenated

        slice_meta = []
        ptr_offset = 0                 # running offset into all_a_vals / all_a_idcs
        b_offset   = 0                 # running offset into all_b_vals (in doubles)

        for c in range(nc):
            for b in range(B):
                for h in range(nh):
                    k_t   = k_chunks[c, b, h]   # [head_dim, seq]
                    v_mat = v_chunks[c, b, h]   # [seq, head_dim]
                    print(f"k_t shape after slice [c={c},b={b},h={h}]: {k_t.shape}")
                    print(f"Slice chunk={c} batch={b} head={h}:")
                    a_vals, a_idcs, a_ptrs, _, _ = to_csr(k_t)

                    # Non-zero columns of V
                    v_nz_cols = [j for j in range(hd) if np.any(v_mat[:, j] != 0.0)]

                    slice_meta.append({
                        'chunk': c, 'batch': b, 'head': h,
                        'ptr_offset':    ptr_offset,
                        'b_offset':      b_offset,
                        'nnz':           len(a_vals),
                        'v_nz_cols':     v_nz_cols,
                        'num_v_nz_cols': len(v_nz_cols),
                    })

                    all_a_vals.extend(a_vals.tolist())
                    all_a_idcs.extend(a_idcs.tolist())
                    all_a_ptrs_list.append(a_ptrs)
                    all_b_vals.extend(v_mat.flatten(order='F').tolist())

                    ptr_offset += len(a_vals)
                    b_offset   += seq * hd

        # Golden: [nc, B, nh, hd, hd] -> flat
        golden = np.zeros((nc, B, nh, hd, hd), dtype=np.float64)
        for c in range(nc):
            for b in range(B):
                for h in range(nh):
                    golden[c, b, h] = k_chunks[c, b, h] @ v_chunks[c, b, h] * scaling_factor
        np_golden = golden.flatten()

        # Convert accumulated lists to numpy
        np_a_vals = np.array(all_a_vals, dtype=np.float64)
        np_a_idcs = np.array(all_a_idcs, dtype=np.uint16)
        np_b_vals = np.array(all_b_vals, dtype=np.float64)

        # Flat a_ptrs: [num_slices * ptrs_stride] — each block is one slice's indptr
        np_a_ptrs_flat = np.zeros(num_slices * ptrs_stride, dtype=np.uint32)
        for i, p in enumerate(all_a_ptrs_list):
            np_a_ptrs_flat[i * ptrs_stride : i * ptrs_stride + len(p)] = p

        gold_len = np_golden.size
        b_len    = len(np_b_vals)

        s  = f"#define NUM_CHUNKS     {nc}\n"
        s += f"#define BATCH          {B}\n"
        s += f"#define NUM_HEADS      {nh}\n"
        s += f"#define HEAD_DIM       {hd}\n"
        s += f"#define SEQ_LEN        {seq}\n"
        s += f"#define NUM_SLICES     {num_slices}\n"
        s += f"#define A_ROWS         {hd}\n"
        s += f"#define B_LEN          {b_len}\n"
        s += f"#define GOLD_LEN       {gold_len}\n"
        s += f"#define PTRS_STRIDE    {ptrs_stride}u\n"
        s += f"#define SCALING_FACTOR {scaling_factor:.17g}\n\n"

        s += (
            "typedef struct {\n"
            "    uint32_t ptr_offset;           // offset into a_vals/a_idcs\n"
            "    uint32_t b_offset;             // offset into b_vals (doubles)\n"
            "    uint32_t nnz;                  // non-zeros in K_T\n"
            "    uint32_t num_v_nz_cols;        // non-zero columns in V\n"
            "    uint32_t v_nz_cols[HEAD_DIM];  // which columns of V are non-zero\n"
            "} slice_meta_t;\n\n"
        )

        s += format_array_definition('double',   'a_vals',      np_a_vals,      section=section) + "\n\n"
        s += format_array_definition('uint16_t', 'a_idcs',      np_a_idcs,      section=section) + "\n\n"
        s += format_array_definition('uint32_t', 'a_ptrs_flat', np_a_ptrs_flat, section=section) + "\n\n"

        s += (
            f"// b_vals: V matrices col-major, all slices concatenated\n"
            f"// Slice s, column j starts at: s*(SEQ_LEN*HEAD_DIM) + j*SEQ_LEN\n"
        )
        s += format_array_definition('double', 'b_vals',    np_b_vals, section=section) + "\n\n"
        s += format_array_definition('double', 'golden_res', np_golden, section=section) + "\n\n"

        res_empty = np.zeros(gold_len, dtype=np.float64)
        s += format_array_definition('double', 'res', res_empty, section=section) + "\n\n"

        # slice_meta array
        s += "const slice_meta_t slice_meta[] = {\n"
        for i, m in enumerate(slice_meta):
            nz_padded = m['v_nz_cols'] + [0] * (hd - len(m['v_nz_cols']))
            nz_str    = ', '.join(str(x) for x in nz_padded)
            s += (f"    // slice {i}: chunk={m['chunk']} batch={m['batch']} "
                  f"head={m['head']}  nnz={m['nnz']}  v_nz_cols={m['num_v_nz_cols']}\n")
            s += (f"    {{ {m['ptr_offset']}u, {m['b_offset']}u, "
                  f"{m['nnz']}u, {m['num_v_nz_cols']}u, "
                  f"{{{nz_str}}} }},\n")
        s += "};\n\n"

        return s

    # ------------------------------------------------------------------
    # Entry point
    # ------------------------------------------------------------------

    def main(self):
        args = self.parser().parse_args()

        import json5
        with args.cfg.open() as f:
            param = json5.loads(f.read())

        param['k']       = args.k       if args.k       else pathlib.Path(param['k'])
        param['v']       = args.v       if args.v       else pathlib.Path(param['v'])
        param['mode']    = args.mode    if args.mode    else param.get('mode')
        param['section'] = args.section if args.section else param.get('section')
        param['chunk']   = args.chunk if args.chunk else param.get('chunk')
        param['batch']   = args.batch if args.batch else param.get('batch')
        param['head']    = args.head if args.head else param.get('head')
        param['col']     = args.col if args.col else param.get('col')

        content = self.emit_header(**param)

        with open(args.output, 'w') as f:
            f.write(content)

        size = args.output.stat().st_size
        print(f"\nWrote {args.output}  ({size} bytes)")


if __name__ == '__main__':
    SNNAttentionDataGen().main()