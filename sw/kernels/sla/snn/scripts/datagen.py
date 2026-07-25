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
        p.add_argument('--mode', choices=['single', 'simd_single', 'full'], default=None,
                       help='single: col-major FP64; simd_single: row-major FP32; full: outer loop')
        p.add_argument('--section', type=str, default=None,
                       help='Memory section for arrays (e.g. ".l1")')
        # single-mode selectors
        p.add_argument('--chunk', type=int, default=0)
        p.add_argument('--batch', type=int, default=0)
        p.add_argument('--head',  type=int, default=0)
        p.add_argument('--col',   type=int, default=0,
                       help='V column index j for single mode')
        p.add_argument('--debug', action='store_true',
                       help='Debug mode: identity K_T, incremental V (16x16)')
        p.add_argument('--simd', type=int, default=None,
                        help='SIMD element bits (32, 16, 8) for special case')
        p.add_argument('output', type=pathlib.Path,
                       help='Output header file path')
        return p


    def emit_header(self, **param):
        mode    = param['mode']
        section = param.get('section')
        debug   = param.get('debug', False)

        # Extract element precision if present (32 for FP32, 64 for FP64, default 64)
        simd = param.get('simd')
        self._elem_bits = simd if simd is not None else 64
        print(f"element_bits = {self._elem_bits} (FP{self._elem_bits})")

        # Skip tensor loading in debug mode (not needed, matrices are generated)
        if debug and mode == 'simd_single':
            print("DEBUG mode: skipping tensor load, using generated identity/incremental matrices")
            k_chunks = None
            v_chunks = None
            nc, B, nh, hd, seq = 1, 1, 1, 16, 16
        else:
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

        sf = param.get('scaling_factor', 1.0 / math.sqrt(hd))
        print(f"scaling_factor = {sf:.8f}")

        header  = emit_license() + "\n"
        header += f"// Mode: {mode}\n"
        if k_chunks is not None:
            header += f"// k_chunks: {list(k_chunks.shape)}\n"
            header += f"// v_chunks: {list(v_chunks.shape)}\n"
        else:
            header += f"// DEBUG: generated {hd}x{seq} identity/incremental matrices\n"
        header += f"// scaling_factor: {sf:.17g}\n"
        if self._elem_bits != 64:
            header += f"// element_bits: {self._elem_bits} (FP{self._elem_bits})\n"
        header += "\n"

        # Modes below all share the same (k, v, chunk, batch, head, col, sf, section, debug) signature.
        # 'single' is deliberately excluded: it doesn't accept a debug kwarg.
        SINGLE_TILE_EMITTERS = {
            'simd_single':       self._emit_single_simd,
            'simd_single_il':    self._emit_single_simd_il,
            'simd_single_il_16': self._emit_single_simd_il_16,
        }

        if mode == 'single':
            header += self._emit_single(
                k_chunks, v_chunks,
                param['chunk'], param['batch'], param['head'], param['col'],
                sf, section)
        elif mode in SINGLE_TILE_EMITTERS:
            if mode == 'simd_single_il_16' and self._elem_bits != 16:
                print(f"WARNING: mode='{mode}' always emits FP16 b_vals; "
                    f"overriding element_bits={self._elem_bits} -> 16 for header consistency")
                self._elem_bits = 16
                header += "// element_bits: 16 (FP16) [forced by mode=simd_single_il_16]\n"
            header += SINGLE_TILE_EMITTERS[mode](
                k_chunks, v_chunks,
                param['chunk'], param['batch'], param['head'], param['col'],
                sf, section, debug=debug)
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

        # Element precision: specifies target data type
        # 64 (FP64) -> 1 column per 64-bit word
        # 32 (FP32) -> 2 columns per 64-bit word
        # 16 (FP16) -> 4 columns per 64-bit word
        # 8  (FP8)  -> 8 columns per 64-bit word
        elem_bits = getattr(self, '_elem_bits', 64)
        num_cols = 64 // elem_bits
        
        # Select numpy dtype based on element bits
        dtype_map = {64: np.float64, 32: np.float32, 16: np.float16, 8: np.float16}
        golden_dtype = dtype_map.get(elem_bits, np.float64)

        # Golden: K_T @ V[:, 0:num_cols] * sf  ->  [head_dim, num_cols] then flatten
        golden_matrix = np.zeros((head_dim, num_cols), dtype=golden_dtype)
        for j in range(min(num_cols, head_dim)):
            # Extract row j from row-major b_vals: this is row j of V
            v_row = b_vals[j * seq:(j + 1) * seq].astype(np.float64)
            # Compute K_T @ (row j of V) -> column j of output
            result = compute_golden(k_t, v_row, scaling_factor)
            golden_matrix[:, j] = result.astype(golden_dtype)
        golden = golden_matrix.flatten()

        s  = f"#define A_ROWS         {a_rows}\n"
        s += f"#define SEQ_LEN        {seq}\n"
        s += f"#define HEAD_DIM       {head_dim}\n"
        s += f"#define B_LEN          {b_len}\n"
        s += f"#define GOLD_LEN       {len(golden)}\n"
        s += f"#define SCALING_FACTOR {scaling_factor:.17g}\n"
        if num_cols > 1:
            s += f"#define SIMD_COLS      {num_cols}\n"
        s += "\n"
        s += f"// chunk={chunk} batch={batch} head={head} col={col}\n"
        s += f"// b_vals: V[{seq},{head_dim}] col-major; column j at offset j*SEQ_LEN\n\n"

        s += format_array_definition('double',   'a_vals',     a_vals,  section=section) + "\n\n"
        s += format_array_definition('uint16_t', 'a_idcs',     a_idcs,  section=section) + "\n\n"
        s += format_array_definition('uint32_t', 'a_ptrs',     a_ptrs,  section=section) + "\n\n"
        s += format_array_definition('double',   'b_vals',     b_vals,  section=section) + "\n\n"
        
        # Golden always stored as double for reference
        golden_double = golden.astype(np.float64)
        s += format_array_definition('double', 'golden_res', golden_double, section=section) + "\n\n"

        # Empty result buffer — filled by kernel, verified against golden_res
        res_empty = np.zeros(len(golden), dtype=golden_dtype)
        if elem_bits == 64:
            s += format_array_definition('double', 'res', res_empty, section=section) + "\n\n"
        elif elem_bits == 32:
            s += format_array_definition('double', 'res', res_empty, section=section) + "\n\n"
        else:
            s += f"// res: FP{elem_bits} values\n"
            s += format_array_definition('uint16_t' if elem_bits == 16 else 'uint8_t', 
                                        'res', 
                                        res_empty.view(np.uint16 if elem_bits == 16 else np.uint8), 
                                        section=section) + "\n\n"

        return s


    # ------------------------------------------------------------------
    # Generator for SIMD inner-loop mode (single slice)
    # ------------------------------------------------------------------

    def _emit_single_simd(self, k_chunks, v_chunks,
                 chunk, batch, head, col,
                 scaling_factor, section, debug=False):
        """Emit data.h for SIMD mode: row-major b_vals (FP32), debug matrix support.
    
        Changes from _emit_single:
        - b_vals: row-major (order='C') instead of col-major, FP32
        - Golden: computed using row-major b_vals (rows of V used as output columns)
        - a_vals: emitted for non-debug (real sparse values); identity diagonal for debug
        - res: float type (matching golden_res precision)
        - Debug mode: identity matrix for k_t, square incremental matrix for v_mat
        """
        
        # Generate matrices based on debug flag
        if debug:
            # Debug mode: generate identity K_T and incremental V (square matrices)
            head_dim = 16
            seq = 16
            # Identity matrix for K_T
            k_t = np.eye(head_dim, seq, dtype=np.float64)
            # Incremental matrix for V: row i has 1.0 at position i
            v_mat = np.eye(seq, head_dim, dtype=np.float64)
        else:
            k_t   = k_chunks[chunk, batch, head]   # [head_dim, seq]
            v_mat = v_chunks[chunk, batch, head]   # [seq, head_dim]
        head_dim, seq = k_t.shape

        # CSR arrays for K_T
        a_vals, a_idcs, a_ptrs, a_rows, _ = to_csr(k_t)

        # b_vals: V matrix in ROW-MAJOR (order='C') as FP32
        # Row-major layout: row i at b_vals[i*seq:(i+1)*seq]
        b_vals = v_mat.flatten(order='C').astype(np.float32)
        b_len  = len(b_vals)   # = head_dim * seq

        # Element precision for golden/results
        elem_bits = getattr(self, '_elem_bits', 64)
        num_cols = 64 // elem_bits
        
        # Select numpy dtype based on element bits
        dtype_map = {64: np.float64, 32: np.float32, 16: np.float16, 8: np.float16}
        golden_dtype = dtype_map.get(elem_bits, np.float64)

        # Golden: K_T @ V with ROW-MAJOR b_vals layout
        # b_vals is row-major: row i of V at b_vals[i*seq:(i+1)*seq]
        # We compute K_T @ V[:num_cols, :] -> result shape [head_dim, num_cols]
        # where column j of result = K_T @ (row j of V)
        golden_matrix = np.zeros((head_dim, num_cols), dtype=golden_dtype)
        for j in range(min(num_cols, head_dim)):
            # Extract row j from row-major b_vals: this is row j of V
            v_row = b_vals[j * seq:(j + 1) * seq].astype(np.float64)
            # Compute K_T @ (row j of V) -> column j of output
            result = compute_golden(k_t, v_row, scaling_factor)
            golden_matrix[:, j] = result.astype(golden_dtype)
        golden = golden_matrix.flatten(order = 'C')

        s  = f"#define A_ROWS         {a_rows}\n"
        s += f"#define SEQ_LEN        {seq}\n"
        s += f"#define HEAD_DIM       {head_dim}\n"
        s += f"#define B_LEN          {b_len}\n"
        s += f"#define GOLD_LEN       {len(golden)}\n"
        s += f"#define SCALING_FACTOR {scaling_factor:.17g}\n"
        if num_cols > 1:
            s += f"#define SIMD_COLS      {num_cols}\n"
        s += "\n"
        s += f"// chunk={chunk} batch={batch} head={head} col={col}\n"
        s += f"// b_vals: V matrix [{head_dim},{seq}] ROW-MAJOR (order='C'), FP32\n"
        if debug:
            s += f"// DEBUG: identity K_T, incremental V (square {head_dim}x{head_dim})\n"
        s += f"// Golden: K_T @ V[:num_cols, :] where row j of V becomes column j of output\n\n"

        # Generate identity matrix CSR for debug mode
        if debug:
            # Identity matrix: all 1.0 on diagonal
            identity_vals = np.ones(head_dim, dtype=np.float64)
            identity_idcs = np.arange(head_dim, dtype=np.uint16)
            identity_ptrs = np.arange(head_dim + 1, dtype=np.uint32)  # [0, 1, 2, ..., head_dim]
            a_vals = identity_vals
            a_idcs = identity_idcs
            a_ptrs = identity_ptrs
        
        s += format_array_definition('double',   'a_vals',     a_vals,  section=section) + "\n\n"
        s += format_array_definition('uint16_t', 'a_idcs',     a_idcs,  section=section) + "\n\n"
        s += format_array_definition('uint32_t', 'a_ptrs',     a_ptrs,  section=section) + "\n\n"
    
        # b_vals as FP32, row-major
        s += format_array_definition('float',    'b_vals',     b_vals,  section=section) + "\n\n"
    
        # Golden stored with computed precision
        s += format_array_definition('double' if elem_bits < 64 else 'double', 
                                'golden_res', golden, section=section) + "\n\n"

        # Empty result buffer — filled by kernel, same type as golden_res
        res_empty = np.zeros(len(golden), dtype=golden_dtype)
        res_type = 'double' if elem_bits < 64 else 'double'
        s += format_array_definition(res_type, 'res', res_empty, section=section) + "\n\n"

        return s

    def _emit_single_simd_il(self, k_chunks, v_chunks,
                chunk, batch, head, col,
                scaling_factor, section, debug=False):
        """Emit data.h for SIMD mode: interleaved b_vals (FP32x2), debug matrix support.

        Changes from previous _emit_single_simd:
        - b_vals: interleaved pairs of rows, so b[i] and b[i+16] are packed
        into the same 64-bit word. Layout:
        """

        if debug:
            head_dim = 32
            seq = 32
            k_t   = np.eye(head_dim, seq, dtype=np.float64)
            v_mat = np.eye(seq, head_dim, dtype=np.float64)
        else:
            k_t   = k_chunks[chunk, batch, head]   # [head_dim, seq]
            v_mat = v_chunks[chunk, batch, head]   # [seq, head_dim]
        head_dim, seq = k_t.shape

        # CSR arrays for K_T
        a_vals, a_idcs, a_ptrs, a_rows, _ = to_csr(k_t)

        # Element precision
        elem_bits = getattr(self, '_elem_bits', 64)
        num_cols = 64 // elem_bits   # number of SIMD lanes, e.g. 2 for FP32

        # b_vals: interleaved pairs of V rows, FP32
        # Row stride for interleaving = seq // num_cols
        # For num_cols=2, seq=16: pairs are (row0,row8),(row1,row9),...,(row7,row15)
        # Each pair covers all head_dim columns of V
        half = seq // num_cols

        b_vals_list = []
        # al momento incrocia 2 righe - valutare su come generalizzare ad n righe
        # esempio identità - 1.0, 0.0, 0.0, 1.0, ... 
        for j in range(head_dim // num_cols):
            for i in range(seq):
                for lane in range(num_cols):
                    b_vals_list.append(np.float32(v_mat[i, j+lane]))
        b_vals = np.array(b_vals_list, dtype=np.float32)
        b_len  = len(b_vals)   # = head_dim * seq
        # Select numpy dtype
        dtype_map = {64: np.float64, 32: np.float32, 16: np.float16, 8: np.float16}
        golden_dtype = dtype_map.get(elem_bits, np.float64)

        # Golden: same math as before, layout doesn't affect correctness
        golden_matrix = np.zeros((head_dim, num_cols), dtype=golden_dtype)
        for j in range(min(num_cols, head_dim)):
            # column j of v_mat, shape [seq] — matches k_t's second dimension
            v_col = v_mat[:, j].astype(np.float64)
            result = compute_golden(k_t, v_col, scaling_factor)
            golden_matrix[:, j] = result.astype(golden_dtype)
        golden = golden_matrix.flatten(order='C')

        s  = f"#define A_ROWS         {a_rows}\n"
        s += f"#define SEQ_LEN        {seq}\n"
        s += f"#define HEAD_DIM       {head_dim}\n"
        s += f"#define B_LEN          {b_len}\n"
        s += f"#define GOLD_LEN       {len(golden)}\n"
        s += f"#define SCALING_FACTOR {scaling_factor:.17g}\n"
        if num_cols > 1:
            s += f"#define SIMD_COLS      {num_cols}\n"
        s += "\n"
        s += f"// chunk={chunk} batch={batch} head={head} col={col}\n"
        s += f"// b_vals: V matrix [{seq},{head_dim}] INTERLEAVED float32x2\n"
        s += f"//   b_vals[2*i]   = v_mat[i,       :] (lane 0)\n"
        s += f"//   b_vals[2*i+1] = v_mat[i+{half}, :] (lane 1)\n"
        s += f"//   SSR b_shift=3: index steps 8 bytes per a_idcs unit\n"
        if debug:
            s += f"// DEBUG: identity K_T, identity V\n"
        s += "\n"

        if debug:
            a_vals = np.ones(head_dim, dtype=np.float64)
            a_idcs = np.arange(head_dim, dtype=np.uint16)
            a_ptrs = np.arange(head_dim + 1, dtype=np.uint32)

        s += format_array_definition('double',   'a_vals',     a_vals,  section=section) + "\n\n"
        s += format_array_definition('uint16_t', 'a_idcs',     a_idcs,  section=section) + "\n\n"
        s += format_array_definition('uint32_t', 'a_ptrs',     a_ptrs,  section=section) + "\n\n"
        s += format_array_definition('float',    'b_vals',     b_vals,  section=section) + "\n\n"
        s += format_array_definition('double',   'golden_res', golden,  section=section) + "\n\n"

        res_empty = np.zeros(len(golden), dtype=golden_dtype)
        s += format_array_definition('double',   'res',        res_empty, section=section) + "\n\n"

        return s



    def _emit_single_simd_il_16(self, k_chunks, v_chunks,
            chunk, batch, head, col,
            scaling_factor, section, debug=False):
        """Emit data.h for SIMD mode: interleaved b_vals (FP16x4), debug matrix support.

        b_vals layout: column/lane-interleaved. For a block of `num_cols` adjacent
        output (head_dim) columns [j, j+1, ..., j+num_cols-1], each seq position i
        contributes one packed word:
            b_vals[block*seq*num_cols + i*num_cols + lane] = v_mat[i, j+lane]
        i.e. one 64-bit word = num_cols fp16 values from the SAME seq row, DIFFERENT
        output columns. This lets a_idcs (raw seq indices from to_csr) index directly
        into b_vals with no remapping, and lets one CSR row (one sparsity pattern)
        drive num_cols output columns at once, matching the kernel's single-pass
        fsd store (no cross-lane reduction).
        """

        if debug:
            head_dim = 64
            seq = 64
            k_t   = np.eye(head_dim, seq, dtype=np.float64)
            v_mat = np.eye(seq, head_dim, dtype=np.float64)
        else:
            k_t   = k_chunks[chunk, batch, head]   # [head_dim, seq]
            v_mat = v_chunks[chunk, batch, head]   # [seq, head_dim]
        head_dim, seq = k_t.shape

        # CSR arrays for K_T
        a_vals, a_idcs, a_ptrs, a_rows, _ = to_csr(k_t)

        # This variant is fixed to FP16, 4 lanes per 64-bit word.
        elem_bits = 16
        num_cols = 64 // elem_bits   # = 4

        if head_dim % num_cols != 0:
            raise ValueError(
                f"head_dim={head_dim} must be divisible by num_cols={num_cols}"
            )

        # b_vals: column/lane-interleaved, FP16.
        # Outer loop over disjoint head_dim blocks of width num_cols (bug fix:
        # block start is j*num_cols, not j).
        b_vals_list = []
        for j in range(head_dim // num_cols):
            col0 = j * num_cols
            for i in range(seq):
                for lane in range(num_cols):
                    b_vals_list.append(np.float16(v_mat[i, col0 + lane]))
        b_vals = np.array(b_vals_list, dtype=np.float16)
        b_len  = len(b_vals)   # = head_dim * seq

        # Select numpy dtype for golden reference
        dtype_map = {64: np.float64, 32: np.float32, 16: np.float16, 8: np.float16}
        golden_dtype = dtype_map.get(elem_bits, np.float64)

        # Golden: only the first block (columns 0..num_cols-1) is validated here.
        golden_matrix = np.zeros((head_dim, num_cols), dtype=golden_dtype)
        for j in range(min(num_cols, head_dim)):
            v_col = v_mat[:, j].astype(np.float64)
            result = compute_golden(k_t, v_col, scaling_factor)
            golden_matrix[:, j] = result.astype(golden_dtype)
        golden = golden_matrix.flatten(order='C')

        s  = f"#define A_ROWS         {a_rows}\n"
        s += f"#define SEQ_LEN        {seq}\n"
        s += f"#define HEAD_DIM       {head_dim}\n"
        s += f"#define B_LEN          {b_len}\n"
        s += f"#define GOLD_LEN       {len(golden)}\n"
        s += f"#define SCALING_FACTOR {scaling_factor:.17g}\n"
        s += f"#define SIMD_COLS      {num_cols}\n"
        s += "\n"
        s += f"// chunk={chunk} batch={batch} head={head} col={col}\n"
        s += f"// b_vals: V matrix [{seq},{head_dim}] INTERLEAVED float16x{num_cols}\n"
        s += f"//   word[i] for block j: "
        s += ", ".join(f"lane{l}=v_mat[i, {l}]" for l in range(num_cols))
        s += f"  (block base column offset = j*{num_cols})\n"
        s += f"//   SSR b_shift=0: index steps 1 word per a_idcs unit, no remap needed\n"
        if debug:
            s += f"// DEBUG: identity K_T, identity V\n"
        s += "\n"

        if debug:
            a_vals = np.ones(head_dim, dtype=np.float64)
            a_idcs = np.arange(head_dim, dtype=np.uint16)
            a_ptrs = np.arange(head_dim + 1, dtype=np.uint32)

        s += format_array_definition('double',    'a_vals',     a_vals,     section=section) + "\n\n"
        s += format_array_definition('uint16_t',  'a_idcs',     a_idcs,     section=section) + "\n\n"
        s += format_array_definition('uint32_t',  'a_ptrs',     a_ptrs,     section=section) + "\n\n"
        s += format_array_definition('__fp16',    'b_vals',     b_vals,     section=section) + "\n\n"
        s += format_array_definition('float',     'golden_res', golden,     section=section) + "\n\n"

        res_empty = np.zeros(len(golden), dtype=golden_dtype)
        s += format_array_definition('double',    'res',        res_empty,  section=section) + "\n\n"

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

        # Use args if provided, otherwise fall back to config
        # NOTE: Use 'is not None' to handle falsy values like chunk=0
        param['k']       = args.k       if args.k is not None       else pathlib.Path(param.get('k', ''))
        param['v']       = args.v       if args.v is not None       else pathlib.Path(param.get('v', ''))
        param['mode']    = args.mode    if args.mode is not None    else param.get('mode', 'single')
        param['section'] = args.section if args.section is not None else param.get('section')
        param['chunk']   = args.chunk   if args.chunk is not None   else param.get('chunk', 0)
        param['batch']   = args.batch   if args.batch is not None   else param.get('batch', 0)
        param['head']    = args.head    if args.head is not None    else param.get('head', 0)
        param['col']     = args.col     if args.col is not None     else param.get('col', 0)
        param['simd']    = args.simd    if args.simd is not None    else param.get('simd')
        param['debug']   = args.debug or param.get('debug', False)  # CLI flag takes precedence 

        content = self.emit_header(**param)

        with open(args.output, 'w') as f:
            f.write(content)

        size = args.output.stat().st_size
        print(f"\nWrote {args.output}  ({size} bytes)")


if __name__ == '__main__':
    SNNAttentionDataGen().main()