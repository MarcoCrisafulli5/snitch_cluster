#!/usr/bin/env python3
# Copyright 2026 ETH Zurich and University of Bologna.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0
#
# Generates data.h for the reshape/permute kernels.
#
# Every golden here is written as the PyTorch line it ports, with numpy's
# .transpose() standing in for torch's .permute() (same operation, different
# name) and .reshape() for both .view() and .reshape(). Nothing is hand-indexed:
# if the C view descriptor and the numpy expression disagree, the disagreement
# is the bug being looked for, and hand-derived indices would hide it.
#
# Four cases, all taken from the real STAtten dataflow:
#
#   chunk    x.view(nc,cs,B,h,N,d).permute(0,2,3,1,4,5).reshape(nc,B,h,cs*N,d)
#            The chunking permute. Non-contiguous after the permute, so the
#            reshape is the one step that copies -- see notes/dataflow.md.
#   bridge   x.transpose(4,3).reshape(T,B,C,N)
#            Layout bridge #5, the one before attn_lif. Output is the dense
#            [timesteps, neurons] word array sla/lif reads.
#   bvals    v.reshape(seq, hd//lanes, lanes).permute(1,0,2).flatten()
#            The V lane-interleave sla/snn's datagen does host-side, moved
#            on-chip. Output is b_vals, byte-for-byte what sla/snn reads.
#   csr      k.transpose(-2,-1).to_sparse_csr()
#            A permute fused into the compaction: K [seq,hd] dense in, K^T CSR
#            out, in the a_vals/a_idcs/a_ptrs form sla/snn and sla/csrmv take.

import argparse
import json5
import pathlib

import numpy as np
from scipy.sparse import csr_matrix
from snitch.util.sim.data_utils_SNN import (
    DataGen,
    emit_license,
    format_array_definition,
    validate_tcdm_footprint,
)

# lanes per 64-bit word -> (numpy dtype, C type), as in sla/snn's MODES
LANE_TYPES = {
    1: (np.float64, 'double'),
    2: (np.float32, 'float'),
    4: (np.float16, '__fp16'),
}


def merged_ndim(shape, stride):
    """Axes left after TensorIterator-style coalescing, size-1 axes dropped.

    Mirrors sla_view_merge(). Reported so the header records whether each case
    fits the 4-dimension SSR limit, rather than leaving it to be rediscovered
    when a stream silently generates the wrong addresses.
    """
    axes = [(sh, st) for sh, st in zip(shape, stride) if sh != 1]
    if not axes:
        return 1
    out = [list(axes[0])]
    for sh, st in axes[1:]:
        if out[-1][1] == st * sh:
            out[-1][0] *= sh
            out[-1][1] = st
        else:
            out.append([sh, st])
    return len(out)


def strides_of(shape):
    """Row-major (C-contiguous) strides in elements, as torch.empty() gives."""
    st, s = [0] * len(shape), 1
    for i in reversed(range(len(shape))):
        st[i] = s
        s *= shape[i]
    return st


def report(name, shape, perm, out_shape):
    src_stride = strides_of(shape)
    v_shape  = [shape[p] for p in perm]
    v_stride = [src_stride[p] for p in perm]
    nd = merged_ndim(v_shape, v_stride)
    fits = "fits" if nd <= 4 else "DOES NOT FIT"
    print(f"  {name:7s} {tuple(shape)} -> {tuple(out_shape)}   "
          f"{nd} dims after merge ({fits} the 4D SSR limit)")
    return nd


class ReshapeDataGen(DataGen):

    def parser(self):
        p = argparse.ArgumentParser(description='Generate data.h for the reshape kernels')
        p.add_argument('-c', '--cfg', type=pathlib.Path, required=True)
        p.add_argument('--section', type=str)
        p.add_argument('--lanes', type=int)
        p.add_argument('output', type=pathlib.Path)
        return p

    def emit_header(self, **p):
        nc      = int(p['num_chunks'])
        cs      = int(p['chunk_size'])
        B       = int(p['batch'])
        h       = int(p['num_heads'])
        N       = int(p['n_tokens'])
        d       = int(p['head_dim'])
        lanes   = int(p.get('lanes', 4))
        workers = int(p['num_workers'])
        section = p.get('section')
        T       = nc * cs
        C       = h * d

        if lanes not in LANE_TYPES:
            raise ValueError(f"lanes={lanes} must be one of {list(LANE_TYPES)}")
        dtype, ctype = LANE_TYPES[lanes]

        rng = np.random.default_rng(int(p.get('seed', 0)))

        # -- the source tensor, shared by the chunk and bridge cases ---------
        # x is (T,B,h,N,d); the chunking permute just regroups T as (nc,cs), so
        # both cases are views of the same buffer, exactly as in the block.
        x = rng.standard_normal((T, B, h, N, d)).astype(np.float64)
        n_x = x.size

        print(f"T={T} (nc={nc} x cs={cs})  B={B}  h={h}  N={N}  d={d}  C={C}")
        print(f"source tensor x: {x.shape} = {n_x} doubles ({n_x * 8 / 1024:.1f} kB)")
        print("cases:")

        # -- case chunk ------------------------------------------------------
        # torch: x.view(nc,cs,B,h,N,d).permute(0,2,3,1,4,5).reshape(nc,B,h,cs*N,d)
        g_chunk = (x.reshape(nc, cs, B, h, N, d)
                    .transpose(0, 2, 3, 1, 4, 5)
                    .reshape(nc, B, h, cs * N, d))
        nd_chunk = report('chunk', (nc, cs, B, h, N, d), (0, 2, 3, 1, 4, 5), g_chunk.shape)

        # -- case bridge -----------------------------------------------------
        # torch: x.transpose(4,3).reshape(T,B,C,N)
        g_bridge = x.transpose(0, 1, 2, 4, 3).reshape(T, B, C, N)
        nd_bridge = report('bridge', (T, B, h, N, d), (0, 1, 2, 4, 3), g_bridge.shape)

        # -- case bvals ------------------------------------------------------
        # torch: v.reshape(seq, hd//lanes, lanes).permute(1,0,2).flatten()
        # One (chunk, head) V slice: seq = cs*N rows of hd = d columns.
        seq, hd = cs * N, d
        if hd % lanes:
            raise ValueError(f"head_dim={hd} must be divisible by lanes={lanes}")
        v = rng.standard_normal((seq, hd)).astype(dtype)
        g_bvals = (v.reshape(seq, hd // lanes, lanes)
                    .transpose(1, 0, 2)
                    .reshape(-1))
        nd_bvals = report('bvals', (seq, hd // lanes, lanes), (1, 0, 2), g_bvals.shape)

        # -- case csr --------------------------------------------------------
        # torch: k.transpose(-2,-1).to_sparse_csr()
        # K is spiking, so the values are all 1.0 and the density is the ~2.8%
        # measured on the real dumps (notes/dataflow.md).
        density = float(p.get('density', 0.03))
        k = (rng.random((seq, hd)) < density).astype(np.float64)
        k_t = k.T                                   # [hd, seq], the snn operand
        sp = csr_matrix(k_t)
        a_vals = sp.data.astype(np.float64)
        a_idcs = sp.indices.astype(np.uint16)       # uint16 as cluster_spmv.h wants
        a_ptrs = sp.indptr.astype(np.uint32)        # length rows+1, leading 0
        nnz = int(sp.nnz)
        nd_csr = report('csr', (seq, hd), (1, 0), k_t.shape)
        print(f"          K^T {k_t.shape}: nnz = {nnz}/{k_t.size} "
              f"({nnz / k_t.size:.4f} dense) -> {len(a_ptrs)} row pointers")

        if max(nd_chunk, nd_bridge, nd_bvals, nd_csr) > 4:
            raise AssertionError("a case needs more than 4 SSR dimensions after "
                                 "merging; narrow the outermost axis in main.c")

        # -- work split ------------------------------------------------------
        # sla_contiguous() splits by narrowing the merged view's outermost axis,
        # the only axis whose slices leave each core a contiguous output run.
        # For the chunking permute that axis is num_chunks, so most cores idle:
        # a measured argument for dataflow.md's conclusion that this particular
        # permute belongs in a DMA descriptor, not a kernel.
        print(f"work split over {workers} workers (outermost merged axis):")
        for name, outer in (('chunk', nc), ('bridge', T * B * h), ('bvals', hd // lanes)):
            print(f"  {name:7s} outer extent {outer} -> "
                  f"{min(outer, workers)} of {workers} cores get work")

        # src and dst share the tensor size; bvals and csr ride in the same
        # buffers, being smaller.
        validate_tcdm_footprint(n_x * 8 * 2, silent=True)

        hh  = emit_license() + "\n"
        hh += "// Reshape/permute goldens. Each is the PyTorch line it ports;\n"
        hh += "// see scripts/datagen.py for the expression that produced it.\n\n"
        hh += f"#define NUM_CHUNKS     {nc}\n"
        hh += f"#define CHUNK_SIZE     {cs}\n"
        hh += f"#define BATCH          {B}\n"
        hh += f"#define NUM_HEADS      {h}\n"
        hh += f"#define N_TOKENS       {N}\n"
        hh += f"#define HEAD_DIM       {d}\n"
        hh += f"#define TIMESTEPS      {T}\n"
        hh += f"#define CHANNELS       {C}\n"
        hh += f"#define SEQ_LEN        {seq}\n"
        hh += f"#define LANES          {lanes}\n"
        hh += f"#define X_LEN          {n_x}\n"
        hh += f"#define BVALS_LEN      {g_bvals.size}\n"
        hh += f"#define CSR_ROWS       {k_t.shape[0]}\n"
        hh += f"#define CSR_COLS       {k_t.shape[1]}\n"
        hh += f"#define CSR_NNZ        {nnz}\n"
        hh += f"#define NUM_WORKERS    {workers}\n\n"

        hh += format_array_definition('double', 'x_src', x.reshape(-1), section=section) + "\n\n"
        hh += format_array_definition('double', 'golden_chunk',
                                      g_chunk.reshape(-1), section=section) + "\n\n"
        hh += format_array_definition('double', 'golden_bridge',
                                      g_bridge.reshape(-1), section=section) + "\n\n"
        hh += format_array_definition(ctype, 'v_src', v.reshape(-1), section=section) + "\n\n"
        hh += format_array_definition(ctype, 'golden_bvals', g_bvals, section=section) + "\n\n"
        hh += format_array_definition('double', 'k_src', k.reshape(-1), section=section) + "\n\n"
        hh += format_array_definition('double', 'golden_a_vals', a_vals, section=section) + "\n\n"
        hh += format_array_definition('uint16_t', 'golden_a_idcs', a_idcs, section=section) + "\n\n"
        hh += format_array_definition('uint32_t', 'golden_a_ptrs', a_ptrs, section=section) + "\n\n"
        return hh

    def main(self):
        args = self.parser().parse_args()
        with args.cfg.open() as f:
            param = json5.loads(f.read())
        for key in ('section', 'lanes'):
            if getattr(args, key) is not None:
                param[key] = getattr(args, key)
        with open(args.output, 'w') as f:
            f.write(self.emit_header(**param))
        print(f"\nWrote {args.output}  ({args.output.stat().st_size} bytes)")


if __name__ == '__main__':
    ReshapeDataGen().main()
