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
#            A permute fused into the compaction: K [cols,rows] dense in, K^T
#            CSR out, in the a_vals/a_idcs/a_ptrs form sla/snn and sla/csrmv
#            take.
#   spike    s[:, :words].to_sparse_csr() on a packed fp16x4 spike tile, index
#            only and scaled: sla_to_spike_csr_fp16x4, one case per density.
#
# JSON knobs (params.json):
#   num_chunks, chunk_size   T = num_chunks * chunk_size timesteps
#   batch, num_heads         B and h of the source tensor x = (T,B,h,N,d)
#   n_tokens, head_dim       N and d; head_dim must divide by `lanes`
#   lanes                    bvals lanes per 64-bit word: 1 | 2 | 4, as sla/snn
#   csr_rows, csr_cols       shape of the CSR output K^T; k is [csr_cols, csr_rows]
#   density                  nonzero fraction of k
#   kernel                   ssr | plain_c, bound by both materialising kernels
#   num_workers              cores the dense legs split over; CSR is single-core
#   seed, section            RNG seed; ELF section for the emitted arrays
#   spk_rows, spk_words,     spike window: spk_rows rows of spk_words words,
#   spk_stride               spk_stride words apart; lanes outside it are spikes
#   spk_scale                multiplier on every emitted lane index
#   spk_densities            one timed case each, plus `edge` first and
#                            `overflow` (median draw, cap = nnz // 2) last

import argparse
import pathlib

import json5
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

# `kernel` -> the enum main.c's selection block binds on.
KERNELS = {'ssr': 0, 'plain_c': 1}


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
    v_shape = [shape[p] for p in perm]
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
        p.add_argument('--kernel', choices=sorted(KERNELS))
        p.add_argument('--density', type=float)
        p.add_argument('--csr-rows', dest='csr_rows', type=int)
        p.add_argument('--csr-cols', dest='csr_cols', type=int)
        p.add_argument('--num-workers', dest='num_workers', type=int)
        p.add_argument('output', type=pathlib.Path)
        return p

    def emit_header(self, **p):
        nc = int(p['num_chunks'])
        cs = int(p['chunk_size'])
        B = int(p['batch'])
        h = int(p['num_heads'])
        N = int(p['n_tokens'])
        d = int(p['head_dim'])
        lanes = int(p.get('lanes', 4))
        workers = int(p['num_workers'])
        section = p.get('section')
        T = nc * cs
        C = h * d

        kernel = str(p.get('kernel', 'ssr'))
        if kernel not in KERNELS:
            raise ValueError(f"kernel={kernel!r} must be one of {sorted(KERNELS)}")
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
        print(f"kernel: {kernel}")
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
        # Distinct magnitudes, not 1.0, so a_vals carries the permutation.
        csr_rows = int(p.get('csr_rows', d))
        csr_cols = int(p.get('csr_cols', seq))
        if csr_rows >= 65536:
            raise ValueError(f"csr_rows={csr_rows}: a_idcs is uint16")
        density = float(p.get('density', 0.03))

        mask = rng.random((csr_cols, csr_rows)) < density
        mag = rng.integers(1, 1 << 20, size=(csr_cols, csr_rows)).astype(np.float64)
        k = (mask * mag).astype(np.float64)

        k_t = k.T                                   # [csr_rows, csr_cols]
        sp = csr_matrix(k_t)
        a_vals = sp.data.astype(np.float64)
        a_idcs = sp.indices.astype(np.uint16)       # uint16 as cluster_spmv.h wants
        a_ptrs = sp.indptr.astype(np.uint32)        # length rows+1, leading 0
        nnz = int(sp.nnz)
        csr_elems = int(k.size)
        nd_csr = report('csr', (csr_cols, csr_rows), (1, 0), k_t.shape)
        print(f"          K^T {k_t.shape}: nnz = {nnz}/{csr_elems} "
              f"({nnz / csr_elems:.4f} dense) -> {len(a_ptrs)} row pointers")

        if max(nd_chunk, nd_bridge, nd_bvals, nd_csr) > 4:
            raise AssertionError("a case needs more than 4 SSR dimensions after "
                                 "merging; narrow the outermost axis in main.c")

        # Measured nnz plus one row of slack, so the kernels bound-check per row.
        csr_cap = max(nnz, 1) + csr_cols

        # -- case spike ------------------------------------------------------
        # Raw fp16 bits: spike +1.0 = 0x3C00, silence +0.0 = 0x0000.
        spk_rows = int(p.get('spk_rows', 8))
        spk_words = int(p.get('spk_words', 24))
        spk_stride = int(p.get('spk_stride', 192))
        spk_scale = int(p.get('spk_scale', 24))
        spk_dens = [float(x) for x in p.get('spk_densities', [0.028])]
        if spk_rows < 2 or spk_words < 14 or spk_stride < spk_words:
            raise ValueError(f"spike window {spk_rows}x{spk_words} (stride "
                             f"{spk_stride}): need rows >= 2, words >= 14, "
                             f"stride >= words")
        if not spk_dens or any(not 0.0 < d < 1.0 for d in spk_dens):
            raise ValueError(f"spk_densities={spk_dens}: each in (0, 1); no "
                             f"CSR case at density 1 (bench/README.md S2)")
        SPK_L, SPK_ONE = 4, 0x3C00
        spk_lanes_row = spk_stride * SPK_L

        def spk_draw(d):
            bits = np.where(rng.random((spk_rows, spk_lanes_row)) < d,
                            SPK_ONE, 0).astype(np.uint16)
            bits[:, spk_words * SPK_L:] = SPK_ONE    # outside the window
            return bits

        # edge: row 0 empty; row 1 = one lane per word, a full word, a full
        # group, and a tail-word lane. One word narrower than the other cases.
        ew = spk_words - 1
        edge = np.where(rng.random((spk_rows, spk_lanes_row)) < 0.2,
                        SPK_ONE, 0).astype(np.uint16)
        edge[:2] = 0
        for lane in range(SPK_L):
            edge[1, lane * SPK_L + lane] = SPK_ONE
        edge[1, 4 * SPK_L:5 * SPK_L] = SPK_ONE
        edge[1, 8 * SPK_L:12 * SPK_L] = SPK_ONE
        edge[1, (ew - 1) * SPK_L + 3] = SPK_ONE
        edge[:, ew * SPK_L:] = SPK_ONE

        def spk_golden(bits, words):
            win = bits[:, :words * SPK_L]
            if np.any(win & 0x8000):
                raise AssertionError("spike: a -0.0 lane would read as a spike")
            idx, ptr = [], [0]
            for r in range(spk_rows):
                idx.extend((np.nonzero(win[r])[0] * spk_scale).tolist())
                ptr.append(len(idx))
            return np.array(idx, np.uint32), np.array(ptr, np.uint32)

        # (name, nominal density or None, bits, words, cap)
        spk_cases = [('edge', None, edge, ew)]
        spk_cases += [(f'd{d:g}', d, spk_draw(d), spk_words) for d in spk_dens]
        med = spk_cases[1 + len(spk_dens) // 2]
        spk_cases.append(('overflow', med[1], med[2].copy(), spk_words))

        spk_src, spk_words_t, spk_cap_t, spk_nnz_t, spk_off_t = [], [], [], [], []
        spk_gidx, spk_gptr = [], []
        print(f"  spike   window {spk_rows}x{spk_words} words (stride "
              f"{spk_stride}), {spk_rows * spk_words * SPK_L} lanes, scale "
              f"{spk_scale}; edge case {ew} words "
              f"({'tail path' if ew % 4 else 'NO tail path'})")
        for i, (name, dnom, bits, words) in enumerate(spk_cases):
            gi, gp = spk_golden(bits, words)
            n = len(gi)
            cap = n if name != 'overflow' else n // 2
            if name == 'overflow' and cap < 1:
                raise AssertionError("overflow case drew < 2 spikes; raise its density")
            spk_src.append(bits.reshape(-1))
            spk_words_t.append(words)
            spk_cap_t.append(cap)
            spk_nnz_t.append(n)
            spk_off_t.append(sum(min(a, b) for a, b in zip(spk_nnz_t[:-1], spk_cap_t[:-1])))
            spk_gidx.append(gi[:cap])
            spk_gptr.append(gp)
            el = spk_rows * words * SPK_L
            print(f"SPIKE case={i} name={name} density_nom={dnom} nnz={n} "
                  f"elements={el} rows={spk_rows} cols={words * SPK_L} cap={cap}")
        spk_cap_max = max(spk_cap_t)
        spk_gidx = np.concatenate(spk_gidx).astype(np.uint32)
        if spk_gidx.size == 0:
            spk_gidx = np.zeros(1, np.uint32)       # a C array cannot be empty
        spk_bytes = (spk_rows * spk_stride * 8 + (spk_cap_max + 1) * 4
                     + (spk_rows + 1) * 4)

        # -- work split ------------------------------------------------------
        # sla_contiguous() splits by narrowing the merged view's outermost axis,
        # the only axis whose slices leave each core a contiguous output run.
        # For the chunking permute that axis is num_chunks, so most cores idle:
        # a measured argument for dataflow.md's conclusion that this particular
        # permute belongs in a DMA descriptor, not a kernel.
        print(f"work split over {workers} workers (outermost merged axis):")
        busy = {}
        for name, outer in (('chunk', nc), ('bridge', T * B * h), ('bvals', hd // lanes)):
            busy[name] = min(outer, workers)
            print(f"  {name:7s} outer extent {outer} -> "
                  f"{busy[name]} of {workers} cores get work")

        # Must match main.c's tcdm_t, so an overflow fails here, not in clang.
        tcdm_bytes = (2 * n_x * 8
                      + 2 * g_bvals.size * (8 // lanes)
                      + csr_elems * 8
                      + csr_cap * 8 + csr_cap * 2 + (csr_rows + 1) * 4
                      + spk_bytes)
        validate_tcdm_footprint(tcdm_bytes, silent=True)

        # For bench/sweep_reshape.py: the measured nnz, not the nominal density.
        print(f"STAT nnz={nnz} csr_cap={csr_cap} elements={n_x} "
              f"csr_elements={csr_elems} csr_rows={csr_rows} csr_cols={csr_cols} "
              f"busy_chunk={busy['chunk']} busy_bridge={busy['bridge']} "
              f"busy_bvals={busy['bvals']} tcdm_bytes={tcdm_bytes}")

        hh = emit_license() + "\n"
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
        hh += f"#define CSR_ROWS       {csr_rows}\n"
        hh += f"#define CSR_COLS       {csr_cols}\n"
        hh += f"#define CSR_ELEMS      {csr_elems}\n"
        hh += f"#define CSR_NNZ        {nnz}\n"
        hh += f"#define CSR_CAP        {csr_cap}\n"
        hh += f"#define NUM_WORKERS    {workers}\n"
        hh += f"#define SPK_CASES      {len(spk_cases)}\n"
        hh += f"#define SPK_ROWS       {spk_rows}\n"
        hh += f"#define SPK_STRIDE     {spk_stride}\n"
        hh += f"#define SPK_SCALE      {spk_scale}\n"
        hh += f"#define SPK_SRC_WORDS  {spk_rows * spk_stride}\n"
        hh += f"#define SPK_CAP_MAX    {spk_cap_max}\n"
        hh += f"#define SPK_IDX_TOTAL  {spk_gidx.size}\n\n"

        hh += "// Kernel variant\n"
        for name, val in sorted(KERNELS.items(), key=lambda kv: kv[1]):
            hh += f"#define RESHAPE_KERNEL_{name.upper():<8s} {val}\n"
        hh += f"#define RESHAPE_KERNEL         {KERNELS[kernel]}\n\n"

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
        # Raw fp16 bits, 8-byte aligned for the DMA.
        hh += format_array_definition('uint16_t', 'spk_src',
                                      np.concatenate(spk_src).astype(np.uint16),
                                      alignment=8, section=section) + "\n\n"
        for uid, arr in (('spk_words', spk_words_t), ('spk_cap', spk_cap_t),
                         ('spk_nnz', spk_nnz_t), ('spk_off', spk_off_t)):
            hh += format_array_definition('uint32_t', uid,
                                          np.array(arr, np.uint32),
                                          section=section) + "\n\n"
        hh += format_array_definition('uint32_t', 'golden_spk_idx', spk_gidx,
                                      section=section) + "\n\n"
        hh += format_array_definition('uint32_t', 'golden_spk_ptr',
                                      np.concatenate(spk_gptr).astype(np.uint32),
                                      section=section) + "\n\n"
        return hh

    def main(self):
        args = self.parser().parse_args()
        with args.cfg.open() as f:
            param = json5.loads(f.read())
        for key in ('section', 'lanes', 'kernel', 'density',
                    'csr_rows', 'csr_cols', 'num_workers'):
            if getattr(args, key) is not None:
                param[key] = getattr(args, key)
        with open(args.output, 'w') as f:
            f.write(self.emit_header(**param))
        print(f"\nWrote {args.output}  ({args.output.stat().st_size} bytes)")


if __name__ == '__main__':
    ReshapeDataGen().main()
