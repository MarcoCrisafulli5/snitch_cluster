#!/usr/bin/env python3
# Copyright 2026 ETH Zurich and University of Bologna.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0
#
# Data and goldens for sla/snn_merge: the whole spike-driven half-attention,
# from LIF stimulus to K^T V, in one cluster and one TCDM residency.
#
#   0a  k = LIF(x_k)      [T, NEURONS] spikes            (step 0a)
#   0b  v = LIF(x_v)      [T, NEURONS] spikes            (step 0b)
#   1   K^T -> CSR, transpose folded into the read strides  (step C)
#   2   res = K^T @ V                                      (step D)
#
# The join between the LIF and the matmul is free, and that is the point of
# chaining them here. The LIF's output is [T][NEURONS] with NEURONS = N*d, and
# K is [seq][hd] with seq = T*N and hd = d. Row-major, those are the *same
# bytes*:
#
#   S[t][token*d + c]  ==  K[t*N + token][c]
#
# so "reshape the spikes into K" is a reinterpretation of the same buffer, not
# a kernel and not a copy. The dense transpose that sla/snn_merge used to
# materialise is likewise gone: sm_to_csr reads K^T straight off K with
# row_stride = 1, col_stride = hd.
#
# Every golden is computed in fp64 op-for-op in the kernels' order. The LIF is
# the stage that makes that matter -- it ends in a threshold, so one ULP of
# drift flips a spike and the hard reset then diverges that neuron's whole
# trajectory. The stimulus is deliberately dyadic (integer multiples of
# input_scale, a power of two) so that every intermediate is exact in fp64 and
# the fused vfmac cannot disagree with a separate multiply and add.
#
# ---------------------------------------------------------------------------
#  The knobs in data/params.json, which carries no comments of its own
# ---------------------------------------------------------------------------
#   timesteps     the chunk's time extent, chunk_size in STAtten terms. With
#   n_tokens      n_tokens = N, seq = timesteps*N is K and V's row count. The
#   head_dim      real per-(chunk, head) slice is cs=2, N=4, d=96 -> seq=8,
#                 hd=96, NEURONS = N*d = 384 (notes/statten-reference.md).
#   plain_c       false: the streamed kernels. true: their plain-C references
#                 *instead* (not in addition -- two [hd, hd] fp64 results do
#                 not fit the 112 KiB heap at hd = 96). Both builds check
#                 against the same goldens; the pair gives the speedup, and
#                 because this lives in params.json rather than a -D flag,
#                 switching always rebuilds (CLAUDE.md's KTYPE rule).
#   tau           LIF hyperparameters, SpikingJelly LIFNode semantics, as in
#   v_threshold   sla/lif: H = V*K1 + X*K2, S = (H >= v_threshold), V = H*(1-S).
#   v_reset       Only v_reset = 0.0 (hard reset) is implemented.
#   decay_input
#   input_max     stimulus is uniform integers in [-input_max, input_max]
#   input_scale   scaled by input_scale, which must be a power of two so the
#                 arithmetic stays exact. Raising input_scale raises the spike
#                 rate, which is what sets K's density and so the whole
#                 pipeline's cost -- the real drive is ~2.8% dense.
#   spmm_form     which product kernel runs: 'row_accum' freps over a row of
#                 V and re-arms three streams per nonzero (sm_spmm_*);
#                 'inner_prod' freps over the CSR row's nonzeros and gathers V
#                 through one indirect SSR (sla/snn's kernels, swept over every
#                 column word). Which wins is set by which count is larger --
#                 PLAN.md S-F3. Both check against the same goldens.
#   num_workers   the LIF splits over neuron words, the product over CSR rows.
#   unroll        4 interleaved membrane chains; neurons must tile
#                 num_workers*unroll.
#   seed          part of the measurement conditions: it sets the spike count,
#                 and every cycle count downstream moves with it.
#   section       dead knob (notes/build-run-measure.md).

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

# The LIF and the compaction stay fp64: K is [seq][hd] with hd innermost, so a
# packed word holds LANES adjacent *channels*, and K^T's rows are channels --
# transposing moves the lane axis from innermost to outermost, a class-C repack
# that no stride can express (notes/shape-ops.md). SIMD_COLS is what lif.h reads.
SIMD_COLS = 1
LANE_T = 'double'

# V and the result are a different matter: the product accumulates whole rows,
# and a row is a row whatever is packed inside it. out_mode picks that width.
OUT_MODES = {
    'fp64':   (1, np.float64, 'double'),
    'fp32x2': (2, np.float32, 'float'),
    'fp16x4': (4, np.float16, '__fp16'),
}

# Which kernel each stage binds to KTYPE, per CLAUDE.md. One knob picks the
# whole build: streamed kernels, or their plain-C references instead.
KERNEL_IDS = ['SM_KERNEL_STREAMED', 'SM_KERNEL_PLAIN_C']

# Which product form runs, per PLAN.md S-F3. Independent of out_mode and of
# plain_c: it selects between two kernels that compute the same thing, so both
# are checked against the same goldens and the pair is the measurement.
SPMM_FORMS = {
    'row_accum':  'SM_SPMM_ROW_ACCUM',
    'inner_prod': 'SM_SPMM_INNER_PROD',
}


def lif_step(V, X, k1, k2, vth):
    """One timestep for a whole neuron vector, mirroring the assembly exactly.

    Same op order as lif.h's fp64 kernel:
        fmul.d   H, V, K1
        fmadd.d  H, X, K2, H      fused
        fsub.d   D, H, VTH
        fsgnjn.d M, ONES, D
        fsgnj.d  D, ONES, D
        fmax.d   S, D, ZEROS
        fmax.d   M, M, ZEROS
        fmul.d   V, H, M
    """
    H = V * k1
    H = X * k2 + H
    D = H - vth
    # sign(D) with IEEE semantics: D == +0.0 has a clear sign bit, so a membrane
    # sitting exactly on the threshold fires -- SpikingJelly's heaviside(x >= 0).
    S = np.maximum(np.copysign(1.0, D), 0.0)
    M = np.maximum(-np.copysign(1.0, D), 0.0)
    return H * M, S


def lif_simulate(X, k1, k2, vth):
    """[T, NEURONS] stimulus -> [T, NEURONS] spikes, membrane private per neuron."""
    V = np.zeros(X.shape[1], dtype=np.float64)
    S = np.zeros_like(X)
    for t in range(X.shape[0]):
        V, S[t] = lif_step(V, X[t], k1, k2, vth)
    return S


def spmm_in_kernel_order(a_vals, a_idcs, a_ptrs, b, cols):
    """res = A @ b, accumulated exactly as sm_spmm() accumulates it."""
    rows = len(a_ptrs) - 1
    res = np.zeros((rows, cols), dtype=np.float64)
    for r in range(rows):
        for k in range(a_ptrs[r], a_ptrs[r + 1]):
            res[r] += np.float64(a_vals[k]) * b[a_idcs[k]]
    return res


def check_edge_cases(k, v, a_ptrs, res, seq, hd):
    """Re-derive the planted cases from the goldens; raise if any has lapsed.

    The battery is planted in the *stimulus* now, not in K and V directly --
    those are the LIF's output and nothing else may write them. A channel is
    silenced or saturated across every token and timestep, which lands as an
    empty or full row of K^T.
    """
    if a_ptrs[1] - a_ptrs[0] != 0:
        raise AssertionError("edge case lost: channel 0 fired, K^T row 0 not empty")
    if np.any(res[0] != 0.0):
        raise AssertionError("empty CSR row 0 must give an all-zero result row")
    if a_ptrs[2] - a_ptrs[1] != seq:
        raise AssertionError("edge case lost: channel 1 did not fire everywhere")
    if not np.array_equal(res[1], v.sum(axis=0)):
        raise AssertionError("full CSR row 1 must give the column sums of V")
    if np.any(v[0] != 0.0):
        raise AssertionError("edge case lost: V row 0 (t=0, token=0) is not silent")
    if not np.all(np.isin(k, (0.0, 1.0))) or not np.all(np.isin(v, (0.0, 1.0))):
        raise AssertionError("LIF output must be exactly 0.0 or 1.0")


class SnnMergeDataGen(DataGen):

    def parser(self):
        p = argparse.ArgumentParser(description='Generate data.h for sla/snn_merge')
        p.add_argument('-c', '--cfg', type=pathlib.Path, required=True)
        p.add_argument('--section', type=str)
        p.add_argument('output', type=pathlib.Path)
        return p

    def emit_header(self, **p):
        T       = int(p['timesteps'])
        N       = int(p['n_tokens'])
        hd      = int(p['head_dim'])
        tau     = float(p['tau'])
        vth     = float(p['v_threshold'])
        vreset  = float(p['v_reset'])
        workers = int(p['num_workers'])
        unroll  = int(p['unroll'])
        imax    = int(p.get('input_max', 4))
        iscale  = float(p.get('input_scale', 0.5))
        plain_c = bool(p.get('plain_c', False))
        spmm_form = p.get('spmm_form', 'row_accum')
        if spmm_form not in SPMM_FORMS:
            raise ValueError(
                f"unknown spmm_form {spmm_form!r}, pick one of {list(SPMM_FORMS)}")
        out_mode = p.get('out_mode', 'fp64')
        if out_mode not in OUT_MODES:
            raise ValueError(f"unknown out_mode {out_mode!r}, pick one of {list(OUT_MODES)}")
        lanes, out_dt, out_ctype = OUT_MODES[out_mode]
        section = p.get('section')

        neurons = N * hd            # the LIF's neuron axis
        seq     = T * N             # K and V row count
        words   = neurons // SIMD_COLS

        if seq >= 65536:
            raise ValueError(f"seq={seq} must fit a uint16 column index")
        if vreset != 0.0:
            raise NotImplementedError(
                "only v_reset = 0.0 (hard reset to zero) is implemented")
        tile = workers * unroll
        if words % tile:
            raise ValueError(
                f"neurons = {words} words must be divisible by "
                f"num_workers*unroll = {workers}*{unroll} = {tile}; "
                f"pick n_tokens*head_dim as a multiple of {tile}")
        if iscale <= 0 or abs(np.log2(iscale) - round(np.log2(iscale))) > 1e-12:
            raise ValueError(
                f"input_scale={iscale} must be a power of two so the stimulus "
                f"is dyadic and every LIF intermediate is exact in fp64")

        # -- charge coefficients, as sla/lif derives them --------------------
        if bool(p.get('decay_input', True)):
            k1, k2 = 1.0 - 1.0 / tau, 1.0 / tau
        else:
            k1, k2 = 1.0 - 1.0 / tau, 1.0

        rng = np.random.default_rng(int(p.get('seed', 0)))

        # -- stimulus, with the edge battery planted in it -------------------
        def stimulus():
            return (rng.integers(-imax, imax + 1, size=(T, neurons))
                    .astype(np.float64) * iscale)

        big = np.float64(imax * iscale * 4)     # certainly fires
        x_k = stimulus()
        x_v = stimulus()
        # channel 0 silent and channel 1 saturated, in every token and timestep
        for tok in range(N):
            x_k[:, tok * hd + 0] = -big
            x_k[:, tok * hd + 1] = big
        # V row 0 is (t=0, token=0): silence that token's whole channel range
        x_v[0, 0:hd] = -big

        # -- 0a / 0b: the LIF stages -----------------------------------------
        s_k = lif_simulate(x_k, k1, k2, vth)
        s_v = lif_simulate(x_v, k1, k2, vth)

        # -- the free join ----------------------------------------------------
        # [T][N*d] and [T*N][d] are the same bytes; assert it rather than trust
        # it, because the whole design rests on this reshape costing nothing.
        k = s_k.reshape(seq, hd)
        v = s_v.reshape(seq, hd)
        for t in range(T):
            for tok in range(N):
                if not np.array_equal(k[t * N + tok], s_k[t, tok * hd:(tok + 1) * hd]):
                    raise AssertionError("the LIF -> K reinterpretation is not identity")

        # -- 1: K^T in CSR (transpose fused into the read) --------------------
        g_kt = k.T.copy()
        sp = csr_matrix(g_kt)
        a_vals = sp.data.astype(np.float64)
        a_idcs = sp.indices.astype(np.uint16)
        a_ptrs = sp.indptr.astype(np.uint32)
        nnz = int(sp.nnz)

        # -- 2: res = K^T @ V --------------------------------------------------
        g_res = spmm_in_kernel_order(a_vals, a_idcs, a_ptrs, v, hd)
        if not np.array_equal(g_res, g_kt @ v):
            raise AssertionError("kernel-order accumulation disagrees with matmul")

        check_edge_cases(k, v, a_ptrs, g_res, seq, hd)

        # -- lane packing for V and the result -------------------------------
        # The packed product is fadd-only, so assert the premise: every nonzero
        # of K^T is exactly 1.0, which it is because K is a LIF's output.
        if not np.all(a_vals == 1.0):
            raise AssertionError('the packed product is fadd-only; a_vals must all be 1.0')
        if hd % lanes:
            raise ValueError(f'head_dim={hd} must be divisible by out lanes={lanes}')
        # Values are small integers (row sums of 0/1 over seq rows), so the
        # narrow dtype is exact and the comparison stays atol = 0.
        if g_res.max() > np.finfo(out_dt).max:
            raise ValueError(f'res max {g_res.max()} overflows {out_mode}')
        if not np.array_equal(g_res.astype(out_dt).astype(np.float64), g_res):
            raise AssertionError(f'res is not exact in {out_mode}')
        g_v_packed = v.astype(out_dt)
        g_res_packed = g_res.astype(out_dt)

        # -- the scaled index view, for the inner-product form ---------------
        # a_idcs_b[k] = a_idcs[k] * row_words. The indirect SSR addresses B as
        # b + (idx << b_shift) in 64-bit words, and hd = 96 makes row_words
        # 96 / 48 / 24 -- never a power of two -- so the row stride rides in
        # the index and b_shift stays 0, which is the configuration sla/snn
        # already verifies. Reasoning in snn_merge.h.
        row_words = hd // lanes
        idx_max = int(a_idcs.max()) * row_words if nnz else 0
        if idx_max > 0xFFFF:
            raise ValueError(
                f'scaled index {idx_max} overflows uint16: {seq} rows of '
                f'{row_words} words. Lower head_dim or widen out lanes.')
        a_idcs_b = (a_idcs.astype(np.uint32) * row_words).astype(np.uint16)

        rate_k = np.count_nonzero(s_k) / s_k.size
        rate_v = np.count_nonzero(s_v) / s_v.size
        print(f"LIF: [{T}, {neurons}] stimulus -> spikes, tau={tau} "
              f"K1={k1:.17g} K2={k2:.17g} v_th={vth}")
        print(f"  spike rate: k {rate_k:.4f}, v {rate_v:.4f}"
              f"   (the real Q(K^T V) drive is ~0.028)")
        print(f"join: [{T}, {neurons}] spikes == [{seq}, {hd}] K, same bytes, no copy")
        print(f"K^T:  [{hd}, {seq}], nnz = {nnz}/{hd * seq} ({nnz / (hd * seq):.3f} dense)")
        rl = np.diff(a_ptrs)
        print(f"  CSR rows: min {rl.min()}, max {rl.max()}, mean {rl.mean():.2f}, "
              f"{(rl == 0).sum()} empty")
        print(f"res:  [{hd}, {hd}] = K^T @ V, max element {g_res.max():.0f}")
        print(f"product form: {spmm_form}  (frep = {'nnz per CSR row' if spmm_form == 'inner_prod' else 'row words'}, "
              f"row_words = {row_words}, max scaled index {idx_max})")
        print(f"work split: LIF {words} words over {workers} workers "
              f"({words // tile} blocks each); product {hd} rows over {workers}")

        # -- TCDM footprint, counted off main.c's buffer list -----------------
        # + hd*seq*2 again for a_idcs_b, the scaled index view
        csr_triple = hd * seq * 8 + 2 * hd * seq * 2 + (hd + 1) * 4
        total = (2 * T * words          # x_k, x_v
                 + 2 * T * words        # k, v  (the fp64 LIF outputs)
                 + seq * hd // lanes    # v packed for the product
                 + hd * hd // lanes     # res, packed
                 ) * 8
        total += csr_triple + workers * 4
        print(f"TCDM: {total / 1024:.1f} KiB of {TCDM_HEAP_SIZE / 1024:.0f} KiB")
        validate_tcdm_footprint(total, silent=True)

        kernel_id = 'SM_KERNEL_PLAIN_C' if plain_c else 'SM_KERNEL_STREAMED'
        form_id = SPMM_FORMS[spmm_form]
        out_id = 'SM_OUT_' + out_mode.upper()

        hh  = emit_license() + "\n"
        hh += "// sla/snn_merge: LIF -> K, LIF -> V, K^T CSR, K^T @ V. fp64.\n"
        hh += f"// LIF: tau={tau} v_threshold={vth} v_reset={vreset}\n"
        hh += "// Goldens simulated op-for-op in the kernels' order.\n\n"

        hh += f"#define TIMESTEPS   {T}\n"
        hh += f"#define N_TOKENS    {N}\n"
        hh += f"#define HEAD_DIM    {hd}\n"
        hh += f"#define NEURONS     {neurons}\n"
        hh += f"#define WORDS       {words}\n"
        hh += f"#define SIMD_COLS   {SIMD_COLS}\n"
        hh += f"#define LANE_T      {LANE_T}\n"
        hh += f"#define UNROLL      {unroll}\n"
        hh += f"#define LIF_K1      {k1:.17g}\n"
        hh += f"#define LIF_K2      {k2:.17g}\n"
        hh += f"#define LIF_VTH     {vth:.17g}\n"
        hh += f"#define SEQ_LEN     {seq}\n"
        hh += f"#define CSR_ROWS    {hd}\n"
        hh += f"#define CSR_COLS    {seq}\n"
        hh += f"#define CSR_NNZ     {nnz}\n"
        hh += f"#define STIM_LEN    {T * words}\n"
        hh += f"#define RES_LEN     {hd * hd}\n"
        hh += f"#define OUT_LANES   {lanes}\n"
        hh += f"#define OUT_LANE_T  {out_ctype}\n"
        hh += f"#define V_WORDS     {seq * hd // lanes}\n"
        hh += f"#define RES_WORDS   {hd * hd // lanes}\n"
        hh += f"#define ROW_WORDS   {row_words}\n"
        hh += f"#define NUM_WORKERS {workers}\n\n"

        hh += "// Kernel selection: `plain_c` in params.json. main.c binds one of\n"
        hh += "// these per stage to KTYPE_* and has no other conditional.\n"
        for i, name in enumerate(KERNEL_IDS):
            hh += f"#define {name:<20s} {i}\n"
        hh += f"#define SM_KERNEL           {kernel_id}\n"
        for i, name in enumerate(['SM_OUT_FP64', 'SM_OUT_FP32X2', 'SM_OUT_FP16X4']):
            hh += f"#define {name:<20s} {i}\n"
        hh += f"#define SM_OUT              {out_id}\n"
        for i, name in enumerate(SPMM_FORMS.values()):
            hh += f"#define {name:<20s} {i}\n"
        hh += f"#define SM_SPMM_FORM        {form_id}\n\n"

        for ctype, name, arr in (
            ('double',   'x_k',           x_k.reshape(-1)),
            ('double',   'x_v',           x_v.reshape(-1)),
            ('double',   'golden_k',      k.reshape(-1)),
            ('double',   'golden_v',      v.reshape(-1)),
            ('double',   'golden_a_vals', a_vals),
            ('uint16_t', 'golden_a_idcs', a_idcs),
            ('uint16_t', 'golden_a_idcs_b', a_idcs_b),
            ('uint32_t', 'golden_a_ptrs', a_ptrs),
            ('double',   'golden_res',    g_res.reshape(-1)),
            (out_ctype,  'golden_v_packed',   g_v_packed.reshape(-1)),
            (out_ctype,  'golden_res_packed', g_res_packed.reshape(-1)),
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
