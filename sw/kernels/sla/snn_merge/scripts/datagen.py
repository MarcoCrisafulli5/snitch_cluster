#!/usr/bin/env python3
# Copyright 2026 ETH Zurich and University of Bologna.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0
#
# Data and goldens for sla/snn_merge: the whole spike-driven half-attention,
# from the shared conv input to K^T V, in one cluster and one TCDM residency.
#
#   A   pre_k = W_k(x_for_qkv), pre_v = W_v(x_for_qkv)   1x1 convs
#   B   pre_* = kappa*pre_* + lambda                     BN, in place
#   0a  k = LIF(pre_k)    [T, NEURONS] spikes            (step 0a)
#   0b  v = LIF(pre_v)    [T, NEURONS] spikes            (step 0b)
#   1   K^T -> CSR, transpose folded into the read strides  (step C)
#   2   res = K^T @ V                                      (step D)
#
# x_for_qkv is loaded **once** and both convs read it: q/k/v share one input in
# MS_SSA_Conv, so the spike structure is decoded once and two weight streams run
# against it (PLAN.md C3). It arrives already compacted to (ptr, byte-offset
# idx) -- the host does that, on-chip compaction is a separate open item.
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
# The conv/BN front-end joins the same way: the conv's natural output is
# [site][cout] with cout innermost, which *is* [site][channel] for the BN and
# [T][NEURONS] for the LIF. One buffer carries all three, and the BN runs in
# place inside it. So the whole chain moves data exactly twice: one DMA in of
# (W, kappa/lambda, x), one DMA out of the result.
#
# Every golden is computed in fp64 op-for-op in the kernels' order. The LIF is
# the stage that makes that matter -- it ends in a threshold, so one ULP of
# drift flips a spike and the hard reset then diverges that neuron's whole
# trajectory. Two things keep that exact now that the LIF eats BN output rather
# than a dyadic stimulus:
#
#   * every value here is dyadic by construction -- w_scale and the per-column
#     scales are powers of two, and kappa folds to a power of two (var is
#     set to 1 - eps and mean to 0), so the conv sums, the BN's multiply-then-add
#     and the LIF's recurrence are all exact in fp64 -- asserted, not assumed,
#     by recomputing the front-end in exact rationals (assert_conv_bn_exact);
#   * LIF_K1 and LIF_K2 must be powers of two, which is asserted below. lif.h
#     emits `fmadd.d` (one rounding) where lif_step() below writes X*K2 + H
#     (two). Those agree only because X*K2 is exact -- with an arbitrary K2 the
#     golden would drift from the kernel and flip spikes. The old dyadic
#     stimulus hid this; it does not any more.
#
# ---------------------------------------------------------------------------
#  The knobs in data/params.json, which carries no comments of its own
# ---------------------------------------------------------------------------
#   timesteps     the chunk's time extent, chunk_size in STAtten terms. With
#   n_tokens      n_tokens = N, seq = timesteps*N is K and V's row count. The
#   head_dim      real per-(chunk, head) slice is cs=2, N=4, d=96 -> seq=8,
#                 hd=96, NEURONS = N*d = 384 (notes/statten-reference.md).
#                 head_dim is also the convs' cout, and seq their site count.
#   cin           the convs' input channel count. **This is the shape knob that
#                 is not the real one.** W is [cin, head_dim] per conv and both
#                 convs are resident, so W costs cin*head_dim*8*2 bytes -- 1536
#                 B per cin at hd = 96 -- against ~59 KiB of headroom once the
#                 rest of the pipeline has its buffers. The deployment cin of
#                 768 is 1.13 MB and needs the streamed, cout-tiled W of
#                 PLAN.md C2.3; here it is 32 and validate_tcdm_footprint()
#                 refuses anything that does not fit.
#   x_period      the shared conv input x_for_qkv, structured rather than
#   x_active      random so K and V have a closed form: channel ci is active at
#                 site s iff (ci + s) % x_period < x_active, and **site 0 is
#                 forced empty**. x_active/x_period is the input density (3/8
#                 = 0.375, against the measured 0.37 of the real conv input),
#                 and the empty site is what exercises the kernel's z = 0 guard
#                 -- the row loop is bottom-tested, so an unguarded empty site
#                 runs 2^32 iterations.
#   w_run         the mock weights, also structured: W_k[ci][d] is nonzero iff
#   w_scale       (d - ci) mod cin < w_run, with magnitude w_scale * 2^-(d % 3).
#                 So one active channel contributes a length-w_run run of
#                 columns and the conv output is a *sliding-window count* of
#                 the active channels -- closed form, asserted against the
#                 accumulated golden below. W_v uses the same rule shifted by
#                 cin/2 so K and V differ and a swapped-branch bug cannot hide.
#                 w_scale must be a power of two (dyadic, hence exact), and
#                 w_run should not divide x_period or every window holds the
#                 same count and the output carries no signal.
#   bn_beta       BatchNorm. gamma is 1 or 2 by channel and var is set to
#   eps           1 - eps with mean 0, so the inference fold gives kappa =
#   conv_bias     gamma and lambda = beta exactly -- dyadic, and the real fold
#                 formula is still the one that computes them. conv_bias
#                 selects lambda's formula (q/k/v carry no bias; proj_conv
#                 does), and bn_beta is the base beta: it sets how far the
#                 post-BN values sit from v_threshold and so the spike rate,
#                 which is this app's whole cost driver. Two channels override
#                 it to plant the edge battery -- see check_front_end_cases().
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
#   spmm_form     which product kernel runs: 'row_accum' freps over a row of
#                 V and re-arms three streams per nonzero (sm_spmm_*);
#                 'inner_prod' freps over the CSR row's nonzeros and gathers V
#                 through one indirect SSR (sla/snn's kernels, swept over every
#                 column word). Which wins is set by which count is larger --
#                 PLAN.md S-F3. Both check against the same goldens.
#   num_workers   the LIF splits over neuron words, the product over CSR rows.
#   unroll        4 interleaved membrane chains; neurons must tile
#                 num_workers*unroll. The BN reuses it as its chain count and
#                 as the group size of the kappa/lambda table, so it must also
#                 match the bn.h kernel main.c binds.
#   section       dead knob (notes/build-run-measure.md).
#
# There is no `seed`: every tensor here is structured, so the data is a function
# of the shape knobs alone and two runs at the same params are identical.

import argparse
from fractions import Fraction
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


# Accumulator registers the conv kernel holds live across its row loop, one
# 64-bit word each. Eight is what fits beside eight load registers without
# touching ft0..ft2 -- snn_merge.h's sm_conv1x1_fp64 and sla/conv1x1 agree on it.
ACC_WORDS = 8

# Interleaved chains in bn_apply_fp64, the BN kernel main.c binds. bn.h fixes it
# per kernel and the kappa/lambda table is laid out in groups of exactly this
# many words, so `unroll` here is not free -- it must match the kernel.
BN_CHAINS = 4


def conv_input(cin, sites, period, active):
    """The shared conv input x_for_qkv, [sites, cin] binary.

    Channel ci is active at site s iff (ci + s) % period < active, except site
    0, which is forced empty: an empty site is the kernel's z = 0 path, and an
    untested guard is not a guard (sla/conv1x1's `empty_sites` knob exists for
    the same reason). Indices come out ascending within a site, which is the
    accumulation order the kernel and the golden both use.
    """
    ci = np.arange(cin)[None, :]
    s = np.arange(sites)[:, None]
    x = (((ci + s) % period) < active).astype(np.float64)
    x[0] = 0.0
    return x


def csr_rows(x, row_bytes):
    """Binary [sites, cin] -> (ptr, byte-offset idx).

    idx holds `ci * row_bytes`, not `ci`: the kernel adds it straight to the W
    base instead of shifting, because a W row here is head_dim*8 = 768 bytes and
    a shift needs a power of two. Same trick as a_idcs_b further down -- put the
    stride in the index and the address arithmetic disappears.
    """
    ptr = np.zeros(x.shape[0] + 1, dtype=np.uint32)
    idx = []
    for s in range(x.shape[0]):
        active = np.flatnonzero(x[s]).astype(np.uint32)
        idx.append(active * np.uint32(row_bytes))
        ptr[s + 1] = ptr[s] + active.size
    return ptr, (np.concatenate(idx).astype(np.uint32) if idx else
                 np.zeros(0, np.uint32))


def mock_weights(cin, cout, run, scale, shift):
    """W[ci][d] = scale * 2^-(d % 3) if (d - ci - shift) mod cin < run else 0.

    One active input channel therefore contributes a length-`run` cyclic run of
    output columns, and the conv output is a sliding-window count of the active
    channels -- see conv_closed_form(). The per-column 2^-(d % 3) breaks the
    period-cin repetition that (d - ci) mod cin would otherwise give along d, so
    channels d and d + cin do not carry identical values; without it K^T rows
    0, cin, 2*cin would be indistinguishable. Every factor is a power of two, so
    the sums stay exact in fp64.
    """
    ci = np.arange(cin)[:, None]
    d = np.arange(cout)[None, :]
    mask = ((d - ci - shift) % cin) < run
    col = np.float64(2.0) ** -(d % 3)
    return np.where(mask, np.float64(scale) * col, 0.0).astype(np.float64)


def conv_closed_form(x, cin, cout, run, scale, shift):
    """The same conv written as what it is: a windowed count of active channels.

    Held against the accumulated golden below. It is an independent statement of
    the arithmetic -- a row-addressing bug in the golden cannot satisfy both.
    """
    sites = x.shape[0]
    out = np.zeros((sites, cout), dtype=np.float64)
    for s in range(sites):
        for d in range(cout):
            n = sum(1 for ci in np.flatnonzero(x[s])
                    if ((d - ci - shift) % cin) < run)
            out[s][d] = np.float64(scale) * np.float64(2.0) ** -(d % 3) * n
    return out


def conv_in_kernel_order(w, ptr, idx, sites, cout, row_bytes):
    """out[s] = sum of the W rows the active channels select, in kernel order.

    One whole row at a time, ascending index -- what sm_conv1x1_fp64 does, and
    the order matters the moment this runs in anything narrower than fp64.
    Tiling cout changes no element's summation order, so the golden needs no
    notion of tiles.
    """
    out = np.zeros((sites, cout), dtype=np.float64)
    for s in range(sites):
        acc = np.zeros(cout, dtype=np.float64)
        for i in range(int(ptr[s]), int(ptr[s + 1])):
            row = int(idx[i]) // row_bytes
            acc = np.float64(acc + w[row])
        out[s] = acc
    return out


def assert_conv_bn_exact(w, ptr, idx, kappa, lam, out, row_bytes):
    """Recompute the front-end in exact rationals; raise if fp64 rounded anywhere.

    This is the claim the whole atol = 0 chain rests on, so it is checked rather
    than argued: if no conv sum and no BN multiply-add rounds, then the fp64
    golden here *is* the exact value, and the two roundings bn.h performs are
    both no-ops. It also settles the fmadd question one stage later -- with an
    exact stimulus and powers of two for K1/K2, lif.h's fused multiply-add and
    lif_step()'s separate multiply and add cannot disagree.
    """
    for s in range(out.shape[0]):
        for d in range(out.shape[1]):
            acc = Fraction(0)
            for i in range(int(ptr[s]), int(ptr[s + 1])):
                acc += Fraction(w[int(idx[i]) // row_bytes][d])
            exact = acc * Fraction(kappa[d]) + Fraction(lam[d])
            if Fraction(out[s][d]) != exact:
                raise AssertionError(
                    f"the conv/BN front-end rounds at site {s} channel {d}: "
                    f"fp64 gives {out[s][d]!r}, the exact value is "
                    f"{float(exact)!r}. Every value here must stay dyadic and "
                    f"small -- check w_scale, gamma and bn_beta")


def bn_fold(gamma, beta, mean, var, eps, bias=None):
    """The inference fold, exactly as sla/bn's datagen does it.

        kappa  = gamma / sqrt(var + eps)
        lambda = beta - mean*kappa                  (bias-free conv: q/k/v)
        lambda = beta + kappa*(bias - mean)         (conv carries a bias: proj)
    """
    kappa = gamma / np.sqrt(var + eps)
    lam = beta - mean * kappa if bias is None else beta + kappa * (bias - mean)
    return kappa, lam


def bn_apply(x, kappa, lam):
    """y = kappa*x + lambda, rounded where bn.h rounds: multiply, then add.

    bn.h is deliberately not a vfmac -- two roundings, not one -- so the golden
    is two operations too. If that kernel ever becomes an fmadd, this changes
    with it (bn.h says so at greater length).
    """
    t = np.float64(x * kappa)
    return np.float64(t + lam)


def interleave_kl(kappa, lam, unroll):
    """kappa/lambda into bn.h's single stream, in the body's pop order.

    Per group of `unroll` words: the unroll kappa words, then the unroll lambda
    words. Reordering this desynchronises the stream from the arithmetic and
    produces plausible wrong numbers rather than an error -- it is what the
    bn-desync mutation on sla/bn injects.
    """
    groups = kappa.size // unroll
    kl = np.concatenate([kappa.reshape(groups, unroll, 1),
                         lam.reshape(groups, unroll, 1)], axis=1)
    return kl.reshape(-1)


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


def check_front_end_cases(x, c_k, c_v, x_k, x_v, lam_k, lam_v):
    """Re-derive the conv/BN cases from their goldens; raise if any has lapsed.

    The battery is planted three stages upstream now -- in the weights and in
    the folded lambda, since nothing may write the conv's or the BN's output but
    the kernels themselves. Each case is restated here as a property of the
    golden, so a change that quietly stops exercising it fails the build.
    """
    if np.any(x[0] != 0.0):
        raise AssertionError("edge case lost: site 0 must have no active channel")
    if np.any(c_k[0] != 0.0) or np.any(c_v[0] != 0.0):
        raise AssertionError(
            "the empty site must convolve to all zeros -- this is the z = 0 "
            "path, and the only place the kernel's empty-site guard is tested")
    if not np.array_equal(x_k[0][:len(lam_k)], lam_k):
        raise AssertionError(
            "edge case lost: at the empty site the BN output must be exactly "
            "lambda, which is what tests lambda's stream independently of kappa")
    if not np.array_equal(x_v[0][:len(lam_v)], lam_v):
        raise AssertionError("edge case lost: V's empty site is not exactly lambda")
    if np.any(c_k[:, 0] != 0.0):
        raise AssertionError(
            "edge case lost: K channel 0 has no weights, so its conv output "
            "must be zero at every site")
    if np.array_equal(c_k, c_v):
        raise AssertionError(
            "K and V convolve to the same thing: a swapped-branch bug would "
            "not show. Give w_v a different shift")
    if np.all(c_k == c_k[:, :1]):
        raise AssertionError(
            "the conv output is constant along d and carries no signal -- "
            "check w_run against x_period")


def check_edge_cases(k, v, a_ptrs, res, seq, hd):
    """Re-derive the planted cases from the goldens; raise if any has lapsed.

    The battery is planted in the *weights and the BN* now, not in K and V
    directly -- those are the LIF's output and nothing else may write them. A
    channel is silenced or saturated across every token and timestep, which
    lands as an empty or full row of K^T.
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
        cin     = int(p['cin'])
        period  = int(p['x_period'])
        active  = int(p['x_active'])
        w_run   = int(p['w_run'])
        w_scale = float(p['w_scale'])
        bn_beta = float(p['bn_beta'])
        eps     = float(p['eps'])
        use_bias = bool(p.get('conv_bias', False))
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
        # -- the conv/BN front-end's own shape constraints --------------------
        # cout is head_dim and sites is seq: the conv writes the LIF's stimulus
        # buffer directly, so its output shape is not free.
        cwords = hd // SIMD_COLS
        if cwords % ACC_WORDS:
            raise ValueError(
                f"cout/lanes = {cwords} words must be a multiple of "
                f"ACC_WORDS = {ACC_WORDS}; pick head_dim as a multiple of "
                f"{ACC_WORDS * SIMD_COLS}")
        if cwords % tile:
            raise ValueError(
                f"channel words = {cwords} must be divisible by "
                f"num_workers*unroll = {tile} for the BN's channel split; "
                f"pick head_dim as a multiple of {tile * SIMD_COLS}")
        if unroll != BN_CHAINS:
            raise ValueError(
                f"unroll={unroll} must be {BN_CHAINS}: it is the LIF's chain "
                f"count *and* bn_apply_fp64's, and the kappa/lambda table is "
                f"laid out in groups of that many words")
        if not 0 < active < period:
            raise ValueError(f"x_active={active} must be in (0, x_period={period})")
        if cin % period:
            raise ValueError(
                f"cin={cin} must be a multiple of x_period={period} so every "
                f"site has the same active count")
        if not 0 < w_run < cin:
            raise ValueError(f"w_run={w_run} must be in (0, cin={cin})")
        if w_run % period == 0:
            raise ValueError(
                f"w_run={w_run} is a multiple of x_period={period}: every window "
                f"then holds exactly {active * w_run // period} active channels "
                f"and the conv output is constant along d, so it carries no "
                f"signal. Pick a w_run that is not a multiple of x_period")
        if w_scale <= 0 or abs(np.log2(w_scale) - round(np.log2(w_scale))) > 1e-12:
            raise ValueError(
                f"w_scale={w_scale} must be a power of two so the weights are "
                f"dyadic and every conv sum is exact in fp64")

        # -- charge coefficients, as sla/lif derives them --------------------
        if bool(p.get('decay_input', True)):
            k1, k2 = 1.0 - 1.0 / tau, 1.0 / tau
        else:
            k1, k2 = 1.0 - 1.0 / tau, 1.0
        # lif.h fuses X*K2 into the membrane with fmadd.d, lif_step() above does
        # not. They agree only while X*K2 and V*K1 are exact -- see the header.
        for name, c in (('LIF_K1', k1), ('LIF_K2', k2)):
            if c != 0.0 and abs(np.log2(abs(c)) - round(np.log2(abs(c)))) > 1e-12:
                raise ValueError(
                    f"{name}={c} must be a power of two: the LIF golden writes "
                    f"X*K2 + H where lif.h emits a fused fmadd.d, and the two "
                    f"agree only when the product is exact. Pick tau a power "
                    f"of two")

        # -- A: the two 1x1 convs, off one shared input ----------------------
        # x_for_qkv is the input to all of q/k/v in MS_SSA_Conv, so it is loaded
        # once and both weight streams run against the same index structure.
        row_bytes = hd * 8
        x = conv_input(cin, seq, period, active)
        x_ptr, x_idx = csr_rows(x, row_bytes)
        w_k = mock_weights(cin, hd, w_run, w_scale, 0)
        w_v = mock_weights(cin, hd, w_run, w_scale, cin // 2)
        # Channel 0 of the K branch gets no weight at all: with lambda below it
        # is the "never fires" case, i.e. an empty row of K^T.
        w_k[:, 0] = 0.0

        c_k = conv_in_kernel_order(w_k, x_ptr, x_idx, seq, hd, row_bytes)
        c_v = conv_in_kernel_order(w_v, x_ptr, x_idx, seq, hd, row_bytes)
        # The closed form is an independent statement of the same arithmetic:
        # a row-addressing bug cannot satisfy both.
        cf_v = conv_closed_form(x, cin, hd, w_run, w_scale, cin // 2)
        if not np.array_equal(c_v, cf_v):
            raise AssertionError(
                "the conv golden disagrees with its closed form (a windowed "
                "count of active input channels)")

        # -- B: BatchNorm, folded to kappa/lambda ----------------------------
        # var = 1 - eps and mean = 0 make the real fold land on kappa = gamma
        # and lambda = beta, both dyadic, so nothing here rounds. gamma
        # alternates 1 and 2 so a kappa of 1 cannot hide a dropped multiply.
        gamma = np.where(np.arange(hd) % 2, np.float64(2.0), np.float64(1.0))
        mean  = np.zeros(hd, dtype=np.float64)
        var   = np.full(hd, 1.0 - eps, dtype=np.float64)
        bias  = np.zeros(hd, dtype=np.float64) if use_bias else None
        beta_k = np.full(hd, bn_beta, dtype=np.float64)
        beta_v = np.full(hd, bn_beta, dtype=np.float64)
        # The K branch's two planted channels: 0 never fires (no weights, and a
        # beta that keeps the membrane below threshold for good), 1 always does.
        beta_k[0] = -1.0
        beta_k[1] = 2.0

        kap_k, lam_k = bn_fold(gamma, beta_k, mean, var, eps, bias)
        kap_v, lam_v = bn_fold(gamma, beta_v, mean, var, eps, bias)
        for kap in (kap_k, kap_v):
            if np.any(np.abs(np.log2(np.abs(kap))
                             - np.round(np.log2(np.abs(kap)))) > 1e-12):
                raise ValueError(
                    "the folded kappa is not a power of two, so kappa*x rounds "
                    "and the fold stops being exact; keep var = 1 - eps, "
                    "mean = 0 and gamma a power of two")
        # Site 0 has no active channel, so the V branch sees exactly lambda_v
        # there. At t = 0 the membrane starts at zero and fires iff K2*y >= vth,
        # so this is what keeps V's first row silent -- the edge case the
        # product's empty-row check downstream depends on.
        if np.any(k2 * lam_v >= vth):
            raise AssertionError(
                f"edge case at risk: lambda_v must stay below vth/K2 = "
                f"{vth / k2} so V row 0 (the empty site) is silent; "
                f"max lambda_v is {lam_v.max()}")

        x_k = bn_apply(c_k, kap_k, lam_k).reshape(T, neurons)
        x_v = bn_apply(c_v, kap_v, lam_v).reshape(T, neurons)
        assert_conv_bn_exact(w_k, x_ptr, x_idx, kap_k, lam_k,
                             x_k.reshape(seq, hd), row_bytes)
        assert_conv_bn_exact(w_v, x_ptr, x_idx, kap_v, lam_v,
                             x_v.reshape(seq, hd), row_bytes)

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

        check_front_end_cases(x, c_k, c_v, x_k.reshape(seq, hd),
                              x_v.reshape(seq, hd), lam_k, lam_v)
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
        # A K that never fires or always fires makes every stage below it
        # meaningless while still passing at atol = 0. bn_beta is the knob.
        if not 0.05 <= rate_k <= 0.95 or not 0.05 <= rate_v <= 0.95:
            raise ValueError(
                f"spike rate k {rate_k:.4f} v {rate_v:.4f} is degenerate: the "
                f"CSR and the product would carry almost no work. Move bn_beta "
                f"(higher fires more), or w_scale")

        nnz_x = int(x_ptr[-1])
        print(f"conv: x_for_qkv [{seq}, {cin}] binary, {nnz_x}/{seq * cin} active "
              f"({nnz_x / (seq * cin):.3f} dense, real is ~0.37), "
              f"{int((np.diff(x_ptr) == 0).sum())} empty site(s)")
        print(f"  W [{cin}, {hd}] x2, {2 * cin * hd * 8 / 1024:.1f} KiB resident "
              f"(deployment cin is 768 -> 1152 KiB, needs PLAN.md C2.3)")
        print(f"  out[s][d] = {w_scale} * 2^-(d%3) * |active channels in a "
              f"{w_run}-wide window|, max {max(c_k.max(), c_v.max()):.4g}")
        print(f"BN:   kappa in {sorted(set(kap_k.tolist()))}, "
              f"lambda_k in [{lam_k.min():.4g}, {lam_k.max():.4g}], "
              f"lambda = {'beta + kappa*(bias - mean)' if use_bias else 'beta - mean*kappa'}")
        print(f"  post-BN range k [{x_k.min():.4g}, {x_k.max():.4g}] "
              f"against v_threshold {vth}")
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
        total = (2 * T * words          # pre_k, pre_v (conv out, BN in place)
                 + 2 * T * words        # k, v  (the fp64 LIF outputs)
                 + seq * hd // lanes    # v packed for the product
                 + hd * hd // lanes     # res, packed
                 + 2 * cin * hd         # w_k, w_v  -- the dominant term
                 + 2 * 2 * hd           # kl_k, kl_v
                 ) * 8
        total += csr_triple + workers * 4
        total += nnz_x * 4 + (seq + 1) * 4      # x_idx, x_ptr
        print(f"TCDM: {total / 1024:.1f} KiB of {TCDM_HEAP_SIZE / 1024:.0f} KiB "
              f"(W is {2 * cin * hd * 8 / 1024:.1f} of it; cin is the knob)")
        validate_tcdm_footprint(total, silent=True)

        kernel_id = 'SM_KERNEL_PLAIN_C' if plain_c else 'SM_KERNEL_STREAMED'
        form_id = SPMM_FORMS[spmm_form]
        out_id = 'SM_OUT_' + out_mode.upper()

        hh  = emit_license() + "\n"
        hh += "// sla/snn_merge: conv -> BN -> LIF -> K^T CSR -> K^T @ V. fp64.\n"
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

        # -- the conv/BN front-end ------------------------------------------
        # SITES, CHANNELS, CWORDS, CWORDS_PER_CORE and BLOCKS_PER_CORE are the
        # names bn.h reads: it is included unmodified over the include path and
        # takes its geometry from *this* app's data.h, the same way lif.h does.
        hh += "// Conv/BN front-end. SITES/CWORDS/... are the names bn.h reads;\n"
        hh += "// it is included unmodified and takes its geometry from here.\n"
        hh += f"#define CIN         {cin}\n"
        hh += f"#define COUT        {hd}\n"
        hh += f"#define SITES       {seq}\n"
        hh += f"#define CHANNELS    {hd}\n"
        hh += f"#define CWORDS      {cwords}\n"
        hh += f"#define CWORDS_PER_CORE {cwords // workers}\n"
        hh += f"#define BLOCKS_PER_CORE {cwords // workers * seq // unroll}\n"
        hh += f"#define KL_WORDS    {2 * cwords}\n"
        hh += f"#define COUT_WORDS  {cwords}\n"
        hh += f"#define ACC_WORDS   {ACC_WORDS}\n"
        hh += f"#define NTILES      {cwords // ACC_WORDS}\n"
        hh += f"#define W_WORDS     {cin * cwords}\n"
        hh += f"#define CONV_NNZ    {nnz_x}\n"
        hh += f"#define ROW_BYTES   {row_bytes}\n"
        hh += f"#define BN_KERNEL_UNROLL {BN_CHAINS}\n\n"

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
            ('uint32_t', 'x_idx',         x_idx),
            ('uint32_t', 'x_ptr',         x_ptr),
            ('double',   'w_k',           w_k.reshape(-1)),
            ('double',   'w_v',           w_v.reshape(-1)),
            ('double',   'kl_k',          interleave_kl(kap_k, lam_k, unroll)),
            ('double',   'kl_v',          interleave_kl(kap_v, lam_v, unroll)),
            ('double',   'golden_conv_k', c_k.reshape(-1)),
            ('double',   'golden_conv_v', c_v.reshape(-1)),
            ('double',   'golden_bn_k',   x_k.reshape(-1)),
            ('double',   'golden_bn_v',   x_v.reshape(-1)),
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
