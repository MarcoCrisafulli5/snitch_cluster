#!/usr/bin/env python3
# Copyright 2026 ETH Zurich and University of Bologna.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0
#
# Data and goldens for sla/attention_block: the whole STAtten MS_SSA_Conv
# forward on one cluster, every stage timed.
#
#   identity                        block input, a membrane (not spikes)
#   x   = shortcut_lif(identity)    [T, N*C] spikes, ~34% dense
#   b   = b_lif(b_bn(b_conv(x)))    for b in k, q, v; ~3% dense each
#   KTV = K^T V   per (chunk, head)   alpha folded into attn_lif, see below
#   A   = Q KTV   per (chunk, head)
#   a   = attn_lif(A)               ~0.13% dense
#   out = proj_bn(proj_conv(a)) + identity
#
# ---------------------------------------------------------------------------
#  Layout: channels-last, [t][n][c], everywhere
# ---------------------------------------------------------------------------
# Every activation is [SITES = T*N][C] with c innermost, 4 fp16 lanes per
# 64-bit word. With c innermost:
#   * the conv's natural [site][cout] output *is* the layout;
#   * every LIF is one [T][N*C] geometry, every BN one [SITES][C];
#   * a (chunk, head) attention tile is a strided 2D window of the buffer;
#   * the residual is elementwise.
#
# ---------------------------------------------------------------------------
#  Numerics: fp16x4, goldens op-for-op
# ---------------------------------------------------------------------------
# Every golden is computed in fp16 in the kernel's operation order. The LIF and
# BN goldens are imported from sla/lif and sla/bn's datagens, whose kernels
# this app includes unmodified. The mock data is dyadic and small, and
# assert_exact() proves the conv and BN sums round nowhere.
#
# alpha = 1/H is folded into attn_lif's K2, exact when alpha*K2 is a power of
# two. The reference order (alpha on K^T V) is simulated and asserted equal.
#
# K^T V is a row scatter over K's own CSR, KTV[d] += V[r] for every K[r][d],
# r ascending, so the transpose is never materialised.
#
# ---------------------------------------------------------------------------
#  The knobs in data/params.json, which carries no comments of its own
# ---------------------------------------------------------------------------
#   timesteps     T. The chunking splits it into T/chunk_size chunks.
#   height        H, W of the spatial map; N = H*W sites per timestep and
#   width         alpha = 1/H (MS_SSA_Conv's scaling_factor, non-dvs path).
#   channels      C, the block's embed dim. heads * head_dim.
#   heads         attention heads; head_dim = channels/heads.
#   chunk_size    timesteps per attention chunk (STAtten's B).
#   cin           the q/k/v convs' reduction depth, the one scaled axis (W
#                 must fit TCDM); extrapolate.py fits cin = 768. proj_conv
#                 runs at its real cin = C via the row gather.
#   tau           LIF hyperparameters, SpikingJelly LIFNode, hard reset:
#   v_threshold   H = V*K1 + X*K2, S = (H >= vth), V = H*(1-S). v_threshold is
#   v_threshold_attn   shortcut/q/k/v's (1.0), v_threshold_attn attn_lif's
#   v_reset       (0.5). Only v_reset = 0 is implemented.
#   decay_input
#   target_x      spike densities the mock data is calibrated to: x_for_qkv
#   target_qkv    (shortcut_lif out), q/k/v, and attn_lif out, as measured
#   target_attn   on the captures.
#   eps           BatchNorm eps (every BN in the model uses 1e-5).
#   mode          lane width, fp16x4 only.
#   num_workers   compute cores. The compactions and the conv split 2 sites
#                 per core, so SITES must be 2*num_workers.
#   unroll        LIF/BN chain count; must be 4 (both kernels hard-code it).
#   seed          the mock data's RNG seed.
#   section       unused.

import argparse
import importlib.util
import pathlib

import json5
import numpy as np
from snitch.util.sim.data_utils_SNN import (
    TCDM_HEAP_SIZE,
    DataGen,
    emit_license,
    format_array_definition,
    validate_tcdm_footprint,
)

HERE = pathlib.Path(__file__).resolve().parent
SLA = HERE.parent.parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# Goldens from the apps whose kernels are included.
_lif = _load('lif_datagen', SLA / 'lif' / 'scripts' / 'datagen.py')
_bn = _load('bn_datagen', SLA / 'bn' / 'scripts' / 'datagen.py')

DT = np.float16
LANES = 4
MODES = {'fp16x4': 'AB_MODE_FP16X4'}
MODE_IDS = ['AB_MODE_FP16X4']

# Accumulator words the conv holds live across its row loop.
ACC_WORDS = 8
# lif.h and bn.h both hard-code four interleaved chains.
UNROLL = 4
# Words of packed LIF constants per worker: ONES, ZEROS, K1, K2, VTH.
LIF_CONST_WORDS = 5

# The pipeline, in execution order: (name, dma|work, extrapolate.py's fit
# variables, description). `cin` for what scans words, `m` = active input
# channels per site for what works per nonzero; empty = already real shape.
STAGES = [
    ('dma_in',     'dma',  (), 'identity, LIF constants, kappa/lambda x4 in'),
    ('lif_sc',     'work', (), 'shortcut_lif, [T, N*C]'),
    ('cmp_x',      'work', ('cin', 'm'), 'x_for_qkv -> per-site channel lists'),
    ('dma_wk',     'dma',  ('cin',), 'W_k in'),
    ('conv_k',     'work', ('m',), 'k_conv, cout = C'),
    ('bn_k',       'work', (), 'k_bn, in place'),
    ('lif_k',      'work', (), 'k_lif, in place'),
    ('cmp_k',      'work', (), 'K -> CSR per (chunk, head) tile'),
    ('dma_wq',     'dma',  ('cin',), 'W_q in'),
    ('conv_q',     'work', ('m',), 'q_conv'),
    ('bn_q',       'work', (), 'q_bn'),
    ('lif_q',      'work', (), 'q_lif'),
    ('cmp_q',      'work', (), 'Q -> CSR per tile'),
    ('dma_wv',     'dma',  ('cin',), 'W_v in'),
    ('conv_v',     'work', ('m',), 'v_conv'),
    ('bn_v',       'work', (), 'v_bn'),
    ('lif_v',      'work', (), 'v_lif (V stays dense)'),
    ('ktv',        'work', (), 'K^T V, all tiles (wide window = whole loop)'),
    ('qktv',       'work', (), 'Q (K^T V), all tiles (wide window in ktv)'),
    ('lif_attn',   'work', (), 'attn_lif, alpha folded into K2'),
    ('cmp_attn',   'work', (), 'attn spikes -> per-site channel lists'),
    ('dma_gather', 'dma',  (), 'proj_conv: gather the active W rows'),
    ('conv_proj',  'work', (), 'proj_conv, real cin = C'),
    ('bn_proj',    'work', (), 'proj_bn, bias folded into lambda'),
    ('dma_id',     'dma',  (), 'identity back in for the residual'),
    ('residual',   'work', (), '+ identity'),
    ('dma_out',    'dma',  (), 'block output out'),
]
STAGE_NAMES = [s[0] for s in STAGES]

# Tensors main.c checks bit for bit after their stage, all [SITES, C] fp16.
CHECKS = ['x', 'conv_k', 'bn_k', 'k', 'conv_q', 'bn_q', 'q',
          'conv_v', 'bn_v', 'v', 'attn_pre', 'attn', 'proj_conv', 'proj_bn',
          'out']


# ---------------------------------------------------------------------------
#  fp16 helpers
# ---------------------------------------------------------------------------
def f16(x):
    """float64 -> fp16, one correctly rounded conversion."""
    return np.asarray(x, dtype=np.float64).astype(DT)


def add16(a, b):
    """One vfadd.h: the exact float64 sum (fp16 spans fit 53 bits), rounded once."""
    return f16(np.asarray(a, np.float64) + np.asarray(b, np.float64))


def pack(a):
    """fp16 lanes -> the uint64 words they occupy, lane 0 in the low bits."""
    a = np.ascontiguousarray(np.asarray(a, dtype=DT).reshape(-1))
    if a.size % LANES:
        raise ValueError(f'{a.size} lanes do not fill whole words')
    return a.view(np.uint64)


def u64_definition(name, words, section=None):
    """A uint64_t array as hex `ull` literals: clang rejects unsuffixed
    decimals above 2^63."""
    words = np.asarray(words, dtype=np.uint64).reshape(-1)
    attrs = f' __attribute__ ((section ("{section}")))' if section else ''
    lines = []
    for i in range(0, len(words), 4):
        lines.append('\t' + ', '.join(f'0x{int(v):016x}ull' for v in words[i:i + 4]) + ',')
    return f'uint64_t {name}[{len(words)}]{attrs} = {{\n' + '\n'.join(lines) + '\n};'


def packed_const(v):
    """One SIMD word holding LANES copies of v, as lif.h's packed kernels read."""
    return np.full(LANES, DT(v), dtype=DT).view(np.uint64)[0]


def is_pow2(x):
    return x > 0 and abs(np.log2(x) - round(np.log2(x))) < 1e-12


# ---------------------------------------------------------------------------
#  The stages, as the kernels compute them
# ---------------------------------------------------------------------------
def lif(X, k1, k2, vth):
    """[T, neurons] fp16 stimulus -> spikes, lif.h's op order (sla/lif's golden)."""
    return _lif.simulate(np.asarray(X, DT), k1, k2, vth, DT)


def bn(x, kap16, lam16):
    """[SITES, C] -> kappa*x + lambda, bn.h's two roundings (sla/bn's golden)."""
    return _bn.bn_apply(np.asarray(x, DT), kap16, lam16, DT)


def active(row):
    """Nonzero lane indices of one fp16 row, ascending -- the compaction order."""
    return np.flatnonzero(np.asarray(row, DT) != 0).astype(np.int64)


def conv_seq(lists, w16):
    """out[s] = sum of the W rows site s's list selects, one vfadd.h per row,
    ascending channel order."""
    out = np.zeros((len(lists), w16.shape[1]), dtype=DT)
    for s, chans in enumerate(lists):
        acc = np.zeros(w16.shape[1], dtype=DT)
        for c in chans:
            acc = add16(acc, w16[c])
        out[s] = acc
    return out


def attention_tiles(q, k, v, n_chunks, chunk_rows, heads, hd):
    """KTV and Q(KTV) per (chunk, head), in the kernels' order.
    Returns (attn_pre, ktv[tile])."""
    sites, C = q.shape
    attn_pre = np.zeros((sites, C), dtype=DT)
    ktvs = []
    for ch in range(n_chunks):
        r0 = ch * chunk_rows
        for h in range(heads):
            c0 = h * hd
            K = k[r0:r0 + chunk_rows, c0:c0 + hd]
            V = v[r0:r0 + chunk_rows, c0:c0 + hd]
            Q = q[r0:r0 + chunk_rows, c0:c0 + hd]
            ktv = np.zeros((hd, hd), dtype=DT)
            for r in range(chunk_rows):
                for d in active(K[r]):
                    ktv[d] = add16(ktv[d], V[r])
            for r in range(chunk_rows):
                acc = np.zeros(hd, dtype=DT)
                for d in active(Q[r]):
                    acc = add16(acc, ktv[d])
                attn_pre[r0 + r, c0:c0 + hd] = acc
            ktvs.append(ktv)
    return attn_pre, ktvs


def assert_exact(name, got16, exact64):
    """Raise if an fp16 golden differs from the exact float64 value -- i.e. if
    anything rounded where the data is meant to keep every sum exact."""
    if not np.array_equal(np.asarray(got16, np.float64), exact64):
        bad = np.argwhere(np.asarray(got16, np.float64) != exact64)[0]
        raise AssertionError(
            f"{name} rounds at {tuple(bad)}: fp16 "
            f"{float(np.asarray(got16)[tuple(bad)])!r}, exact "
            f"{float(exact64[tuple(bad)])!r}. The mock data must stay dyadic "
            f"and small so the order of the sums cannot matter")


# ---------------------------------------------------------------------------
#  Mock data, calibrated to the captured densities
# ---------------------------------------------------------------------------
W_VALS = np.array([0.0, 0.125, -0.125, 0.25, -0.25, 0.5, -0.5])
W_PROB = np.array([0.40, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10])
X_BASE = np.array([-0.5, 0.0, 0.25, 0.5, 1.0])


def planted_m(target_x, cin):
    """Active conv-input channels per site at this cin (extrapolate.py's `m`)."""
    return max(1, int(round(target_x * cin)))


def mock_identity(rng, sites, C, cin, target_x):
    """Block input: 2.0 (fires at once) with probability p, else a value from
    X_BASE. Returns a function of p, to bisect against target_x.

    The conv's channels [0, cin) are planted: exactly m of them fire at every
    site, as at the real cin, where the per-site count is nearly constant.
    """
    u = rng.random((sites, C))
    base = rng.choice(X_BASE, size=(sites, C))
    m = planted_m(target_x, cin)
    if m < LANES:
        raise ValueError(f"cin={cin} plants {m} < {LANES} active channels per "
                         f"site; site 1 needs a full word")
    chosen = [rng.permutation(cin)[:m] for _ in range(sites)]
    # Site 1's first word fires in all four lanes.
    rest = np.array([c for c in rng.permutation(cin) if c >= LANES][:m - LANES],
                    dtype=np.int64)     # empty when m == LANES: keep it integer
    chosen[1] = np.concatenate([np.arange(LANES), rest])

    def make(p):
        x = np.where(u < p, 2.0, base)
        x[:, :cin] = 0.0
        for s in range(1, sites):
            x[s, chosen[s]] = 2.0
        # Site 0 stays empty on the conv's channels: the z = 0 guard.
        return f16(x)
    return make


def mock_w(rng, rows, cols):
    return f16(rng.choice(W_VALS, size=(rows, cols), p=W_PROB))


def mock_w_balanced(rng, rows, cols):
    """W whose every column sums to exactly zero, so no channel runs hot;
    chain()'s shared channels add concentration back in a controlled amount."""
    if rows % 2:
        raise ValueError(f"balanced W needs an even row count, got {rows}")
    half = rng.choice(W_VALS, size=(rows // 2, cols), p=W_PROB)
    w = np.concatenate([half, -half], axis=0)
    for c in range(cols):
        w[:, c] = w[rng.permutation(rows), c]
    return f16(w)


def bisect_p(make, rate_of, target, iters=24):
    lo, hi = 0.0, 1.0
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if rate_of(make(mid)) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


class AttentionBlockDataGen(DataGen):

    def parser(self):
        p = argparse.ArgumentParser(description='Generate data.h for sla/attention_block')
        p.add_argument('-c', '--cfg', type=pathlib.Path, required=True)
        p.add_argument('--section', type=str)
        p.add_argument('--cin', type=int, help='override cin (sweeps)')
        p.add_argument('output', type=pathlib.Path)
        return p

    # -- the whole chain, fast path for calibration -------------------------
    # Shared with the final emit, so calibration and emission cannot disagree.
    def chain(self, g, identity, theta, n_shared):
        T, N, C, heads, hd = g['T'], g['N'], g['C'], g['heads'], g['hd']
        sites, cin = g['sites'], g['cin']
        x = lif(identity.reshape(T, N * C), g['k1'], g['k2'], g['vth']).reshape(sites, C)
        xb = x[:, :cin].astype(np.float64)
        w = dict(g['w'])
        # Shared channels take W_k's column in all three branches, so they
        # spike alike in Q, K and V: without them attn_lif never fires.
        for b in ('q', 'v'):
            wb = w[b].copy()
            for i in range(n_shared):
                c = (i % heads) * hd + i // heads
                wb[:, c] = w['k'][:, c]
            w[b] = wb
        out = {'x': x, 'w': w}
        # Every channel fires from rest at the same conv value theta.
        lam16 = f16(g['vth'] / g['k2'] - g['kap16'].astype(np.float64) * theta)
        for b in ('k', 'q', 'v'):
            conv = f16(xb @ w[b].astype(np.float64))
            pre = bn(conv, g['kap16'], lam16)
            out['conv_' + b], out['bn_' + b] = conv, pre
            out[b] = lif(pre.reshape(T, N * C), g['k1'], g['k2'], g['vth']).reshape(sites, C)
        out['lam16'] = lam16
        return out

    def attn_rate(self, g, o):
        """attn_lif density via exact integer matmuls (values are small ints)."""
        T, N, C, heads, hd = g['T'], g['N'], g['C'], g['heads'], g['hd']
        rows = g['chunk_rows']
        a = np.zeros((g['sites'], C))
        for ch in range(g['n_chunks']):
            rs = slice(ch * rows, (ch + 1) * rows)
            for h in range(heads):
                cs = slice(h * hd, (h + 1) * hd)
                K = o['k'][rs, cs].astype(np.float64)
                V = o['v'][rs, cs].astype(np.float64)
                Q = o['q'][rs, cs].astype(np.float64)
                a[rs, cs] = Q @ (K.T @ V)
        s = lif(f16(a).reshape(T, N * C), g['k1'], g['k2a'], g['vth_a'])
        return np.count_nonzero(s) / s.size

    def emit_header(self, **p):
        T = int(p['timesteps'])
        Hh, Ww = int(p['height']), int(p['width'])
        N = Hh * Ww
        C = int(p['channels'])
        heads = int(p['heads'])
        cs = int(p['chunk_size'])
        cin = int(p['cin'])
        tau = float(p['tau'])
        vth = float(p['v_threshold'])
        vth_a = float(p['v_threshold_attn'])
        vreset = float(p['v_reset'])
        eps = float(p['eps'])
        workers = int(p['num_workers'])
        unroll = int(p['unroll'])
        seed = int(p['seed'])
        mode = p.get('mode', 'fp16x4')
        section = p.get('section')
        tx, tq, ta = float(p['target_x']), float(p['target_qkv']), float(p['target_attn'])

        # -- shape checks ------------------------------------------------------
        if mode not in MODES:
            raise ValueError(f"mode {mode!r}: only {list(MODES)} is implemented")
        if vreset != 0.0:
            raise NotImplementedError("only v_reset = 0.0 (hard reset) is implemented")
        if unroll != UNROLL:
            raise ValueError(f"unroll={unroll}: lif.h and bn.h hard-code {UNROLL} chains")
        if C % heads:
            raise ValueError(f"channels={C} must split into heads={heads}")
        hd = C // heads
        if T % cs:
            raise ValueError(f"timesteps={T} must split into chunk_size={cs}")
        n_chunks = T // cs
        sites = T * N
        chunk_rows = cs * N
        if sites != 2 * workers:
            raise ValueError(
                f"sites = T*N = {sites} must be 2*num_workers = {2 * workers}: "
                f"the conv and the per-site compactions give each core two sites")
        if n_chunks * heads != 2 * workers:
            raise ValueError(
                f"(chunk, head) tiles = {n_chunks * heads} must be 2*num_workers: "
                f"the tile compactions give each core two tiles")
        if C % LANES or hd % LANES:
            raise ValueError(f"channels and head_dim must be multiples of {LANES}")
        cwords, hwords = C // LANES, hd // LANES
        if cwords % ACC_WORDS:
            raise ValueError(f"C/{LANES} = {cwords} words must tile ACC_WORDS = {ACC_WORDS}")
        if cwords % (workers * unroll):
            raise ValueError(f"channel words {cwords} must tile num_workers*unroll for the BN split")
        words = N * C // LANES          # LIF neuron words per timestep
        if words % (workers * unroll):
            raise ValueError(f"LIF words {words} must tile num_workers*unroll")
        if chunk_rows % workers and hd % workers:
            raise ValueError("the products split KTV rows over workers")
        if hd % workers:
            raise ValueError(f"head_dim={hd} must split over {workers} workers (KTV rows)")
        if cin % LANES or not 0 < cin <= C:
            raise ValueError(f"cin={cin} must be a positive multiple of {LANES}, <= C")
        row_bytes = cwords * 8
        if (cin - 1) * row_bytes >= 2 ** 32:
            raise ValueError("x index byte offsets overflow uint32")

        # -- LIF coefficients, as sla/lif derives them ------------------------
        if bool(p.get('decay_input', True)):
            k1, k2 = 1.0 - 1.0 / tau, 1.0 / tau
        else:
            k1, k2 = 1.0 - 1.0 / tau, 1.0
        alpha = 1.0 / Hh
        k2a = alpha * k2
        for nm, c in (('K1', k1), ('K2', k2), ('alpha*K2', k2a), ('alpha', alpha)):
            if not is_pow2(c):
                raise ValueError(
                    f"{nm} = {c} must be a power of two: alpha is folded into "
                    f"attn_lif's K2 and that fold, like lif.h's fused vfmac, is "
                    f"exact only for powers of two")

        # -- BN: mean 0 and var = 1 - eps, so the fold lands kappa on gamma ---
        # q/k/v: kappa = 1.5 (not 1, so a dropped multiply shows), lambda by
        # calibration. proj_bn tests per-channel kappa in {1, 2}.
        mean = np.zeros(C)
        var = np.full(C, 1.0 - eps)
        gamma = np.full(C, 1.5)
        gamma_p = np.where(np.arange(C) % 2, 2.0, 1.0)
        kap, _ = _bn.fold(gamma, np.zeros(C), mean, var, eps)
        if not np.array_equal(kap, gamma):
            raise ValueError("kappa must fold to gamma exactly (var + eps must be 1.0)")
        kap16 = f16(kap)

        rng = np.random.default_rng(seed)
        make_id = mock_identity(rng, sites, C, cin, tx)
        # W for the three branches at the scaled cin, and proj at the real C.
        w = {b: mock_w_balanced(rng, cin, C) for b in ('k', 'q', 'v')}
        w_proj = mock_w(rng, C, C)
        bias = f16(rng.choice([-0.25, -0.125, 0.0, 0.125, 0.25], size=C))
        beta_p = f16(rng.choice([-0.5, -0.25, 0.0, 0.25, 0.5], size=C))

        g = dict(T=T, N=N, C=C, heads=heads, hd=hd, sites=sites, cin=cin,
                 k1=k1, k2=k2, k2a=k2a, vth=vth, vth_a=vth_a, kap16=kap16,
                 w=w, n_chunks=n_chunks, chunk_rows=chunk_rows)

        # -- calibrate: x density, then (n_shared, lambda) for q/k/v and attn -
        def x_rate(ident):
            x = lif(ident.reshape(T, N * C), k1, k2, vth)
            return np.count_nonzero(x) / x.size
        p_x = bisect_p(make_id, x_rate, tx)
        identity = make_id(p_x)

        # theta, the conv value a channel fires at from rest, on a dyadic grid
        # so every lambda is exact in fp16. The q/k/v rate falls as it rises.
        theta_grid = np.arange(0.0, 4.0, 1.0 / 32)

        def qkv_rate(o):
            return np.mean([np.count_nonzero(o[b]) / o[b].size for b in 'kqv'])

        def fit_theta(n_sh):
            lo, hi = 0, len(theta_grid) - 1
            while lo < hi:                      # first grid theta with rate <= target
                mid = (lo + hi) // 2
                if qkv_rate(self.chain(g, identity, theta_grid[mid], n_sh)) > tq:
                    lo = mid + 1
                else:
                    hi = mid
            # pick the closer of the two neighbours
            best = lo
            if lo > 0:
                r_at = qkv_rate(self.chain(g, identity, theta_grid[lo], n_sh))
                r_bf = qkv_rate(self.chain(g, identity, theta_grid[lo - 1], n_sh))
                if abs(np.log(max(r_bf, 1e-9) / tq)) < abs(np.log(max(r_at, 1e-9) / tq)):
                    best = lo - 1
            return theta_grid[best]

        # Grid neighbours are candidates too, with q/k/v within 20% of target
        # and the proj gather fitting the two KTV tiles' space.
        max_gather = (2 * hd * hwords) // cwords
        cands = []
        for n_sh in (0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96):
            if n_sh > C:
                break
            t0 = fit_theta(n_sh)
            for theta in (t0 - 1.0 / 32, t0, t0 + 1.0 / 32):
                if theta < 0:
                    continue
                o = self.chain(g, identity, theta, n_sh)
                cands.append((n_sh, theta, qkv_rate(o), self.attn_rate(g, o)))
        ok = [c for c in cands
              if c[3] > 0 and 0.8 * tq <= c[2] <= 1.25 * tq
              and round(c[3] * sites * C) <= max_gather]
        if not ok:
            raise ValueError(
                f"no calibration fires attn_lif on 1..{max_gather} channels with "
                f"q/k/v within 20% of {tq} -- move target_attn or target_qkv")
        # closest in log-space to target_attn
        ok.sort(key=lambda c: abs(np.log(c[3] / ta)))
        cands = ok[:5]
        n_sh, theta, r_qkv, r_attn = ok[0]

        o = self.chain(g, identity, theta, n_sh)
        x, w = o['x'], o['w']
        lam16 = o['lam16']

        # -- the goldens, op-for-op -----------------------------------------
        x_lists = [active(x[s, :cin]) for s in range(sites)]
        gold = {'x': x}
        for b in ('k', 'q', 'v'):
            conv = conv_seq(x_lists, w[b])
            assert_exact(f'conv_{b}', conv,
                         x[:, :cin].astype(np.float64) @ w[b].astype(np.float64))
            if not np.array_equal(conv, o['conv_' + b]):
                raise AssertionError(f"conv_{b}: sequential golden != calibration path")
            pre = bn(conv, kap16, lam16)
            assert_exact(f'bn_{b}', pre,
                         conv.astype(np.float64) * kap16.astype(np.float64)
                         + lam16.astype(np.float64))
            spk = lif(pre.reshape(T, N * C), k1, k2, vth).reshape(sites, C)
            gold['conv_' + b], gold['bn_' + b], gold[b] = conv, pre, spk
        q, k, v = gold['q'], gold['k'], gold['v']
        for b in ('x', 'k', 'q', 'v'):
            if not np.all(np.isin(gold[b], (DT(0), DT(1)))):
                raise AssertionError(f"{b}: LIF output must be exactly 0.0 or 1.0")
            if np.any(np.signbit(gold[b])):
                raise AssertionError(f"{b}: a -0.0 spike would read as nonzero bits")

        attn_pre, ktvs = attention_tiles(q, k, v, n_chunks, chunk_rows, heads, hd)
        attn = lif(attn_pre.reshape(T, N * C), k1, k2a, vth_a).reshape(sites, C)
        # The reference order: alpha on K^T V (MS_SSA_Conv), K2 unscaled.
        ref_pre = f16(alpha * attn_pre.astype(np.float64))
        ref = lif(ref_pre.reshape(T, N * C), k1, k2, vth_a).reshape(sites, C)
        if not np.array_equal(attn, ref):
            raise AssertionError("folding alpha into attn_lif's K2 changed a spike")
        gold['attn_pre'], gold['attn'] = attn_pre, attn

        a_lists = [active(attn[s]) for s in range(sites)]
        proj_conv = conv_seq(a_lists, w_proj)
        exact = np.zeros((sites, C))
        for s, cl in enumerate(a_lists):
            for c in cl:
                exact[s] += w_proj[c].astype(np.float64)
        assert_exact('proj_conv', proj_conv, exact)
        kap_p, lam_p = _bn.fold(gamma_p, beta_p.astype(np.float64), mean, var, eps,
                                bias.astype(np.float64))
        kap_p16, lam_p16 = f16(kap_p), f16(lam_p)
        if not np.array_equal(lam_p16.astype(np.float64), lam_p):
            raise AssertionError("proj lambda = beta + kappa*bias must be exact in fp16")
        proj_bn = bn(proj_conv, kap_p16, lam_p16)
        out = add16(proj_bn, identity)
        gold['proj_conv'], gold['proj_bn'], gold['out'] = proj_conv, proj_bn, out

        # -- the sparse structures the kernels must produce -----------------
        # x lists per core (2 sites each), byte offsets into W.
        x_cap = 2 * cin
        g_x_idx = np.full((workers, x_cap), 0xFFFFFFFF, dtype=np.uint32)
        g_x_ptr = np.zeros((workers, 3), dtype=np.uint32)
        for i in range(workers):
            ents = []
            for j, s in enumerate((2 * i, 2 * i + 1)):
                ents += list(x_lists[s] * row_bytes)
                g_x_ptr[i, j + 1] = len(ents)
            g_x_idx[i, :len(ents)] = ents

        # K and Q CSR per tile, idcs = d*HEAD_WORDS (KTV row word offsets).
        def tile_csr(m):
            ptrs, idcs = [], []
            for ch in range(n_chunks):
                for h in range(heads):
                    t = m[ch * chunk_rows:(ch + 1) * chunk_rows, h * hd:(h + 1) * hd]
                    ptr, ent = [0], []
                    for r in range(chunk_rows):
                        ent += list(active(t[r]) * hwords)
                        ptr.append(len(ent))
                    ptrs.append(ptr)
                    idcs.append(ent)
            cap = max(4, max(len(e) for e in idcs))
            ga = np.full((len(idcs), cap), 0xFFFFFFFF, dtype=np.uint32)
            for i, e in enumerate(idcs):
                ga[i, :len(e)] = e
            return np.array(ptrs, dtype=np.uint32), ga, cap, [len(e) for e in idcs]
        g_k_ptr, g_k_idx, kt_cap, k_nnz = tile_csr(k)
        g_q_ptr, g_q_idx, q_cap, q_nnz = tile_csr(q)

        # attn lists per core (channels), and the gathered proj index.
        per_core = [[a_lists[2 * i], a_lists[2 * i + 1]] for i in range(workers)]
        attn_cap = max(4, max(len(a) + len(b) for a, b in per_core))
        g_a_idx = np.full((workers, attn_cap), 0xFFFFFFFF, dtype=np.uint32)
        g_a_ptr = np.zeros((workers, 3), dtype=np.uint32)
        for i, (a, b) in enumerate(per_core):
            ents = list(a) + list(b)
            g_a_idx[i, :len(ents)] = ents
            g_a_ptr[i] = [0, len(a), len(ents)]
        nnz_attn = sum(len(a) for a in a_lists)
        gather_rows = max(4, nnz_attn)
        g_p_idx = np.full(gather_rows, 0xFFFFFFFF, dtype=np.uint32)
        g_p_idx[:nnz_attn] = np.arange(nnz_attn, dtype=np.uint32) * row_bytes
        g_p_ptr = np.concatenate([[0], np.cumsum([len(a) for a in a_lists])]).astype(np.uint32)

        # -- coverage: what the data exercises, re-derived from the goldens --
        if len(x_lists[0]) != 0:
            raise AssertionError("edge case lost: site 0 must have no active conv channel")
        if not np.all(x[1, :LANES] == 1):
            raise AssertionError("edge case lost: site 1's first word must fire in all lanes")
        if nnz_attn == 0:
            raise AssertionError("attn_lif is dead: proj_conv would test nothing")
        ktv_multi = sum(int((np.bincount(np.concatenate(
            [active(k[ch * chunk_rows + r, h * hd:(h + 1) * hd]) for r in range(chunk_rows)]
            + [np.zeros(0, np.int64)]), minlength=hd) >= 2).sum())
            for ch in range(n_chunks) for h in range(heads))
        q_multi = sum(int((np.diff(p) >= 2).sum()) for p in g_q_ptr)
        proj_multi = sum(len(a) >= 2 for a in a_lists)

        # -- TCDM footprint, off main.c's tcdm_t ---------------------------
        act_words = sites * cwords
        ktv_words = hd * hwords
        wbuf_words = max(cin * cwords, 2 * ktv_words, gather_rows * cwords)
        nst = len(STAGES)
        tcdm = (2 * act_words + wbuf_words + 4 * 2 * cwords
                + 2 * workers * LIF_CONST_WORDS) * 8
        tcdm += (workers * x_cap + workers * 4
                 + 2 * workers * (kt_cap + chunk_rows + 1 + q_cap + chunk_rows + 1)
                 + workers * attn_cap + workers * 4
                 + gather_rows + sites + 1
                 + nst * (workers + 1) + nst + 4 * len(CHECKS) * workers) * 4

        # -- report ----------------------------------------------------------
        dens = {b: np.count_nonzero(gold[b]) / gold[b].size for b in ('x', 'k', 'q', 'v', 'attn')}
        xin = np.count_nonzero(x[:, :cin]) / x[:, :cin].size
        print(f"shape: T={T} N={N} ({Hh}x{Ww}) C={C} heads={heads} hd={hd} "
              f"chunks={n_chunks}x{chunk_rows} rows, sites={sites}, fp16x4")
        print(f"cin (q/k/v conv reduction depth) = {cin}   <- scaled; real is {C}")
        print(f"alpha = 1/H = {alpha}, folded into attn_lif K2 = {k2a} (exact)")
        print(f"densities (target):  x_for_qkv {dens['x']:.4f} ({tx})  "
              f"[conv channels {xin:.4f}]")
        print(f"  k {dens['k']:.4f}  q {dens['q']:.4f}  v {dens['v']:.4f} ({tq})   "
              f"attn {dens['attn']:.5f} ({ta})")
        print(f"calibration: p_x={p_x:.4f}  theta_qkv={theta}  shared channels={n_sh}  (best 5 of the admissible candidates below)")
        for c in cands:
            print(f"    shared {c[0]:3d}: theta {c[1]:.4f}  qkv {c[2]:.4f}  attn {c[3]:.5f}")
        print(f"nnz: x lists {sum(len(l) for l in x_lists)} (max/site "
              f"{max(len(l) for l in x_lists)}), K tiles max {kt_cap} "
              f"(total {sum(k_nnz)}), Q tiles max {q_cap} (total {sum(q_nnz)}), "
              f"attn {nnz_attn} (max/core {attn_cap})")
        print(f"coverage: KTV rows with >= 2 adds {ktv_multi}, Q rows with >= 2 nnz "
              f"{q_multi}, proj sites with >= 2 rows {proj_multi}, "
              f"empty proj sites {sum(len(a) == 0 for a in a_lists)}")
        print(f"KTV max element {max(float(t.max()) for t in ktvs)}, "
              f"attn_pre max {float(attn_pre.max())}")
        print(f"TCDM: {tcdm / 1024:.1f} KiB of {TCDM_HEAP_SIZE / 1024:.0f} "
              f"(W buffer {wbuf_words * 8 / 1024:.1f} KiB = max(W {cin * cwords * 8 / 1024:.1f}, "
              f"KTV x2 {2 * ktv_words * 8 / 1024:.1f}, gather {gather_rows * cwords * 8 / 1024:.1f}))")
        print(f"STAT cin={cin} dens_x={dens['x']:.6f} dens_k={dens['k']:.6f} "
              f"dens_q={dens['q']:.6f} dens_v={dens['v']:.6f} dens_attn={dens['attn']:.6f} "
              f"nnz_x={sum(len(l) for l in x_lists)} nnz_k={sum(k_nnz)} "
              f"nnz_q={sum(q_nnz)} nnz_attn={nnz_attn} tcdm_kib={tcdm / 1024:.2f}")
        # After the report, so a config that does not fit says why.
        validate_tcdm_footprint(tcdm, silent=True)

        # -- emit ------------------------------------------------------------
        def lif_consts(k2v, vthv):
            row = [packed_const(1.0), packed_const(0.0), packed_const(k1),
                   packed_const(k2v), packed_const(vthv)]
            return np.array([row] * workers, dtype=np.uint64)

        def kl(kap_, lam_):
            groups = cwords // unroll
            return pack(np.concatenate([np.asarray(kap_, DT).reshape(groups, unroll, LANES),
                                        np.asarray(lam_, DT).reshape(groups, unroll, LANES)],
                                       axis=1))

        hh = emit_license() + "\n"
        hh += "// sla/attention_block: the whole STAtten MS_SSA_Conv, fp16x4,\n"
        hh += "// channels-last [t][n][c]. Goldens op-for-op in fp16.\n"
        hh += f"// densities: x {dens['x']:.4f} k {dens['k']:.4f} q {dens['q']:.4f} "
        hh += f"v {dens['v']:.4f} attn {dens['attn']:.5f}\n\n"
        defs = [
            ('TIMESTEPS', T), ('N_TOKENS', N), ('CHANNELS', C), ('HEADS', heads),
            ('HEAD_DIM', hd), ('CHUNK_SIZE', cs), ('N_CHUNKS', n_chunks),
            ('CHUNK_ROWS', chunk_rows), ('SITES', sites), ('LANES', LANES),
            ('SIMD_COLS', LANES), ('CIN', cin),
            ('NEURONS', N * C), ('WORDS', words), ('ACT_WORDS', act_words),
            ('CWORDS', cwords), ('CWORDS_PER_CORE', cwords // workers),
            ('BLOCKS_PER_CORE', cwords // workers * sites // unroll),
            ('KL_WORDS', 2 * cwords), ('HEAD_WORDS', hwords),
            ('KTV_WORDS', ktv_words), ('ATTN_TILES', n_chunks * heads),
            ('COUT', C), ('COUT_WORDS', cwords), ('ACC_WORDS', ACC_WORDS),
            ('NTILES', cwords // ACC_WORDS), ('ROW_BYTES', row_bytes),
            ('W_WORDS', cin * cwords), ('W_PROJ_WORDS', C * cwords),
            ('WBUF_WORDS', wbuf_words),
            ('X_CAP', x_cap), ('KT_CAP', kt_cap), ('Q_CAP', q_cap),
            ('ATTN_CAP', attn_cap), ('GATHER_ROWS', gather_rows),
            ('NNZ_ATTN', nnz_attn),
            ('NUM_WORKERS', workers), ('UNROLL', unroll),
            ('LIF_CONST_WORDS', LIF_CONST_WORDS), ('NSTAGES', len(STAGES)),
            ('NCHECKS', len(CHECKS)),
        ]
        for nm, val in defs:
            hh += f"#define {nm:<16s} {val}\n"
        hh += "#define LANE_T           __fp16\n"
        # lif.h's non-packed kernels splat these; the packed ones main.c binds
        # read the per-core tables below instead (two thresholds in one binary).
        hh += f"#define LIF_K1           {k1:.17g}\n"
        hh += f"#define LIF_K2           {k2:.17g}\n"
        hh += f"#define LIF_VTH          {vth:.17g}\n\n"

        hh += "// Stage ids, in execution order (datagen.py STAGES).\n"
        for i, s in enumerate(STAGES):
            hh += f"#define ST_{s[0].upper():<14s} {i}\n"
        hh += "\n// Checked tensors (datagen.py CHECKS).\n"
        for i, c in enumerate(CHECKS):
            hh += f"#define CK_{c.upper():<14s} {i}\n"
        hh += "\n// Lane width: `mode` in params.json. main.c binds KTYPE_* from it.\n"
        for i, nm in enumerate(MODE_IDS):
            hh += f"#define {nm:<24s} {i}\n"
        hh += f"#define AB_MODE                  {MODES[mode]}\n\n"

        arrays = [
            ('uint64_t', 'l3_identity', pack(identity)),
            ('uint64_t', 'l3_w_k', pack(w['k'])),
            ('uint64_t', 'l3_w_q', pack(w['q'])),
            ('uint64_t', 'l3_w_v', pack(w['v'])),
            ('uint64_t', 'l3_w_proj', pack(w_proj)),
            ('uint64_t', 'l3_kl', np.concatenate([kl(kap16, lam16)] * 3
                                                 + [kl(kap_p16, lam_p16)])),
            ('uint64_t', 'l3_lif_consts', np.concatenate(
                [lif_consts(k2, vth).reshape(-1), lif_consts(k2a, vth_a).reshape(-1)])),
        ]
        for c in CHECKS:
            arrays.append(('uint64_t', 'golden_' + c, pack(gold[c])))
        arrays += [
            ('uint64_t', 'golden_ktv_last', np.concatenate([pack(ktvs[-2]), pack(ktvs[-1])])),
            ('uint32_t', 'golden_x_idx', g_x_idx.reshape(-1)),
            ('uint32_t', 'golden_x_ptr', g_x_ptr.reshape(-1)),
            ('uint32_t', 'golden_k_idx', g_k_idx.reshape(-1)),
            ('uint32_t', 'golden_k_ptr', g_k_ptr.reshape(-1)),
            ('uint32_t', 'golden_q_idx', g_q_idx.reshape(-1)),
            ('uint32_t', 'golden_q_ptr', g_q_ptr.reshape(-1)),
            ('uint32_t', 'golden_a_idx', g_a_idx.reshape(-1)),
            ('uint32_t', 'golden_a_ptr', g_a_ptr.reshape(-1)),
            ('uint32_t', 'golden_p_idx', g_p_idx),
            ('uint32_t', 'golden_p_ptr', g_p_ptr),
        ]
        for ctype, name, arr in arrays:
            if ctype == 'uint64_t':
                hh += u64_definition(name, arr, section) + "\n\n"
            else:
                hh += format_array_definition(ctype, name, np.asarray(arr),
                                              section=section) + "\n\n"
        return hh

    def main(self):
        args = self.parser().parse_args()
        with args.cfg.open() as f:
            param = json5.loads(f.read())
        if args.section is not None:
            param['section'] = args.section
        if args.cin is not None:
            param['cin'] = args.cin
        with open(args.output, 'w') as f:
            f.write(self.emit_header(**param))
        print(f"\nWrote {args.output}  ({args.output.stat().st_size} bytes)")


if __name__ == '__main__':
    AttentionBlockDataGen().main()
