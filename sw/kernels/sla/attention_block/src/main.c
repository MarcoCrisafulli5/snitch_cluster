// Copyright 2026 ETH Zurich and University of Bologna.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// The whole STAtten MS_SSA_Conv forward on one cluster, every stage timed.
//
//   x   = shortcut_lif(identity)                          lif.h, in place
//   K   = k_lif(k_bn(k_conv(x)))  -> CSR per tile          ab_conv, bn.h, lif.h
//   Q   = q_lif(q_bn(q_conv(x)))  -> CSR per tile
//   V   = v_lif(v_bn(v_conv(x)))     stays dense
//   A   = Q (K^T V)   per (chunk, head), alpha in attn_lif  ab_ktv, ab_qktv
//   a   = attn_lif(A)                                     lif.h, in place
//   out = proj_bn(proj_conv(a)) + identity                gather, ab_conv, bn.h
//
// Every activation is channels-last [SITES][C], so every join between stages
// is a reinterpretation of one buffer. K and Q leave as CSRs, V stays dense.
//
// Timing, per stage (STAGES in datagen.py):
//   cyc[stage][core]  kernel-only window, timer + FPU fence around the call(s)
//   wide[stage]       barrier to barrier on core 0
//
// Every stage's output is copied to L3 outside every window and checked
// bit for bit after the pipeline, so a wrong stage is named.

#include "snrt.h"
#include "stddef.h"
#include "runtime.h"
#include "dma.h"
#include "data.h"
#include "lif.h"            // sla/lif/src, unmodified
#include "bn.h"             // sla/bn/src,  unmodified
#include "attention_block.h"

// Every LIF binds the packed kernel: per-core constant tables give the two
// thresholds (1.0, and 0.5 for attn_lif with alpha folded into K2).
#if AB_MODE == AB_MODE_FP16X4
    #define KTYPE_LIF   lif_update_packed_fp16x4
    #define KTYPE_BN    bn_apply_fp16x4
    #define KTYPE_CMP   ab_compact_fp16x4
    #define KTYPE_CONV  ab_conv_fp16x4
    #define KTYPE_KTV   ab_ktv_fp16x4
    #define KTYPE_QKTV  ab_qktv_fp16x4
    #define KTYPE_ADD   ab_add_fp16x4
    #define MODE_NAME   "fp16x4"
#else
    #error "AB_MODE is not one of the values data.h defines -- check `mode` in data/params.json"
#endif

#define DMA_CORE   NUM_WORKERS
#define NCORES     (NUM_WORKERS + 1)
// LIF neuron words per core (every LIF is [TIMESTEPS][WORDS]) and residual
// words per core.
#define LIF_WPC    (WORDS / NUM_WORKERS)
#define ADD_WPC    (ACT_WORDS / NUM_WORKERS)
// KTV rows each core owns, as word offsets into one tile's KTV.
#define KTV_RPC    (HEAD_DIM / NUM_WORKERS)

static_assert(sizeof(__fp16) * LANES == sizeof(double), "4 fp16 lanes per word");
static_assert(SITES == 2 * NUM_WORKERS, "two sites per core: conv and site compactions");
static_assert(ATTN_TILES == 2 * NUM_WORKERS, "two (chunk, head) tiles per core");
static_assert(CHUNK_ROWS == NUM_WORKERS, "one Q(K^T V) row per core per tile");
static_assert(HEAD_DIM % NUM_WORKERS == 0, "KTV rows split evenly");
static_assert(ACT_WORDS == SITES * CWORDS, "activations are [SITES][C]");
static_assert(ACT_WORDS == TIMESTEPS * WORDS,
              "[SITES][C] and the LIF's [T][N*C] must be the same bytes");
static_assert(WORDS % (NUM_WORKERS * UNROLL) == 0, "LIF split in whole blocks");
static_assert(CWORDS_PER_CORE * NUM_WORKERS == CWORDS, "BN channel split exact");
static_assert(BLOCKS_PER_CORE * UNROLL == CWORDS_PER_CORE * SITES, "BN frep count");
static_assert(NTILES * ACC_WORDS == COUT_WORDS, "conv tiles cover cout");
static_assert(ROW_BYTES == COUT_WORDS * 8, "idx holds byte offsets of W rows");
static_assert(CIN % LANES == 0, "the x compaction reads whole words");
static_assert(WBUF_WORDS >= W_WORDS && WBUF_WORDS >= 2 * KTV_WORDS &&
              WBUF_WORDS >= GATHER_ROWS * CWORDS, "wbuf holds every role");
static_assert(KTV_WORDS == HEAD_DIM * HEAD_WORDS, "KTV is [hd][hd]");

// ---------------------------------------------------------------------------
//  L3: the check copies, the output, the reduced timers, the error counts
// ---------------------------------------------------------------------------
uint64_t __attribute__((section(".data"))) chk[NCHECKS][ACT_WORDS];
uint64_t __attribute__((section(".data"))) chk_ktv[2 * KTV_WORDS];

uint32_t __attribute__((section(".data"))) cyc_max[NSTAGES];
uint32_t __attribute__((section(".data"))) cyc_min[NSTAGES];
uint32_t __attribute__((section(".data"))) cyc_w0[NSTAGES];
uint32_t __attribute__((section(".data"))) cyc_wide[NSTAGES];
uint32_t __attribute__((section(".data"))) cyc_busy[NSTAGES];
uint32_t __attribute__((section(".data"))) cyc_sum_max, cyc_sum_wide;

// Mismatched 64-bit words per checked tensor, and per small structure.
uint32_t __attribute__((section(".data"))) err_act[NCHECKS];
uint32_t __attribute__((section(".data")))
    err_ktv, err_x_csr, err_k_csr, err_q_csr, err_a_csr, err_p_csr, err_cap;

// The goldens, in CHECKS order (datagen.py).
static const uint64_t * const golden_act[NCHECKS] = {
    golden_x, golden_conv_k, golden_bn_k, golden_k, golden_conv_q, golden_bn_q,
    golden_q, golden_conv_v, golden_bn_v, golden_v, golden_attn_pre,
    golden_attn, golden_proj_conv, golden_proj_bn, golden_out,
};

// ---------------------------------------------------------------------------
//  TCDM
// ---------------------------------------------------------------------------
typedef struct {
    // identity -> x spikes -> (free) -> Q(K^T V) -> attn spikes -> identity -> out
    double   act_x[ACT_WORDS];
    // k conv/BN/spikes -> q -> v (kept: K^T V reads it) -> proj conv/BN
    double   act_p[ACT_WORDS];
    // one conv's W at the scaled cin / two KTV tiles / the gathered proj rows
    double   wbuf[WBUF_WORDS];
    // kappa/lambda for k, q, v, proj, each in bn.h's interleaved pop order
    double   kl[4][KL_WORDS];
    // packed LIF constants, replicated per core: [0] vth 1.0, [1] attn_lif
    double   lif_k[2][NUM_WORKERS][LIF_CONST_WORDS];
    uint32_t x_idx[NUM_WORKERS][X_CAP];
    uint32_t x_ptr[NUM_WORKERS][4];
    uint32_t k_idx[ATTN_TILES][KT_CAP];
    uint32_t k_ptr[ATTN_TILES][CHUNK_ROWS + 1];
    uint32_t q_idx[ATTN_TILES][Q_CAP];
    uint32_t q_ptr[ATTN_TILES][CHUNK_ROWS + 1];
    uint32_t a_idx[NUM_WORKERS][ATTN_CAP];
    uint32_t a_ptr[NUM_WORKERS][4];
    uint32_t p_idx[GATHER_ROWS];
    uint32_t p_ptr[SITES + 1];
    uint32_t cap_over[NCORES];
    uint32_t cyc[NSTAGES][NCORES];
    uint32_t wide[NSTAGES];
    uint32_t t_open;
    uint32_t err[NCHECKS + 1][NUM_WORKERS];
} tcdm_t;

tcdm_t __tcdm __attribute__((section(".tcdm")));

static_assert(sizeof(tcdm_t) <= 112 * 1024, "TCDM heap overflow (112 KiB usable)");

// ---------------------------------------------------------------------------
//  Timing and check-copy helpers
// ---------------------------------------------------------------------------
// t_open is in TCDM: an L3 load would sit inside the window.

static inline void stage_open(uint32_t const core) {
    snrt_cluster_hw_barrier();
    if (core == 0) __tcdm.t_open = __rt_get_timer();
}

static inline void stage_close(uint32_t const core, uint32_t const st) {
    snrt_cluster_hw_barrier();
    if (core == 0) __tcdm.wide[st] = __rt_get_timer() - __tcdm.t_open;
}

static inline uint32_t tic(void) { return __rt_get_timer(); }

// Kernel-only window: the fence makes it completion, not issue, time.
static inline void toc(uint32_t const st, uint32_t const core, uint32_t const t0) {
    __rt_fpu_fence_full();
    __tcdm.cyc[st][core] += __rt_get_timer() - t0;
}

// Copy a stage's output to L3 for the check, outside every window.
static inline void check_copy(uint32_t const core, uint32_t const ck,
                              const double * const src) {
    if (core != DMA_CORE) return;
    snrt_dma_start_1d(chk[ck], (void *)src, ACT_WORDS * sizeof(double));
    snrt_dma_wait_all();
}

static inline void dma_in(void *dst, const void *src, uint32_t bytes) {
    snrt_dma_start_1d(dst, (void *)src, bytes);
}

// ---------------------------------------------------------------------------
//  One q/k/v branch: W in, conv, BN, LIF -- the three share everything else
// ---------------------------------------------------------------------------
static void branch(uint32_t const core, const uint64_t * const w_l3,
                   uint32_t const st_dma, uint32_t const st_conv,
                   uint32_t const st_bn, uint32_t const st_lif,
                   uint32_t const kl_i, uint32_t const ck_conv) {
    uint32_t t0;

    // -- W in -------------------------------------------------------------
    stage_open(core);
    if (core == DMA_CORE) {
        t0 = tic();
        dma_in(__tcdm.wbuf, w_l3, W_WORDS * sizeof(double));
        snrt_dma_wait_all();
        __tcdm.cyc[st_dma][core] = __rt_get_timer() - t0;
    }
    stage_close(core, st_dma);

    // -- conv, 2 sites per core, against this core's own channel lists -----
    stage_open(core);
    if (core < NUM_WORKERS) {
        t0 = tic();
        KTYPE_CONV(__tcdm.wbuf, __tcdm.x_idx[core], __tcdm.x_ptr[core],
                   __tcdm.act_p + 2 * core * COUT_WORDS, 2);
        toc(st_conv, core, t0);
    }
    stage_close(core, st_conv);
    check_copy(core, ck_conv, __tcdm.act_p);

    // -- BN in place, split over channels (bn.h) ----------------------------
    stage_open(core);
    if (core < NUM_WORKERS) {
        uint32_t const off = core * CWORDS_PER_CORE;
        t0 = tic();
        KTYPE_BN(__tcdm.act_p + off, __tcdm.act_p + off,
                 __tcdm.kl[kl_i] + 2 * off, BLOCKS_PER_CORE);
        toc(st_bn, core, t0);
    }
    stage_close(core, st_bn);
    check_copy(core, ck_conv + 1, __tcdm.act_p);

    // -- LIF in place, split over neuron words ------------------------------
    stage_open(core);
    if (core < NUM_WORKERS) {
        double * const p = __tcdm.act_p + core * LIF_WPC;
        t0 = tic();
        KTYPE_LIF(p, p, LIF_WPC, __tcdm.lif_k[0][core]);
        toc(st_lif, core, t0);
    }
    stage_close(core, st_lif);
    check_copy(core, ck_conv + 2, __tcdm.act_p);
}

// A (chunk, head) tile's base in a [SITES][CWORDS] buffer.
static inline double *tile_base(double * const buf, uint32_t const tile) {
    uint32_t const ch = tile / HEADS, h = tile % HEADS;
    return buf + ch * CHUNK_ROWS * CWORDS + h * HEAD_WORDS;
}

// The two tiles a core compacts, K or Q.
static void compact_tiles(uint32_t const core, uint32_t const st,
                          uint32_t * const idx, uint32_t const cap,
                          uint32_t (* const ptr)[CHUNK_ROWS + 1]) {
    stage_open(core);
    if (core < NUM_WORKERS) {
        uint32_t const t0 = tic();
        for (uint32_t j = 0; j < 2; ++j) {
            uint32_t const tile = 2 * core + j;
            uint32_t const n = KTYPE_CMP(tile_base(__tcdm.act_p, tile), CHUNK_ROWS,
                                         CWORDS, HEAD_WORDS, HEAD_WORDS,
                                         idx + tile * cap, ptr[tile], cap);
            if (n > cap) __tcdm.cap_over[core] = 1;
        }
        toc(st, core, t0);
    }
    stage_close(core, st);
}

// Mismatched 64-bit words between two TCDM word arrays.
static uint32_t cmp_words(const double * const a, const double * const b,
                          uint32_t const words) {
    const volatile uint32_t * const x = (const volatile uint32_t *)a;
    const volatile uint32_t * const y = (const volatile uint32_t *)b;
    uint32_t e = 0;
    for (uint32_t i = 0; i < words; ++i)
        e += (x[2 * i] != y[2 * i]) | (x[2 * i + 1] != y[2 * i + 1]);
    return e;
}

// Mismatches between a TCDM uint32 array and its L3 golden.
static uint32_t cmp_u32(const uint32_t * const a, const uint32_t * const g,
                        uint32_t const n) {
    uint32_t e = 0;
    for (uint32_t i = 0; i < n; ++i) e += a[i] != g[i];
    return e;
}

int main() {
    uint32_t const core = snrt_cluster_core_idx();
    uint32_t t0;

    if (core == 0) {
        for (uint32_t s = 0; s < NSTAGES; ++s) {
            __tcdm.wide[s] = 0;
            for (uint32_t c = 0; c < NCORES; ++c) __tcdm.cyc[s][c] = 0;
        }
        for (uint32_t c = 0; c < NCORES; ++c) __tcdm.cap_over[c] = 0;
    }

    // ======================================================================
    //  The pipeline
    // ======================================================================

    // -- dma_in: identity, LIF constants, all four kappa/lambda tables ------
    stage_open(core);
    if (core == DMA_CORE) {
        t0 = tic();
        dma_in(__tcdm.act_x, l3_identity, ACT_WORDS * sizeof(double));
        dma_in(__tcdm.lif_k, l3_lif_consts, sizeof(__tcdm.lif_k));
        dma_in(__tcdm.kl, l3_kl, sizeof(__tcdm.kl));
        snrt_dma_wait_all();
        __tcdm.cyc[ST_DMA_IN][core] = __rt_get_timer() - t0;
    }
    stage_close(core, ST_DMA_IN);

    // -- shortcut_lif, in place: identity -> x_for_qkv ----------------------
    stage_open(core);
    if (core < NUM_WORKERS) {
        double * const p = __tcdm.act_x + core * LIF_WPC;
        t0 = tic();
        KTYPE_LIF(p, p, LIF_WPC, __tcdm.lif_k[0][core]);
        toc(ST_LIF_SC, core, t0);
    }
    stage_close(core, ST_LIF_SC);
    check_copy(core, CK_X, __tcdm.act_x);

    // -- x_for_qkv -> each core's two sites' channel lists ------------------
    // Decoded once; all three convs run against it (q/k/v share an input).
    stage_open(core);
    if (core < NUM_WORKERS) {
        t0 = tic();
        uint32_t const n = KTYPE_CMP(__tcdm.act_x + 2 * core * CWORDS, 2, CWORDS,
                                     CIN / LANES, ROW_BYTES, __tcdm.x_idx[core],
                                     __tcdm.x_ptr[core], X_CAP);
        if (n > X_CAP) __tcdm.cap_over[core] = 1;
        toc(ST_CMP_X, core, t0);
    }
    stage_close(core, ST_CMP_X);

    // -- K, then Q (both leave as CSRs), then V (stays dense) ---------------
    branch(core, l3_w_k, ST_DMA_WK, ST_CONV_K, ST_BN_K, ST_LIF_K, 0, CK_CONV_K);
    compact_tiles(core, ST_CMP_K, &__tcdm.k_idx[0][0], KT_CAP, __tcdm.k_ptr);
    branch(core, l3_w_q, ST_DMA_WQ, ST_CONV_Q, ST_BN_Q, ST_LIF_Q, 1, CK_CONV_Q);
    compact_tiles(core, ST_CMP_Q, &__tcdm.q_idx[0][0], Q_CAP, __tcdm.q_ptr);
    branch(core, l3_w_v, ST_DMA_WV, ST_CONV_V, ST_BN_V, ST_LIF_V, 2, CK_CONV_V);

    // -- K^T V and Q (K^T V), tile by tile -----------------------------------
    // KTV double-buffers in wbuf, so one barrier per tile.
    stage_open(core);
    for (uint32_t tile = 0; tile < ATTN_TILES; ++tile) {
        double * const ktv = __tcdm.wbuf + (tile & 1) * KTV_WORDS;
        if (core < NUM_WORKERS) {
            t0 = tic();
            KTYPE_KTV(tile_base(__tcdm.act_p, tile), __tcdm.k_ptr[tile],
                      __tcdm.k_idx[tile], core * KTV_RPC * HEAD_WORDS,
                      (core + 1) * KTV_RPC * HEAD_WORDS, ktv);
            toc(ST_KTV, core, t0);
        }
        snrt_cluster_hw_barrier();
        if (core < NUM_WORKERS) {
            t0 = tic();
            KTYPE_QKTV(ktv, __tcdm.q_ptr[tile], __tcdm.q_idx[tile], core,
                       tile_base(__tcdm.act_x, tile) + core * CWORDS);
            toc(ST_QKTV, core, t0);
        }
    }
    stage_close(core, ST_KTV);     // wide[ST_QKTV] stays 0: one loop, one window
    check_copy(core, CK_ATTN_PRE, __tcdm.act_x);
    if (core == DMA_CORE) {        // the last two tiles' K^T V, before wbuf is reused
        snrt_dma_start_1d(chk_ktv, __tcdm.wbuf, 2 * KTV_WORDS * sizeof(double));
        snrt_dma_wait_all();
    }

    // -- attn_lif, in place; alpha rides in its K2 ---------------------------
    stage_open(core);
    if (core < NUM_WORKERS) {
        double * const p = __tcdm.act_x + core * LIF_WPC;
        t0 = tic();
        KTYPE_LIF(p, p, LIF_WPC, __tcdm.lif_k[1][core]);
        toc(ST_LIF_ATTN, core, t0);
    }
    stage_close(core, ST_LIF_ATTN);
    check_copy(core, CK_ATTN, __tcdm.act_x);

    // -- attn spikes -> each core's two sites' channel lists -----------------
    stage_open(core);
    if (core < NUM_WORKERS) {
        t0 = tic();
        uint32_t const n = KTYPE_CMP(__tcdm.act_x + 2 * core * CWORDS, 2, CWORDS,
                                     CWORDS, 1, __tcdm.a_idx[core],
                                     __tcdm.a_ptr[core], ATTN_CAP);
        if (n > ATTN_CAP) __tcdm.cap_over[core] = 1;
        toc(ST_CMP_ATTN, core, t0);
    }
    stage_close(core, ST_CMP_ATTN);

    // -- proj_conv's gather: the DMA core fetches only the active W rows ----
    // Slot j gets the j-th active row in site order, so the conv needs no remap.
    stage_open(core);
    if (core == DMA_CORE) {
        t0 = tic();
        uint32_t j = 0;
        __tcdm.p_ptr[0] = 0;
        for (uint32_t c = 0; c < NUM_WORKERS; ++c) {
            for (uint32_t s = 0; s < 2; ++s) {
                for (uint32_t e = __tcdm.a_ptr[c][s]; e < __tcdm.a_ptr[c][s + 1]; ++e) {
                    if (j < GATHER_ROWS && e < ATTN_CAP) {
                        uint32_t const ch = __tcdm.a_idx[c][e];
                        dma_in(__tcdm.wbuf + j * CWORDS, l3_w_proj + ch * CWORDS, ROW_BYTES);
                        __tcdm.p_idx[j] = j * ROW_BYTES;
                    }
                    ++j;
                }
                __tcdm.p_ptr[2 * c + s + 1] = j;
            }
        }
        if (j > GATHER_ROWS) __tcdm.cap_over[core] = 1;
        snrt_dma_wait_all();
        __tcdm.cyc[ST_DMA_GATHER][core] = __rt_get_timer() - t0;
    }
    stage_close(core, ST_DMA_GATHER);

    // -- proj_conv over the gathered rows ------------------------------------
    stage_open(core);
    if (core < NUM_WORKERS && !__tcdm.cap_over[DMA_CORE]) {
        t0 = tic();
        KTYPE_CONV(__tcdm.wbuf, __tcdm.p_idx, __tcdm.p_ptr + 2 * core,
                   __tcdm.act_p + 2 * core * COUT_WORDS, 2);
        toc(ST_CONV_PROJ, core, t0);
    }
    stage_close(core, ST_CONV_PROJ);
    check_copy(core, CK_PROJ_CONV, __tcdm.act_p);

    // -- proj_bn, bias folded into lambda ------------------------------------
    stage_open(core);
    if (core < NUM_WORKERS) {
        uint32_t const off = core * CWORDS_PER_CORE;
        t0 = tic();
        KTYPE_BN(__tcdm.act_p + off, __tcdm.act_p + off,
                 __tcdm.kl[3] + 2 * off, BLOCKS_PER_CORE);
        toc(ST_BN_PROJ, core, t0);
    }
    stage_close(core, ST_BN_PROJ);
    check_copy(core, CK_PROJ_BN, __tcdm.act_p);

    // -- identity back in -----------------------------------------------------
    stage_open(core);
    if (core == DMA_CORE) {
        t0 = tic();
        dma_in(__tcdm.act_x, l3_identity, ACT_WORDS * sizeof(double));
        snrt_dma_wait_all();
        __tcdm.cyc[ST_DMA_ID][core] = __rt_get_timer() - t0;
    }
    stage_close(core, ST_DMA_ID);

    // -- the residual: out = proj_bn + identity, into act_x -----------------
    stage_open(core);
    if (core < NUM_WORKERS) {
        uint32_t const off = core * ADD_WPC;
        t0 = tic();
        KTYPE_ADD(__tcdm.act_p + off, __tcdm.act_x + off, __tcdm.act_x + off, ADD_WPC);
        toc(ST_RESIDUAL, core, t0);
    }
    stage_close(core, ST_RESIDUAL);

    // -- the block's output out ---------------------------------------------
    stage_open(core);
    if (core == DMA_CORE) {
        t0 = tic();
        snrt_dma_start_1d(chk[CK_OUT], __tcdm.act_x, ACT_WORDS * sizeof(double));
        snrt_dma_wait_all();
        __tcdm.cyc[ST_DMA_OUT][core] = __rt_get_timer() - t0;
    }
    stage_close(core, ST_DMA_OUT);

    // ======================================================================
    //  Reduce the timers (core 0), then verify every stage
    // ======================================================================
    if (core == 0) {
        uint32_t smax = 0, swide = 0;
        for (uint32_t s = 0; s < NSTAGES; ++s) {
            uint32_t mx = 0, mn = 0xFFFFFFFFu, busy = 0;
            for (uint32_t c = 0; c < NCORES; ++c) {
                uint32_t const v = __tcdm.cyc[s][c];
                if (!v) continue;
                if (v > mx) mx = v;
                if (v < mn) mn = v;
                ++busy;
            }
            cyc_max[s] = mx;
            cyc_min[s] = busy ? mn : 0;
            cyc_w0[s] = __tcdm.cyc[s][0];
            cyc_wide[s] = __tcdm.wide[s];
            cyc_busy[s] = busy;
            smax += mx;
            swide += __tcdm.wide[s];
        }
        cyc_sum_max = smax;
        cyc_sum_wide = swide;
    }

    // -- the big tensors: stage check copy + golden into TCDM, compare 8 ways
    // Everything is in L3 now, so the two activation buffers are free.
    for (uint32_t ck = 0; ck < NCHECKS + 2; ++ck) {
        uint32_t const words = ck < NCHECKS ? ACT_WORDS : KTV_WORDS;
        if (core == DMA_CORE) {
            if (ck < NCHECKS) {
                dma_in(__tcdm.act_x, chk[ck], words * sizeof(double));
                dma_in(__tcdm.act_p, golden_act[ck], words * sizeof(double));
            } else {
                uint32_t const t = ck - NCHECKS;
                dma_in(__tcdm.wbuf, chk_ktv + t * KTV_WORDS, words * sizeof(double));
                dma_in(__tcdm.wbuf + KTV_WORDS, golden_ktv_last + t * KTV_WORDS,
                       words * sizeof(double));
            }
            snrt_dma_wait_all();
        }
        snrt_cluster_hw_barrier();
        if (core < NUM_WORKERS) {
            uint32_t const wpc = words / NUM_WORKERS;
            const double * const a = ck < NCHECKS ? __tcdm.act_x : __tcdm.wbuf;
            const double * const b = ck < NCHECKS ? __tcdm.act_p : __tcdm.wbuf + KTV_WORDS;
            uint32_t const e = cmp_words(a + core * wpc, b + core * wpc, wpc);
            if (ck < NCHECKS) __tcdm.err[ck][core] = e;
            else if (ck == NCHECKS) __tcdm.err[NCHECKS][core] = e;
            else __tcdm.err[NCHECKS][core] += e;
        }
        snrt_cluster_hw_barrier();
    }

    if (core != 0) return 0;

    // -- reduce, and the small structures, still in TCDM -----------------
    uint32_t errs = 0;
    for (uint32_t ck = 0; ck < NCHECKS; ++ck) {
        uint32_t e = 0;
        for (uint32_t c = 0; c < NUM_WORKERS; ++c) e += __tcdm.err[ck][c];
        err_act[ck] = e;
        errs += e;
    }
    for (uint32_t c = 0; c < NUM_WORKERS; ++c) err_ktv += __tcdm.err[NCHECKS][c];

    // The CSRs and lists: pointers in full, indices up to each count.
    for (uint32_t c = 0; c < NUM_WORKERS; ++c) {
        err_x_csr += cmp_u32(__tcdm.x_ptr[c], golden_x_ptr + 3 * c, 3);
        err_x_csr += cmp_u32(__tcdm.x_idx[c], golden_x_idx + X_CAP * c,
                             golden_x_ptr[3 * c + 2]);
        err_a_csr += cmp_u32(__tcdm.a_ptr[c], golden_a_ptr + 3 * c, 3);
        err_a_csr += cmp_u32(__tcdm.a_idx[c], golden_a_idx + ATTN_CAP * c,
                             golden_a_ptr[3 * c + 2]);
    }
    for (uint32_t t = 0; t < ATTN_TILES; ++t) {
        uint32_t const kp = CHUNK_ROWS + 1;
        err_k_csr += cmp_u32(__tcdm.k_ptr[t], golden_k_ptr + kp * t, kp);
        err_k_csr += cmp_u32(__tcdm.k_idx[t], golden_k_idx + KT_CAP * t,
                             golden_k_ptr[kp * t + CHUNK_ROWS]);
        err_q_csr += cmp_u32(__tcdm.q_ptr[t], golden_q_ptr + kp * t, kp);
        err_q_csr += cmp_u32(__tcdm.q_idx[t], golden_q_idx + Q_CAP * t,
                             golden_q_ptr[kp * t + CHUNK_ROWS]);
    }
    err_p_csr += cmp_u32(__tcdm.p_ptr, golden_p_ptr, SITES + 1);
    err_p_csr += cmp_u32(__tcdm.p_idx, golden_p_idx, NNZ_ATTN);
    for (uint32_t c = 0; c < NCORES; ++c) err_cap += __tcdm.cap_over[c];

    errs += err_ktv + err_x_csr + err_k_csr + err_q_csr + err_a_csr + err_p_csr
          + err_cap;

    // Clamped: the exit code truncates to 8 bits.
    return errs > 255u ? 255u : errs;
}
