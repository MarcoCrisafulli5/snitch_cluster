// Copyright 2026 ETH Zurich and University of Bologna.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Reshape/permute kernels: the four shape ops the STAtten pipeline needs, each
// written as the PyTorch expression it ports and each verified at atol = 0.
//
//   chunk    x.view(nc,cs,B,h,N,d).permute(0,2,3,1,4,5).reshape(nc,B,h,cs*N,d)
//   bridge   x.transpose(4,3).reshape(T,B,C,N)          -> what sla/lif reads
//   bvals    v.reshape(seq,hd//L,L).permute(1,0,2)      -> what sla/snn reads
//   csr      k.transpose(-2,-1).to_sparse_csr()         -> a_vals/a_idcs/a_ptrs
//
// Before any of them runs, sla_view_selftest() checks that the view descriptor
// reproduces SSR configurations that are already known to work -- lif.h's 3D
// stream, lif_csr.h's 2D stream and dnn/transpose's write stream -- register
// for register. Stride errors fail silently on this hardware (no fault, no
// crash, just wrong data), so an abstraction that generates SSR configs has to
// prove itself against configs that predate it.

#include "snrt.h"
#include "stddef.h"
#include "runtime.h"
#include "dma.h"
#include "data.h"
#include "sla_view.h"
#include "reshape.h"

#define DMA_CORE NUM_WORKERS

#if LANES == 1
typedef double lane_t;
#elif LANES == 2
typedef float lane_t;
#elif LANES == 4
typedef __fp16 lane_t;
#else
#error "LANES must be 1, 2 or 4 -- check lanes in data/params.json"
#endif

static_assert(sizeof(lane_t) * LANES == sizeof(double),
              "LANES lanes of lane_t must exactly fill one 64-bit word");

#define CSR_MAX_NNZ (CSR_ROWS * CSR_COLS)

// Longest stream the selftest replays (lif.h's, at TIMESTEPS x WORDS = 4 x 96).
#define SELFTEST_WORDS 384

// Outputs, in L3 so verify.py can read them back.
double   __attribute__((section(".data"))) res_chunk[X_LEN];
double   __attribute__((section(".data"))) res_bridge[X_LEN];
lane_t   __attribute__((section(".data"))) res_bvals[BVALS_LEN];
double   __attribute__((section(".data"))) res_a_vals[CSR_MAX_NNZ];
uint16_t __attribute__((section(".data"))) res_a_idcs[CSR_MAX_NNZ];
uint32_t __attribute__((section(".data"))) res_a_ptrs[CSR_ROWS + 1];
uint32_t __attribute__((section(".data"))) res_nnz;

// Worker 0's time and the slowest worker's, per case. The second is the honest
// one when the split is uneven, which for the chunking permute it badly is.
uint32_t __attribute__((section(".data"))) cycle_chunk,  cycle_chunk_max,  cycle_chunk_copy;
uint32_t __attribute__((section(".data"))) cycle_bridge, cycle_bridge_max, cycle_bridge_copy;
uint32_t __attribute__((section(".data"))) cycle_bvals,  cycle_bvals_max,  cycle_bvals_copy;
uint32_t __attribute__((section(".data"))) cycle_csr, cycle_csr_c;
// Cores that drew work. The chunking permute's outermost axis is num_chunks = 2,
// so six of eight idle -- a measured argument for dataflow.md's conclusion that
// this particular permute belongs in a DMA descriptor rather than a kernel.
uint32_t __attribute__((section(".data"))) busy_chunk, busy_bridge, busy_bvals;
uint32_t __attribute__((section(".data"))) selftest_errs;

typedef struct {
    double   src [X_LEN];
    double   dst [X_LEN];
    lane_t   vsrc[BVALS_LEN];
    lane_t   vdst[BVALS_LEN];
    double   ksrc[CSR_MAX_NNZ];
    double   a_vals[CSR_MAX_NNZ];
    uint16_t a_idcs[CSR_MAX_NNZ];
    uint32_t a_ptrs[CSR_ROWS + 1];
    double   st_ref[SELFTEST_WORDS];    // selftest: hand-written config's output
    double   st_got[SELFTEST_WORDS];    //           the descriptor's
    uint32_t cycles[NUM_WORKERS];
    uint32_t copy  [NUM_WORKERS];
    uint32_t busy  [NUM_WORKERS];
} tcdm_t;

static_assert(X_LEN >= SELFTEST_WORDS,
              "the selftest replays its streams over __tcdm.src");

tcdm_t __tcdm __attribute__((section(".tcdm")));

static_assert(sizeof(tcdm_t) <= 128 * 1024, "TCDM overflow (128 kB per cluster)");

// ---------------------------------------------------------------------------
//  Self-test: does the view descriptor reproduce known-good SSR configs?
// ---------------------------------------------------------------------------

// Drain an already-armed SSR0 read stream of `words` words into `dst`. Every
// arming in the selftest is followed by one of these: a read stream that is
// armed and then abandoned stays busy forever, and the next scfgri to that SSR
// never returns -- which hangs the core with no error of any kind.
static void drain_copy(uint32_t const words, double * const dst) {
    __rt_sssr_cfg_write(0, 1, __RT_SSSR_REG_REPEAT);
    __rt_sssr_bound_stride_1d(1, words, sizeof(double));
    __rt_sssr_cfg_write_ptr(dst, 1, __RT_SSSR_REG_WPTR_0);

    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        "frep.o  %[nm1], 1, 0, 0 \n"
        "fsgnj.d ft1, ft0, ft0   \n"
        :: [nm1]"r"(words - 1) : "memory"
    );
    __rt_sssr_wait_done(1);
    __RT_SSSR_BLOCK_END
}

// Did the two configurations visit the same addresses in the same order? Over
// real data that is what equal output means, and it is a stronger claim than
// equal bound/stride registers: the descriptor is allowed to merge axes the
// hand-written config left separate, which changes the registers but not a
// single address.
//
// `trivial` guards the case that would make this vacuous -- if the stream were
// a plain linear read, any two configs would agree. Every config below is a
// genuine permutation, so the output must differ from the source somewhere.
static uint32_t seq_differs(
    const double * const ref,
    const double * const got,
    const double * const src,
    uint32_t const       words
) {
    uint32_t d = 0, trivial = 1;
    for (uint32_t i = 0; i < words; ++i) {
        if (ref[i] != got[i]) ++d;
        if (ref[i] != src[i]) trivial = 0;
    }
    return d + trivial;
}

// Returns the number of mismatches. Zero means the descriptor drives the SSRs
// over exactly the addresses the hand-written kernels drive them over.
static uint32_t sla_view_selftest(
    const double * const src,
    double * const       ref,
    double * const       got
) {
    uint32_t     errs = 0;
    sla_view_t   v;
    sla_stream_t st;
    uint32_t     shape[SLA_MAX_DIM];

    // -- lif.h's 3D stimulus stream ---------------------------------------
    // __rt_sssr_bound_stride_3d(0, UNROLL, 8, TIMESTEPS, WORDS*8, nblk, UNROLL*8)
    // over an x array of [TIMESTEPS][WORDS] words. As a view that is
    //     x.view(TIMESTEPS, nblk, UNROLL).permute(1, 0, 2)
    // and the reshape is stride-compatible, so PyTorch would not copy either.
    {
        uint32_t const TS = 4, UNROLL = 4, WORDS = 96, NBLK = WORDS / UNROLL;
        uint32_t const n  = TS * WORDS;

        __rt_sssr_cfg_write(0, 0, __RT_SSSR_REG_REPEAT);
        __rt_sssr_bound_stride_3d(0, UNROLL, 8, TS, WORDS * 8, NBLK, UNROLL * 8);
        __rt_sssr_cfg_write_ptr((void *)src, 0, __RT_SSSR_REG_RPTR_2);
        drain_copy(n, ref);

        shape[0] = TS; shape[1] = WORDS;
        sla_view_init(&v, 2, shape, 1);
        shape[0] = TS; shape[1] = NBLK; shape[2] = UNROLL;
        if (sla_view_reshape(&v, 3, shape)) ++errs;   // must be view-compatible
        uint8_t const perm[3] = {1, 0, 2};
        sla_view_permute(&v, perm);
        if (sla_view_lower(&st, &v) || st.ndim != 3 || st.words != n) ++errs;
        SLA_SSR_ARM(st, 0, __RT_SSSR_REG_RPTR_0, src);
        drain_copy(n, got);

        errs += seq_differs(ref, got, src, n);
    }

    // -- lif_csr.h's 2D interleaved-chain stream ---------------------------
    // __rt_sssr_bound_stride_2d(0, UNROLL, len*8, len, 8): UNROLL chains of
    // `len` nonzeros with chain as the fast axis, i.e. a flat (UNROLL, len)
    // block read transposed.
    {
        uint32_t const UNROLL = 4, LEN = 37, n = UNROLL * LEN;

        __rt_sssr_cfg_write(0, 0, __RT_SSSR_REG_REPEAT);
        __rt_sssr_bound_stride_2d(0, UNROLL, LEN * 8, LEN, 8);
        __rt_sssr_cfg_write_ptr((void *)src, 0, __RT_SSSR_REG_RPTR_1);
        drain_copy(n, ref);

        shape[0] = UNROLL; shape[1] = LEN;
        sla_view_init(&v, 2, shape, 1);
        sla_view_transpose(&v, 0, 1);
        if (sla_view_lower(&st, &v) || st.ndim != 2 || st.words != n) ++errs;
        SLA_SSR_ARM(st, 0, __RT_SSSR_REG_RPTR_0, src);
        drain_copy(n, got);

        errs += seq_differs(ref, got, src, n);
    }

    // -- dnn/transpose's stream pair ---------------------------------------
    // ssr1_i = {sizeof(double)*M_stride, sizeof(double)} over bounds {N, M},
    // with M_stride == M: the column-major traversal of an [M, N] tile.
    {
        uint32_t const M = 16, N = 24, n = M * N;

        __rt_sssr_cfg_write(0, 0, __RT_SSSR_REG_REPEAT);
        __rt_sssr_bound_stride_2d(0, N, M * 8, M, 8);
        __rt_sssr_cfg_write_ptr((void *)src, 0, __RT_SSSR_REG_RPTR_1);
        drain_copy(n, ref);

        shape[0] = N; shape[1] = M;
        sla_view_init(&v, 2, shape, 1);
        sla_view_transpose(&v, 0, 1);
        if (sla_view_lower(&st, &v) || st.ndim != 2 || st.words != n) ++errs;
        SLA_SSR_ARM(st, 0, __RT_SSSR_REG_RPTR_0, src);
        drain_copy(n, got);

        errs += seq_differs(ref, got, src, n);

        // Its matching read stream, ssr0_i = {8, N*8} over {N, M}, is the one
        // place descriptor and hand-written config legitimately differ: a
        // row-major read of [M, N] merges into a single contiguous run, so the
        // descriptor emits 1D where transpose.h writes 2D. Identical addresses,
        // one dimension fewer -- so check the merge rather than the registers.
        sla_view_init(&v, 2, shape, 1);
        if (sla_view_lower(&st, &v) || st.ndim != 1) ++errs;
        if (st.words != n || st.stride[0] != sizeof(double)) ++errs;
    }

    // -- the class-C detector must actually fire ---------------------------
    // A view that moves the packed lane axis off the inside is a repack, not a
    // stride change, and has to be refused rather than silently mis-streamed.
    {
        shape[0] = SEQ_LEN; shape[1] = HEAD_DIM;
        sla_view_init(&v, 2, shape, LANES);
        sla_view_transpose(&v, 0, 1);            // lane axis is now outermost
#if LANES > 1
        if (!sla_view_repacks(&v))   ++errs;
        if (!sla_view_lower(&st, &v)) ++errs;    // must refuse to lower
#endif
        sla_view_init(&v, 2, shape, LANES);      // untouched: still lowerable
        if (sla_view_repacks(&v))    ++errs;
        if (sla_view_lower(&st, &v)) ++errs;
    }

    return errs;
}

// ---------------------------------------------------------------------------
//  Running one dense case
// ---------------------------------------------------------------------------
// Cores narrow the merged view's outermost axis -- the only axis whose slices
// leave each core one contiguous run of output. Returns 1 if this core drew
// work and produced exactly the words it should have, 0 if it drew none, and
// 2 if the kernel came up short (a view that failed to lower, which would
// otherwise show up only as silently missing output).
//
// `copy` receives the cycles spent inside sla_contiguous() alone. The caller
// times the whole thing, and the difference is what building and lowering the
// view costs -- a few hundred cycles of integer work that is fixed per call and
// therefore dominates at small sizes. In a real pipeline the view is built once
// and reused, so the two numbers answer different questions and neither one on
// its own is the honest answer.
static uint32_t run_contiguous(
    sla_view_t * const v,
    const void * const src,
    void * const       dst,
    uint32_t const     coreid,
    uint32_t * const   copy
) {
    *copy = 0;
    sla_view_merge(v);                       // biggest available outer axis

    uint32_t const outer = v->shape[0];
    uint32_t const lo    = (coreid * outer) / NUM_WORKERS;
    uint32_t const hi    = ((coreid + 1) * outer) / NUM_WORKERS;
    if (hi == lo) return 0;

    uint32_t const lanes = v->lanes ? v->lanes : 1;
    uint32_t const per   = (sla_view_numel(v) / outer) / lanes;   // words per outer step

    uint32_t const off   = sla_view_narrow(v, 0, lo, hi - lo);

    const double * const from =
        (const double *)((const char *)src + off * (sizeof(double) / lanes));
    double * const to = (double *)dst + lo * per;

    uint32_t t = __rt_get_timer();
#if RESHAPE_PLAIN_C
    uint32_t const words = sla_contiguous_c(v, from, to);
#else
    uint32_t const words = sla_contiguous(v, from, to);
#endif
    __rt_fpu_fence_full();
    *copy = __rt_get_timer() - t;

    return (words == (hi - lo) * per) ? 1 : 2;
}

// Publish this core's timing into the shared arrays and, on core 0, reduce.
static void publish(
    uint32_t const   coreid,
    uint32_t const   cycles,
    uint32_t const   copy,
    uint32_t const   busy,
    uint32_t * const c0,
    uint32_t * const cmax,
    uint32_t * const ccopy,
    uint32_t * const nbusy
) {
    if (coreid < NUM_WORKERS) {
        __tcdm.cycles[coreid] = cycles;
        __tcdm.copy  [coreid] = copy;
        __tcdm.busy  [coreid] = busy;
    }
    snrt_cluster_hw_barrier();
    if (coreid == 0) {
        uint32_t m = 0, k = 0, n = 0;
        for (uint32_t c = 0; c < NUM_WORKERS; ++c) {
            if (__tcdm.cycles[c] > m) m = __tcdm.cycles[c];
            if (__tcdm.copy  [c] > k) k = __tcdm.copy[c];
            n += (__tcdm.busy[c] != 0);
            if (__tcdm.busy[c] == 2) ++selftest_errs;   // kernel came up short
        }
        *c0 = __tcdm.cycles[0];
        *cmax  = m;
        *ccopy = k;
        *nbusy = n;
    }
    snrt_cluster_hw_barrier();
}

int main() {
    uint32_t const coreid = snrt_cluster_core_idx();

    if (coreid == DMA_CORE) {
        snrt_dma_start_1d(__tcdm.src,  x_src, sizeof(x_src), 0);
        snrt_dma_start_1d(__tcdm.vsrc, v_src, sizeof(v_src), 0);
        snrt_dma_start_1d(__tcdm.ksrc, k_src, sizeof(k_src), 0);
        snrt_dma_wait_all(0);
    }
    snrt_cluster_hw_barrier();

    if (coreid == 0)
        selftest_errs = sla_view_selftest(__tcdm.src, __tcdm.st_ref, __tcdm.st_got);
    snrt_cluster_hw_barrier();

    sla_view_t v;
    uint32_t   shape[SLA_MAX_DIM];
    uint32_t   cycles, copy, busy;

    // -- chunk -------------------------------------------------------------
    // x.view(nc,cs,B,h,N,d).permute(0,2,3,1,4,5).reshape(nc,B,h,cs*N,d)
    cycles = __rt_get_timer();
    busy   = 0;
    copy   = 0;
    if (coreid < NUM_WORKERS) {
        shape[0] = NUM_CHUNKS; shape[1] = CHUNK_SIZE; shape[2] = BATCH;
        shape[3] = NUM_HEADS;  shape[4] = N_TOKENS;   shape[5] = HEAD_DIM;
        sla_view_init(&v, 6, shape, 1);
        uint8_t const perm[6] = {0, 2, 3, 1, 4, 5};
        sla_view_permute(&v, perm);
        busy = run_contiguous(&v, __tcdm.src, __tcdm.dst, coreid, &copy);
    }
    cycles = __rt_get_timer() - cycles;
    __rt_fpu_fence_full();
    publish(coreid, cycles, copy, busy, &cycle_chunk, &cycle_chunk_max,
            &cycle_chunk_copy, &busy_chunk);

    if (coreid == 0) {
        // The reshape after the permute is *not* stride-compatible: torch.view()
        // would raise here and torch.reshape() would fall back to a copy. That
        // is the entire reason this op costs anything, so assert it rather than
        // assume it -- and check that the same reshape is free on the result.
        shape[0] = NUM_CHUNKS; shape[1] = CHUNK_SIZE; shape[2] = BATCH;
        shape[3] = NUM_HEADS;  shape[4] = N_TOKENS;   shape[5] = HEAD_DIM;
        sla_view_init(&v, 6, shape, 1);
        uint8_t const perm[6] = {0, 2, 3, 1, 4, 5};
        sla_view_permute(&v, perm);
        uint32_t out[5] = {NUM_CHUNKS, BATCH, NUM_HEADS, CHUNK_SIZE * N_TOKENS, HEAD_DIM};
        if (sla_view_reshape(&v, 5, out) == 0) ++selftest_errs;

        shape[0] = NUM_CHUNKS; shape[1] = BATCH; shape[2] = NUM_HEADS;
        shape[3] = CHUNK_SIZE; shape[4] = N_TOKENS; shape[5] = HEAD_DIM;
        sla_view_init(&v, 6, shape, 1);              // the materialised result
        if (sla_view_reshape(&v, 5, out) != 0) ++selftest_errs;   // now free
    }
    if (coreid == DMA_CORE) {
        snrt_dma_start_1d(res_chunk, __tcdm.dst, sizeof(res_chunk), 0);
        snrt_dma_wait_all(0);
    }
    snrt_cluster_hw_barrier();

    // -- bridge ------------------------------------------------------------
    // x.transpose(4,3).reshape(T,B,C,N) -- the [timesteps, neurons] dense word
    // array sla/lif streams. attn_lif is elementwise, so this transpose exists
    // for the *next* conv, not for the LIF.
    cycles = __rt_get_timer();
    busy   = 0;
    copy   = 0;
    if (coreid < NUM_WORKERS) {
        shape[0] = TIMESTEPS; shape[1] = BATCH; shape[2] = NUM_HEADS;
        shape[3] = N_TOKENS;  shape[4] = HEAD_DIM;
        sla_view_init(&v, 5, shape, 1);
        sla_view_transpose(&v, 4, 3);
        busy = run_contiguous(&v, __tcdm.src, __tcdm.dst, coreid, &copy);
    }
    cycles = __rt_get_timer() - cycles;
    __rt_fpu_fence_full();
    publish(coreid, cycles, copy, busy, &cycle_bridge, &cycle_bridge_max,
            &cycle_bridge_copy, &busy_bridge);

    if (coreid == DMA_CORE) {
        snrt_dma_start_1d(res_bridge, __tcdm.dst, sizeof(res_bridge), 0);
        snrt_dma_wait_all(0);
    }
    snrt_cluster_hw_barrier();

    // -- bvals -------------------------------------------------------------
    // v.reshape(seq, hd//LANES, LANES).permute(1,0,2), the lane interleave
    // sla/snn's datagen does host-side. LANES elements share a 64-bit word, so
    // the lane axis has to stay innermost; sla_view_repacks() is what says it
    // does, and the selftest proves that check can fail.
    cycles = __rt_get_timer();
    busy   = 0;
    copy   = 0;
    if (coreid < NUM_WORKERS) {
        shape[0] = SEQ_LEN; shape[1] = HEAD_DIM / LANES; shape[2] = LANES;
        sla_view_init(&v, 3, shape, LANES);
        uint8_t const perm[3] = {1, 0, 2};
        sla_view_permute(&v, perm);
        busy = sla_view_repacks(&v)
             ? 2 : run_contiguous(&v, __tcdm.vsrc, __tcdm.vdst, coreid, &copy);
    }
    cycles = __rt_get_timer() - cycles;
    __rt_fpu_fence_full();
    publish(coreid, cycles, copy, busy, &cycle_bvals, &cycle_bvals_max,
            &cycle_bvals_copy, &busy_bvals);

    if (coreid == DMA_CORE) {
        snrt_dma_start_1d(res_bvals, __tcdm.vdst, sizeof(res_bvals), 0);
        snrt_dma_wait_all(0);
    }
    snrt_cluster_hw_barrier();

    // -- csr ---------------------------------------------------------------
    // k.transpose(-2,-1).to_sparse_csr(): the permute is fused into the
    // compaction, so K^T is never materialised. Single-core -- a_ptrs is a
    // running total, and splitting it needs a prefix sum over per-core counts.
    if (coreid == 0) {
        shape[0] = SEQ_LEN; shape[1] = HEAD_DIM;
        sla_view_init(&v, 2, shape, 1);
        sla_view_transpose(&v, 0, 1);

        // Plain-C reference first, into the same TCDM buffers, for the same
        // reason lif_csr keeps one: it isolates what streaming buys on a loop
        // whose body cannot be frep'd anyway. The SSR run below overwrites it.
        cycles = __rt_get_timer();
        uint32_t const nnz_c = sla_to_sparse_csr_c(&v, __tcdm.ksrc, __tcdm.a_vals,
                                                   __tcdm.a_idcs, __tcdm.a_ptrs);
        cycle_csr_c = __rt_get_timer() - cycles;

        cycles = __rt_get_timer();
        res_nnz = sla_to_sparse_csr(&v, __tcdm.ksrc, __tcdm.a_vals,
                                    __tcdm.a_idcs, __tcdm.a_ptrs);
        cycle_csr = __rt_get_timer() - cycles;

        if (nnz_c != res_nnz) ++selftest_errs;
    }
    snrt_cluster_hw_barrier();

    if (coreid == DMA_CORE) {
        snrt_dma_start_1d(res_a_vals, __tcdm.a_vals, sizeof(res_a_vals), 0);
        snrt_dma_start_1d(res_a_idcs, __tcdm.a_idcs, sizeof(res_a_idcs), 0);
        snrt_dma_start_1d(res_a_ptrs, __tcdm.a_ptrs, sizeof(res_a_ptrs), 0);
        snrt_dma_wait_all(0);
    }
    snrt_cluster_hw_barrier();

    if (coreid != 0) return 0;

    // -- verify ------------------------------------------------------------
    // Every op here is a pure move: no arithmetic, so no rounding, so equality
    // is the only defensible comparison. atol = 0 throughout.
    uint32_t errs = selftest_errs;
    for (uint32_t i = 0; i < X_LEN; ++i) {
        if (res_chunk [i] != golden_chunk [i]) ++errs;
        if (res_bridge[i] != golden_bridge[i]) ++errs;
    }
    for (uint32_t i = 0; i < BVALS_LEN; ++i)
        if (res_bvals[i] != golden_bvals[i]) ++errs;

    if (res_nnz != CSR_NNZ) ++errs;
    for (uint32_t i = 0; i < CSR_NNZ; ++i) {
        if (res_a_vals[i] != golden_a_vals[i]) ++errs;
        if (res_a_idcs[i] != golden_a_idcs[i]) ++errs;
    }
    for (uint32_t r = 0; r <= CSR_ROWS; ++r)
        if (res_a_ptrs[r] != golden_a_ptrs[r]) ++errs;

    return errs;
}
