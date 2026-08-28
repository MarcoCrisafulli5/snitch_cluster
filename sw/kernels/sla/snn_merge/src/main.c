// Copyright 2026 ETH Zurich and University of Bologna.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// The spike-driven half-attention, end to end on one cluster and one TCDM
// residency: two LIF stages feeding the sparse product that consumes them.
//
//   0a  k = LIF(x_k)                  spikes [T, NEURONS]     lif.h
//   0b  v = LIF(x_v)                  spikes [T, NEURONS]     lif.h
//   1   K^T -> CSR                    transpose in the strides  sm_to_csr
//   2   res = K^T @ V                 CSR rows split 8 ways     sm_spmm
//
// Two loads and no other data movement. x_k and x_v are DMA'd in once; every
// stage after that reads and writes TCDM, and the result is DMA'd out once.
//
// **The join between stage 0 and stage 1 costs nothing.** The LIF writes
// [T][NEURONS] with NEURONS = N*d; the product reads K as [seq][hd] with
// seq = T*N and hd = d. Row-major those are the same bytes --
// S[t][token*d + c] == K[t*N + token][c] -- so K is the LIF's output buffer
// reinterpreted, not a copy of it. datagen.py asserts the identity elementwise
// rather than trusting it, since the whole shape of this file depends on it.
//
// The dense transpose sla/snn_merge used to materialise is gone for the same
// reason: sm_to_csr reads K^T straight off K with row_stride = 1,
// col_stride = hd, so stage 1 is one pass over K and stage B no longer exists.
//
// Every stage is checked against its own golden at atol = 0. Nothing here
// rounds: the LIF's stimulus is dyadic so its arithmetic is exact, spikes are
// exactly 0.0 or 1.0, and the product is a sum of them.

#include "snrt.h"
#include "stddef.h"
#include "runtime.h"
#include "dma.h"
#include "data.h"
#include "lif.h"            // sla/lif/src, on the include path via app.mk
#include "snn_merge.h"

// ---------------------------------------------------------------------------
//  The one selection block (CLAUDE.md: one KTYPE binding, driven by data.h)
// ---------------------------------------------------------------------------
// `plain_c` in params.json picks the whole build: the streamed kernels, or
// their plain-C references *instead of* them. Not both -- at hd = 96 a second
// [hd, hd] fp64 result is 73.7 kB and the heap is 112 KiB. The goldens in
// data.h are the reference either way; running the two builds gives the
// speedup, and switching always rebuilds because data.h depends on params.json.
#if   SM_KERNEL == SM_KERNEL_STREAMED
    #define KTYPE_LIF  lif_update_fp64
    #define KTYPE_CSR  sm_to_csr
  #if   SM_OUT == SM_OUT_FP64
    #define KTYPE_PACK    sm_pack_fp64
    #define KTYPE_SPMM_RA sm_spmm_fp64
    #define KTYPE_SPMM_IP sm_spmm_innerp_fp64
  #elif SM_OUT == SM_OUT_FP32X2
    #define KTYPE_PACK    sm_pack_fp32x2
    #define KTYPE_SPMM_RA sm_spmm_fp32x2
    #define KTYPE_SPMM_IP sm_spmm_innerp_fp32x2
  #elif SM_OUT == SM_OUT_FP16X4
    #define KTYPE_PACK    sm_pack_fp16x4
    #define KTYPE_SPMM_RA sm_spmm_fp16x4
    #define KTYPE_SPMM_IP sm_spmm_innerp_fp16x4
  #else
    #error "SM_OUT is not one of the values data.h defines -- check `out_mode` in data/params.json"
  #endif
#elif SM_KERNEL == SM_KERNEL_PLAIN_C
    #define KTYPE_LIF  lif_update_c
    #define KTYPE_CSR  sm_to_csr_c
    #define KTYPE_PACK sm_pack_c
    // One plain-C product, and it is the reference for both forms.
    #define KTYPE_SPMM_RA sm_spmm_c_lanes
    #define KTYPE_SPMM_IP sm_spmm_c_lanes
#else
    #error "SM_KERNEL is not one of the values data.h defines -- check `plain_c` in data/params.json"
#endif

// ...and which of the two product forms runs. They compute the same thing by
// opposite loop orders -- row-accumulate freps over a row of V and re-arms
// three streams per nonzero; inner-product freps over the CSR row's nonzeros
// and gathers V through one indirect SSR. Both are checked against the same
// goldens, so the pair is a measurement (PLAN.md S-F3), not a choice of one.
#if   SM_SPMM_FORM == SM_SPMM_ROW_ACCUM
    #define KTYPE_SPMM KTYPE_SPMM_RA
    #define FORM_NAME  "row accumulate"
#elif SM_SPMM_FORM == SM_SPMM_INNER_PROD
    #define KTYPE_SPMM KTYPE_SPMM_IP
    #define FORM_NAME  "inner product"
#else
    #error "SM_SPMM_FORM is not one of the values data.h defines -- check `spmm_form` in data/params.json"
#endif

typedef LANE_T lane_t;

#define DMA_CORE  NUM_WORKERS
#define MAX_NNZ   (CSR_ROWS * CSR_COLS)

static_assert(sizeof(lane_t) * SIMD_COLS == sizeof(double),
              "SIMD_COLS lanes of lane_t must fill one 64-bit word");
static_assert(STIM_LEN == SEQ_LEN * HEAD_DIM,
              "the LIF's [T, NEURONS] output must be exactly K's [seq, hd] -- "
              "this is the free-join identity the pipeline rests on");
static_assert(WORDS % (NUM_WORKERS * UNROLL) == 0,
              "neuron words must tile num_workers*unroll -- see datagen.py");
static_assert(CSR_ROWS == HEAD_DIM && CSR_COLS == SEQ_LEN, "K^T is [hd, seq]");
static_assert(RES_LEN == HEAD_DIM * HEAD_DIM, "res is [hd, hd]");
// The inner-product form carries V's row stride inside the index instead of in
// the SSR's shift, so the scaled index must still fit the uint16 a_idcs is.
// datagen.py refuses the shape that would overflow; this is the same check at
// compile time, so the two cannot drift.
static_assert((CSR_COLS - 1) * ROW_WORDS <= 0xFFFF,
              "a_idcs_b[k] = a_idcs[k]*ROW_WORDS must fit uint16 -- see snn_merge.h");

// Outputs, in L3 so verify.py can read them back after simulation.
double   __attribute__((section(".data"))) res_k[STIM_LEN];
double   __attribute__((section(".data"))) res_v[STIM_LEN];
double   __attribute__((section(".data"))) res_a_vals[MAX_NNZ];
uint16_t __attribute__((section(".data"))) res_a_idcs[MAX_NNZ];
uint16_t __attribute__((section(".data"))) res_a_idcs_b[MAX_NNZ];
uint32_t __attribute__((section(".data"))) res_a_ptrs[CSR_ROWS + 1];
double   __attribute__((section(".data"))) res_out[RES_WORDS];
double   __attribute__((section(".data"))) res_vpacked[V_WORDS];
uint32_t __attribute__((section(".data"))) res_nnz;

// Per-stage cycles. The LIF and the product are split over workers, so the
// slowest worker is the honest number; the compaction is single-core.
uint32_t __attribute__((section(".data"))) cycle_lif, cycle_lif_max;
uint32_t __attribute__((section(".data"))) cycle_csr, cycle_scale;
uint32_t __attribute__((section(".data"))) cycle_pack, cycle_pack_max;
uint32_t __attribute__((section(".data"))) cycle_spmm, cycle_spmm_max;
uint32_t __attribute__((section(".data"))) busy_lif, busy_spmm;

// Per-check mismatch counts. main() can only return 8 bits, so a bare total
// says "something is wrong" and nothing more -- these say which stage. Written
// by core 0 during verification and read back by verify.py.
uint32_t __attribute__((section(".data")))
    err_lif, err_csr, err_idcs, err_idcs_b, err_ptrs, err_vpacked, err_res;

typedef struct {
    double   x_k[STIM_LEN];         // stimulus, DMA'd in
    double   x_v[STIM_LEN];
    // The LIF's spike output. Read as [T][NEURONS] by stage 0 and as
    // [seq][hd] by stages 1 and 2 -- the same bytes, no copy between them.
    double   k[STIM_LEN];
    double   v[STIM_LEN];
    double   a_vals[MAX_NNZ];
    uint16_t a_idcs[MAX_NNZ];
    // The same indices scaled by ROW_WORDS, i.e. V-row offsets in 64-bit words.
    // Only the inner-product form reads it; it is built either way so the two
    // builds run the same pipeline and their cycle counts compare directly.
    uint16_t a_idcs_b[MAX_NNZ];
    uint32_t a_ptrs[CSR_ROWS + 1];
    // V again, lane-packed, and the packed result. At OUT_LANES = 4 the result
    // is a quarter of its fp64 size -- 18.4 kB instead of 73.7 at hd = 96.
    double   v_packed[V_WORDS];
    double   res[RES_WORDS];
    uint32_t cycles[NUM_WORKERS], cycles_pack[NUM_WORKERS], cycles_spmm[NUM_WORKERS];
} tcdm_t;

tcdm_t __tcdm __attribute__((section(".tcdm")));

// 112 KiB, not the cluster's full 128 -- the rest is stack and runtime state.
// Same limit datagen.py's validate_tcdm_footprint() enforces.
static_assert(sizeof(tcdm_t) <= 112 * 1024, "TCDM heap overflow (112 KiB usable)");

int main() {
    uint32_t const coreid = snrt_cluster_core_idx();
    uint32_t       t;

    // -- the only load ------------------------------------------------------
    if (coreid == DMA_CORE) {
        snrt_dma_start_1d(__tcdm.x_k, x_k, sizeof(x_k), 0);
        snrt_dma_start_1d(__tcdm.x_v, x_v, sizeof(x_v), 0);
        snrt_dma_wait_all(0);
    }
    snrt_cluster_hw_barrier();

    // -- 0a / 0b: both LIF stages ------------------------------------------
    // Split over neuron words: the membrane recurses along time and every
    // neuron is independent, so each core owns a contiguous word slice in every
    // timestep and no core talks to another. K and V are independent stimuli,
    // so the two calls are just twice the work, same split.
    if (coreid < NUM_WORKERS) {
        uint32_t const wpc = WORDS / NUM_WORKERS;
        t = __rt_get_timer();
        KTYPE_LIF(__tcdm.x_k + coreid * wpc, __tcdm.k + coreid * wpc, wpc);
        KTYPE_LIF(__tcdm.x_v + coreid * wpc, __tcdm.v + coreid * wpc, wpc);
        __rt_fpu_fence_full();
        __tcdm.cycles[coreid] = __rt_get_timer() - t;
    }
    snrt_cluster_hw_barrier();

    // -- 1: K^T -> CSR, transpose folded into the read strides --------------
    // Single-core: a_ptrs is a running total across rows, so splitting it needs
    // a prefix sum over per-core counts.
    if (coreid == 0) {
        uint32_t m = 0, n = 0;
        for (uint32_t c = 0; c < NUM_WORKERS; ++c) {
            if (__tcdm.cycles[c] > m) m = __tcdm.cycles[c];
            n += (__tcdm.cycles[c] != 0);
        }
        cycle_lif = __tcdm.cycles[0];
        cycle_lif_max = m;
        busy_lif = n;

        t = __rt_get_timer();
        res_nnz = KTYPE_CSR(__tcdm.k, CSR_ROWS, CSR_COLS, 1, HEAD_DIM,
                            __tcdm.a_vals, __tcdm.a_idcs, __tcdm.a_ptrs);
        cycle_csr = __rt_get_timer() - t;

        // -- 1a: the scaled index view --------------------------------------
        // O(nnz) integer work, single core like the compaction above, and
        // amortised over every column word of the product. Built in both
        // builds so the two forms are timed against the same pipeline.
        t = __rt_get_timer();
        sm_scale_idcs(__tcdm.a_idcs, __tcdm.a_idcs_b, res_nnz, ROW_WORDS);
        cycle_scale = __rt_get_timer() - t;
    }
    snrt_cluster_hw_barrier();

    // -- 1b: lane-pack V ----------------------------------------------------
    // The product accumulates whole rows of V, so V and the result can be
    // packed even though K cannot (transposing K crosses the lane axis --
    // snn_merge.h says why). Split by output words; each core owns a
    // contiguous run, so the source offset is its first word times OUT_LANES.
    if (coreid < NUM_WORKERS) {
        uint32_t const wpc = V_WORDS / NUM_WORKERS;
        t = __rt_get_timer();
        KTYPE_PACK(__tcdm.v + coreid * wpc * OUT_LANES,
                   __tcdm.v_packed + coreid * wpc,
                   wpc * OUT_LANES);
        __rt_fpu_fence_full();
        __tcdm.cycles_pack[coreid] = __rt_get_timer() - t;
    }
    snrt_cluster_hw_barrier();

    // -- 2: res = K^T @ V ---------------------------------------------------
    if (coreid < NUM_WORKERS) {
        uint32_t const r0 = (coreid * CSR_ROWS) / NUM_WORKERS;
        uint32_t const r1 = ((coreid + 1) * CSR_ROWS) / NUM_WORKERS;
        t = __rt_get_timer();
        KTYPE_SPMM(__tcdm.a_idcs, __tcdm.a_idcs_b, __tcdm.a_ptrs, __tcdm.v_packed,
                   ROW_WORDS, r0, r1, __tcdm.res);
        __rt_fpu_fence_full();
        __tcdm.cycles_spmm[coreid] = __rt_get_timer() - t;
    }
    snrt_cluster_hw_barrier();

    if (coreid == 0) {
        uint32_t m = 0, n = 0;
        for (uint32_t c = 0; c < NUM_WORKERS; ++c) {
            if (__tcdm.cycles_spmm[c] > m) m = __tcdm.cycles_spmm[c];
            n += (__tcdm.cycles_spmm[c] != 0);
        }
        cycle_spmm = __tcdm.cycles_spmm[0];
        cycle_spmm_max = m;
        busy_spmm = n;
        m = 0;
        for (uint32_t c = 0; c < NUM_WORKERS; ++c)
            if (__tcdm.cycles_pack[c] > m) m = __tcdm.cycles_pack[c];
        cycle_pack = __tcdm.cycles_pack[0];
        cycle_pack_max = m;
    }
    snrt_cluster_hw_barrier();

    if (coreid == DMA_CORE) {
        snrt_dma_start_1d(res_k,      __tcdm.k,      sizeof(res_k), 0);
        snrt_dma_start_1d(res_v,      __tcdm.v,      sizeof(res_v), 0);
        snrt_dma_start_1d(res_a_vals, __tcdm.a_vals, sizeof(res_a_vals), 0);
        snrt_dma_start_1d(res_a_idcs, __tcdm.a_idcs, sizeof(res_a_idcs), 0);
        snrt_dma_start_1d(res_a_idcs_b, __tcdm.a_idcs_b, sizeof(res_a_idcs_b), 0);
        snrt_dma_start_1d(res_a_ptrs, __tcdm.a_ptrs, sizeof(res_a_ptrs), 0);
        snrt_dma_start_1d(res_vpacked, __tcdm.v_packed, sizeof(res_vpacked), 0);
        snrt_dma_start_1d(res_out,    __tcdm.res,    sizeof(res_out), 0);
        snrt_dma_wait_all(0);
    }
    snrt_cluster_hw_barrier();

    if (coreid != 0) return 0;

    // -- verify -------------------------------------------------------------
    uint32_t errs = 0;

    // 0a / 0b: the spike trains. A wrong LIF poisons everything downstream, so
    // check it here rather than inferring it from the product.
    for (uint32_t i = 0; i < STIM_LEN; ++i) {
        if (__tcdm.k[i] != golden_k[i]) ++err_lif;
        if (__tcdm.v[i] != golden_v[i]) ++err_lif;
    }

    // 1: the CSR built off the LIF's own output, read transposed.
    if (res_nnz != CSR_NNZ) ++err_csr;
    for (uint32_t i = 0; i < CSR_NNZ; ++i) {
        if (__tcdm.a_vals[i] != golden_a_vals[i]) ++err_csr;
        if (__tcdm.a_idcs[i] != golden_a_idcs[i]) ++err_idcs;
        if (__tcdm.a_idcs_b[i] != golden_a_idcs_b[i]) ++err_idcs_b;
    }
    for (uint32_t r = 0; r <= CSR_ROWS; ++r)
        if (__tcdm.a_ptrs[r] != golden_a_ptrs[r]) ++err_ptrs;

    // 1b / 2: the packed V and the product, compared lane by lane. The values
    // are small integers (row sums of 0/1), exact in every lane width, so this
    // stays atol = 0 even in fp16.
    {
        const OUT_LANE_T * const vp = (const OUT_LANE_T *)__tcdm.v_packed;
        const OUT_LANE_T * const rp = (const OUT_LANE_T *)__tcdm.res;
        for (uint32_t i = 0; i < SEQ_LEN * HEAD_DIM; ++i)
            if ((double)vp[i] != (double)golden_v_packed[i]) ++err_vpacked;
        for (uint32_t i = 0; i < RES_LEN; ++i)
            if ((double)rp[i] != (double)golden_res_packed[i]) ++err_res;
    }

    errs = err_lif + err_csr + err_idcs + err_idcs_b + err_ptrs
         + err_vpacked + err_res;

    // main()'s return value is the process exit code, 8 bits wide, so a raw
    // count can alias to 0 and read as a pass -- RES_LEN alone is 9216 here.
    // Clamp so "nonzero means failure" actually holds; verify.py reports the
    // true mismatch count from simulation memory.
    return errs > 255u ? 255u : errs;
}
