#include "stdint.h"

// Sizing parameters
#define ROW_BLOCK_CNT 4         // Number of contiguous row pointer blocks cached in L1
#define ROW_BLOCK_SIZE 256      // Rows per row pointer block in L1
#define ELEM_BUF_SIZE 4096      // Maximum length of sparse fiber (values and column indices) per buffer in L1
#define LOG_SCOOPS_PER_BUF 5    // Max. scoops per fiber buffer (minimum scoop size 1)

// Used to manage workload portion and exchange info between FS and workers
typedef struct {
    uint32_t row_idx;
    uint32_t row_idx_start;
    uint32_t row_idx_pte;
    uint32_t block_nonlast;
    uint32_t rowptrs_0;
    uint32_t rowptrs[ROW_BLOCK_CNT*ROW_BLOCK_SIZE];
} fscc_info_t;

// Used as swappable buffer for workers
typedef struct {
    double vals[ELEM_BUF_SIZE];
    uint16_t idcs[ELEM_BUF_SIZE];
    double res[ROW_BLOCK_SIZE];
    uint32_t res_len;
} fscc_mbuf_t;

// Works on rows within single buffer, distributed by atomic semaphore.
// An inactive core takes no scoops but must still reach the barriers.
// Returns the kernel-only cycles, summed over scoops.
static inline uint32_t worker_row_loop(
    fscc_info_t * const info,
    double * const      tcdm_vec,
    uint16_t * const    tcdm_vec_idcs,
    uint32_t const      tcdm_vec_len,
    uint32_t const      r_start,
    uint32_t const      r_pte,
    double *            res_vals,
    double * const      shifted_tcdm_vals,
    uint16_t * const    shifted_tcdm_idcs,
    uint32_t const      active
) {
    if (!active) return 0;
    uint32_t kernel = 0;
    double res_init = 0.0;
    res_vals -= r_start;
    uint32_t scoop_size = ((r_pte-r_start) >> (uint32_t)LOG_SCOOPS_PER_BUF) + 1;
    //SSR_BEGIN
    do {
        uint32_t r_scoop = __atomic_fetch_add(&info->row_idx, scoop_size, __ATOMIC_RELAXED);
        if (r_scoop >= r_pte) break;
        uint32_t r_scoop_pte = r_scoop + scoop_size;
        if (r_pte < r_scoop_pte) r_scoop_pte = r_pte;
        uint32_t r_scoop_len = r_scoop_pte - r_scoop;
        uint32_t * rowptrs = info->rowptrs + (int32_t)(r_scoop-1);
        uint32_t t_kernel = __rt_get_timer();
        KTYPE(
            shifted_tcdm_vals, shifted_tcdm_idcs, rowptrs, r_scoop_len,
            #ifdef SPV
            tcdm_vec, tcdm_vec_idcs, tcdm_vec_len, res_vals + r_scoop, 1, &res_init, 0
            #else
            tcdm_vec, 0, res_vals + r_scoop, 1
            #endif
        );
        // Fence before the read, else the timer returns issue time.
        __rt_fpu_fence_full();
        kernel += __rt_get_timer() - t_kernel;
    } while (1);
    //SSR_END
    return kernel;
}

// Iterates over buffers as they are filled by FS
static inline void worker_spmv_slice(
    fscc_info_t * const info,
    fscc_mbuf_t * const mbuf,
    double * const      tcdm_vec,
    // Extensions for sparse vectors
    uint16_t * const    tcdm_vec_idcs,
    uint32_t const      tcdm_vec_len,
    uint32_t const      active,
    // Kernel-only cycles, summed over buffers
    uint32_t * const    kernel_cycles
) {
    uint32_t kernel = 0;
    uint32_t mat_buf_idx = 0;
    uint32_t row_end_last = 0;
    snrt_cluster_hw_barrier();
    snrt_cluster_hw_barrier();
    do {
        double * tcdm_vals = mbuf[mat_buf_idx].vals - row_end_last;
        uint16_t * tcdm_idcs = mbuf[mat_buf_idx].idcs - row_end_last;
        __rt_fpu_fence_full();
        snrt_cluster_hw_barrier();
        uint32_t r_start = info->row_idx_start;
        uint32_t r_pte = info->row_idx_pte;
        kernel += worker_row_loop(
            info, tcdm_vec, tcdm_vec_idcs, tcdm_vec_len,
            r_start, r_pte, mbuf[mat_buf_idx].res,
            tcdm_vals, tcdm_idcs, active
        );
        __rt_fpu_fence_full();
        row_end_last = info->rowptrs[r_pte-1];
        snrt_cluster_hw_barrier();
        mat_buf_idx ^= 1u;
    } while (info->block_nonlast);
    __rt_fpu_fence_full();
    snrt_cluster_hw_barrier();
    snrt_cluster_hw_barrier();
    if (kernel_cycles) *kernel_cycles = kernel;
}

// Proportion next buffer, waiting for row pointer and data DMA transfers in the process
static inline volatile uint32_t fs_nextlower_elem_idx_dispatch(
    const uint32_t * const data,
    uint32_t const len,
    uint32_t const pte,
    uint32_t const mat_dma_id,
    uint32_t const row_dma_id
) {
    uint32_t mat_dma_wait = 1;
    if (mat_dma_wait && __rt_dma_completed_id() >= mat_dma_id) {
        snrt_cluster_hw_barrier();
        mat_dma_wait = 0;
    }
    snrt_dma_wait(row_dma_id, 0);
    uint32_t max = pte - 1;
    uint32_t lo = 0;
    uint32_t hi = len - 1;
    uint32_t ret_idx = lo;
    uint32_t ret_dist = max;
    while (lo <= hi) {
        if (mat_dma_wait && __rt_dma_completed_id() >= mat_dma_id) {
            snrt_cluster_hw_barrier();
            mat_dma_wait = 0;
        }
        uint32_t mid = lo + ((hi - lo) >> 1u);
        uint32_t dmid = data[mid];
        if (dmid < max) lo = mid + 1;
        else if (dmid > max) hi = mid - 1;
        else  {
            if (mat_dma_wait) {
                snrt_dma_wait(mat_dma_id, 0);
                snrt_cluster_hw_barrier();
            }
            return mid;
        }
        if (lo <= max) {
            uint32_t new_dist = max - lo;
            if (new_dist < ret_dist) {
                ret_idx = mid;
                ret_dist = new_dist;
            }
        }
    }
    if (mat_dma_wait) {
        snrt_dma_wait(mat_dma_id, 0);
        snrt_cluster_hw_barrier();
    }
    return ret_idx;
}

// Copy back result data, returning the updated result pointer
static inline double * fs_spmv_res_wb(
    fscc_mbuf_t * const mbuf,
    double * res_vals
)
{
    if (mbuf->res_len)
        snrt_dma_start_1d(res_vals, mbuf->res, mbuf->res_len * sizeof(double), 0);
    return res_vals + mbuf->res_len;
}

// Slice workload dynamically, copy it into double-buffers, and cop y out results
static inline void fs_spmv_slice(
    fscc_info_t * const info,
    fscc_mbuf_t * const mbuf,
    uint32_t const      slice_start,
    uint32_t const      slice_pte,
    uint32_t * const    mat_ptrs,
    uint16_t * const    mat_idcs,
    double * const      mat_vals,
    double *            res_vals
) {
    // Copy initial block of rows, mat is A, so mat_ptrs is a_ptrs
    uint32_t row_dma_id = snrt_dma_start_1d(info->rowptrs, mat_ptrs + slice_start, ROW_BLOCK_SIZE * sizeof(uint32_t), 0); 
    uint32_t mat_dma_id = row_dma_id;
    // Update row buffer to next iteration
    uint32_t mat_buf_idx = 0;                               // Which side of the matrix double buffer to use
    uint32_t tcdm_rptr_start = 0;                           // Initialize start row pointer to 0 as implied
    volatile uint32_t * tcdm_rptrs_curr = info->rowptrs;    // Pointer to current PTE row pointer in TCDM buffer
    uint32_t slice_offs_base = slice_start;                 // Offset at base of TCDM buffer
    uint32_t slice_offs = slice_start;                      // Current offset within slice in DRAM
    uint32_t block_offs = ROW_BLOCK_SIZE;                   // PTE offset in TCDM buffer to which we have fetched
    // Pre-store the pre-pointer as 0, deassert last block
    uint32_t rowprts_0_next = 0;
    info->rowptrs_0 = 0;
    info->block_nonlast = 1;
    // Pre-init result buffer lengths as 0
    mbuf[0].res_len = 0;
    mbuf[1].res_len = 0;
    // Iterate over blocks until end of slice reached
    while (slice_offs != slice_pte) {
        // Handle end of slice: no fetch, different window size
        uint32_t last_block_size = slice_pte - slice_offs;
        uint32_t nonlast_block = (ROW_BLOCK_SIZE < last_block_size);
        uint32_t window_size = nonlast_block ? ROW_BLOCK_SIZE : last_block_size;
        // Determine new packet limits by analyzing TCDM buffer, wait for and launch workers
        uint32_t tcdm_rptr_pte_idx = fs_nextlower_elem_idx_dispatch(
            (const uint32_t * const) tcdm_rptrs_curr, window_size, tcdm_rptr_start + ELEM_BUF_SIZE, mat_dma_id, row_dma_id);
        // On second encounter of buffer: copy out results
        res_vals = fs_spmv_res_wb(mbuf + mat_buf_idx, res_vals);
        info->rowptrs_0 = rowprts_0_next;
        uint32_t tcdm_rptr_pte = tcdm_rptrs_curr[tcdm_rptr_pte_idx];
        uint32_t tcdm_rptr_len = tcdm_rptr_pte_idx + 1;
        uint32_t slice_offs_rel = slice_offs - slice_offs_base;
        // Copy data and record info for computation launch next slice epoch
        uint32_t mat_data_len = tcdm_rptr_pte - tcdm_rptr_start;
        if (mat_data_len) {
            snrt_dma_start_1d(mbuf[mat_buf_idx].vals, mat_vals + tcdm_rptr_start, mat_data_len * sizeof(double), 0);
            mat_dma_id = snrt_dma_start_1d(mbuf[mat_buf_idx].idcs, mat_idcs + tcdm_rptr_start, mat_data_len * sizeof(uint16_t), 0);
        }
        uint32_t row_idx_pte_next = slice_offs_rel + tcdm_rptr_len;
        // Advance slice position and blocks
        slice_offs += tcdm_rptr_len;
        tcdm_rptr_start = tcdm_rptr_pte;
        tcdm_rptrs_curr += tcdm_rptr_len;
        rowprts_0_next = info->rowptrs_0;
        // Fetch new row data if we need to
        if (nonlast_block && row_idx_pte_next + ROW_BLOCK_SIZE >= block_offs) {
            // Handle TCDM buffer rollover
            if (block_offs == ROW_BLOCK_SIZE * ROW_BLOCK_CNT) {
                block_offs = 0;                             // Write blocks to beginning of TCDM buffer
                slice_offs_base = slice_offs;               // Start blocks from DRAM exactly at last finished row
                tcdm_rptrs_curr = info->rowptrs;            // Search from beginning of TCDM buffer from now on
                rowprts_0_next = tcdm_rptr_start;           // Store pre-row pointer for simple core management
            }
            // Fetch block and iterate offset
            row_dma_id = snrt_dma_start_1d(
                info->rowptrs + block_offs, mat_ptrs + slice_offs_base + block_offs, ROW_BLOCK_SIZE * sizeof(uint32_t), 0);
            block_offs += ROW_BLOCK_SIZE;
        }
        // Record number of rows for later result copy-out
        mbuf[mat_buf_idx].res_len = tcdm_rptr_len;
        // Repoint buffer
        mat_buf_idx ^= 1u;
        snrt_cluster_hw_barrier();
        // Set new shared row info for workers
        info->row_idx = slice_offs_rel;                     // Reset to start of block
        info->row_idx_start = slice_offs_rel;               // Reset to start of block
        info->row_idx_pte = row_idx_pte_next;               // Mark end of block as computed
    }
    snrt_dma_wait(mat_dma_id, 0);
    snrt_cluster_hw_barrier();
    // Second-to-last copy-out
    res_vals = fs_spmv_res_wb(mbuf + mat_buf_idx, res_vals);
    snrt_dma_wait_all(0);
    info->rowptrs_0 = rowprts_0_next;
    info->block_nonlast = 0;
    snrt_cluster_hw_barrier();    // Wait for data processing (final)
    snrt_cluster_hw_barrier();
    res_vals = fs_spmv_res_wb(mbuf + (mat_buf_idx^1), res_vals);
    snrt_dma_wait_all();
    snrt_cluster_hw_barrier();
}