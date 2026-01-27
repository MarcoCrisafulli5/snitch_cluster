#include "stdint.h"
#include "snn.h"

// Sizing parameters
#define ROW_BLOCK_CNT 4         // Number of contiguous row pointer blocks cached in L1
#define ROW_BLOCK_SIZE 256      // Rows per row pointer block in L1
#define ELEM_BUF_SIZE 4096      // Maximum length of sparse fiber (values and column indices) per buffer in L1
#define LOG_SCOOPS_PER_BUF 5    // Max. scoops per fiber buffer (minimum scoop size 1)

#define D_ELEM_BUF_SIZE 4096    // Maximum lenght for a single activation buffer in L1 

#define TILE_CI A_H

#define IM2ROW_COLS IM2ROW_GOLD_COLS

#define ELEM_BUF_SIZE_IM2ROW K * K * TILE_CI * 8 // TCDM buffer se for the im2row

#define I2R_LEN K * K * A_C // TCDM buffer se for the im2row

typedef struct {
    uint16_t __attribute__ ((aligned(4))) col_idcs[K * K * A_C];
} csr_idcs_tcdm;

typedef struct {
    uint16_t __attribute__ ((aligned(4))) col_idcs[A_C];
} csr_idcs_tcdm_o;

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

typedef struct {
    uint16_t idcs_i[ELEM_BUF_SIZE];
    uint16_t idcs_o[ELEM_BUF_SIZE];
    double   im_res[A_H * A_W];
} fscc_mbuf_w;

//-- Used as swappable buffer for uncompressed/dense matrixes
typedef struct {
    __fp16 vals[D_ELEM_BUF_SIZE];
    uint16_t h;
    uint16_t w;
    uint16_t c;
} fscc_mbuf_d_fp16;

//-- Used as swappable buffer for dense im2row
typedef struct {
    __fp16 im2row[ELEM_BUF_SIZE_IM2ROW];
} fscc_mbuf_i2r_d;

typedef struct{
    uint16_t rptr[A_H * A_W];
    csr_idcs_tcdm wcore_id[8]; // one buffer for each worker core 
} fscc_mbuf_sv_imap;

typedef struct{
    uint16_t rptr[OF_ROWS * OF_COLS];
    csr_idcs_tcdm_o col_idcs; // one buffer for each worker core 
} fscc_mbuf_sv_imap_o;

typedef struct{
    uint32_t rptr[A_H * A_W];
    uint16_t __attribute__ ((aligned(4))) col_idcs[K * K * A_C]; // one buffer for each worker core 
} fscc_mbuf_sv_imap_2;

typedef struct{
    uint32_t rptr;
    uint8_t  c_idcs[OF_CHAN];
} csr_vects_tcdm;

typedef struct{
    csr_vects_tcdm csr_vects[8]; // one buffer for each worker core, the tot is A_H * A_W
} fscc_mbuf_sv_omap;

typedef struct{
    uint16_t rptr[K * K * OF_COLS * OF_ROWS];
    csr_idcs_tcdm wcore_id[8]; // one buffer for each worker core 
} fscc_mbuf_im2csr;

typedef struct{
    uint16_t rptr[K * K * OF_COLS * OF_ROWS];
    uint16_t __attribute__ ((aligned(4))) col_idcs[K * K * A_C]; // one buffer for each worker core 
} fscc_mbuf_im2csr_try;

typedef struct{
   uint16_t rptr[K * K * OF_COLS * OF_ROWS];
   uint16_t __attribute__ ((aligned(4))) col_idcs[K * K * A_C]; // one buffer for each worker core 
} fscc_mbuf_im2csr_2;

//-- Used as swappable buffer for dense wights
typedef struct {
    __fp16 weights[K * K * A_C * 8];
} fscc_mbuf_w_d;

// Works on rows within single buffer, distributed by atomic semaphore
static inline void worker_row_loop(
    fscc_info_t * const info,
    double * const      tcdm_vec,
    uint16_t * const    tcdm_vec_idcs,
    uint32_t const      tcdm_vec_len,
    uint32_t const      r_start,
    uint32_t const      r_pte,
    double *            res_vals,
    double * const      shifted_tcdm_vals,
    uint16_t * const    shifted_tcdm_idcs
) {
    double res_init = 0.0;
    res_vals -= r_start;
    uint32_t scoop_size = ((r_pte-r_start) >> (uint32_t)LOG_SCOOPS_PER_BUF) + 1;
    SSR_BEGIN
    do {
        uint32_t r_scoop = __atomic_fetch_add(&info->row_idx, scoop_size, __ATOMIC_RELAXED);
        if (r_scoop >= r_pte) break;
        uint32_t r_scoop_pte = r_scoop + scoop_size;
        if (r_pte < r_scoop_pte) r_scoop_pte = r_pte;
        uint32_t r_scoop_len = r_scoop_pte - r_scoop;
        uint32_t * rowptrs = info->rowptrs + (int32_t)(r_scoop-1);
        KTYPE(
            shifted_tcdm_vals, shifted_tcdm_idcs, rowptrs, r_scoop_len,
            #ifdef SPV
            tcdm_vec, tcdm_vec_idcs, tcdm_vec_len, res_vals + r_scoop, 1, &res_init, 0
            #else
            tcdm_vec, 0, res_vals + r_scoop, 1
            #endif
        );
    } while (1);
    SSR_END
}

// Iterates over buffers as they are filled by FS
static inline void worker_spmv_slice(
    fscc_info_t * const info,
    fscc_mbuf_t * const mbuf,
    double * const      tcdm_vec,
    // Extensions for sparse vectors
    uint16_t * const    tcdm_vec_idcs,
    uint32_t const      tcdm_vec_len
) {
    uint32_t mat_buf_idx = 0;
    uint32_t row_end_last = 0;
    __rt_barrier();
    __rt_barrier();
    do {
        double * tcdm_vals = mbuf[mat_buf_idx].vals - row_end_last;
        uint16_t * tcdm_idcs = mbuf[mat_buf_idx].idcs - row_end_last;
        __rt_fpu_fence_full();
        __rt_barrier();
        uint32_t r_start = info->row_idx_start;
        uint32_t r_pte = info->row_idx_pte;
        worker_row_loop(
            info, tcdm_vec, tcdm_vec_idcs, tcdm_vec_len,
            r_start, r_pte, mbuf[mat_buf_idx].res,
            tcdm_vals, tcdm_idcs
        );
        row_end_last = info->rowptrs[r_pte-1];
        __rt_barrier();
        mat_buf_idx ^= 1u;
    } while (info->block_nonlast);
    __rt_fpu_fence_full();
    __rt_barrier();
    __rt_barrier();
}

// Iterates over buffers as they are filled by FS
static inline void __attribute__ ((noinline)) worker_slice_csr_compression_snn(
    fscc_mbuf_i2r_d * const mbuf_i2r,
    fscc_mbuf_w_d   * const mbuf_w,
    csr_vects_fp16 *        csr,
    uint32_t                coreid
) {
    uint32_t worker_compression_len = K * K * A_C;
    uint32_t mat_buf_idx = 0;
    uint32_t row_end_last = 0;
    __rt_barrier();
    __fp16* tcdm_spikes = mbuf_i2r[mat_buf_idx].im2row + coreid * worker_compression_len;
    //__fp16* tcdm_spikes = mbuf_i2r[mat_buf_idx].im2row + coreid * worker_compression_len;
    //if(coreid==1){ 
    //    
    //    __fp16* tcdm_spikes = mbuf_i2r[mat_buf_idx].im2row;
    //    //__fp16* tcdm_spikes = mbuf_w[mat_buf_idx].weights;
    //    for(int i = 0; i < worker_compression_len; i++)
    //    {   
    //        asm volatile (
    //            "flh ft0, 0(%[tcdm])   \n"
    //            "nop                   \n"
    //            "nop                   \n"
    //            "nop                   \n"
    //            "nop                   \n"
    //            : [tcdm]"+&r"(tcdm_spikes)
    //        );
    //        tcdm_spikes++;
    //    }
    //}

    //return;
    //uint32_t row_index_im2row = 0;
    //uint32_t im2row_scoop = __atomic_fetch_add(&row_index_im2row, worker_compression_len, __ATOMIC_RELAXED);
    
    compress_to_CSR_fp16(
        tcdm_spikes, //-- input matrix
        1,                            //-- num rows
        K * K * A_C,                  //-- cols of the im2row
        &csr[coreid + mat_buf_idx * 8]                           //-- csr matrix in TCDM
    );
    //mat_buf_idx ^= 1u;
    if(coreid == 1){
        for(int i = 0; i < 8; i++)
            for(int j = 0; j < csr->r_ptr; j++)
            {   
                __fp16 __attribute__ ((aligned(8))) *element_ptr;     
                element_ptr = &csr->values[j];
                //printf("%p\n", element_ptr);
                asm volatile (
                    "flh ft0, 0(%[tcdm])   \n"
                    "nop                   \n"
                    "nop                   \n"
                    "nop                   \n"
                    "nop                   \n"
                : [tcdm]"+&r"(element_ptr)
                );
            }
    }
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
        __rt_barrier();
        mat_dma_wait = 0;
    }
    __rt_dma_wait(row_dma_id);
    uint32_t max = pte - 1;
    uint32_t lo = 0;
    uint32_t hi = len - 1;
    uint32_t ret_idx = lo;
    uint32_t ret_dist = max;
    while (lo <= hi) {
        if (mat_dma_wait && __rt_dma_completed_id() >= mat_dma_id) {
            __rt_barrier();
            mat_dma_wait = 0;
        }
        uint32_t mid = lo + ((hi - lo) >> 1u);
        uint32_t dmid = data[mid];
        if (dmid < max) lo = mid + 1;
        else if (dmid > max) hi = mid - 1;
        else  {
            if (mat_dma_wait) {
                __rt_dma_wait(mat_dma_id);
                __rt_barrier();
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
        __rt_dma_wait(mat_dma_id);
        __rt_barrier();
    }
    return ret_idx;
}

// Copy back result data, returning the updated result pointer
static inline double * fs_spmv_res_wb(
    fscc_mbuf_t * const mbuf,
    double * res_vals
) {
    if (mbuf->res_len)
        __rt_dma_start_1d(res_vals, mbuf->res, mbuf->res_len * sizeof(double));
    return res_vals + mbuf->res_len;
}

static __attribute__ ((noinline)) void fs_dm_im2row(
    fscc_mbuf_i2r_d * const mbuf_i2r,
    fscc_mbuf_w_d   * const mbuf_w,
    __fp16 *            ifmap_ptr,
    uint16_t            ifmap_rows, // wrap into layer infto struct
    uint16_t            ifmap_cols, // wrap into layer info struct
    uint16_t            tile_ci,
    uint16_t            conv_stride,
    __fp16 *            weights_src,
    uint16_t            k,
    uint16_t            compute_cores
){
    uint32_t w_dma_id          = 0;
    uint32_t row_dma_id        = 0;
    uint32_t mbuf_i2r_idx      = 0;
    uint32_t mbuf_w_idx        = 0;

    //-- Pre-init result buffer lengths as 0
    //-- Iterate over ifmap until end is reached

    //-- Handle end of ifmap and leftovers: no fetch, do moething else:
    //-- TODO
    //-------
    printf("core 8: %p\n", mbuf_w[mbuf_w_idx].weights);
    //-- Transfer weights to TCDM
    w_dma_id = __rt_dma_start_1d(mbuf_w[mbuf_w_idx].weights, weights_src , k * k * tile_ci * sizeof(__fp16));
    
    //-- Transfer ifmap and do the im2row:
    for(int i = 0; i < compute_cores; i++){
        row_dma_id = __rt_dma_start_2d(
                          mbuf_i2r[mbuf_w_idx].im2row + i * (k*k*tile_ci) //-- dst ptr
                        , ifmap_ptr + i * tile_ci                         //-- src ptr TODO: add support for strided conv
                        , k * tile_ci * sizeof(__fp16)                    //-- size
                        , k * tile_ci * ifmap_cols * sizeof(__fp16)       //-- src stride
                        , k * tile_ci * sizeof(__fp16)                    //-- dst stride
                        , k                                               //-- repeat
                        );
        //__rt_dma_wait(w_dma_id);
    }
    __rt_dma_wait(w_dma_id);
    __rt_barrier();
    return;
}

//-- FS core tiling with sparse ifmap and dense weights.
static __attribute__ ((noinline)) void fs_svi_dw(  
    //-- dst weights
    fscc_mbuf_w_d     *  const mbuf_w,
    fscc_mbuf_sv_imap *        mbuf_imap_s,
    
    //-- src weights
    csr_vects_fp16_dram *const imap_src_s,
    __fp16 *                   weights_src,
    
    //-- src mempot
    __fp16*                    dram_v,

    //-- dst mempot           
    __fp16*                    mbuf_v,

    //-- Convolution data
    uint16_t                   tile_co, //-- Numebr of computed out neurons 
    uint16_t                   tile_ci, //-- Number of input channels
    uint16_t                   c_stride,//-- Stride of the convolution
    uint16_t                   k,       //-- filter si
    uint16_t                   compute_cores //-- number of worker cores
){
    uint32_t w_dma_id          = 0;
    uint32_t row_dma_id        = 0;
    uint32_t mbuf_i2r_idx      = 0;
    uint32_t mbuf_w_idx        = 0;

    //-- Pre-init result buffer lengths as 0
    //-- Iterate over ifmap until end is reached

    //-- Handle end of ifmap and leftovers: no fetch, do moething else:
    //-- TODO
    //-------
    uint32_t rptr_to_copy = A_W * A_H;

    //-- Transfer weights to TCDM
    __rt_dma_start_1d(mbuf_w[mbuf_w_idx].weights, weights_src, k * k * tile_ci * sizeof(__fp16));

    //-- Transfer mem. pot to TCDM
    __rt_dma_start_1d(mbuf_v, dram_v, tile_co * sizeof(__fp16));

    //-- Transfer weights to TCDM
    __rt_dma_start_1d(mbuf_w[mbuf_w_idx].weights, weights_src, k * k * tile_ci * sizeof(__fp16));

    //-- Transfer rptrs to TCDM and do the im2row on them
    w_dma_id = __rt_dma_start_1d(&mbuf_imap_s[mbuf_w_idx].rptr[0], imap_src_s->rptr, A_H * A_W * sizeof(uint32_t));

    rptr_to_copy -= A_W * A_H; //-- decresase the number of pointers to copy in TCDM, at the moment we copied everything    
    __rt_dma_wait(w_dma_id);

    //-- Load some col_idcs. We do a separate im2row
//   for(int i = 0; i < compute_cores; i++)
//       for(int j = 0; j < K * K; j++){
//           __rt_dma_start_1d(mbuf_col_idcs, &col_idcs[(j % K) * A_W + i * c_stride], *mbuf_rptr * sizeof(uint32_t));
//           mbuf_col_idcs += *mbuf_rptr;
//           //col_idcs    += *mbuf_rptr;
//           mbuf_rptr += (j % K) + i * c_stride;
//           mbuf_rptr++;
//       }

    for(int i = 0; i < compute_cores; i++){
        uint32_t row_idx = 0; //-- Used to change ifmap line at each csr_vect transfer to TCDM 
        uint8_t * col_idcs_dst = &mbuf_imap_s[mbuf_w_idx].wcore_id[i].col_idcs[0];
        for(int j = 0; j < K * K; j++){
            uint32_t rptr = mbuf_imap_s[mbuf_w_idx].rptr[j];
            w_dma_id = __rt_dma_start_1d(col_idcs_dst, imap_src_s->col_idcs[j % K + row_idx * A_W + i * c_stride], rptr * sizeof(uint32_t));
            //w_dma_id = __rt_dma_start_1d(col_idcs_dst, imap_src_s->col_idcs[0], rptr * sizeof(uint8_t));               
            //col_idcs_dst += rptr;
            if(j % k == 0)
                row_idx++;
        }
        //row_idx++;
    }
    __rt_dma_wait(w_dma_id);
    __rt_barrier();
    return;
}

//-- FS core tiling with sparse ifmap and dense weights.
static __attribute__ ((noinline)) void fs_svi_dw_im2csr(  
    //-- dst weights
    fscc_mbuf_w_d     *  const mbuf_w,
    fscc_mbuf_im2csr  *        mbuf_imap_s,
    
    //-- src weights
    csr_vects_fp16_dram *const imap_src_s,
    __fp16 *                   weights_src,
    
    //-- src mempot
    __fp16*                    dram_v,

    //-- dst mempot           
    __fp16*                    mbuf_v,

    //-- Convolution data
    uint16_t                   tile_co, //-- Numebr of computed out neurons 
    uint16_t                   tile_ci, //-- Number of input channels
    uint16_t                   c_stride,//-- Stride of the convolution
    uint16_t                   k,       //-- filter si
    uint16_t                   compute_cores, //-- number of worker cores
    uint32_t                   simd_factor
){
    uint32_t w_dma_id          = 0;
    uint32_t row_dma_id        = 0;
    uint32_t mbuf_i2r_idx      = 0;
    uint32_t mbuf_w_idx        = 0;

    //-- Pre-init result buffer lengths as 0
    //-- Iterate over ifmap until end is reached

    //-- Handle end of ifmap and leftovers: no fetch, do moething else:
    //-- TODO
    //-------
    uint32_t rptr_to_copy = A_W * A_H;

    //-- Transfer mem. pot to TCDM
    __rt_dma_start_1d(mbuf_v, dram_v, tile_co * simd_factor * sizeof(__fp16));

    //-- Tranfer first set of weights in TCDM
    __rt_dma_start_1d(mbuf_w[mbuf_w_idx].weights, weights_src, K * K * tile_ci * sizeof(double));

    //-- Transfer ALL rptrs to TCDM and do the im2row on-the-fly
    for(int i = 0; i < OF_ROWS * OF_COLS; i++)
        w_dma_id = __rt_dma_start_2d(&mbuf_imap_s[mbuf_w_idx].rptr[i * K * K],  //-- dst ptr
                                    //&imap_src_s->rptr[i* sizeof(uint16_t)],     //-- src ptr TODO: add support for strided conv
                                    &imap_src_s->rptr[i], 
                                    K * sizeof(uint16_t),                       //-- size
                                    A_W * sizeof(uint16_t),                     //-- src stride   
                                    K * sizeof(uint16_t),                       //-- dst stride
                                    K                                           //-- repeat
                                );
    
    __rt_dma_wait(w_dma_id);
    //-- Transfer first set of col idcs and do the im2row on-the-fly
    for(int i = 0; i < compute_cores; i++){
        uint32_t row_idx = 0; //-- Used to change ifmap line at each csr_vect transfer to TCDM 
        for(int j = 0; j < K * K; j++){
            uint32_t rptr = mbuf_imap_s[0].rptr[j];
            //w_dma_id = __rt_dma_start_1d(&mbuf_imap_s[mbuf_i2r_idx].wcore_id[i].col_idcs[j * A_C], &imap_src_s->col_idcs[j % K + row_idx * A_W + i * c_stride][0], rptr * sizeof(uint16_t)); 
            w_dma_id = __rt_dma_start_1d(&mbuf_imap_s[mbuf_i2r_idx].wcore_id[i].col_idcs[j * A_C], &imap_src_s->col_idcs[j % K + row_idx * A_W + i * c_stride], rptr * sizeof(uint16_t));           

            if(j % k == 0 && i != 0)
                row_idx++;
        }
    }
    mbuf_i2r_idx ^= 1u; //-- Change ifmap TCDM buffer
    mbuf_w_idx   ^= 1u; //-- Change weights TCDM buffer
    __rt_dma_wait(w_dma_id); 
    __rt_barrier(); 
    //-- Worker cores start computing --//

    //-- Double buffering outer loop
    for(int32_t q = compute_cores; q < OF_ROWS * OF_CHAN; q += compute_cores){
        //__rt_barrier();
        if(q > compute_cores)
            __rt_barrier();
        //-- Transfer weights to TCDM in double buffering. Wegihts for all the ifmap in TCDM
        for(int32_t j = 0; j < OF_CHAN/simd_factor; j++){
            w_dma_id = __rt_dma_start_1d(mbuf_w[mbuf_w_idx].weights + j*(K*K*A_C), weights_src, K * K * A_C * sizeof(double));
            mbuf_w_idx ^= 1u;
            __rt_dma_wait(w_dma_id);
            if(q < OF_ROWS * OF_CHAN - compute_cores)
                __rt_barrier();
        }
       
        //-- Transfer ifmaps to TCDM in double buffering
        for(int32_t i = 0; i < compute_cores; i++){
            uint32_t row_idx = 0; //-- Used to change ifmap line at each csr_vect transfer to TCDM 
            //uint8_t * col_idcs_dst = &mbuf_imap_s[mbuf_i2r_idx].wcore_id[i].col_idcs[0];
            for(int32_t j = 0; j < K * K; j++){
                uint32_t rptr = mbuf_imap_s[0].rptr[j];
                //uint32_t rptr = mbuf_imap_s[0].rptr[j];
                //w_dma_id = __rt_dma_start_1d(&mbuf_imap_s[mbuf_i2r_idx].wcore_id[i].col_idcs[j * TILE_CI], imap_src_s->col_idcs[j % K + row_idx * A_W + i * c_stride + q], rptr * sizeof(uint32_t));
                w_dma_id = __rt_dma_start_1d(&mbuf_imap_s[mbuf_i2r_idx].wcore_id[i].col_idcs[j * A_C], imap_src_s->col_idcs[j % K + row_idx * A_W + i * c_stride + q], rptr * sizeof(uint32_t));
                if(j % k == 0 && i != 0)
                    row_idx++;
            }
        }
        __rt_dma_wait(w_dma_id);
        if(q >= OF_ROWS * OF_CHAN - compute_cores)
            __rt_barrier();
        mbuf_i2r_idx ^= 1u;
    }
    return;
}


// Iterates over buffers as they are filled by FS
static inline void __attribute__ ((noinline)) worker_snn_mm_broken(
    fscc_mbuf_w_d     * const mbuf_w,
    fscc_mbuf_im2csr  * const mbuf_imap_s,
    fscc_mbuf_sv_imap * const mbuf_omap_s,
    __fp16            *       v,
    uint32_t                  c_stride,
    uint32_t                  coreid,
    uint32_t                  num_cores,
    uint32_t                  simd_factor
) {
    uint32_t mat_buf_idx = 0;
    uint32_t co_idx = 0;
    
    //-- Set ifmap pointers
    uint16_t*  col_idcs_imap = &mbuf_imap_s[mat_buf_idx].wcore_id[coreid].col_idcs[0];
    uint16_t* rptr_imap     =  mbuf_imap_s[mat_buf_idx].rptr; 
    
    //-- Compute indirected vector sum
    uint32_t ofmap; //-- TODO: repmap it to mbuf_omap_idcs
    
    unsigned long long vth_hex   = 0x4182418241824182;
    double vth_v_d = *(double*)&vth_hex;

    unsigned long long alpha_int = 0x3a663a663a663a66;  // Represents 1.0 in double precision
    double alpha = *(double*)&alpha_int;

    //-- Def. a variable to store the sum of rptr vals
    uint32_t mbuf_w_idx[num_cores];
    uint32_t mbuf_if_idx[num_cores];
    uint16_t rptr_patch[num_cores];
    double   in_curr[num_cores];
    uint16_t*  col_idcs_omap[num_cores];
    uint16_t* rptr_omap[num_cores];    
    mbuf_omap_s[mat_buf_idx].rptr[coreid] = 0;

    //-- wait to have the data in TCDM
    __rt_barrier();
    //-- Set Stream Stride
    __rt_sssr_cfg_write(__RT_SSSR_IDX_CFG(1,0,0), 1, __RT_SSSR_REG_IDX_CFG);
    __RT_SSSR_BLOCK_BEGIN
    for(uint32_t q = 0; q < OF_ROWS * OF_ROWS; q += num_cores){
        for(uint32_t j = 0; j < OF_CHAN/simd_factor; j++){

            //-- Set output pointers 
            col_idcs_omap[coreid] = &mbuf_omap_s[mat_buf_idx].wcore_id[coreid].col_idcs[j * simd_factor];
            rptr_omap[coreid]     = &mbuf_omap_s[mat_buf_idx].rptr[coreid];

            //-- Load membrane potential
            asm volatile ( 
                "fld         ft3, 0(%[v_d])            \n" 
                :
                : [v_d]"r"(v)
                : "ft3"
            );
            
            for(uint32_t i = 0; i < K * K; i++){
                //rptr_patch[coreid] = mbuf_imap_s[mbuf_if_idx[coreid]].rptr[i + coreid * K * K];
                rptr_patch[coreid] = mbuf_imap_s[0].rptr[i];
                if(rptr_patch[coreid] != 0){
            
                    //-- Set boundaries of the stream
                    __rt_sssr_cfg_write(rptr_patch[coreid] - 1, 1, __RT_SSSR_REG_BOUND_0);

                    //-- Set w_vals pointer
                    //__rt_sssr_cfg_write_ptr(mbuf_w, 1, __RT_SSSR_REG_IDX_BASE);
                    __rt_sssr_cfg_write_ptr(&mbuf_w[mbuf_w_idx[coreid]].weights[i * A_C], 1, __RT_SSSR_REG_IDX_BASE);
                    
                    //-- Set spike indices pointer
                    //__rt_sssr_cfg_write_ptr(&mbuf_imap_s[mbuf_if_idx[coreid]].wcore_id[coreid].col_idcs[i * A_C], 1, __RT_SSSR_REG_RPTR_INDIR);
                    __rt_sssr_cfg_write_ptr(&mbuf_imap_s[mbuf_if_idx[coreid]].wcore_id[coreid].col_idcs[i * A_C], 1, __RT_SSSR_REG_RPTR_INDIR);

                    //-- Start stream 
                    asm volatile (
                        //-- Frep with vfadd (SIMD), we employ 4 reduction registers
                        "frep.o     %[rptr], 1, 3, 0b0101      \n"
                        "vfadd.h     ft3, ft1, ft3             \n"
                        : 
                        : [rptr]"r"(rptr_patch[coreid] - 1)
                        : "memory", "ft3", "ft4", "ft5", "ft6", "fs0"
                    );          
                } 
            }
            
            asm volatile(
                //-- Register Reduction
                "vfadd.h     ft3, ft3, ft4             \n"
                "vfadd.h     ft5, ft5, ft6             \n"
                "vfadd.h     ft3, ft3, ft5             \n"
            
                //-- LIF activation function       
                "vfmul.r.h   ft3, ft3, %[alpha]        \n" //-- Decay   
                "vfle.h       t3, ft3, %[vth_v_d]      \n" //-- Thresholding
                "fsd         ft3, 0(%[v_d])            \n" //-- Store new membrane potential
            
                //-- Bitmasking + branch + store
                "lh           t5, 0(%[rptr_o])         \n"
                "andi         t4, t3, 1                \n" //-- Mask it
                "addi         %[co_idx], %[co_idx], 1  \n"
                "bgeu         zero, t4, 1f             \n" //-- Check, if spike --> go forward, if not jump to 1f
                "addi         t5, t5, 1                \n"
                "sh           %[co_idx], 0(%[cidcs_o]) \n" //-- Store index
            
            "1:  andi         t4, t3, 2                \n" //-- Second mask
                "addi         %[co_idx], %[co_idx], 1  \n"
                "bgeu         zero, t4, 2f             \n" //-- Check if spike
                "addi         t5, t5, 1                \n"
                "sh           %[co_idx], 4(%[cidcs_o]) \n" //-- Store Index   
            
            "2:  andi         t4, t3, 4                \n" //-- Third Mask
                "addi         %[co_idx], %[co_idx], 1  \n"
                "bgeu         zero, t4, 3f             \n" //-- Check if spike
                "addi         t5, t5, 1                \n"
                "sh           %[co_idx], 8(%[cidcs_o]) \n" //-- Store index
            
            "3:  andi         t4, t3, 8                \n" //-- Fouth Mask
                "addi         %[co_idx], %[co_idx], 1  \n"
                "bgeu         zero, t4, 4f             \n" //-- Check if spike
                "addi         t5, t5, 1                \n"
                "sh           %[co_idx], 12(%[cidcs_o])\n" //-- Store Index
            
            "4:  sh           t5, 0(%[rptr_o])         \n"
            
                //-- Reset reduction registers
                "fcvt.d.w     ft3, zero                \n"
                "fcvt.d.w     ft4, zero                \n"
                "fcvt.d.w     ft5, zero                \n"
                "fcvt.d.w     ft6, zero                \n"
            
                : [rptr_o]"+&r"(rptr_omap[coreid]), [cidcs_o]"+&r"(col_idcs_omap[coreid])
                : [v_d]"r"(v), [vth_v_d]"f"(vth_v_d), [alpha]"f"(alpha), [co_idx]"r"(co_idx)
                : "memory", "ft3", "ft4", "ft5", "ft6", "fs0", "t3", "t4", "t5"
            );
            mbuf_w_idx[coreid] ^= 1u;
            __rt_barrier();
        }
        mbuf_if_idx[coreid] ^= 1u;
        __rt_barrier();
    }
    __RT_SSSR_BLOCK_END
}


//-- FS core tiling with sparse ifmap and dense weights.
static __attribute__ ((noinline)) void fs_svi_dw_im2csr_single_row(  
    //-- dst weights
    fscc_mbuf_w_d     *  const mbuf_w,
    fscc_mbuf_im2csr_try  *        mbuf_imap_s,
    
    //-- src weights
    csr_vects_fp16_dram *const imap_src_s,
    __fp16 *                   weights_src,
    
    //-- src mempot
    __fp16*                    dram_v,

    //-- dst mempot           
    __fp16*                    mbuf_v,

    //-- Convolution data
    uint16_t                   tile_co, //-- Numebr of computed out neurons 
    uint16_t                   tile_ci, //-- Number of input channels
    uint16_t                   c_stride,//-- Stride of the convolution
    uint16_t                   k,       //-- filter si
    uint16_t                   compute_cores, //-- number of worker cores
    uint32_t                   simd_factor
){
    uint32_t w_dma_id          = 0;
    uint32_t row_dma_id        = 0;
    uint32_t mbuf_i2r_idx      = 0;
    uint32_t mbuf_w_idx        = 0;
    uint32_t rptr_acc          = 0;
    uint32_t nc_cores          = 8;
    //-- Pre-init result buffer lengths as 0
    //-- Iterate over ifmap until end is reached

    //-- Handle end of ifmap and leftovers: no fetch, do moething else:
    //-- TODO
    //-------
    uint32_t rptr_to_copy = A_W * A_H;

    //-- Transfer mem. pot to TCDM
    __rt_dma_start_1d(mbuf_v, dram_v, tile_co * simd_factor * sizeof(__fp16));

    //-- Tranfer first set of weights in TCDM
    __rt_dma_start_1d(mbuf_w[mbuf_w_idx].weights, weights_src, I2R_LEN * sizeof(double) * nc_cores);

    //-- Transfer ALL rptrs to TCDM and do the im2row on-the-fly
    for(int i = 0; i < OF_ROWS * OF_COLS; i++){ //OF_ROWS * OF_COLS
        w_dma_id = __rt_dma_start_2d(&mbuf_imap_s[mbuf_w_idx].rptr[i * K * K],  //-- dst ptr
                                    &imap_src_s->rptr[i],     //-- src ptr TODO: add support for strided conv
                                    K * sizeof(uint16_t),                       //-- size
                                    A_W * sizeof(uint16_t),                     //-- src stride   
                                    K * sizeof(uint16_t),                       //-- dst stride
                                    K                                           //-- repeat
                                );
    }
    __rt_dma_wait(w_dma_id);

    //-- Transfer first set of col idcs
    uint32_t row_idx = 0; //-- Used to change ifmap line at each csr_vect transfer to TCDM 
    for(int j = 0; j < K * K; j++){
        uint32_t rptr = mbuf_imap_s[mbuf_i2r_idx].rptr[j];
        w_dma_id = __rt_dma_start_1d(&mbuf_imap_s[mbuf_i2r_idx].col_idcs[j * A_C], imap_src_s->col_idcs[j % K + row_idx * A_W], rptr * sizeof(uint16_t));   
        rptr_acc += rptr;         
        if(j % k == 0 && j != 0)
            row_idx++;
    }
    
    mbuf_i2r_idx ^= 1u; //-- Change ifmap TCDM buffer
    mbuf_w_idx   ^= 1u; //-- Change weights TCDM buffer
    __rt_dma_wait(w_dma_id); 
    __rt_barrier(); 

    //-- Double buffering outer loop
    for(int32_t q = 0; q < A_W * A_H; q++){
        if(q > compute_cores)
            __rt_barrier();

        //__rt_barrier();
        //-- Transfer weights to TCDM in double buffering. Wegihts for all the ifmap in TCDM
        for(int32_t j = 0; j < OF_CHAN/(simd_factor * nc_cores); j++){
            w_dma_id = __rt_dma_start_1d(mbuf_w[mbuf_w_idx].weights, weights_src, I2R_LEN * sizeof(double) * nc_cores); //* nc_cores);
            mbuf_w_idx ^= 1u;
            __rt_dma_wait(w_dma_id);
            if(q < A_W * A_H - 1)
                __rt_barrier();
        }
       
        //-- Transfer ifmaps to TCDM in double buffering
        uint32_t row_idx = 0; 
        for(int32_t j = 0; j < K * K; j++){
            uint32_t rptr = mbuf_imap_s[0].rptr[j];
            w_dma_id = __rt_dma_start_1d(&mbuf_imap_s[mbuf_i2r_idx].col_idcs[rptr_acc], imap_src_s->col_idcs[j % K + row_idx * A_W + q * c_stride], rptr * sizeof(uint16_t));
            rptr_acc += rptr;
            if(j % k == 0 && j != 0)
                row_idx++;
        }
        
        __rt_dma_wait(w_dma_id);
        if(q >= A_W * A_H - 1)
            __rt_barrier();
        mbuf_i2r_idx ^= 1u;
    }
    return;

}



// Iterates over buffers as they are filled by FS
static inline void __attribute__ ((noinline)) worker_snn_mm_broken_single_row(
    fscc_mbuf_w_d     * const mbuf_w,
    fscc_mbuf_im2csr_try  * const mbuf_imap_s,
    fscc_mbuf_sv_imap * const mbuf_omap_s,
    __fp16            *       v,
    uint32_t                  c_stride,
    uint32_t                  coreid,
    uint32_t                  num_cores,
    uint32_t                  simd_factor
) {
    uint32_t mat_buf_idx = 0;
    uint32_t co_idx = 0;
    //-- wait to have the data in TCDM
    __rt_barrier();
    
    //-- Set ifmap pointers
    //uint8_t*  col_idcs_imap = &mbuf_imap_s[mat_buf_idx].wcore_id[coreid].col_idcs[0];
    //uint32_t* rptr_imap     =  mbuf_imap_s[mat_buf_idx].rptr; 
    
    //-- Compute indirected vector sum
    uint32_t ofmap; //-- TODO: repmap it to mbuf_omap_idcs
    
    unsigned long long vth_hex   = 0x4182418241824182;
    double vth_v_d = *(double*)&vth_hex;

    unsigned long long alpha_int = 0x3a663a663a663a66;  // Represents 1.0 in double precision
    double alpha = *(double*)&alpha_int;

    //-- Def. a variable to store the sum of rptr vals
    uint32_t  mbuf_w_idx[num_cores];
    uint32_t  mbuf_if_idx[num_cores];
    uint32_t  rptr_patch[num_cores];
    uint32_t  row_idx[num_cores];
    double    in_curr[num_cores];
    uint16_t* col_idcs_omap[num_cores];
    uint16_t* rptr_omap[num_cores];    
    mbuf_omap_s[mat_buf_idx].rptr[coreid] = 0;

    uint32_t nc_cores = 8;

    //-- Set Stream Stride
    __rt_sssr_cfg_write(__RT_SSSR_IDX_CFG(2,0,0), 1, __RT_SSSR_REG_IDX_CFG);
    __RT_SSSR_BLOCK_BEGIN
    for(uint32_t q = 0; q < A_W * A_H; q++){
        for(uint32_t j = 0; j < OF_CHAN/(simd_factor * nc_cores); j++){

            //-- Set output pointers 
            col_idcs_omap[coreid] = &mbuf_omap_s[mat_buf_idx].wcore_id[coreid].col_idcs[j * simd_factor];
            rptr_omap[coreid]     = &mbuf_omap_s[mat_buf_idx].rptr[coreid];

            //-- Load membrane potential
            asm volatile ( 
                "fld         ft3, 0(%[v_d])            \n" 
                :
                : [v_d]"r"(v)
                : "ft3"
            );
            
            for(uint32_t i = 0; i < K * K; i++){
                rptr_patch[coreid] = mbuf_imap_s[0].rptr[i + q * K * K];
                if(rptr_patch[coreid] != 0){

                    //-- Set boundaries of the stream
                    __rt_sssr_cfg_write(rptr_patch[coreid] - 1, 1, __RT_SSSR_REG_BOUND_0);

                    //-- Set w_vals pointer
                    //__rt_sssr_cfg_write_ptr(mbuf_w, 1, __RT_SSSR_REG_IDX_BASE);
                    __rt_sssr_cfg_write_ptr(&mbuf_w[mbuf_w_idx[coreid]].weights[coreid * I2R_LEN], 1, __RT_SSSR_REG_IDX_BASE);

                    //-- Set spike indices pointer
                    //__rt_sssr_cfg_write_ptr(mbuf_imap_s, 1, __RT_SSSR_REG_RPTR_INDIR);
                   
                    __rt_sssr_cfg_write_ptr(&mbuf_imap_s[mbuf_w_idx[coreid]].col_idcs[i * A_C], 1, __RT_SSSR_REG_RPTR_INDIR);
                    //-- Start stream 
                    asm volatile (
                        //-- Frep with vfadd (SIMD), we employ 4 reduction registers
                        "frep.o     %[rptr], 1, 3, 0b0101      \n"
                        "vfadd.h     ft3, ft1, ft3             \n"
                        : 
                        : [rptr]"r"(rptr_patch[coreid] - 1)
                        : "memory", "ft3", "ft4", "ft5", "ft6", "fs0"
                    );    
                } 
            }

            //asm volatile(
            //    //-- Register Reduction
            //    "vfadd.h     ft3, ft3, ft4             \n"
            //    "vfadd.h     ft5, ft5, ft6             \n"
            //    "vfadd.h     ft3, ft3, ft5             \n"
            //
            //    //-- LIF activation function       
            //    "vfmul.r.h   ft3, ft3, %[alpha]        \n" //-- Decay   
            //    "vfle.h       t3, ft3, %[vth_v_d]      \n" //-- Thresholding
            //    "fsd         ft3, 0(%[v_d])            \n" //-- Store new membrane potential
            //
            //    //-- Bitmasking + branch + store
            //    "lh           t5, 0(%[rptr_o])         \n"
            //    "andi         t4, t3, 1                \n" //-- Mask it
            //    "addi         %[co_idx], %[co_idx], 1  \n"
            //    "bgeu         zero, t4, 1f             \n" //-- Check, if spike --> go forward, if not jump to 1f
            //    "addi         t5, t5, 1                \n"
            //    "sh           %[co_idx], 0(%[cidcs_o]) \n" //-- Store index
            //
            //"1:  andi         t4, t3, 2                \n" //-- Second mask
            //    "addi         %[co_idx], %[co_idx], 1  \n"
            //    "bgeu         zero, t4, 2f             \n" //-- Check if spike
            //    "addi         t5, t5, 1                \n"
            //    "sh           %[co_idx], 4(%[cidcs_o]) \n" //-- Store Index   
            //
            //"2:  andi         t4, t3, 4                \n" //-- Third Mask
            //    "addi         %[co_idx], %[co_idx], 1  \n"
            //    "bgeu         zero, t4, 3f             \n" //-- Check if spike
            //    "addi         t5, t5, 1                \n"
            //    "sh           %[co_idx], 8(%[cidcs_o]) \n" //-- Store index
            //
            //"3:  andi         t4, t3, 8                \n" //-- Fouth Mask
            //    "addi         %[co_idx], %[co_idx], 1  \n"
            //    "bgeu         zero, t4, 4f             \n" //-- Check if spike
            //    "addi         t5, t5, 1                \n"
            //    "sh           %[co_idx], 12(%[cidcs_o])\n" //-- Store Index
            //
            //"4:  sh           t5, 0(%[rptr_o])         \n"
            //
            //    //-- Reset reduction registers
            //    "fcvt.d.w     ft3, zero                \n"
            //    "fcvt.d.w     ft4, zero                \n"
            //    "fcvt.d.w     ft5, zero                \n"
            //    "fcvt.d.w     ft6, zero                \n"
            //
            //    : [rptr_o]"+&r"(rptr_omap[coreid]), [cidcs_o]"+&r"(col_idcs_omap[coreid])
            //    : [v_d]"r"(v), [vth_v_d]"f"(vth_v_d), [alpha]"f"(alpha), [co_idx]"r"(co_idx)
            //    : "memory", "ft3", "ft4", "ft5", "ft6", "fs0", "t3", "t4", "t5"
            //);
            mbuf_w_idx[coreid] ^= 1u;
            __rt_barrier();
        }
        mbuf_if_idx[coreid] ^= 1u;
        __rt_barrier();
    }
    __RT_SSSR_BLOCK_END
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
    // Copy initial block of rows
    uint32_t row_dma_id = __rt_dma_start_1d(info->rowptrs, mat_ptrs + slice_start, ROW_BLOCK_SIZE * sizeof(uint32_t));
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
            __rt_dma_start_1d(mbuf[mat_buf_idx].vals, mat_vals + tcdm_rptr_start, mat_data_len * sizeof(double));
            mat_dma_id = __rt_dma_start_1d(mbuf[mat_buf_idx].idcs, mat_idcs + tcdm_rptr_start, mat_data_len * sizeof(uint16_t));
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
            row_dma_id = __rt_dma_start_1d(
                info->rowptrs + block_offs, mat_ptrs + slice_offs_base + block_offs, ROW_BLOCK_SIZE * sizeof(uint32_t));
            block_offs += ROW_BLOCK_SIZE;
        }
        // Record number of rows for later result copy-out
        mbuf[mat_buf_idx].res_len = tcdm_rptr_len;
        // Repoint buffer
        mat_buf_idx ^= 1u;
        __rt_barrier();
        // Set new shared row info for workers
        info->row_idx = slice_offs_rel;                     // Reset to start of block
        info->row_idx_start = slice_offs_rel;               // Reset to start of block
        info->row_idx_pte = row_idx_pte_next;               // Mark end of block as computed
    }
    __rt_dma_wait(mat_dma_id);
    __rt_barrier();
    // Second-to-last copy-out
    res_vals = fs_spmv_res_wb(mbuf + mat_buf_idx, res_vals);
    info->rowptrs_0 = rowprts_0_next;
    info->block_nonlast = 0;
    __rt_barrier();    // Wait for data processing (final)
    __rt_barrier();
    res_vals = fs_spmv_res_wb(mbuf + (mat_buf_idx^1), res_vals);
    __rt_dma_wait_all();
    __rt_barrier();
}