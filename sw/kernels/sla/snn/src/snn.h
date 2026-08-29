// LibSLA: The Snitch Linear Algebra library, powered by sparse SSRs
// Copyright 2021 ETH Zurich and University of Bologna.

// Author: Paul Scheffler <paulsc@iis.ee.ethz.ch>

#include <stdint.h>
//#include "../data/prob.spike_32_32_5.h"
#include "runtime.h"

typedef float v2f32 __attribute__((vector_size(8)));
typedef __fp16 v4f16 __attribute__((vector_size(8)));
typedef char v8f8 __attribute__((vector_size(8)));

#define Km 3
#define Cm 30

// ============
//    Macros
// ============

#define SLA_INDIR_FMA(raccum, raoffs, raidx, raflt, rbval, rbflt)     "slli    "#raidx", "#raidx", 3          \n     add     "#raidx", "#rbval", "#raidx"   \n     fld     "#rbflt", "#raoffs"("#raidx")  \n     fmadd.d "#raccum", "#raflt", "#rbflt", "#raccum" \n"

#define SLA_INDIR_FADD(rtgt, raoffs, raidx, raflt, rbval, rbflt)     "slli    "#raidx", "#raidx", 3          \n     add     "#raidx", "#rbval", "#raidx"   \n     fld     "#rbflt", "#raoffs"("#raidx")  \n     fadd.d  "#rtgt", "#raflt", "#rbflt"    \n"

#define SLA_INDIR_REG_FMA(raccum, raoffs, raidx, raflt, rbval, rbflt, rbshf)     "sll     "#raidx", "#raidx", "#rbshf"   \n     add     "#raidx", "#rbval", "#raidx"   \n     fld     "#rbflt", "#raoffs"("#raidx")  \n     fmadd.d "#raccum", "#raflt", "#rbflt", "#raccum" \n"

#define SLA_REDUCE_FT3_6(raccum)     "fadd.d  ft4, ft4, ft5  \n     fadd.d  ft6, ft6, ft7  \n     fadd.d  fs0, fs0, ft3  \n     fadd.d  ft4, ft4, ft6  \n     fadd.d  "#raccum", fs0, ft4 \n"

#define SLA_REDUCE_FT3_5(raccum)     "fadd.d  ft3, ft3, ft4  \n     fadd.d  ft5, ft5, ft6  \n     fadd.d  ft7, ft7, ft3  \n     fadd.d  "#raccum", ft5, ft7 \n"

#define SLA_REDUCE_FT3_4(raccum)     "fadd.d  ft3, ft3, ft4  \n     fadd.d  ft5, ft5, ft6  \n     fadd.d  "#raccum", ft3, ft5 \n"

#define SLA_REDUCE_FT4_5(raccum)     "fadd.d  ft4, ft4, ft5  \n     fadd.d  ft6, ft6, ft7  \n     fadd.d  fs0, fs0, ft4  \n     fadd.d  "#raccum", ft6, fs0 \n"

#define SLA_REDUCE_FT4_4(raccum)     "fadd.d  ft4, ft4, ft5  \n     fadd.d  ft6, ft6, ft7  \n     fadd.d  "#raccum", ft4, ft6 \n"

#define SLA_VREDUCE_FT4_4(raccum)    "vfadd.s  ft4, ft4, ft5  \n    vfadd.s  ft6, ft6, ft7  \n    vfadd.s  "#raccum", ft4, ft6 \n"

#define SLA_VREDUCE_FT3_5(raccum)    "vfadd.s  ft3, ft3, ft4  \n    vfadd.s  ft5, ft5, ft6  \n    vfadd.s  ft7, ft7, ft3  \n    vfadd.s  "#raccum", ft5, ft7 \n"

#define SLA_VREDUCE_FT4_4_16(raccum)    "vfadd.h  ft4, ft4, ft5  \n    vfadd.h  ft6, ft6, ft7  \n    vfadd.h  "#raccum", ft4, ft6 \n"

#define SLA_VREDUCE_FT3_5_16(raccum)     "vfadd.h  ft4, ft4, ft5  \n    vfadd.h  ft6, ft6, ft7  \n    vfadd.h  ft4, ft4, ft6  \n    vfadd.h  "#raccum", ft4, ft3 \n"
// =====================
// keep same column but change the b col
// =====================

//static __attribute__((always_inline)) double __sla_inl_c_sv8_dv_dotp(
//    double *    a_vals,
//    uint8_t *    a_idcs,
//    uint32_t    a_len,
//    double *    b_vals,
//    double      res_init
//) {
//    for (int i = 0; i < a_len; ++i) {
//        res_init += a_vals[i] * b_vals[a_idcs[i]];
//    }
//    return res_init;
//}

//static __attribute__((always_inline)) double __sla_inl_issr_sv8_dv_dotp(
//    double *    a_vals,
//    uint8_t *    a_idcs,
//    uint32_t    a_len,
//    double *    b_vals,
//    double      res_init
//) {
//    if (a_len == 0) return res_init;
//    __RT_SSSR_BLOCK_BEGIN
//    asm volatile (
//        "fcvt.d.w   ft3, zero               \n"
//        __RT_SSSR_SCFGWI(%[bstr], 0, __RT_SSSR_REG_STRIDE_0)
//        __RT_SSSR_SCFGWI(%[icfg], 1, __RT_SSSR_REG_IDX_CFG)
//        __RT_SSSR_SCFGWI(%[aldc], 31, __RT_SSSR_REG_BOUND_0)
//        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_IDX_BASE)
//        __RT_SSSR_SCFGWI(%[aidc], 1, __RT_SSSR_REG_RPTR_INDIR)
//        __RT_SSSR_SCFGWI(%[aval], 0, __RT_SSSR_REG_RPTR_0)
//        // Use 6 reduction registers
//        "frep.i     %[sldc], 1, 4, 0b0001   \n"
//        "fmv.d      ft4, ft3                \n"
//        "frep.o     %[aldc], 1, 5, 0b1001   \n"
//        "fmadd.d    ft3, ft1, ft0, ft3      \n"
//        SLA_REDUCE_FT3_6(%[acc])
//        : [acc]"+&f"(res_init)
//        : [aval]"r"(a_vals), [aidc]"r"(a_idcs), [aldc]"r"(a_len-1),
//          [bval]"r"(b_vals), [icfg]"r"(0), [bstr]"r"(8), [sldc]"r"(4)
//        : "memory", "ft3", "ft4", "ft5", "ft6", "ft7", "fs0"
//    );
//    __RT_SSSR_BLOCK_END
//    return res_init;
//}

//static __attribute__((always_inline)) void __sla_inl_c_sm8_dv_innerp_d(
//    double *    a_vals,
//    uint8_t *    a_idcs,
//    uint32_t *  a_ptrs,
//    uint32_t    a_rows,
//    double *    b_vals,
//    uint32_t    b_shift,
//    double *    res,
//    uint32_t    res_stride
//) {
//    for (int r = 0; r < a_rows; ++r) {
//        double acc = 0.0;
//        for (int e = a_ptrs[r]; e < a_ptrs[r+1]; ++e) {
//            acc += a_vals[e]*b_vals[a_idcs[e] << b_shift];
//        }
//        *res = acc;
//        res += res_stride;
//    }
//}

static __attribute__((always_inline)) void __sla_inl_issr_sm8_dm_bstatic(
    double *    a_vals,
    uint32_t *  a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_maj_stride,   // e.g. CSR x DR -> DR: 1
    uint32_t    b_min_shift,    // e.g. CSR x DR -> DR: log2_cols_b
    double *    res,            // e.g. CSR x DR -> DR: a_rows X 2^b_min_shift
    uint32_t    res_maj_stride, // e.g. CSR x DR -> DR: 1
    uint32_t    res_min_stride, // e.g. CSR x DR -> DR: 1 << log2_cols_b
    uint32_t    res_maj_len     // e.g. CSR x DR -> DR: 1 << log2_cols_b
) { 
    double res_val;
    __rt_sssr_cfg_write(__RT_SSSR_IDX_CFG(2,b_min_shift,0), 1, __RT_SSSR_REG_IDX_CFG);
    __rt_sssr_cfg_write(8, 0, __RT_SSSR_REG_STRIDE_0);
    for (int r = 0; r < a_rows; ++r) // change a row
    {   
        uint32_t a_elems;
        a_elems = a_ptrs[r+1] - a_ptrs[r];
        //printf("a_elems: %d\n", a_elems);
        //printf("b_min_shift: %d\n", b_min_shift);
        //printf("b_vals: %p\n", b_vals);
        if(a_elems != 0){
            //printf("b_val_ptr: %p\n", b_vals);
            for(int k = 0; k < res_maj_len; k++) // change b col (res_maj_len = 4)
            {   
                __rt_sssr_cfg_write(a_elems-1, 31, __RT_SSSR_REG_BOUND_0);
                __rt_sssr_cfg_write_ptr(b_vals, 1, __RT_SSSR_REG_IDX_BASE);
                __rt_sssr_cfg_write_ptr(a_idcs, 1, __RT_SSSR_REG_RPTR_INDIR);
                __rt_sssr_cfg_write_ptr(a_vals, 0, __RT_SSSR_REG_RPTR_0);
                __RT_SSSR_BLOCK_BEGIN // __sla_inl_issr_sv8_dv_dotp
                asm volatile (
                    "fcvt.d.w   ft3, zero               \n"
                    //__RT_SSSR_SCFGWI(%[bstr], 0, __RT_SSSR_REG_STRIDE_0)         
                    //__RT_SSSR_SCFGWI(%[aldc], 31, __RT_SSSR_REG_BOUND_0)
                    //__RT_SSSR_SCFGWI(%[icfg], 1, __RT_SSSR_REG_IDX_CFG)
                    //__RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_IDX_BASE)
                    //__RT_SSSR_SCFGWI(%[aidc], 1, __RT_SSSR_REG_RPTR_INDIR)
                    //__RT_SSSR_SCFGWI(%[aval], 0, __RT_SSSR_REG_RPTR_0)
                    // Use 4 reduction registers
                    "frep.i     %[sldc], 1, 2, 0b0001   \n"
                    "fmv.d      ft4, ft3                \n"
                    "frep.o     %[aldc], 1, 3, 0b1001   \n"
                    "fmadd.d    ft3, ft1, ft0, ft3      \n"
                    SLA_REDUCE_FT3_4(%[acc])
                    : [acc]"+&f"(res_val)
                    : [aval]"r"(a_vals), [aidc]"r"(a_idcs), [aldc]"r"(a_elems-1),
                      [bval]"r"(b_vals), [icfg]"r"(2), [bstr]"r"(8), [sldc]"r"(2)
                    : "memory", "ft3", "ft4", "ft5", "ft6", "ft7", "fs0"
                );
                __RT_SSSR_BLOCK_END
                *res = res_val;
                res    += 1;
                b_vals += 1; 
            }
        }
        a_idcs += a_elems;
        a_vals += a_elems;
        b_vals -= res_maj_len;
    }
}

/*
static __attribute__((noinline)) void sla_issr_sm32_dmp2_example(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_maj_stride,   // e.g. CSR x DR -> DR: 1
    uint32_t    b_min_shift,    // e.g. CSR x DR -> DR: log2_cols_b
    double *    res,            // e.g. CSR x DR -> DR: a_rows X 2^b_min_shift
    uint32_t    res_maj_stride, // e.g. CSR x DR -> DR: 1
    uint32_t    res_min_stride, // e.g. CSR x DR -> DR: 1 << log2_cols_b
    uint32_t    res_maj_len     // e.g. CSR x DR -> DR: 1 << log2_cols_b
) {
    //printf("b_vals_ptr %p\n", b_vals);
    for (int i = 0; i < res_maj_len; ++i) {
        // Internal shiftable CsrMV loop
        __sla_inl_issr_sm32_dv_innerp_d(
           a_vals, a_idcs, a_ptrs, a_rows,
           b_vals, b_min_shift,
           res, res_min_stride
        );
        // Advance result and dense column
        b_vals += b_maj_stride;
        res += res_maj_stride;
    }
}

static __attribute__((noinline)) void sla_issr_sm32_dmp2_bstatic(
    double *    a_vals,
    uint32_t *  a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_maj_stride,   // e.g. CSR x DR -> DR: 1
    uint32_t    b_min_shift,    // e.g. CSR x DR -> DR: log2_cols_b
    double *    res,            // e.g. CSR x DR -> DR: a_rows X 2^b_min_shift
    uint32_t    res_maj_stride, // e.g. CSR x DR -> DR: 1
    uint32_t    res_min_stride, // e.g. CSR x DR -> DR: 1 << log2_cols_b
    uint32_t    res_maj_len     // e.g. CSR x DR -> DR: 1 << log2_cols_b
) {
    const uint32_t* rlst = a_ptrs + a_rows;
    __rt_sssr_cfg_write(__RT_SSSR_IDX_CFG(2,b_shift,0), 1, __RT_SSSR_REG_IDX_CFG);
    __rt_sssr_cfg_write(8, 0, __RT_SSSR_REG_STRIDE_0);
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        // Load base row pointer
        "lw         t3, rml               \n" // B col number (internal loop limit)
        "lw         t4, 0(%[rptr])        \n" // t4 <-- a_ptr[0]
        "lw         t5, 4(%[rptr])        \n" // t1 <-- a_ptr[1]
        // Handle empty cases
        "lw         t6, 0(%[rlst])        \n" // t6 <-- a_ptr[nnz] 
        "beq        %[rptr], %[rlst], 10f \n" // No rows: exit
        "beq        t4, t6, 55f           \n" // No nonzeroes: go through motions to write zeros without SSR setup
        // SSR setup
    "12: sub        t5, t5, t4            \n" // t5 <-- a_ptr[1]- a_ptr[0]
        __RT_SSSR_SCFGWI(t5, 31, __RT_SSSR_REG_BOUND_0) 
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_IDX_BASE) 
        "slli       t6, t4, 1             \n"
        "add        t6, %[aidc], t6       \n"     // offset indices to first row
        __RT_SSSR_SCFGWI(t6, 1, __RT_SSSR_REG_RPTR_INDIR)
        "slli       t6, t4, 3           \n"
        "add        t6, %[aval], t6     \n"     // Offset values to first row
        __RT_SSSR_SCFGWI(t6, 0, __RT_SSSR_REG_RPTR_0)
        
        // Prepare first iteration: load row end pointer, initialize ft3
    "55: fmv.d      ft3, %[f0]          \n"
        "j          11f                 \n"
        // Row loop reentry: iterate result

        // Row loop start
    "11: addi       %[rptr], %[rptr], 4 \n"
        "ble        t5, t4, 0f          \n"     // a_ptrs[r+1] == a_ptrs[r] --> empty
        "sub        t6, t5, t4          \n"
        "mv         t4, t5              \n"
        "lw         t5, 4(%[rptr])      \n"
        "fmadd.d    ft4, ft1, ft0, %[f0]\n"
        "beq        t6, %[c1], 1f       \n"     // a_ptrs[r+1] == a_ptrs[r] + 1 --> 1 elem
        "beq        t6, %[c2], 2f       \n"     // a_ptrs[r+1] == a_ptrs[r] + 1 --> 2 elems
        "beq        t6, %[c3], 3f       \n"     // a_ptrs[r+1] == a_ptrs[r] + 1 --> 3 elems

        // Computes on ft3..ft6 (4 regs)
        "fmadd.d    ft5, ft1, ft0, %[f0]\n"
        "fmadd.d    ft6, ft1, ft0, %[f0]\n"
        "addi       t6, t6, -4          \n"
        "frep.o     t6, 1, 3, 0b1001    \n"
        "fmadd.d    ft3, ft1, ft0, ft3  \n"
        SLA_REDUCE_FT3_4(ft4)
        "fmv.d      ft3, %[f0]          \n"     // Reset reg here to relax reduction dependency
        "fsd        ft4, 0 (%[res])     \n"
        "bne        t3, zero, 12f       \n" // if(rml != 0) jump
        "add        %[b_val], %[b_val], 8 \n"
        "add        %[res], %[res], %[rstr]\n"
        "bne        %[rptr], %[rlst], 9b\n"


        "j          10f                 \n"
        // For <4 elements, reduction not worth the overhead
    "3:  fmadd.d    ft4, ft1, ft0, ft4  \n"
    "2:  fmadd.d    ft4, ft1, ft0, ft4  \n"
    "1:  fsd        ft4, 0 (%[res])     \n"
        "bne        t3, zero, 12f       \n" // if(rml != 0) jump
        "bne        %[rptr], %[rlst], 9b\n"
        "j          10f                 \n"
    "0:  mv         t4, t5              \n"
        "lw         t5, 4(%[rptr])      \n"
        "fsd        %[f0], 0 (%[res])   \n"
        "bne        t3, zero, 12f       \n" // if(rml != 0) jump
        "bne        %[rptr], %[rlst], 9b\n"
        "j          10f                 \n"
    "10:"
        :   [rptr]"+&r"(a_ptrs), [res]"+&r"(res), [rlst]"+&r"(rlst)
        :   [c1]"r"(1), [c2]"r"(2), [c3]"r"(3), [c4]"r"(4), [c5]"r"(5),
            [aval]"r"(a_vals), [aidc]"r"(a_idcs), [bval]"r"(b_vals),
            [f0]"f"(0.0), [rstr]"r"(res_stride << 3), [rml]"+&r"(res_maj_len)
        :   "memory", "t4", "t5", "t6",
            "ft3", "ft4", "ft5", "ft6", "ft7", "fs0"
    );
    __RT_SSSR_BLOCK_END
}


static __attribute__((always_inline)) void __sla_inl_issr_sm32_dv_b_static(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_shift,
    double *    res,
    uint32_t    res_stride
) {
    //printf("b_vals: %p\n", b_vals);
    //printf("b_shift: %d\n", b_shift);
    const uint32_t* rlst = a_ptrs + a_rows;
    __rt_sssr_cfg_write(__RT_SSSR_IDX_CFG(2,b_shift,0), 1, __RT_SSSR_REG_IDX_CFG);
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        // Load base row pointer
        "lw         t4, 0(%[rptr])      \n"
        // Handle empty cases
        "lw         t6, 0(%[rlst])      \n"
        "beq        %[rptr], %[rlst], 10f \n"   // No rows: exit
        "beq        t4, t6, 55f         \n"     // No nonzeroes: go through motions to write zeros without SSR setup
        // SSR setup
        "sub        t6, t6, t4          \n"
        "addi       t6, t6, -1          \n"     // prestore nnz-1
        __RT_SSSR_SCFGWI(t6, 31, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_IDX_BASE)
        "li         t6, 8               \n"     // prestore 8
        __RT_SSSR_SCFGWI(t6, 0, __RT_SSSR_REG_STRIDE_0)
        "slli       t6, t4, 1           \n"
        "add        t6, %[aidc], t6     \n"     // offset indices to first row
        __RT_SSSR_SCFGWI(t6, 1, __RT_SSSR_REG_RPTR_INDIR)
        "slli       t6, t4, 3           \n"
        "add        t6, %[aval], t6     \n"     // Offset values to first row
        __RT_SSSR_SCFGWI(t6, 0, __RT_SSSR_REG_RPTR_0)
        // Prepare first iteration: load row end pointer, initialize ft3
    "55: lw         t5, 4(%[rptr])      \n"
        "fmv.d      ft3, %[f0]          \n"
        "j          11f                 \n"
        // Row loop reentry: iterate result
    "9:  add        %[res], %[res], %[rstr]\n"
        // Row loop start
    "11: addi       %[rptr], %[rptr], 4 \n"
        "ble        t5, t4, 0f          \n"     // a_ptrs[r+1] == a_ptrs[r] --> empty
        "sub        t6, t5, t4          \n"
        "mv         t4, t5              \n"
        "lw         t5, 4(%[rptr])      \n"
        "fmadd.d    ft4, ft1, ft0, %[f0]\n"
        "beq        t6, %[c1], 1f       \n"     // a_ptrs[r+1] == a_ptrs[r] + 1 --> 1 elem
        "beq        t6, %[c2], 2f       \n"     // a_ptrs[r+1] == a_ptrs[r] + 1 --> 2 elems
        "beq        t6, %[c3], 3f       \n"     // a_ptrs[r+1] == a_ptrs[r] + 1 --> 3 elems

        // Computes on ft3..ft6 (4 regs)
        "fmadd.d    ft5, ft1, ft0, %[f0]\n"
        "fmadd.d    ft6, ft1, ft0, %[f0]\n"
        "addi       t6, t6, -4          \n"
        "frep.o     t6, 1, 3, 0b1001    \n"
        "fmadd.d    ft3, ft1, ft0, ft3  \n"
        SLA_REDUCE_FT3_4(ft4)

        "fmv.d      ft3, %[f0]          \n"     // Reset reg here to relax reduction dependency
        "fsd        ft4, 0 (%[res])     \n"
        "bne        %[rptr], %[rlst], 9b\n"
        "j          10f                 \n"
        // For <4 elements, reduction not worth the overhead
    "3:  fmadd.d    ft4, ft1, ft0, ft4  \n"
    "2:  fmadd.d    ft4, ft1, ft0, ft4  \n"
    "1:  fsd        ft4, 0 (%[res])     \n"
        "bne        %[rptr], %[rlst], 9b\n"
        "j          10f                 \n"
    "0:  mv         t4, t5              \n"
        "lw         t5, 4(%[rptr])      \n"
        "fsd        %[f0], 0 (%[res])   \n"
        "bne        %[rptr], %[rlst], 9b\n"
        "j          10f                 \n"

    "10:"
        :   [rptr]"+&r"(a_ptrs), [res]"+&r"(res), [rlst]"+&r"(rlst)
        :   [c1]"r"(1), [c2]"r"(2), [c3]"r"(3), [c4]"r"(4), [c5]"r"(5),
            [aval]"r"(a_vals), [aidc]"r"(a_idcs), [bval]"r"(b_vals),
            [f0]"f"(0.0), [rstr]"r"(res_stride << 3)
        :   "memory", "t4", "t5", "t6",
            "ft3", "ft4", "ft5", "ft6", "ft7", "fs0"
    );
    __RT_SSSR_BLOCK_END
}
*/


static __attribute__((always_inline)) void __sla_inl_c_sm8_dm_bstatic(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_maj_stride,   // e.g. CSR x DR -> DR: 1
    uint32_t    b_min_shift,    // e.g. CSR x DR -> DR: log2_cols_b
    double *    res,            // e.g. CSR x DR -> DR: a_rows X 2^b_min_shift
    uint32_t    res_maj_stride, // e.g. CSR x DR -> DR: 1
    uint32_t    res_min_stride, // e.g. CSR x DR -> DR: 1 << log2_cols_b
    uint32_t    res_maj_len     // e.g. CSR x DR -> DR: 1 << log2_cols_b
) {
    for (int r = 0; r < a_rows; ++r) 
    { // change a row
        for(int k = 0; k < res_maj_len; k++)
        { // change b col
            double acc = 0.0;
            for (int e = a_ptrs[r]; e < a_ptrs[r+1]; ++e) 
                acc += a_vals[e]*b_vals[a_idcs[e] << b_min_shift];        
            *res    = acc;
            res    += 1;
            b_vals += 1; 
        }
        b_vals -= res_maj_len;
    }
}

//static __attribute__((always_inline)) void __sla_inl_c_sm8_dmp2_innerp_d(
//    double *    a_vals,
//    uint8_t *    a_idcs,
//    uint32_t *  a_ptrs,
//    uint32_t    a_rows,
//    double *    b_vals,
//    uint32_t    b_maj_stride,   // e.g. CSR x DR -> DR: 1
//    uint32_t    b_min_shift,    // e.g. CSR x DR -> DR: log2_cols_b
//    double *    res,            // e.g. CSR x DR -> DR: a_rows X 2^b_min_shift
//    uint32_t    res_maj_stride, // e.g. CSR x DR -> DR: 1
//    uint32_t    res_min_stride, // e.g. CSR x DR -> DR: 1 << log2_cols_b
//    uint32_t    res_maj_len     // e.g. CSR x DR -> DR: 1 << log2_cols_b
//) {
//    for (int i = 0; i < res_maj_len; ++i) {
//        // Internal shiftable CsrMV loop
//        __sla_inl_c_sm8_dv_innerp_d(
//           a_vals, a_idcs, a_ptrs, a_rows,
//           b_vals, b_min_shift,
//           res, res_min_stride
//        );
//        // Advance result and dense column
//        b_vals += b_maj_stride;
//        res += res_maj_stride;
//    }
//}

// ======================
//    sv8_dv_dotp
// ======================

static __attribute__((always_inline)) double __sla_inl_c_sv8_dv_dotp(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals,
    double      res_init
) {
    for (int i = 0; i < a_len; ++i) {
        res_init += a_vals[i] * b_vals[a_idcs[i]];
    }
    return res_init;
}

static __attribute__((always_inline)) double __sla_inl_opt_sv8_dv_dotp(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals,
    double      res_init
) {
    asm volatile (
        "lbu t0, 0(%[aidc])          \n"
    "1:  lbu t1, 1(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 1\n"
        "addi   %[aval], %[aval], 8     \n"
        "fld    ft0, -8(%[aval])        \n"
        SLA_INDIR_FMA(%[acc], 0, t0, ft0, %[bval], ft1)
        "beq    %[avpt], %[aval], 2f    \n"
        "lbu t0, 1(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 1\n"
        "addi   %[aval], %[aval], 8     \n"
        "fld    ft0, -8(%[aval])        \n"
        SLA_INDIR_FMA(%[acc], 0, t1, ft0, %[bval], ft1)
        "bne    %[avpt], %[aval], 1b    \n 2:"
        : [acc]"+&f"(res_init), [aidc]"+&r"(a_idcs), [aval]"+&r"(a_vals)
        : [avpt]"r"(a_vals + a_len), [bval]"r"(b_vals)
        : "memory", "t0", "t1", "ft0", "ft1"
    );
    return res_init;
}

static __attribute__((always_inline)) double __sla_inl_ssr_sv8_dv_dotp(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals,
    double      res_init
) {
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        __RT_SSSR_SCFGWI(%[c8], 1, __RT_SSSR_REG_STRIDE_0)
        __RT_SSSR_SCFGWI(%[aldc], 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 1, __RT_SSSR_REG_RPTR_0)
        "lbu t0, 0(%[aidc])          \n"
    "1:  lbu t1, 1(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 1\n"
        SLA_INDIR_FMA(%[acc], 0, t0, ft1, %[bval], ft3)
        "beq    %[aipt], %[aidc], 2f    \n"
        "lbu t0, 1(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 1\n"
        SLA_INDIR_FMA(%[acc], 0, t1, ft1, %[bval], ft3)
        "bne    %[aipt], %[aidc], 1b    \n 2:"
        : [acc]"+&f"(res_init), [aidc]"+&r"(a_idcs), [aval]"+&r"(a_vals)
        : [aldc]"r"(a_len - 1), [aipt]"r"(a_idcs + a_len), [bval]"r"(b_vals), [c8]"r"(8)
        : "memory", "t0", "t1", "ft3"
    );
    __RT_SSSR_BLOCK_END
    return res_init;
}

static __attribute__((always_inline)) double __sla_inl_issr_sv8_dv_dotp(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals,
    double      res_init
) {
    if (a_len == 0) return res_init;
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        "fcvt.d.w   ft3, zero               \n"
        __RT_SSSR_SCFGWI(%[bstr], 0, __RT_SSSR_REG_STRIDE_0)
        __RT_SSSR_SCFGWI(%[icfg], 1, __RT_SSSR_REG_IDX_CFG)
        __RT_SSSR_SCFGWI(%[aldc], 31, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[aidc], 1, __RT_SSSR_REG_RPTR_INDIR)
        __RT_SSSR_SCFGWI(%[aval], 0, __RT_SSSR_REG_RPTR_0)
        // Use 6 reduction registers
        "frep.i     %[sldc], 1, 4, 0b0001   \n"
        "fmv.d      ft4, ft3                \n"
        "frep.o     %[aldc], 1, 5, 0b1001   \n"
        "fmadd.d    ft3, ft1, ft0, ft3      \n"
        SLA_REDUCE_FT3_6(%[acc])
        : [acc]"+&f"(res_init)
        : [aval]"r"(a_vals), [aidc]"r"(a_idcs), [aldc]"r"(a_len-1),
          [bval]"r"(b_vals), [icfg]"r"(0), [bstr]"r"(8), [sldc]"r"(4)
        : "memory", "ft3", "ft4", "ft5", "ft6", "ft7", "fs0"
    );
    __RT_SSSR_BLOCK_END
    return res_init;
}

// ======================
//    sv8_dv_accum
// ======================

// Results will be accumulated onto b_vals.
// If the trget result is *not* b_vals, b_vals must be copied beforehand!

static __attribute__((always_inline)) void __sla_inl_c_sv8_dv_accum(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals
) {
    for (int i = 0; i < a_len; ++i) {
        double* b_val = b_vals + a_idcs[i];
        *b_val = a_vals[i] + *b_val;
    }
}

static __attribute__((always_inline)) void __sla_inl_opt_sv8_dv_accum(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals
) {
    asm volatile (
        "lbu t0, 0(%[aidc])          \n"
    "1:  lbu t1, 1(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 1\n"
        "addi   %[aval], %[aval], 8     \n"
        "fld    ft0, -8(%[aval])        \n"
        SLA_INDIR_FADD(ft2, 0, t0, ft0, %[bval], ft1)
        "fsd     ft2, 0(t0)             \n"
        "beq    %[avpt], %[aval], 2f    \n"
        "lbu t0, 1(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 1\n"
        "addi   %[aval], %[aval], 8     \n"
        "fld    ft0, -8(%[aval])        \n"
        SLA_INDIR_FADD(ft2, 0, t1, ft0, %[bval], ft1)
        "fsd     ft2, 0(t1)             \n"
        "bne    %[avpt], %[aval], 1b    \n 2:"
        : [aidc]"+&r"(a_idcs), [aval]"+&r"(a_vals)
        : [avpt]"r"(a_vals + a_len), [bval]"r"(b_vals)
        : "memory", "t0", "t1", "ft0", "ft1", "ft2"
    );
}

static __attribute__((always_inline)) void __sla_inl_ssr_sv8_dv_accum(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals
) {
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        __RT_SSSR_SCFGWI(%[c8], 1, __RT_SSSR_REG_STRIDE_0)
        __RT_SSSR_SCFGWI(%[aldc], 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 1, __RT_SSSR_REG_RPTR_0)
        "lbu t0, 0(%[aidc])          \n"
    "1:  lbu t1, 1(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 1\n"
        SLA_INDIR_FADD(ft4, 0, t0, ft1, %[bval], ft3)
        "fsd     ft4, 0(t0)             \n"
        "beq    %[aipt], %[aidc], 2f    \n"
        "lbu t0, 1(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 1\n"
        SLA_INDIR_FADD(ft4, 0, t1, ft1, %[bval], ft3)
        "fsd     ft4, 0(t1)             \n"
        "bne    %[aipt], %[aidc], 1b    \n 2:"
        : [aidc]"+&r"(a_idcs), [aval]"+&r"(a_vals)
        : [aldc]"r"(a_len - 1), [aipt]"r"(a_idcs + a_len), [bval]"r"(b_vals), [c8]"r"(8)
        : "memory", "t0", "t1", "ft3", "ft4"
    );
    __RT_SSSR_BLOCK_END
}

static __attribute__((always_inline)) void __sla_inl_issr_sv8_dv_accum(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals
) {
    if (a_len == 0) return;
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        __RT_SSSR_SCFGWI(%[bstr], 2, __RT_SSSR_REG_STRIDE_0)
        __RT_SSSR_SCFGWI(%[icfg], 31, __RT_SSSR_REG_IDX_CFG)
        __RT_SSSR_SCFGWI(%[aldc], 31, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[aidc], 1, __RT_SSSR_REG_RPTR_INDIR)
        __RT_SSSR_SCFGWI(%[bval], 0, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[aidc], 0, __RT_SSSR_REG_WPTR_INDIR)
        __RT_SSSR_SCFGWI(%[aval], 2, __RT_SSSR_REG_RPTR_0)
        "frep.o     %[aldc], 1, 1, 0    \n"
        "fadd.d     ft0, ft1, ft2       \n"
        ::[aval]"r"(a_vals), [aidc]"r"(a_idcs), [aldc]"r"(a_len-1),
          [bval]"r"(b_vals), [icfg]"r"(0), [bstr]"r"(8), [sldc]"r"(4)
        : "memory"
    );
    __RT_SSSR_BLOCK_END
}

// ==========================
//    sm8_dv_innerp_d
// ==========================

static __attribute__((always_inline)) void __sla_inl_c_sm8_dv_innerp_d(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_shift,
    double *    res,
    uint32_t    res_stride
) {
    for (int r = 0; r < a_rows; ++r) {
        double acc = 0.0;
        for (int e = a_ptrs[r]; e < a_ptrs[r+1]; ++e) {
            acc += a_vals[e]*b_vals[a_idcs[e] << b_shift];
        }
        *res = acc;
        res += res_stride;
    }
}

static __attribute__((always_inline)) void __sla_inl_opt_sm8_dv_innerp_d(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_shift,
    double *    res,
    uint32_t    res_stride
) {
    if (a_rows == 0) return;
    asm volatile (
        // Make copies of result and base address, Preload first row pointer
        "lw     t3, 0(%[aptr])      \n"
        "addi   %[aptr], %[aptr], 4 \n"
        "lw     t2, 0(%[aptr])      \n"
        "slli   t4, t3, 0x3         \n"
        "slli   t1, t3, 0      \n"
        "add    t4, t4, %[aval]     \n"
        "add    t1, t1, %[aidc]     \n"
        "fmv.d  ft3, %[f0]          \n"
        "ble    t2, t3, 2f          \n"
        "j      3f                  \n"
        // Outer loop over rows (previous result store here)
    "0:  lw     t2, 4(%[aptr])      \n"
        "addi   %[aptr], %[aptr], 4 \n"
        "fsd    ft3, 0 (%[res])     \n"
        "add    %[res], %[res], %[rstr] \n"
        "fmv.d  ft3, %[f0]          \n"
        "ble    t2, t3, 2f          \n"
        // Inner loop setup: skipped on empty row
    "3:  lbu t5, 0(t1)           \n"
        "mv     t3, t2              \n"
        "slli   t2, t2, 0x3         \n"
        "add    t2,  t2, %[aval]    \n"
        // Inner loop over elements in row
    "1:  addi   t1, t1, 1      \n"
        "lbu t0, 0(t1)           \n"
        "addi   t4, t4, 8           \n"
        "fld    ft0, -8(t4)         \n"
        SLA_INDIR_REG_FMA(ft3, 0, t5, ft0, %[bval], ft1, %[bshf])
        "beq    t2, t4, 2f          \n"
        "addi   t1, t1, 1      \n"
        "lbu t5, 0(t1)           \n"
        "addi   t4, t4, 8           \n"
        "fld    ft0, -8(t4)         \n"
        SLA_INDIR_REG_FMA(ft3, 0, t0, ft0, %[bval], ft1, %[bshf])
        "bne    t2, t4, 1b          \n"
        // Iterate row or store final value
    "2:  bne    %[aptr], %[apte], 0b\n"
        "fsd    ft3, 0 (%[res])     \n"
        : [res]"+&r"(res), [aptr]"+&r"(a_ptrs)
        : [apte]"r"(a_ptrs+a_rows), [aval]"r"(a_vals), [aidc]"r"(a_idcs), [bval]"r"(b_vals),
          [f0]"f"(0.0), [rstr]"r"(res_stride << 3), [bshf]"r"(b_shift + 3)
        : "memory", "t0", "t1", "t2", "t3", "t4", "t5", "ft0", "ft1", "ft3"
    );
}

static __attribute__((always_inline)) void __sla_inl_ssr_sm8_dv_innerp_d(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_shift,
    double *    res,
    uint32_t    res_stride
) {
    if (a_rows == 0) return;
    uint32_t a_ptrs0 = a_ptrs[0];
    uint32_t * a_ptrsl = a_ptrs + a_rows;
    uint32_t len = *a_ptrsl - a_ptrs0 - 1;
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        // If no elements in rows: skip SSR setup
        "beqz   %[len], 55f         \n"
        // Set up SSR 0
        "li     t0, 8               \n"
        __RT_SSSR_SCFGWI(t0, 1, __RT_SSSR_REG_STRIDE_0)
        __RT_SSSR_SCFGWI(%[len], 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 1, __RT_SSSR_REG_RPTR_0)
        // Make copies of result and base address, Preload first row pointer
    "55: lw     t3, 0(%[aptr])      \n"
        "addi   %[aptr], %[aptr], 4 \n"
        "lw     t2, 0(%[aptr])      \n"
        "slli   t1, t3, 0      \n"
        "add    t1, t1, %[aidc]     \n"
        "fmv.d  ft3, %[f0]          \n"
        // Enable SSRs
        "ble    t2, t3, 2f          \n"
        "j      3f                  \n"
        // Outer loop over rows (previous result store here)
    "0:  lw     t2, 4(%[aptr])      \n"
        "addi   %[aptr], %[aptr], 4 \n"
        "fsd    ft3, 0 (%[res])     \n"
        "add    %[res], %[res], %[rstr] \n"
        "fmv.d  ft3, %[f0]          \n"
        "ble    t2, t3, 2f          \n"
        // Inner loop setup: skipped on empty row
    "3:  lbu t5, 0(t1)           \n"
        "mv     t3, t2              \n"
        "lbu t0, 1(t1)      \n"
        "slli   t2, t2, 0      \n"
        "add    t2,  t2, %[aidc]    \n"
    "1:  addi   t1, t1, 1      \n"
        "lbu t6, 1(t1)      \n"
        SLA_INDIR_REG_FMA(ft3, 0, t5, ft1, %[bval], ft4, %[bshf])
        "beq    t2, t1, 2f          \n"
        "addi   t1, t1, 1      \n"
        "lbu t5, 1(t1)      \n"
        SLA_INDIR_REG_FMA(ft3, 0, t0, ft1, %[bval], ft4, %[bshf])
        "beq    t2, t1, 2f          \n"
        "addi   t1, t1, 1      \n"
        "lbu t0, 1(t1)      \n"
        SLA_INDIR_REG_FMA(ft3, 0, t6, ft1, %[bval], ft4, %[bshf])
        "bne    t2, t1, 1b          \n"
        // Iterate row or store final value
    "2:  bne    %[aptr], %[aptl], 0b\n"
        "fsd    ft3, 0 (%[res])     \n"
        : [res]"+&r"(res), [aptr]"+&r"(a_ptrs)
        : [aptl]"r"(a_ptrsl), [aval]"r"(a_vals+a_ptrs0), [aidc]"r"(a_idcs), [bval]"r"(b_vals),
          [f0]"f"(0.0), [len]"r"(len), [rstr]"r"(res_stride << 3), [bshf]"r"(b_shift + 3)
        : "memory", "t0", "t1", "t2", "t3", "t5", "t6", "ft3", "ft4"
    );
    __RT_SSSR_BLOCK_END
}

static __attribute__((always_inline)) void __sla_inl_issr_sm8_dv_innerp_d(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_shift,
    double *    res,
    uint32_t    res_stride
) {
    const uint32_t* rlst = a_ptrs + a_rows;
    __rt_sssr_cfg_write(__RT_SSSR_IDX_CFG(0,b_shift,0), 1, __RT_SSSR_REG_IDX_CFG);
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        // Load base row pointer
        "lw         t4, 0(%[rptr])      \n"
        // Handle empty cases
        "lw         t6, 0(%[rlst])      \n"
        "beq        %[rptr], %[rlst], 10f \n"   // No rows: exit
        "beq        t4, t6, 55f         \n"     // No nonzeroes: go through motions to write zeros without SSR setup
        // SSR setup
        "sub        t6, t6, t4          \n"
        "addi       t6, t6, -1          \n"     // prestore nnz-1
        __RT_SSSR_SCFGWI(t6, 31, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_IDX_BASE)
        "li         t6, 8               \n"     // prestore 8
        __RT_SSSR_SCFGWI(t6, 0, __RT_SSSR_REG_STRIDE_0)
        "slli       t6, t4, 1           \n"
        "add        t6, %[aidc], t6     \n"     // offset indices to first row
        __RT_SSSR_SCFGWI(t6, 1, __RT_SSSR_REG_RPTR_INDIR)
        "slli       t6, t4, 3           \n"
        "add        t6, %[aval], t6     \n"     // Offset values to first row
        __RT_SSSR_SCFGWI(t6, 0, __RT_SSSR_REG_RPTR_0)
        // Prepare first iteration: load row end pointer, initialize ft3
    "55: lw         t5, 4(%[rptr])      \n"
        "fmv.d      ft3, %[f0]          \n"
        "j          11f                 \n"
        // Row loop reentry: iterate result
    "9:  add        %[res], %[res], %[rstr]\n"
        // Row loop start
    "11: addi       %[rptr], %[rptr], 4 \n"
        "ble        t5, t4, 0f          \n"     // a_ptrs[r+1] == a_ptrs[r] --> empty
        "sub        t6, t5, t4          \n"
        "mv         t4, t5              \n"
        "lw         t5, 4(%[rptr])      \n"
        "fmadd.d    ft4, ft1, ft0, %[f0]\n"
        "beq        t6, %[c1], 1f       \n"     // a_ptrs[r+1] == a_ptrs[r] + 1 --> 1 elem
        "beq        t6, %[c2], 2f       \n"     // a_ptrs[r+1] == a_ptrs[r] + 1 --> 2 elems
        "beq        t6, %[c3], 3f       \n"     // a_ptrs[r+1] == a_ptrs[r] + 1 --> 3 elems

        // Computes on ft3..fs0 (6 regs)
        "frep.i     %[c2], 1, 3, 0b001  \n"
        "fmadd.d    ft5, ft1, ft0, %[f0]\n"
        "beq        t6, %[c4], 4f       \n"     // a_ptrs[r+1] == a_ptrs[r] + 1 --> 4 elems
        "fmadd.d    fs0, ft1, ft0, %[f0]\n"
        "beq        t6, %[c5], 5f       \n"     // a_ptrs[r+1] == a_ptrs[r] + 1 --> 5 elems
        "addi       t6, t6, -6          \n"
        "frep.o     t6, 1, 5, 0b1001    \n"
        "fmadd.d    ft3, ft1, ft0, ft3  \n"
        SLA_REDUCE_FT3_6(ft4)

        "fmv.d      ft3, %[f0]          \n"     // Reset reg here to relax reduction dependency
        "fsd        ft4, 0 (%[res])     \n"
        "bne        %[rptr], %[rlst], 9b\n"
        "j          10f                 \n"
        // For <4 elements, reduction not worth the overhead
    "3:  fmadd.d    ft4, ft1, ft0, ft4  \n"
    "2:  fmadd.d    ft4, ft1, ft0, ft4  \n"
    "1:  fsd        ft4, 0 (%[res])     \n"
        "bne        %[rptr], %[rlst], 9b\n"
        "j          10f                 \n"
    "0:  mv         t4, t5              \n"
        "lw         t5, 4(%[rptr])      \n"
        "fsd        %[f0], 0 (%[res])   \n"
        "bne        %[rptr], %[rlst], 9b\n"
        "j          10f                 \n"

        // For 4+ elements, reduce
    "4:" SLA_REDUCE_FT4_4(ft4)
        "fsd        ft4, 0 (%[res])     \n"
        "bne        %[rptr], %[rlst], 9b\n"
        "j          10f                 \n"
    "5:" SLA_REDUCE_FT4_5(ft4)
        "fsd        ft4, 0 (%[res])     \n"
        "bne        %[rptr], %[rlst], 9b\n"
        "j          10f                 \n"
    "10:"
        :   [rptr]"+&r"(a_ptrs), [res]"+&r"(res), [rlst]"+&r"(rlst)
        :   [c1]"r"(1), [c2]"r"(2), [c3]"r"(3), [c4]"r"(4), [c5]"r"(5),
            [aval]"r"(a_vals), [aidc]"r"(a_idcs), [bval]"r"(b_vals),
            [f0]"f"(0.0), [rstr]"r"(res_stride << 3)
        :   "memory", "t4", "t5", "t6",
            "ft3", "ft4", "ft5", "ft6", "ft7", "fs0"
    );
    __RT_SSSR_BLOCK_END
}

// ==========================
//    sm8_dm_innerp_d
// ==========================


static __attribute__((always_inline)) void __sla_inl_c_sm8_dmp2_innerp_d(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_maj_stride,   // e.g. CSR x DR -> DR: 1
    uint32_t    b_min_shift,    // e.g. CSR x DR -> DR: log2_cols_b
    double *    res,            // e.g. CSR x DR -> DR: a_rows X 2^b_min_shift
    uint32_t    res_maj_stride, // e.g. CSR x DR -> DR: 1
    uint32_t    res_min_stride, // e.g. CSR x DR -> DR: 1 << log2_cols_b
    uint32_t    res_maj_len     // e.g. CSR x DR -> DR: 1 << log2_cols_b
) {
    for (int i = 0; i < res_maj_len; ++i) {
        // Internal shiftable CsrMV loop
        __sla_inl_c_sm8_dv_innerp_d(
           a_vals, a_idcs, a_ptrs, a_rows,
           b_vals, b_min_shift,
           res, res_min_stride
        );
        // Advance result and dense column
        b_vals += b_maj_stride;
        res += res_maj_stride;
    }
}


static __attribute__((always_inline)) void __sla_inl_opt_sm8_dmp2_innerp_d(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_maj_stride,   // e.g. CSR x DR -> DR: 1
    uint32_t    b_min_shift,    // e.g. CSR x DR -> DR: log2_cols_b
    double *    res,            // e.g. CSR x DR -> DR: a_rows X 2^b_min_shift
    uint32_t    res_maj_stride, // e.g. CSR x DR -> DR: 1
    uint32_t    res_min_stride, // e.g. CSR x DR -> DR: 1 << log2_cols_b
    uint32_t    res_maj_len     // e.g. CSR x DR -> DR: 1 << log2_cols_b
) {
    for (int i = 0; i < res_maj_len; ++i) {
        // Internal shiftable CsrMV loop
        __sla_inl_opt_sm8_dv_innerp_d(
           a_vals, a_idcs, a_ptrs, a_rows,
           b_vals, b_min_shift,
           res, res_min_stride
        );
        // Advance result and dense column
        b_vals += b_maj_stride;
        res += res_maj_stride;
    }
}


static __attribute__((always_inline)) void __sla_inl_ssr_sm8_dmp2_innerp_d(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_maj_stride,   // e.g. CSR x DR -> DR: 1
    uint32_t    b_min_shift,    // e.g. CSR x DR -> DR: log2_cols_b
    double *    res,            // e.g. CSR x DR -> DR: a_rows X 2^b_min_shift
    uint32_t    res_maj_stride, // e.g. CSR x DR -> DR: 1
    uint32_t    res_min_stride, // e.g. CSR x DR -> DR: 1 << log2_cols_b
    uint32_t    res_maj_len     // e.g. CSR x DR -> DR: 1 << log2_cols_b
) {
    for (int i = 0; i < res_maj_len; ++i) {
        // Internal shiftable CsrMV loop
        __sla_inl_ssr_sm8_dv_innerp_d(
           a_vals, a_idcs, a_ptrs, a_rows,
           b_vals, b_min_shift,
           res, res_min_stride
        );
        // Advance result and dense column
        b_vals += b_maj_stride;
        res += res_maj_stride;
    }
}


static __attribute__((always_inline)) void __sla_inl_issr_sm8_dmp2_innerp_d(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_maj_stride,   // e.g. CSR x DR -> DR: 1
    uint32_t    b_min_shift,    // e.g. CSR x DR -> DR: log2_cols_b
    double *    res,            // e.g. CSR x DR -> DR: a_rows X 2^b_min_shift
    uint32_t    res_maj_stride, // e.g. CSR x DR -> DR: 1
    uint32_t    res_min_stride, // e.g. CSR x DR -> DR: 1 << log2_cols_b
    uint32_t    res_maj_len     // e.g. CSR x DR -> DR: 1 << log2_cols_b
) {
    for (int i = 0; i < res_maj_len; ++i) {
        // Internal shiftable CsrMV loop
        __sla_inl_issr_sm8_dv_innerp_d(
           a_vals, a_idcs, a_ptrs, a_rows,
           b_vals, b_min_shift,
           res, res_min_stride
        );
        // Advance result and dense column
        b_vals += b_maj_stride;
        res += res_maj_stride;
    }
}


// ============================
//    sv8_sv8_dotp
// ============================

static __attribute__((always_inline)) double __sla_inl_c_sv8_sv8_dotp(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t    a_len,
    double*     b_vals,
    uint8_t   *  b_idcs,
    uint32_t    b_len,
    double      res_init
) {
    uint8_t* bse_a = a_idcs;
    uint8_t* bse_b = b_idcs;
    uint8_t* a_pte = a_idcs + a_len;
    uint8_t* b_pte = b_idcs + b_len;
    double acc = res_init;
    uint8_t a_idx = *a_idcs;
    uint8_t b_idx = *b_idcs;
    while (1) {
        if (a_idx == b_idx) {
            double arga = a_vals[a_idcs - bse_a];
            double argb = b_vals[b_idcs - bse_b];
            acc += arga * argb;
            ++a_idcs;
            ++b_idcs;
            if (a_idcs == a_pte || b_idcs == b_pte) return acc;
            a_idx = *a_idcs;
            b_idx = *b_idcs;
        }
        while (a_idx > b_idx) {
            ++b_idcs;
            if (b_idcs >= b_pte) return acc;
            b_idx = *b_idcs;
        }
        while (a_idx < b_idx) {
            ++a_idcs;
            if (a_idcs >= a_pte) return acc;
            a_idx = *a_idcs;
        }
    }
}

static __attribute__((always_inline)) double __sla_inl_opt_sv8_sv8_dotp(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t    a_len,
    double*     b_vals,
    uint8_t   *  b_idcs,
    uint32_t    b_len,
    double      res_init
) {
    if (a_len == 0 || b_len == 0) return res_init;
    asm volatile (
        // Preload first indices
        "lbu     t0, 0(%[aidc])          \n" // t0: *a_idcs
        "lbu     t1, 0(%[bidc])          \n" // t1: *b_idcs
        // Jump to skip block if not match
        "bgtu       t0, t1, 2f              \n"
        "bltu       t0, t1, 3f              \n"
        // MATCH: Load new idx, load value of a to ft0 using tmp t5
    "1:  lbu     t0, 1(%[aidc])     \n"
        "sub        t5, %[aidc], %[aibs]    \n"
        "slli       t5, t5, 3        \n"
        "add        t5,  %[aval], t5        \n"
        "fld        ft0, 0(t5)              \n"
        // Load new idx, load value of b to ft1 using tmp t5
        "sub        t5, %[bidc], %[bibs]    \n"
        "slli       t5, t5, 3        \n"
        "lbu     t1, 1(%[bidc])     \n" // Moved here to avoid load stalls
        "add        t5,  %[bval], t5        \n"
        "fld        ft1, 0(t5)              \n"
        // Increment indices and MAC
        "addi       %[aidc], %[aidc], 1\n"
        "addi       %[bidc], %[bidc], 1\n"
        "fmadd.d    %[acc], ft0, ft1, %[acc]\n"
        // Check if either index stream over (can then be rearranged below)
        "bgeu       %[aidc], %[aipt], 9f    \n"
        "bgeu       %[bidc], %[bipt], 9f    \n"
        // Branch to skip loop unless another match (assumed less likely)
        "bgtu       t0, t1, 2f              \n"
        "bltu       t0, t1, 3f              \n"
        "j          1b                      \n"
        // Advance b while a_idx > b_idx
    "2: lbu      t1, 1(%[bidc])     \n" // Never speculative as checked in block 1
        "addi       %[bidc], %[bidc], 1\n"
        "beq        %[bidc], %[bipt], 9f    \n"
        "bgtu       t0, t1, 2b              \n"
        "beq        t0, t1, 1b              \n" // Jump to block 1 if match
        // Advance a while a_idx < b_idx
    "3: lbu      t0, 1(%[aidc])     \n" // Never speculative as checked in block 1
        "addi       %[aidc], %[aidc], 1\n"
        "beq        %[aidc], %[aipt], 9f    \n"
        "bltu       t0, t1, 3b              \n"
        "beq        t0, t1, 1b              \n" // Jump to block 1 if match
        "j          2b                      \n" // Jump back to block 2
        // Get out
    "9:"
        : [acc]"+&f"(res_init),
          [aidc]"+&r"(a_idcs), [bidc]"+&r"(b_idcs),
          [aibs]"+&r"(a_idcs), [bibs]"+&r"(b_idcs)
        : [aval]"r"(a_vals), [aipt]"r"(a_idcs + a_len),
          [bval]"r"(b_vals), [bipt]"r"(b_idcs + b_len)
        : "memory", "t0", "t1", "t2", "t3", "t4", "t5",
          "ft0", "ft1"
    );
    return res_init;
}

static __attribute__((always_inline)) double __sla_inl_ssr_sv8_sv8_dotp(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t    a_len,
    double*     b_vals,
    uint8_t   *  b_idcs,
    uint32_t    b_len,
    double      res_init
) {
    return __sla_inl_opt_sv8_sv8_dotp(
        a_vals, a_idcs, a_len,
        b_vals, b_idcs, b_len,
        res_init
    );
}

static __attribute__((always_inline)) double __sla_inl_sssr_sv8_sv8_dotp(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals,
    uint8_t *    b_idcs,
    uint32_t    b_len,
    double      res_init
) {
    if (a_len == 0 || b_len == 0) return res_init;
    const uint32_t idx_cfg = __RT_SSSR_IDX_CFG(0, 0, __RT_SSSR_IDX_NOMERGE);
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        "fcvt.d.w   ft3, zero                       \n"
        __RT_SSSR_SCFGWI(%[icfg], 31, __RT_SSSR_REG_IDX_CFG)
        __RT_SSSR_SCFGWI(%[aldc], 0, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 0, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[aidc], 0, __RT_SSSR_REG_RPTR_MST_NOSLV)
        __RT_SSSR_SCFGWI(%[bldc], 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[bidc], 1, __RT_SSSR_REG_RPTR_MST_NOSLV)
        // Use 6 reduction registers
        "frep.i     %[sldc], 1, 4, 0b0001    \n"
        "fmv.d      ft4, ft3                        \n"
        "frep.o     %[cm1], 0xa00 | 1, 4, 0b1001    \n"
        "fmadd.d    ft3, ft1, ft0, ft3              \n"
        SLA_REDUCE_FT3_6(%[acc])
        : [acc]"+&f"(res_init)
        : [icfg]"r"(idx_cfg), [cm1]"r"(-1), [sldc]"r"(4),
          [aval]"r"(a_vals), [aidc]"r"(a_idcs), [aldc]"r"(a_len-1),
          [bval]"r"(b_vals), [bidc]"r"(b_idcs), [bldc]"r"(b_len-1)
        : "memory", "ft3", "ft4", "ft5", "ft6", "ft7", "fs0"
    );
    __RT_SSSR_BLOCK_END
    return res_init;
}

// ===========================
//    sv8_sv8_add
// ===========================



static __attribute__((always_inline)) uint32_t __sla_inl_c_sv8_sv8_add(
    double*     a_vals,
    uint8_t *    a_idcs,
    uint32_t    a_len,
    
    double*     b_vals,
    uint8_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint8_t *    res_idcs
) {
    uint8_t* bse_res = res_idcs;
    uint8_t* a_pte = a_idcs + a_len;
    uint8_t* b_pte = b_idcs + b_len;
    uint8_t a_idx = *a_idcs;
    uint8_t b_idx = *b_idcs;
    // Both a and b not done
    while (a_idcs != a_pte && b_idcs != b_pte) {
        if (a_idx == b_idx) {
            *(res_idcs++) = a_idx;
            *(res_vals++) = *(a_vals++) + *(b_vals++);
            a_idx = *(++a_idcs);
            b_idx = *(++b_idcs);
        }
        else if (a_idx < b_idx) {
            *(res_idcs++) = a_idx;
            *(res_vals++) = *(a_vals++);
            a_idx = *(++a_idcs);
        }
        else {
            *(res_idcs++) = b_idx;
            *(res_vals++) = *(b_vals++);
            b_idx = *(++b_idcs);
        }
    }
    // b done, but not a: dump remainder of a
    while (a_idcs != a_pte) {
        *(res_idcs++) = *(a_idcs++);
        *(res_vals++) = *(a_vals++);
    }
    // a done, but not b: dump remainder of b
    while (b_idcs != b_pte) {
        *(res_idcs++) = *(b_idcs++);
        *(res_vals++) = *(b_vals++);
    }
    // Both a and b done, return lengh
    return res_idcs - bse_res;
}

static __attribute__((always_inline)) uint32_t __sla_inl_opt_sv8_sv8_add(
    double*     a_vals,
    uint8_t *    a_idcs,
    uint32_t    a_len,
    
    double*     b_vals,
    uint8_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint8_t *    res_idcs
) {
    uint8_t* bse_res = res_idcs;
    asm volatile (
        // PREAMBLE: preload first indices
        "lbu     t0, 0(%[aidc])          \n"
        "lbu     t1, 0(%[bidc])          \n"
        // if one done: skip both-not-done loop
        "beq        %[aidc], %[aipt], 14f   \n"
        "beq        %[bidc], %[bipt], 15f   \n"
        // BOTH NOT DONE REENTRY
    "1:  addi       %[ridc], %[ridc], 1\n"
        "addi       %[rval], %[rval], 8     \n"
        // jump to right single-side path or stay if equal
        "bltu       t0, t1, 2f              \n"
        "bgtu       t0, t1, 3f              \n"
        // INDICES EQUAL: write back index
        "sb     t0, -1(%[ridc])    \n"
        // advance a
        "lbu     t0, 1(%[aidc])     \n"
        "fld        ft0, 0(%[aval])         \n"
        "addi       %[aidc], %[aidc], 1\n"
        "addi       %[aval], %[aval], 8     \n"
        // advance b
        "lbu     t1, 1(%[bidc])     \n"
        "fld        ft1, 0(%[bval])         \n"
        "addi       %[bidc], %[bidc], 1\n"
        "addi       %[bval], %[bval], 8     \n"
        // write back res
        "fadd.d     ft2, ft0, ft1           \n"
        "fsd        ft2, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto correct one-sided loop
        "beq        %[aidc], %[aipt], 15f   \n"
        "bne        %[bidc], %[bipt], 1b    \n"
        "j          4f                      \n"
        // B AHEAD OF A: write a value
    "2:  sb     t0, -1(%[ridc])    \n"
        "lbu     t0, 1(%[aidc])     \n"
        "fld        ft0, 0(%[aval])         \n"
        "addi       %[aidc], %[aidc], 1\n"
        "addi       %[aval], %[aval], 8     \n"
        "fsd        ft0, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], %[aipt], 15f   \n"
        "bne        %[bidc], %[bipt], 1b    \n"
        "j          4f                      \n"
        // A AHEAD OF B: write b value
    "3:  sb     t1, -1(%[ridc])   \n"
        "lbu     t1, 1(%[bidc])     \n"
        "fld        ft1, 0(%[bval])         \n"
        "addi       %[bidc], %[bidc], 1\n"
        "addi       %[bval], %[bval], 8     \n"
        "fsd        ft1, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], %[aipt], 15f   \n"
        "bne        %[bidc], %[bipt], 1b    \n"
        "j          4f                      \n"
        // B DONE, BUT NOT A: guard check whether a done
    "14: beq        %[aidc], %[aipt], 9f    \n"
        // dump remainder of a
    "4:  sb     t0, 0(%[ridc])          \n"
        "lbu     t0, 1(%[aidc])     \n"
        "fld        ft0, 0(%[aval])         \n"
        "addi       %[ridc], %[ridc], 1\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[aidc], %[aidc], 1\n"
        "addi       %[aval], %[aval], 8     \n"
        "fsd        ft0, -8(%[rval])        \n"
        "bne        %[aidc], %[aipt], 4b    \n"
        "j          9f                      \n"
        // A DONE, BUT NOT B: guard check whether b done
    "15: beq        %[bidc], %[bipt], 9f    \n"
        // dump remainder of b
    "5:  sb     t1, 0(%[ridc])          \n"
        "lbu     t1, 1(%[bidc])     \n"
        "fld        ft1, 0(%[bval])         \n"
        "addi       %[ridc], %[ridc], 1\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[bidc], %[bidc], 1\n"
        "addi       %[bval], %[bval], 8     \n"
        "fsd        ft1, -8(%[rval])        \n"
        "bne        %[bidc], %[bipt], 5b    \n"
        // GET OUT
    "9:"
        : [aval]"+&r"(a_vals), [aidc]"+&r"(a_idcs),
          [bval]"+&r"(b_vals), [bidc]"+&r"(b_idcs),
          [rval]"+&r"(res_vals), [ridc]"+&r"(res_idcs)
        : [aipt]"r"(a_idcs + a_len),  [bipt]"r"(b_idcs + b_len)
        : "memory", "t0", "t1", "ft0", "ft1", "ft2"
    );
    return res_idcs - bse_res;
}

static __attribute__((always_inline)) uint32_t __sla_inl_ssr_sv8_sv8_add(
    double*     a_vals,
    uint8_t *    a_idcs,
    uint32_t    a_len,
    
    double*     b_vals,
    uint8_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint8_t *    res_idcs
) {
    uint8_t* bse_res = res_idcs;
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        // PREAMBLE: set up SSRs
        "li         t0, 8                   \n"
        __RT_SSSR_SCFGWI(t0, 31, __RT_SSSR_REG_STRIDE_0)
        "addi       t0, %[alen], -1         \n"
        __RT_SSSR_SCFGWI(t0, 0, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 0, __RT_SSSR_REG_RPTR_0)
        "addi       t0, %[blen], -1         \n"
        __RT_SSSR_SCFGWI(t0, 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_RPTR_0)
        // compute aipt (t2), bipt (t3)
        "slli       t2, %[alen], 0     \n"
        "add        t2, %[aidc], t2         \n"
        "slli       t3, %[blen], 0     \n"
        "add        t3, %[bidc], t3         \n"
        // preload first indices
        "lbu     t0, 0(%[aidc])          \n"
        "lbu     t1, 0(%[bidc])          \n"
        // if one done: skip both-not-done loop
        "beq        %[aidc], t2, 14f        \n"
        "beq        %[bidc], t3, 15f        \n"
        // BOTH NOT DONE REENTRY
    "1:  addi       %[ridc], %[ridc], 1\n"
        "addi       %[rval], %[rval], 8     \n"
        // jump to right single-side path or stay if equal
        "bltu       t0, t1, 2f              \n"
        "bgtu       t0, t1, 3f              \n"
        // INDICES EQUAL: write back index
        "sb     t0, -1(%[ridc])    \n"
        // advance a
        "lbu     t0, 1(%[aidc])     \n"
        "addi       %[aidc], %[aidc], 1\n"
        // advance b
        "lbu     t1, 1(%[bidc])     \n"
        "addi       %[bidc], %[bidc], 1\n"
        // write back res
        "fadd.d     ft3, ft0, ft1           \n"
        "fsd        ft3, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto correct one-sided loop
        "beq        %[aidc], t2, 15f        \n"
        "bne        %[bidc], t3, 1b         \n"
        "j          4f                      \n"
        // B AHEAD OF A: write a value
    "2:  sb     t0, -1(%[ridc])    \n"
        "lbu     t0, 1(%[aidc])     \n"
        "addi       %[aidc], %[aidc], 1\n"
        "fsd        ft0, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], t2, 15f        \n"
        "bne        %[bidc], t3, 1b         \n"
        "j          4f                      \n"
        // A AHEAD OF B: write b value
    "3:  sb     t1, -1(%[ridc])    \n"
        "lbu     t1, 1(%[bidc])     \n"
        "addi       %[bidc], %[bidc], 1\n"
        "fsd        ft1, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], t2, 15f        \n"
        "bne        %[bidc], t3, 1b         \n"
        "j          4f                      \n"
        // B DONE, BUT NOT A: guard check whether a done
    "14: beq        %[aidc], t2, 9f         \n"
        // dump remainder of a
    "4:  sb     t0, 0(%[ridc])          \n"
        "lbu     t0, 1(%[aidc])     \n"
        "addi       %[ridc], %[ridc], 1\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[aidc], %[aidc], 1\n"
        "fsd        ft0, -8(%[rval])        \n"
        "bne        %[aidc], t2, 4b         \n"
        "j          9f                      \n"
        // A DONE, BUT NOT B: guard check whether b done
    "15: beq        %[bidc], t3, 9f         \n"
        // dump remainder of b
    "5:  sb     t1, 0(%[ridc])          \n"
        "lbu     t1, 1(%[bidc])     \n"
        "addi       %[ridc], %[ridc], 1\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[bidc], %[bidc], 1\n"
        "fsd        ft1, -8(%[rval])        \n"
        "bne        %[bidc], t3, 5b         \n"
        // GET OUT
    "9:"
        : [aval]"+&r"(a_vals), [aidc]"+&r"(a_idcs),
          [bval]"+&r"(b_vals), [bidc]"+&r"(b_idcs),
          [rval]"+&r"(res_vals), [ridc]"+&r"(res_idcs)
        : [alen]"r"(a_len),  [blen]"r"(b_len)
        : "memory", "t0", "t1", "t2", "t3", "ft3"
    );
    __RT_SSSR_BLOCK_END
    return res_idcs - bse_res;
}

static __attribute__((always_inline)) uint32_t __sla_inl_sssr_sv8_sv8_add(
    double*     a_vals,
    uint8_t *    a_idcs,
    uint32_t    a_len,
    
    double*     b_vals,
    uint8_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint8_t *    res_idcs
) {
    const uint32_t idx_cfg = __RT_SSSR_IDX_CFG(0, 0, __RT_SSSR_IDX_MERGE);
    uint32_t res_len;
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        __RT_SSSR_SCFGWI(%[icfg], 31, __RT_SSSR_REG_IDX_CFG)
        __RT_SSSR_SCFGWI(%[aldc], 0, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 0, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[aidc], 0, __RT_SSSR_REG_RPTR_MST_TOSLV)
        __RT_SSSR_SCFGWI(%[bldc], 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[bidc], 1, __RT_SSSR_REG_RPTR_MST_TOSLV)
        __RT_SSSR_SCFGWI(%[cm1], 2, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[rval], 2, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[ridc], 2,__RT_SSSR_REG_WPTR_SLV)
        "frep.o    %[cm1], 0xa00 | 1, 1, 0  \n"
        "fadd.d    ft2, ft1, ft0            \n"
        // Wait for FPU, read result length
        __RT_FPU_FENCE
        __RT_SSSR_SCFGRI(%[rlen], 2, __RT_SSSR_REG_IDX_ISECT)
        : [rlen]"+r"(res_len)
        : [icfg]"r"(idx_cfg), [cm1]"r"(-1),
          [aval]"r"(a_vals), [aidc]"r"(a_idcs), [aldc]"r"(a_len-1),
          
          [bval]"r"(b_vals), [bidc]"r"(b_idcs), [bldc]"r"(b_len-1),
          [rval]"r"(res_vals), [ridc]"r"(res_idcs)
        : "memory"
    );
    __RT_SSSR_BLOCK_END
    return res_len;
}



static __attribute__((always_inline)) uint32_t __sla_inl_c_sv8_sv8_add_scale(
    double*     a_vals,
    uint8_t *    a_idcs,
    uint32_t    a_len,
    double a_scale,
    double*     b_vals,
    uint8_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint8_t *    res_idcs
) {
    uint8_t* bse_res = res_idcs;
    uint8_t* a_pte = a_idcs + a_len;
    uint8_t* b_pte = b_idcs + b_len;
    uint8_t a_idx = *a_idcs;
    uint8_t b_idx = *b_idcs;
    // Both a and b not done
    while (a_idcs != a_pte && b_idcs != b_pte) {
        if (a_idx == b_idx) {
            *(res_idcs++) = a_idx;
            *(res_vals++) = a_scale * *(a_vals++) + *(b_vals++);
            a_idx = *(++a_idcs);
            b_idx = *(++b_idcs);
        }
        else if (a_idx < b_idx) {
            *(res_idcs++) = a_idx;
            *(res_vals++) = a_scale * *(a_vals++);
            a_idx = *(++a_idcs);
        }
        else {
            *(res_idcs++) = b_idx;
            *(res_vals++) = *(b_vals++);
            b_idx = *(++b_idcs);
        }
    }
    // b done, but not a: dump remainder of a
    while (a_idcs != a_pte) {
        *(res_idcs++) = *(a_idcs++);
        *(res_vals++) = a_scale * *(a_vals++);
    }
    // a done, but not b: dump remainder of b
    while (b_idcs != b_pte) {
        *(res_idcs++) = *(b_idcs++);
        *(res_vals++) = *(b_vals++);
    }
    // Both a and b done, return lengh
    return res_idcs - bse_res;
}

static __attribute__((always_inline)) uint32_t __sla_inl_opt_sv8_sv8_add_scale(
    double*     a_vals,
    uint8_t *    a_idcs,
    uint32_t    a_len,
    double a_scale,
    double*     b_vals,
    uint8_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint8_t *    res_idcs
) {
    uint8_t* bse_res = res_idcs;
    asm volatile (
        // PREAMBLE: preload first indices
        "lbu     t0, 0(%[aidc])          \n"
        "lbu     t1, 0(%[bidc])          \n"
        // if one done: skip both-not-done loop
        "beq        %[aidc], %[aipt], 14f   \n"
        "beq        %[bidc], %[bipt], 15f   \n"
        // BOTH NOT DONE REENTRY
    "1:  addi       %[ridc], %[ridc], 1\n"
        "addi       %[rval], %[rval], 8     \n"
        // jump to right single-side path or stay if equal
        "bltu       t0, t1, 2f              \n"
        "bgtu       t0, t1, 3f              \n"
        // INDICES EQUAL: write back index
        "sb     t0, -1(%[ridc])    \n"
        // advance a
        "lbu     t0, 1(%[aidc])     \n"
        "fld        ft0, 0(%[aval])         \n"
        "addi       %[aidc], %[aidc], 1\n"
        "addi       %[aval], %[aval], 8     \n"
        // advance b
        "lbu     t1, 1(%[bidc])     \n"
        "fld        ft1, 0(%[bval])         \n"
        "addi       %[bidc], %[bidc], 1\n"
        "addi       %[bval], %[bval], 8     \n"
        // write back res
        "fmadd.d    ft2, %[ascl], ft1, ft0  \n"
        "fsd        ft2, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto correct one-sided loop
        "beq        %[aidc], %[aipt], 15f   \n"
        "bne        %[bidc], %[bipt], 1b    \n"
        "j          4f                      \n"
        // B AHEAD OF A: write a value
    "2:  sb     t0, -1(%[ridc])    \n"
        "lbu     t0, 1(%[aidc])     \n"
        "fld        ft0, 0(%[aval])         \n"
        "addi       %[aidc], %[aidc], 1\n"
        "addi       %[aval], %[aval], 8     \n"
        "fmul.d     ft3, %[ascl], ft0       \n"
        "fsd        ft3, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], %[aipt], 15f   \n"
        "bne        %[bidc], %[bipt], 1b    \n"
        "j          4f                      \n"
        // A AHEAD OF B: write b value
    "3:  sb     t1, -1(%[ridc])   \n"
        "lbu     t1, 1(%[bidc])     \n"
        "fld        ft1, 0(%[bval])         \n"
        "addi       %[bidc], %[bidc], 1\n"
        "addi       %[bval], %[bval], 8     \n"
        "fsd        ft1, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], %[aipt], 15f   \n"
        "bne        %[bidc], %[bipt], 1b    \n"
        "j          4f                      \n"
        // B DONE, BUT NOT A: guard check whether a done
    "14: beq        %[aidc], %[aipt], 9f    \n"
        // dump remainder of a
    "4:  sb     t0, 0(%[ridc])          \n"
        "lbu     t0, 1(%[aidc])     \n"
        "fld        ft0, 0(%[aval])         \n"
        "addi       %[ridc], %[ridc], 1\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[aidc], %[aidc], 1\n"
        "addi       %[aval], %[aval], 8     \n"
        "fmul.d     ft3, %[ascl], ft0       \n"
        "fsd        ft3, -8(%[rval])        \n"
        "bne        %[aidc], %[aipt], 4b    \n"
        "j          9f                      \n"
        // A DONE, BUT NOT B: guard check whether b done
    "15: beq        %[bidc], %[bipt], 9f    \n"
        // dump remainder of b
    "5:  sb     t1, 0(%[ridc])          \n"
        "lbu     t1, 1(%[bidc])     \n"
        "fld        ft1, 0(%[bval])         \n"
        "addi       %[ridc], %[ridc], 1\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[bidc], %[bidc], 1\n"
        "addi       %[bval], %[bval], 8     \n"
        "fsd        ft1, -8(%[rval])        \n"
        "bne        %[bidc], %[bipt], 5b    \n"
        // GET OUT
    "9:"
        : [aval]"+&r"(a_vals), [aidc]"+&r"(a_idcs),
          [bval]"+&r"(b_vals), [bidc]"+&r"(b_idcs),
          [rval]"+&r"(res_vals), [ridc]"+&r"(res_idcs)
        : [aipt]"r"(a_idcs + a_len), [ascl]"r"(a_scale), [bipt]"r"(b_idcs + b_len)
        : "memory", "t0", "t1", "ft0", "ft1", "ft2"
    );
    return res_idcs - bse_res;
}

static __attribute__((always_inline)) uint32_t __sla_inl_ssr_sv8_sv8_add_scale(
    double*     a_vals,
    uint8_t *    a_idcs,
    uint32_t    a_len,
    double a_scale,
    double*     b_vals,
    uint8_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint8_t *    res_idcs
) {
    uint8_t* bse_res = res_idcs;
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        // PREAMBLE: set up SSRs
        "li         t0, 8                   \n"
        __RT_SSSR_SCFGWI(t0, 31, __RT_SSSR_REG_STRIDE_0)
        "addi       t0, %[alen], -1         \n"
        __RT_SSSR_SCFGWI(t0, 0, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 0, __RT_SSSR_REG_RPTR_0)
        "addi       t0, %[blen], -1         \n"
        __RT_SSSR_SCFGWI(t0, 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_RPTR_0)
        // compute aipt (t2), bipt (t3)
        "slli       t2, %[alen], 0     \n"
        "add        t2, %[aidc], t2         \n"
        "slli       t3, %[blen], 0     \n"
        "add        t3, %[bidc], t3         \n"
        // preload first indices
        "lbu     t0, 0(%[aidc])          \n"
        "lbu     t1, 0(%[bidc])          \n"
        // if one done: skip both-not-done loop
        "beq        %[aidc], t2, 14f        \n"
        "beq        %[bidc], t3, 15f        \n"
        // BOTH NOT DONE REENTRY
    "1:  addi       %[ridc], %[ridc], 1\n"
        "addi       %[rval], %[rval], 8     \n"
        // jump to right single-side path or stay if equal
        "bltu       t0, t1, 2f              \n"
        "bgtu       t0, t1, 3f              \n"
        // INDICES EQUAL: write back index
        "sb     t0, -1(%[ridc])    \n"
        // advance a
        "lbu     t0, 1(%[aidc])     \n"
        "addi       %[aidc], %[aidc], 1\n"
        // advance b
        "lbu     t1, 1(%[bidc])     \n"
        "addi       %[bidc], %[bidc], 1\n"
        // write back res
        "fmadd.d    ft3, %[ascl], ft1, ft0  \n"
        "fsd        ft3, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto correct one-sided loop
        "beq        %[aidc], t2, 15f        \n"
        "bne        %[bidc], t3, 1b         \n"
        "j          4f                      \n"
        // B AHEAD OF A: write a value
    "2:  sb     t0, -1(%[ridc])    \n"
        "lbu     t0, 1(%[aidc])     \n"
        "addi       %[aidc], %[aidc], 1\n"
        "fmul.d     ft3, %[ascl], ft0       \n"
        "fsd        ft3, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], t2, 15f        \n"
        "bne        %[bidc], t3, 1b         \n"
        "j          4f                      \n"
        // A AHEAD OF B: write b value
    "3:  sb     t1, -1(%[ridc])    \n"
        "lbu     t1, 1(%[bidc])     \n"
        "addi       %[bidc], %[bidc], 1\n"
        "fsd        ft1, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], t2, 15f        \n"
        "bne        %[bidc], t3, 1b         \n"
        "j          4f                      \n"
        // B DONE, BUT NOT A: guard check whether a done
    "14: beq        %[aidc], t2, 9f         \n"
        // dump remainder of a
    "4:  sb     t0, 0(%[ridc])          \n"
        "lbu     t0, 1(%[aidc])     \n"
        "addi       %[ridc], %[ridc], 1\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[aidc], %[aidc], 1\n"
        "fmul.d     ft3, %[ascl], ft0       \n"
        "fsd        ft3, -8(%[rval])        \n"
        "bne        %[aidc], t2, 4b         \n"
        "j          9f                      \n"
        // A DONE, BUT NOT B: guard check whether b done
    "15: beq        %[bidc], t3, 9f         \n"
        // dump remainder of b
    "5:  sb     t1, 0(%[ridc])          \n"
        "lbu     t1, 1(%[bidc])     \n"
        "addi       %[ridc], %[ridc], 1\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[bidc], %[bidc], 1\n"
        "fsd        ft1, -8(%[rval])        \n"
        "bne        %[bidc], t3, 5b         \n"
        // GET OUT
    "9:"
        : [aval]"+&r"(a_vals), [aidc]"+&r"(a_idcs),
          [bval]"+&r"(b_vals), [bidc]"+&r"(b_idcs),
          [rval]"+&r"(res_vals), [ridc]"+&r"(res_idcs)
        : [alen]"r"(a_len), [ascl]"r"(a_scale), [blen]"r"(b_len)
        : "memory", "t0", "t1", "t2", "t3", "ft3"
    );
    __RT_SSSR_BLOCK_END
    return res_idcs - bse_res;
}

static __attribute__((always_inline)) uint32_t __sla_inl_sssr_sv8_sv8_add_scale(
    double*     a_vals,
    uint8_t *    a_idcs,
    uint32_t    a_len,
    double a_scale,
    double*     b_vals,
    uint8_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint8_t *    res_idcs
) {
    const uint32_t idx_cfg = __RT_SSSR_IDX_CFG(0, 0, __RT_SSSR_IDX_MERGE);
    uint32_t res_len;
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        __RT_SSSR_SCFGWI(%[icfg], 31, __RT_SSSR_REG_IDX_CFG)
        __RT_SSSR_SCFGWI(%[aldc], 0, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 0, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[aidc], 0, __RT_SSSR_REG_RPTR_MST_TOSLV)
        __RT_SSSR_SCFGWI(%[bldc], 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[bidc], 1, __RT_SSSR_REG_RPTR_MST_TOSLV)
        __RT_SSSR_SCFGWI(%[cm1], 2, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[rval], 2, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[ridc], 2,__RT_SSSR_REG_WPTR_SLV)
        "frep.o    %[cm1], 0xa00 | 1, 1, 0  \n"
        "fmadd.d   ft2, %[ascl], ft1, ft0   \n"
        // Wait for FPU, read result length
        __RT_FPU_FENCE
        __RT_SSSR_SCFGRI(%[rlen], 2, __RT_SSSR_REG_IDX_ISECT)
        : [rlen]"+r"(res_len)
        : [icfg]"r"(idx_cfg), [cm1]"r"(-1),
          [aval]"r"(a_vals), [aidc]"r"(a_idcs), [aldc]"r"(a_len-1),
          [ascl]"r"(a_scale),
          [bval]"r"(b_vals), [bidc]"r"(b_idcs), [bldc]"r"(b_len-1),
          [rval]"r"(res_vals), [ridc]"r"(res_idcs)
        : "memory"
    );
    __RT_SSSR_BLOCK_END
    return res_len;
}


// ================================
//    sm8_sv8_innerp_d
// ================================



static __attribute__((always_inline)) void __sla_inl_c_sm8_sv8_innerp_d(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint8_t *    b_idcs,
    uint32_t    b_len,
    double *    res,
    uint32_t    res_stride,
    double *    res_init,
    uint32_t    res_init_stride
) {
    uint32_t rstart = a_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t rend = a_ptrs[r+1];
        *res = __sla_inl_c_sv8_sv8_dotp(
            a_vals + rstart, a_idcs + rstart, rend - rstart,
            b_vals, b_idcs, b_len,
            *res_init
        );
        res += res_stride;
        res_init += res_init_stride;
        rstart = rend;
    }
}


static __attribute__((always_inline)) void __sla_inl_opt_sm8_sv8_innerp_d(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint8_t *    b_idcs,
    uint32_t    b_len,
    double *    res,
    uint32_t    res_stride,
    double *    res_init,
    uint32_t    res_init_stride
) {
    uint32_t rstart = a_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t rend = a_ptrs[r+1];
        *res = __sla_inl_opt_sv8_sv8_dotp(
            a_vals + rstart, a_idcs + rstart, rend - rstart,
            b_vals, b_idcs, b_len,
            *res_init
        );
        res += res_stride;
        res_init += res_init_stride;
        rstart = rend;
    }
}


static __attribute__((always_inline)) void __sla_inl_ssr_sm8_sv8_innerp_d(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint8_t *    b_idcs,
    uint32_t    b_len,
    double *    res,
    uint32_t    res_stride,
    double *    res_init,
    uint32_t    res_init_stride
) {
    uint32_t rstart = a_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t rend = a_ptrs[r+1];
        *res = __sla_inl_ssr_sv8_sv8_dotp(
            a_vals + rstart, a_idcs + rstart, rend - rstart,
            b_vals, b_idcs, b_len,
            *res_init
        );
        res += res_stride;
        res_init += res_init_stride;
        rstart = rend;
    }
}


static __attribute__((always_inline)) void __sla_inl_sssr_sm8_sv8_innerp_d(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint8_t *    b_idcs,
    uint32_t    b_len,
    double *    res,
    uint32_t    res_stride,
    double *    res_init,
    uint32_t    res_init_stride
) {
    uint32_t rstart = a_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t rend = a_ptrs[r+1];
        *res = __sla_inl_sssr_sv8_sv8_dotp(
            a_vals + rstart, a_idcs + rstart, rend - rstart,
            b_vals, b_idcs, b_len,
            *res_init
        );
        res += res_stride;
        res_init += res_init_stride;
        rstart = rend;
    }
}


// ===========================
//    sm8_sm8_add
// ===========================



static __attribute__((always_inline)) void __sla_inl_c_sm8_sm8_add(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint8_t *    b_idcs,
    uint32_t *  b_ptrs,
    double *    c_vals,
    uint8_t *    c_idcs,
    uint32_t *  c_ptrs,
    uint32_t    c_rstart    // Usually zero
) {
    *(c_ptrs++) = c_rstart;
    uint32_t a_rstart = a_ptrs[0];
    uint32_t b_rstart = b_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t a_rend = a_ptrs[r+1];
        uint32_t b_rend = b_ptrs[r+1];
        uint32_t c_rlen = __sla_inl_c_sv8_sv8_add(
            a_vals + a_rstart, a_idcs + a_rstart, a_rend - a_rstart,
            b_vals + b_rstart, b_idcs + b_rstart, b_rend - b_rstart,
            c_vals, c_idcs
        );
        c_vals += c_rlen;
        c_idcs += c_rlen;
        c_rstart += c_rlen;
        *(c_ptrs++) = c_rstart;
        a_rstart = a_rend;
        b_rstart = b_rend;
    }
}


static __attribute__((always_inline)) void __sla_inl_opt_sm8_sm8_add(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint8_t *    b_idcs,
    uint32_t *  b_ptrs,
    double *    c_vals,
    uint8_t *    c_idcs,
    uint32_t *  c_ptrs,
    uint32_t    c_rstart    // Usually zero
) {
    *(c_ptrs++) = c_rstart;
    uint32_t a_rstart = a_ptrs[0];
    uint32_t b_rstart = b_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t a_rend = a_ptrs[r+1];
        uint32_t b_rend = b_ptrs[r+1];
        uint32_t c_rlen = __sla_inl_opt_sv8_sv8_add(
            a_vals + a_rstart, a_idcs + a_rstart, a_rend - a_rstart,
            b_vals + b_rstart, b_idcs + b_rstart, b_rend - b_rstart,
            c_vals, c_idcs
        );
        c_vals += c_rlen;
        c_idcs += c_rlen;
        c_rstart += c_rlen;
        *(c_ptrs++) = c_rstart;
        a_rstart = a_rend;
        b_rstart = b_rend;
    }
}


static __attribute__((always_inline)) void __sla_inl_ssr_sm8_sm8_add(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint8_t *    b_idcs,
    uint32_t *  b_ptrs,
    double *    c_vals,
    uint8_t *    c_idcs,
    uint32_t *  c_ptrs,
    uint32_t    c_rstart    // Usually zero
) {
    *(c_ptrs++) = c_rstart;
    uint32_t a_rstart = a_ptrs[0];
    uint32_t b_rstart = b_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t a_rend = a_ptrs[r+1];
        uint32_t b_rend = b_ptrs[r+1];
        uint32_t c_rlen = __sla_inl_ssr_sv8_sv8_add(
            a_vals + a_rstart, a_idcs + a_rstart, a_rend - a_rstart,
            b_vals + b_rstart, b_idcs + b_rstart, b_rend - b_rstart,
            c_vals, c_idcs
        );
        c_vals += c_rlen;
        c_idcs += c_rlen;
        c_rstart += c_rlen;
        *(c_ptrs++) = c_rstart;
        a_rstart = a_rend;
        b_rstart = b_rend;
    }
}


static __attribute__((always_inline)) void __sla_inl_sssr_sm8_sm8_add(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint8_t *    b_idcs,
    uint32_t *  b_ptrs,
    double *    c_vals,
    uint8_t *    c_idcs,
    uint32_t *  c_ptrs,
    uint32_t    c_rstart    // Usually zero
) {
    *(c_ptrs++) = c_rstart;
    uint32_t a_rstart = a_ptrs[0];
    uint32_t b_rstart = b_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t a_rend = a_ptrs[r+1];
        uint32_t b_rend = b_ptrs[r+1];
        uint32_t c_rlen = __sla_inl_sssr_sv8_sv8_add(
            a_vals + a_rstart, a_idcs + a_rstart, a_rend - a_rstart,
            b_vals + b_rstart, b_idcs + b_rstart, b_rend - b_rstart,
            c_vals, c_idcs
        );
        c_vals += c_rlen;
        c_idcs += c_rlen;
        c_rstart += c_rlen;
        *(c_ptrs++) = c_rstart;
        a_rstart = a_rend;
        b_rstart = b_rend;
    }
}



// ======================
//    sv16_dv_dotp
// ======================

static __attribute__((always_inline)) double __sla_inl_c_sv16_dv_dotp(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals,
    double      res_init
) {
    for (int i = 0; i < a_len; ++i) {
        res_init += a_vals[i] * b_vals[a_idcs[i]];
    }
    return res_init;
}

static __attribute__((always_inline)) double __sla_inl_opt_sv16_dv_dotp(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals,
    double      res_init
) {
    asm volatile (
        "lhu t0, 0(%[aidc])          \n"
    "1:  lhu t1, 2(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 2\n"
        "addi   %[aval], %[aval], 8     \n"
        "fld    ft0, -8(%[aval])        \n"
        SLA_INDIR_FMA(%[acc], 0, t0, ft0, %[bval], ft1)
        "beq    %[avpt], %[aval], 2f    \n"
        "lhu t0, 2(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 2\n"
        "addi   %[aval], %[aval], 8     \n"
        "fld    ft0, -8(%[aval])        \n"
        SLA_INDIR_FMA(%[acc], 0, t1, ft0, %[bval], ft1)
        "bne    %[avpt], %[aval], 1b    \n 2:"
        : [acc]"+&f"(res_init), [aidc]"+&r"(a_idcs), [aval]"+&r"(a_vals)
        : [avpt]"r"(a_vals + a_len), [bval]"r"(b_vals)
        : "memory", "t0", "t1", "ft0", "ft1"
    );
    return res_init;
}

static __attribute__((always_inline)) double __sla_inl_ssr_sv16_dv_dotp(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals,
    double      res_init
) {
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        __RT_SSSR_SCFGWI(%[c8], 1, __RT_SSSR_REG_STRIDE_0)
        __RT_SSSR_SCFGWI(%[aldc], 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 1, __RT_SSSR_REG_RPTR_0)
        "lhu t0, 0(%[aidc])          \n"
    "1:  lhu t1, 2(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 2\n"
        SLA_INDIR_FMA(%[acc], 0, t0, ft1, %[bval], ft3)
        "beq    %[aipt], %[aidc], 2f    \n"
        "lhu t0, 2(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 2\n"
        SLA_INDIR_FMA(%[acc], 0, t1, ft1, %[bval], ft3)
        "bne    %[aipt], %[aidc], 1b    \n 2:"
        : [acc]"+&f"(res_init), [aidc]"+&r"(a_idcs), [aval]"+&r"(a_vals)
        : [aldc]"r"(a_len - 1), [aipt]"r"(a_idcs + a_len), [bval]"r"(b_vals), [c8]"r"(8)
        : "memory", "t0", "t1", "ft3"
    );
    __RT_SSSR_BLOCK_END
    return res_init;
}

static __attribute__((always_inline)) double __sla_inl_issr_sv16_dv_dotp(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals,
    double      res_init
) {
    if (a_len == 0) return res_init;
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        "fcvt.d.w   ft3, zero               \n"
        __RT_SSSR_SCFGWI(%[bstr], 0, __RT_SSSR_REG_STRIDE_0)
        __RT_SSSR_SCFGWI(%[icfg], 1, __RT_SSSR_REG_IDX_CFG)
        __RT_SSSR_SCFGWI(%[aldc], 31, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[aidc], 1, __RT_SSSR_REG_RPTR_INDIR)
        __RT_SSSR_SCFGWI(%[aval], 0, __RT_SSSR_REG_RPTR_0)
        // Use 5 reduction registers
        "frep.i     %[sldc], 1, 3, 0b0001   \n"
        "fmv.d      ft4, ft3                \n"
        "frep.o     %[aldc], 1, 4, 0b1001   \n"
        "fmadd.d    ft3, ft1, ft0, ft3      \n"
        SLA_REDUCE_FT3_5(%[acc])
        : [acc]"+&f"(res_init)
        : [aval]"r"(a_vals), [aidc]"r"(a_idcs), [aldc]"r"(a_len-1),
          [bval]"r"(b_vals), [icfg]"r"(1), [bstr]"r"(8), [sldc]"r"(3)
        : "memory", "ft3", "ft4", "ft5", "ft6", "ft7", "fs0"
    );
    __RT_SSSR_BLOCK_END
    return res_init;
}

// ======================
//    sv16_dv_accum
// ======================

// Results will be accumulated onto b_vals.
// If the trget result is *not* b_vals, b_vals must be copied beforehand!

static __attribute__((always_inline)) void __sla_inl_c_sv16_dv_accum(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals
) {
    for (int i = 0; i < a_len; ++i) {
        double* b_val = b_vals + a_idcs[i];
        *b_val = a_vals[i] + *b_val;
    }
}

static __attribute__((always_inline)) void __sla_inl_opt_sv16_dv_accum(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals
) {
    asm volatile (
        "lhu t0, 0(%[aidc])          \n"
    "1:  lhu t1, 2(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 2\n"
        "addi   %[aval], %[aval], 8     \n"
        "fld    ft0, -8(%[aval])        \n"
        SLA_INDIR_FADD(ft2, 0, t0, ft0, %[bval], ft1)
        "fsd     ft2, 0(t0)             \n"
        "beq    %[avpt], %[aval], 2f    \n"
        "lhu t0, 2(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 2\n"
        "addi   %[aval], %[aval], 8     \n"
        "fld    ft0, -8(%[aval])        \n"
        SLA_INDIR_FADD(ft2, 0, t1, ft0, %[bval], ft1)
        "fsd     ft2, 0(t1)             \n"
        "bne    %[avpt], %[aval], 1b    \n 2:"
        : [aidc]"+&r"(a_idcs), [aval]"+&r"(a_vals)
        : [avpt]"r"(a_vals + a_len), [bval]"r"(b_vals)
        : "memory", "t0", "t1", "ft0", "ft1", "ft2"
    );
}

static __attribute__((always_inline)) void __sla_inl_ssr_sv16_dv_accum(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals
) {
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        __RT_SSSR_SCFGWI(%[c8], 1, __RT_SSSR_REG_STRIDE_0)
        __RT_SSSR_SCFGWI(%[aldc], 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 1, __RT_SSSR_REG_RPTR_0)
        "lhu t0, 0(%[aidc])          \n"
    "1:  lhu t1, 2(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 2\n"
        SLA_INDIR_FADD(ft4, 0, t0, ft1, %[bval], ft3)
        "fsd     ft4, 0(t0)             \n"
        "beq    %[aipt], %[aidc], 2f    \n"
        "lhu t0, 2(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 2\n"
        SLA_INDIR_FADD(ft4, 0, t1, ft1, %[bval], ft3)
        "fsd     ft4, 0(t1)             \n"
        "bne    %[aipt], %[aidc], 1b    \n 2:"
        : [aidc]"+&r"(a_idcs), [aval]"+&r"(a_vals)
        : [aldc]"r"(a_len - 1), [aipt]"r"(a_idcs + a_len), [bval]"r"(b_vals), [c8]"r"(8)
        : "memory", "t0", "t1", "ft3", "ft4"
    );
    __RT_SSSR_BLOCK_END
}

static __attribute__((always_inline)) void __sla_inl_issr_sv16_dv_accum(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals
) {
    if (a_len == 0) return;
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        __RT_SSSR_SCFGWI(%[bstr], 2, __RT_SSSR_REG_STRIDE_0)
        __RT_SSSR_SCFGWI(%[icfg], 31, __RT_SSSR_REG_IDX_CFG)
        __RT_SSSR_SCFGWI(%[aldc], 31, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[aidc], 1, __RT_SSSR_REG_RPTR_INDIR)
        __RT_SSSR_SCFGWI(%[bval], 0, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[aidc], 0, __RT_SSSR_REG_WPTR_INDIR)
        __RT_SSSR_SCFGWI(%[aval], 2, __RT_SSSR_REG_RPTR_0)
        "frep.o     %[aldc], 1, 1, 0    \n"
        "fadd.d     ft0, ft1, ft2       \n"
        ::[aval]"r"(a_vals), [aidc]"r"(a_idcs), [aldc]"r"(a_len-1),
          [bval]"r"(b_vals), [icfg]"r"(1), [bstr]"r"(8), [sldc]"r"(3)
        : "memory"
    );
    __RT_SSSR_BLOCK_END
}

// ==========================
//    sm16_dv_innerp_d
// ==========================

static __attribute__((always_inline)) void __sla_inl_c_sm16_dv_innerp_d(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_shift,
    double *    res,
    uint32_t    res_stride
) {
    for (int r = 0; r < a_rows; ++r) {
        double acc = 0.0;
        for (int e = a_ptrs[r]; e < a_ptrs[r+1]; ++e) {
            acc += a_vals[e]*b_vals[a_idcs[e] << b_shift];
        }
        *res = acc;
        res += res_stride;
    }
}

static __attribute__((always_inline)) void __sla_inl_opt_sm16_dv_innerp_d(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_shift,
    double *    res,
    uint32_t    res_stride
) {
    if (a_rows == 0) return;
    asm volatile (
        // Make copies of result and base address, Preload first row pointer
        "lw     t3, 0(%[aptr])      \n"
        "addi   %[aptr], %[aptr], 4 \n"
        "lw     t2, 0(%[aptr])      \n"
        "slli   t4, t3, 0x3         \n"
        "slli   t1, t3, 1      \n"
        "add    t4, t4, %[aval]     \n"
        "add    t1, t1, %[aidc]     \n"
        "fmv.d  ft3, %[f0]          \n"
        "ble    t2, t3, 2f          \n"
        "j      3f                  \n"
        // Outer loop over rows (previous result store here)
    "0:  lw     t2, 4(%[aptr])      \n"
        "addi   %[aptr], %[aptr], 4 \n"
        "fsd    ft3, 0 (%[res])     \n"
        "add    %[res], %[res], %[rstr] \n"
        "fmv.d  ft3, %[f0]          \n"
        "ble    t2, t3, 2f          \n"
        // Inner loop setup: skipped on empty row
    "3:  lhu t5, 0(t1)           \n"
        "mv     t3, t2              \n"
        "slli   t2, t2, 0x3         \n"
        "add    t2,  t2, %[aval]    \n"
        // Inner loop over elements in row
    "1:  addi   t1, t1, 2      \n"
        "lhu t0, 0(t1)           \n"
        "addi   t4, t4, 8           \n"
        "fld    ft0, -8(t4)         \n"
        SLA_INDIR_REG_FMA(ft3, 0, t5, ft0, %[bval], ft1, %[bshf])
        "beq    t2, t4, 2f          \n"
        "addi   t1, t1, 2      \n"
        "lhu t5, 0(t1)           \n"
        "addi   t4, t4, 8           \n"
        "fld    ft0, -8(t4)         \n"
        SLA_INDIR_REG_FMA(ft3, 0, t0, ft0, %[bval], ft1, %[bshf])
        "bne    t2, t4, 1b          \n"
        // Iterate row or store final value
    "2:  bne    %[aptr], %[apte], 0b\n"
        "fsd    ft3, 0 (%[res])     \n"
        : [res]"+&r"(res), [aptr]"+&r"(a_ptrs)
        : [apte]"r"(a_ptrs+a_rows), [aval]"r"(a_vals), [aidc]"r"(a_idcs), [bval]"r"(b_vals),
          [f0]"f"(0.0), [rstr]"r"(res_stride << 3), [bshf]"r"(b_shift + 3)
        : "memory", "t0", "t1", "t2", "t3", "t4", "t5", "ft0", "ft1", "ft3"
    );
}

static __attribute__((always_inline)) void __sla_inl_ssr_sm16_dv_innerp_d(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_shift,
    double *    res,
    uint32_t    res_stride
) {
    if (a_rows == 0) return;
    uint32_t a_ptrs0 = a_ptrs[0];
    uint32_t * a_ptrsl = a_ptrs + a_rows;
    uint32_t len = *a_ptrsl - a_ptrs0 - 1;
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        // If no elements in rows: skip SSR setup
        "beqz   %[len], 55f         \n"
        // Set up SSR 0
        "li     t0, 8               \n"
        __RT_SSSR_SCFGWI(t0, 1, __RT_SSSR_REG_STRIDE_0)
        __RT_SSSR_SCFGWI(%[len], 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 1, __RT_SSSR_REG_RPTR_0)
        // Make copies of result and base address, Preload first row pointer
    "55: lw     t3, 0(%[aptr])      \n"
        "addi   %[aptr], %[aptr], 4 \n"
        "lw     t2, 0(%[aptr])      \n"
        "slli   t1, t3, 1      \n"
        "add    t1, t1, %[aidc]     \n"
        "fmv.d  ft3, %[f0]          \n"
        // Enable SSRs
        "ble    t2, t3, 2f          \n"
        "j      3f                  \n"
        // Outer loop over rows (previous result store here)
    "0:  lw     t2, 4(%[aptr])      \n"
        "addi   %[aptr], %[aptr], 4 \n"
        "fsd    ft3, 0 (%[res])     \n"
        "add    %[res], %[res], %[rstr] \n"
        "fmv.d  ft3, %[f0]          \n"
        "ble    t2, t3, 2f          \n"
        // Inner loop setup: skipped on empty row
    "3:  lhu t5, 0(t1)           \n"
        "mv     t3, t2              \n"
        "lhu t0, 2(t1)      \n"
        "slli   t2, t2, 1      \n"
        "add    t2,  t2, %[aidc]    \n"
    "1:  addi   t1, t1, 2      \n"
        "lhu t6, 2(t1)      \n"
        SLA_INDIR_REG_FMA(ft3, 0, t5, ft1, %[bval], ft4, %[bshf])
        "beq    t2, t1, 2f          \n"
        "addi   t1, t1, 2      \n"
        "lhu t5, 2(t1)      \n"
        SLA_INDIR_REG_FMA(ft3, 0, t0, ft1, %[bval], ft4, %[bshf])
        "beq    t2, t1, 2f          \n"
        "addi   t1, t1, 2      \n"
        "lhu t0, 2(t1)      \n"
        SLA_INDIR_REG_FMA(ft3, 0, t6, ft1, %[bval], ft4, %[bshf])
        "bne    t2, t1, 1b          \n"
        // Iterate row or store final value
    "2:  bne    %[aptr], %[aptl], 0b\n"
        "fsd    ft3, 0 (%[res])     \n"
        : [res]"+&r"(res), [aptr]"+&r"(a_ptrs)
        : [aptl]"r"(a_ptrsl), [aval]"r"(a_vals+a_ptrs0), [aidc]"r"(a_idcs), [bval]"r"(b_vals),
          [f0]"f"(0.0), [len]"r"(len), [rstr]"r"(res_stride << 3), [bshf]"r"(b_shift + 3)
        : "memory", "t0", "t1", "t2", "t3", "t5", "t6", "ft3", "ft4"
    );
    __RT_SSSR_BLOCK_END
}

static __attribute__((always_inline)) void __sla_inl_issr_sm16_dv_innerp_d_fadd_simd16(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_shift,
    double *    res,
    uint32_t    res_stride
) {
    const uint32_t* rlst = a_ptrs + a_rows;
    __rt_sssr_cfg_write(__RT_SSSR_IDX_CFG(1,b_shift,0), 1, __RT_SSSR_REG_IDX_CFG);
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        // Load base row pointer
        "lw         t4, 0(%[rptr])      \n"
        "vfcpka.h.s ft8, %[f0], %[f0]   \n"  // ft8[0:1] = 0.0h
        "vfcpkb.h.s ft8, %[f0], %[f0]   \n"  // ft8[2:3] = 0.0h  (4-lane zero const)
        // Handle empty cases
        "lw         t6, 0(%[rlst])      \n"
        "beq        %[rptr], %[rlst], 10f \n"   // No rows: exit
        "beq        t4, t6, 55f         \n"     // No nonzeroes: go through motions to write zeros without SSR setup
        // SSR setup
        "sub        t6, t6, t4          \n"
        "addi       t6, t6, -1          \n"     // prestore nnz-1
        __RT_SSSR_SCFGWI(t6, 31, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_IDX_BASE)
        "slli       t6, t4, 1           \n"
        "add        t6, %[aidc], t6     \n"
        __RT_SSSR_SCFGWI(t6, 1, __RT_SSSR_REG_RPTR_INDIR)
        // Prepare first iteration: load row end pointer, initialize ft3
    "55: lw         t5, 4(%[rptr])      \n"
        // Initialize vector zero accumulator
        "vfcpka.h.s ft3, %[f0], %[f0]   \n"
        "vfcpkb.h.s ft3, %[f0], %[f0]   \n"  // ft3 = 4-lane zero accumulator
        "j          11f                 \n"
        // Row loop reentry: iterate result
    "9:  add        %[res], %[res], %[rstr]\n"
        // Row loop start
    "11: addi       %[rptr], %[rptr], 4 \n"
        "ble        t5, t4, 0f          \n"     // empty row
        "sub        t6, t5, t4          \n"
        "mv         t4, t5              \n"
        "lw         t5, 4(%[rptr])      \n"
        "vfadd.h    ft4, ft1, ft8    \n"    // ft4 = ft1 + [0,0], consume first element
        "beq        t6, %[c1], 1f       \n"
        "beq        t6, %[c2], 2f       \n"
        "beq        t6, %[c3], 3f       \n"

        // Computes on ft3..ft7 (5 regs). Stagger mask is 0b0101 = rd (bit 0) +
        // rs2 (bit 2), the accumulator of a 3-operand vfadd. NOT 0b1001 as the
        // fmadd kernels use: snitch_sequencer.sv:652-655 maps bit 3 to bits
        // [31:27], which is rs3 only on an R4-type. On vfadd those are opcode
        // bits, so 0b1001 corrupted the instruction on every iteration with
        // stagger_cnt != 0 -- invisible until a CSR row was long enough to make
        // this frep run more than once. See PLAN.md S0.
        "frep.o     %[c2], 1, 3, 0b001  \n"
        "vfadd.h    ft5, ft1, ft8    \n"
        "beq        t6, %[c4], 4f       \n"
        "addi       t6, t6, -5          \n"
        "frep.o     t6, 1, 4, 0b0101    \n"
        "vfadd.h    ft3, ft1, ft3       \n"
        SLA_VREDUCE_FT3_5_16(ft4)           // these macros need vfadd.h too, see note

        "vfcpka.h.s ft3, %[f0], %[f0]   \n"    // reset ft3 = [0,0]
        "vfcpkb.h.s ft3, %[f0], %[f0]   \n"
        "fsd        ft4, 0 (%[res])     \n"
        "bne        %[rptr], %[rlst], 9b\n"
        "j          10f                 \n"
        // For <4 elements
    "3:  vfadd.h    ft4, ft1, ft4       \n"
    "2:  vfadd.h    ft4, ft1, ft4       \n"
    "1:  fsd        ft4, 0 (%[res])     \n"
        "bne        %[rptr], %[rlst], 9b\n"
        "j          10f                 \n"
    "0:  mv         t4, t5              \n"
        "lw         t5, 4(%[rptr])      \n"
        "fsd        ft8, 0 (%[res])  \n"
        "bne        %[rptr], %[rlst], 9b\n"
        "j          10f                 \n"

        // For 4 elements
    "4:" SLA_VREDUCE_FT4_4_16(ft4)
        "fsd        ft4, 0 (%[res])     \n"
        "bne        %[rptr], %[rlst], 9b\n"
        "j          10f                 \n"
    "10:"
        :   [rptr]"+&r"(a_ptrs), [res]"+&r"(res), [rlst]"+&r"(rlst)
        :   [c1]"r"(1), [c2]"r"(2), [c3]"r"(3), [c4]"r"(4), [c5]"r"(5),
            [aidc]"r"(a_idcs), [bval]"r"(b_vals),
            [f0]"f"(0.0), [fv0]"f"(0.0),
            [rstr]"r"(res_stride << 3)
        :   "memory", "t4", "t5", "t6",
            "ft3", "ft4", "ft5", "ft6", "ft7", "ft8", "fs0"
    );
    __RT_SSSR_BLOCK_END
}

static __attribute__((always_inline)) void __sla_inl_issr_sm16_dv_innerp_d_fadd_simd32(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_shift,
    double *    res,
    uint32_t    res_stride
) {
    const uint32_t* rlst = a_ptrs + a_rows;
    __rt_sssr_cfg_write(__RT_SSSR_IDX_CFG(1,b_shift,0), 1, __RT_SSSR_REG_IDX_CFG);
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        // Load base row pointer
        "lw         t4, 0(%[rptr])      \n"
        "vfcpka.s.s ft8, %[f0], %[f0]   \n"  // ft8 = [0.0, 0.0], use as constant zero for comparisons SIMD
        // Handle empty cases
        "lw         t6, 0(%[rlst])      \n"
        "beq        %[rptr], %[rlst], 10f \n"   // No rows: exit
        "beq        t4, t6, 55f         \n"     // No nonzeroes: go through motions to write zeros without SSR setup
        // SSR setup
        "sub        t6, t6, t4          \n"
        "addi       t6, t6, -1          \n"     // prestore nnz-1
        __RT_SSSR_SCFGWI(t6, 31, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_IDX_BASE)
        "slli       t6, t4, 1           \n"
        "add        t6, %[aidc], t6     \n"
        __RT_SSSR_SCFGWI(t6, 1, __RT_SSSR_REG_RPTR_INDIR)
        // Prepare first iteration: load row end pointer, initialize ft3
    "55: lw         t5, 4(%[rptr])      \n"
        // Initialize vector zero accumulator
        "vfcpka.s.s ft3, %[f0], %[f0]   \n"    // ft3 = [0.0, 0.0] packed
        "j          11f                 \n"
        // Row loop reentry: iterate result
    "9:  add        %[res], %[res], %[rstr]\n"
        // Row loop start
    "11: addi       %[rptr], %[rptr], 4 \n"
        "ble        t5, t4, 0f          \n"     // empty row
        "sub        t6, t5, t4          \n"
        "mv         t4, t5              \n"
        "lw         t5, 4(%[rptr])      \n"
        "vfadd.s    ft4, ft1, ft8    \n"    // ft4 = ft1 + [0,0], consume first element
        "beq        t6, %[c1], 1f       \n"
        "beq        t6, %[c2], 2f       \n"
        "beq        t6, %[c3], 3f       \n"

        // Computes on ft3..ft7 (5 regs)
        "frep.o     %[c2], 1, 3, 0b001  \n"
        "vfadd.s    ft5, ft1, ft8    \n"
        "beq        t6, %[c4], 4f       \n"
        "addi       t6, t6, -5          \n"
        "frep.o     t6, 1, 4, 0b0101    \n"
        "vfadd.s    ft3, ft1, ft3       \n"
        SLA_VREDUCE_FT3_5(ft4)           // these macros need vfadd.s too, see note

        "vfcpka.s.s ft3, %[f0], %[f0]   \n"    // reset ft3 = [0,0]
        "fsd        ft4, 0 (%[res])     \n"
        "bne        %[rptr], %[rlst], 9b\n"
        "j          10f                 \n"
        // For <4 elements
    "3:  vfadd.s    ft4, ft1, ft4       \n"
    "2:  vfadd.s    ft4, ft1, ft4       \n"
    "1:  fsd        ft4, 0 (%[res])     \n"
        "bne        %[rptr], %[rlst], 9b\n"
        "j          10f                 \n"
    "0:  mv         t4, t5              \n"
        "lw         t5, 4(%[rptr])      \n"
        "fsd        ft8, 0 (%[res])  \n"
        "bne        %[rptr], %[rlst], 9b\n"
        "j          10f                 \n"

        // For 4 elements
    "4:" SLA_VREDUCE_FT4_4(ft4)
        "fsd        ft4, 0 (%[res])     \n"
        "bne        %[rptr], %[rlst], 9b\n"
        "j          10f                 \n"
    "10:"
        :   [rptr]"+&r"(a_ptrs), [res]"+&r"(res), [rlst]"+&r"(rlst)
        :   [c1]"r"(1), [c2]"r"(2), [c3]"r"(3), [c4]"r"(4), [c5]"r"(5),
            [aidc]"r"(a_idcs), [bval]"r"(b_vals),
            [f0]"f"(0.0), [fv0]"f"(0.0),
            [rstr]"r"(res_stride << 3)
        :   "memory", "t4", "t5", "t6",
            "ft3", "ft4", "ft5", "ft6", "ft7", "ft8", "fs0"
    );
    __RT_SSSR_BLOCK_END
}


static __attribute__((always_inline)) void __sla_inl_issr_sm16_dv_innerp_d_fadd(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_shift,
    double *    res,
    uint32_t    res_stride
) {
    const uint32_t* rlst = a_ptrs + a_rows;
    __rt_sssr_cfg_write(__RT_SSSR_IDX_CFG(1,b_shift,0), 1, __RT_SSSR_REG_IDX_CFG);
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        // Load base row pointer
        "lw         t4, 0(%[rptr])      \n"
        // Handle empty cases
        "lw         t6, 0(%[rlst])      \n"
        "beq        %[rptr], %[rlst], 10f \n"   // No rows: exit
        "beq        t4, t6, 55f         \n"     // No nonzeroes: go through motions to write zeros without SSR setup
        // SSR setup
        "sub        t6, t6, t4          \n"
        "addi       t6, t6, -1          \n"     // prestore nnz-1
        __RT_SSSR_SCFGWI(t6, 31, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_IDX_BASE)
        //"li         t6, 8               \n"     // prestore 8
        //__RT_SSSR_SCFGWI(t6, 0, __RT_SSSR_REG_STRIDE_0)
        "slli       t6, t4, 1           \n"     //Indices offset: a_idcs + (first_nnz_index * 2) (uint16_t = 2 bytes)
        "add        t6, %[aidc], t6     \n"     // offset indices to first row
        __RT_SSSR_SCFGWI(t6, 1, __RT_SSSR_REG_RPTR_INDIR)
       // "slli       t6, t4, 3           \n"     //a_vals are fp64 so each value is 8 bytes -> a_vals + (first_nnz_index * 8)
       // "add        t6, %[aval], t6     \n"     // Offset values to first row
       // __RT_SSSR_SCFGWI(t6, 0, __RT_SSSR_REG_RPTR_0)
        // Prepare first iteration: load row end pointer, initialize ft3
    "55: lw         t5, 4(%[rptr])      \n"
        "fmv.d      ft3, %[f0]          \n"
        "j          11f                 \n"
        // Row loop reentry: iterate result
    "9:  add        %[res], %[res], %[rstr]\n"
        // Row loop start
    "11: addi       %[rptr], %[rptr], 4 \n"
        "ble        t5, t4, 0f          \n"     // a_ptrs[r+1] == a_ptrs[r] --> empty
        "sub        t6, t5, t4          \n"
        "mv         t4, t5              \n"
        "lw         t5, 4(%[rptr])      \n"
        "fadd.d    ft4, ft1, %[f0]\n"           //ft1 contains b_vals
        "beq        t6, %[c1], 1f       \n"     // a_ptrs[r+1] == a_ptrs[r] + 1 --> 1 elem
        "beq        t6, %[c2], 2f       \n"     // a_ptrs[r+1] == a_ptrs[r] + 1 --> 2 elems
        "beq        t6, %[c3], 3f       \n"     // a_ptrs[r+1] == a_ptrs[r] + 1 --> 3 elems

        // Computes on ft3..ft7 (5 regs)
        "frep.o     %[c2], 1, 3, 0b001  \n"
        "fadd.d    ft5, ft1, %[f0]\n"
        "beq        t6, %[c4], 4f       \n"     // a_ptrs[r+1] == a_ptrs[r] + 1 --> 4 elems
        "addi       t6, t6, -5          \n"
        "frep.o     t6, 1, 4, 0b0101    \n"
        "fadd.d    ft3, ft1, ft3  \n"
        SLA_REDUCE_FT3_5(ft4)

        "fmv.d      ft3, %[f0]          \n"     // Reset reg here to relax reduction dependency
        "fsd        ft4, 0 (%[res])     \n"
        "bne        %[rptr], %[rlst], 9b\n"
        "j          10f                 \n"
        // For <4 elements, reduction not worth the overhead
    "3:  fadd.d    ft4, ft1, ft4  \n"
    "2:  fadd.d    ft4, ft1, ft4  \n"
    "1:  fsd        ft4, 0 (%[res])     \n"
        "bne        %[rptr], %[rlst], 9b\n"
        "j          10f                 \n"
    "0:  mv         t4, t5              \n"
        "lw         t5, 4(%[rptr])      \n"
        "fsd        %[f0], 0 (%[res])   \n"
        "bne        %[rptr], %[rlst], 9b\n"
        "j          10f                 \n"

        // For 4+ elements, reduce
    "4:" SLA_REDUCE_FT4_4(ft4)
        "fsd        ft4, 0 (%[res])     \n"
        "bne        %[rptr], %[rlst], 9b\n"
        "j          10f                 \n"
    "10:"
        :   [rptr]"+&r"(a_ptrs), [res]"+&r"(res), [rlst]"+&r"(rlst)
        :   [c1]"r"(1), [c2]"r"(2), [c3]"r"(3), [c4]"r"(4), [c5]"r"(5),
             [aidc]"r"(a_idcs), [bval]"r"(b_vals), //removed [aval]"r"(a_vals)
            [f0]"f"(0.0), [rstr]"r"(res_stride << 3)
        :   "memory", "t4", "t5", "t6",
            "ft3", "ft4", "ft5", "ft6", "ft7", "fs0"
    );
    __RT_SSSR_BLOCK_END
}


static __attribute__((always_inline)) void __sla_inl_issr_sm16_dv_innerp_d(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_shift,
    double *    res,
    uint32_t    res_stride
) {
    const uint32_t* rlst = a_ptrs + a_rows;
    __rt_sssr_cfg_write(__RT_SSSR_IDX_CFG(1,b_shift,0), 1, __RT_SSSR_REG_IDX_CFG);
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        // Load base row pointer
        "lw         t4, 0(%[rptr])      \n"
        // Handle empty cases
        "lw         t6, 0(%[rlst])      \n"
        "beq        %[rptr], %[rlst], 10f \n"   // No rows: exit
        "beq        t4, t6, 55f         \n"     // No nonzeroes: go through motions to write zeros without SSR setup
        // SSR setup
        "sub        t6, t6, t4          \n"
        "addi       t6, t6, -1          \n"     // prestore nnz-1
        __RT_SSSR_SCFGWI(t6, 31, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_IDX_BASE)
        "li         t6, 8               \n"     // prestore 8
        __RT_SSSR_SCFGWI(t6, 0, __RT_SSSR_REG_STRIDE_0)
        "slli       t6, t4, 1           \n"
        "add        t6, %[aidc], t6     \n"     // offset indices to first row
        __RT_SSSR_SCFGWI(t6, 1, __RT_SSSR_REG_RPTR_INDIR)
        "slli       t6, t4, 3           \n"
        "add        t6, %[aval], t6     \n"     // Offset values to first row
        __RT_SSSR_SCFGWI(t6, 0, __RT_SSSR_REG_RPTR_0)
        // Prepare first iteration: load row end pointer, initialize ft3
    "55: lw         t5, 4(%[rptr])      \n"
        "fmv.d      ft3, %[f0]          \n"
        "j          11f                 \n"
        // Row loop reentry: iterate result
    "9:  add        %[res], %[res], %[rstr]\n"
        // Row loop start
    "11: addi       %[rptr], %[rptr], 4 \n"
        "ble        t5, t4, 0f          \n"     // a_ptrs[r+1] == a_ptrs[r] --> empty
        "sub        t6, t5, t4          \n"
        "mv         t4, t5              \n"
        "lw         t5, 4(%[rptr])      \n"
        "fmadd.d    ft4, ft1, ft0, %[f0]\n"
        "beq        t6, %[c1], 1f       \n"     // a_ptrs[r+1] == a_ptrs[r] + 1 --> 1 elem
        "beq        t6, %[c2], 2f       \n"     // a_ptrs[r+1] == a_ptrs[r] + 1 --> 2 elems
        "beq        t6, %[c3], 3f       \n"     // a_ptrs[r+1] == a_ptrs[r] + 1 --> 3 elems

        // Computes on ft3..ft7 (5 regs)
        "frep.o     %[c2], 1, 3, 0b001  \n"
        "fmadd.d    ft5, ft1, ft0, %[f0]\n"
        "beq        t6, %[c4], 4f       \n"     // a_ptrs[r+1] == a_ptrs[r] + 1 --> 4 elems
        "addi       t6, t6, -5          \n"
        "frep.o     t6, 1, 4, 0b1001    \n"
        "fmadd.d    ft3, ft1, ft0, ft3  \n"
        SLA_REDUCE_FT3_5(ft4)

        "fmv.d      ft3, %[f0]          \n"     // Reset reg here to relax reduction dependency
        "fsd        ft4, 0 (%[res])     \n"
        "bne        %[rptr], %[rlst], 9b\n"
        "j          10f                 \n"
        // For <4 elements, reduction not worth the overhead
    "3:  fmadd.d    ft4, ft1, ft0, ft4  \n"
    "2:  fmadd.d    ft4, ft1, ft0, ft4  \n"
    "1:  fsd        ft4, 0 (%[res])     \n"
        "bne        %[rptr], %[rlst], 9b\n"
        "j          10f                 \n"
    "0:  mv         t4, t5              \n"
        "lw         t5, 4(%[rptr])      \n"
        "fsd        %[f0], 0 (%[res])   \n"
        "bne        %[rptr], %[rlst], 9b\n"
        "j          10f                 \n"

        // For 4+ elements, reduce
    "4:" SLA_REDUCE_FT4_4(ft4)
        "fsd        ft4, 0 (%[res])     \n"
        "bne        %[rptr], %[rlst], 9b\n"
        "j          10f                 \n"
    "10:"
        :   [rptr]"+&r"(a_ptrs), [res]"+&r"(res), [rlst]"+&r"(rlst)
        :   [c1]"r"(1), [c2]"r"(2), [c3]"r"(3), [c4]"r"(4), [c5]"r"(5),
            [aval]"r"(a_vals), [aidc]"r"(a_idcs), [bval]"r"(b_vals),
            [f0]"f"(0.0), [rstr]"r"(res_stride << 3)
        :   "memory", "t4", "t5", "t6",
            "ft3", "ft4", "ft5", "ft6", "ft7", "fs0"
    );
    __RT_SSSR_BLOCK_END
}

// ==========================
//    sm16_dm_innerp_d
// ==========================


static __attribute__((always_inline)) void __sla_inl_c_sm16_dmp2_innerp_d(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_maj_stride,   // e.g. CSR x DR -> DR: 1
    uint32_t    b_min_shift,    // e.g. CSR x DR -> DR: log2_cols_b
    double *    res,            // e.g. CSR x DR -> DR: a_rows X 2^b_min_shift
    uint32_t    res_maj_stride, // e.g. CSR x DR -> DR: 1
    uint32_t    res_min_stride, // e.g. CSR x DR -> DR: 1 << log2_cols_b
    uint32_t    res_maj_len     // e.g. CSR x DR -> DR: 1 << log2_cols_b
) {
    for (int i = 0; i < res_maj_len; ++i) {
        // Internal shiftable CsrMV loop
        __sla_inl_c_sm16_dv_innerp_d(
           a_vals, a_idcs, a_ptrs, a_rows,
           b_vals, b_min_shift,
           res, res_min_stride
        );
        // Advance result and dense column
        b_vals += b_maj_stride;
        res += res_maj_stride;
    }
}


static __attribute__((always_inline)) void __sla_inl_opt_sm16_dmp2_innerp_d(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_maj_stride,   // e.g. CSR x DR -> DR: 1
    uint32_t    b_min_shift,    // e.g. CSR x DR -> DR: log2_cols_b
    double *    res,            // e.g. CSR x DR -> DR: a_rows X 2^b_min_shift
    uint32_t    res_maj_stride, // e.g. CSR x DR -> DR: 1
    uint32_t    res_min_stride, // e.g. CSR x DR -> DR: 1 << log2_cols_b
    uint32_t    res_maj_len     // e.g. CSR x DR -> DR: 1 << log2_cols_b
) {
    for (int i = 0; i < res_maj_len; ++i) {
        // Internal shiftable CsrMV loop
        __sla_inl_opt_sm16_dv_innerp_d(
           a_vals, a_idcs, a_ptrs, a_rows,
           b_vals, b_min_shift,
           res, res_min_stride
        );
        // Advance result and dense column
        b_vals += b_maj_stride;
        res += res_maj_stride;
    }
}


static __attribute__((always_inline)) void __sla_inl_ssr_sm16_dmp2_innerp_d(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_maj_stride,   // e.g. CSR x DR -> DR: 1
    uint32_t    b_min_shift,    // e.g. CSR x DR -> DR: log2_cols_b
    double *    res,            // e.g. CSR x DR -> DR: a_rows X 2^b_min_shift
    uint32_t    res_maj_stride, // e.g. CSR x DR -> DR: 1
    uint32_t    res_min_stride, // e.g. CSR x DR -> DR: 1 << log2_cols_b
    uint32_t    res_maj_len     // e.g. CSR x DR -> DR: 1 << log2_cols_b
) {
    for (int i = 0; i < res_maj_len; ++i) {
        // Internal shiftable CsrMV loop
        __sla_inl_ssr_sm16_dv_innerp_d(
           a_vals, a_idcs, a_ptrs, a_rows,
           b_vals, b_min_shift,
           res, res_min_stride
        );
        // Advance result and dense column
        b_vals += b_maj_stride;
        res += res_maj_stride;
    }
}


static __attribute__((always_inline)) void __sla_inl_issr_sm16_dmp2_innerp_d(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_maj_stride,   // e.g. CSR x DR -> DR: 1
    uint32_t    b_min_shift,    // e.g. CSR x DR -> DR: log2_cols_b
    double *    res,            // e.g. CSR x DR -> DR: a_rows X 2^b_min_shift
    uint32_t    res_maj_stride, // e.g. CSR x DR -> DR: 1
    uint32_t    res_min_stride, // e.g. CSR x DR -> DR: 1 << log2_cols_b
    uint32_t    res_maj_len     // e.g. CSR x DR -> DR: 1 << log2_cols_b
) {
    for (int i = 0; i < res_maj_len; ++i) {
        // Internal shiftable CsrMV loop
        __sla_inl_issr_sm16_dv_innerp_d(
           a_vals, a_idcs, a_ptrs, a_rows,
           b_vals, b_min_shift,
           res, res_min_stride
        );
        // Advance result and dense column
        b_vals += b_maj_stride;
        res += res_maj_stride;
    }
}


// ============================
//    sv16_sv16_dotp
// ============================

static __attribute__((always_inline)) double __sla_inl_c_sv16_sv16_dotp(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t    a_len,
    double*     b_vals,
    uint16_t   *  b_idcs,
    uint32_t    b_len,
    double      res_init
) {
    uint16_t* bse_a = a_idcs;
    uint16_t* bse_b = b_idcs;
    uint16_t* a_pte = a_idcs + a_len;
    uint16_t* b_pte = b_idcs + b_len;
    double acc = res_init;
    uint16_t a_idx = *a_idcs;
    uint16_t b_idx = *b_idcs;
    while (1) {
        if (a_idx == b_idx) {
            double arga = a_vals[a_idcs - bse_a];
            double argb = b_vals[b_idcs - bse_b];
            acc += arga * argb;
            ++a_idcs;
            ++b_idcs;
            if (a_idcs == a_pte || b_idcs == b_pte) return acc;
            a_idx = *a_idcs;
            b_idx = *b_idcs;
        }
        while (a_idx > b_idx) {
            ++b_idcs;
            if (b_idcs >= b_pte) return acc;
            b_idx = *b_idcs;
        }
        while (a_idx < b_idx) {
            ++a_idcs;
            if (a_idcs >= a_pte) return acc;
            a_idx = *a_idcs;
        }
    }
}

static __attribute__((always_inline)) double __sla_inl_opt_sv16_sv16_dotp(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t    a_len,
    double*     b_vals,
    uint16_t   *  b_idcs,
    uint32_t    b_len,
    double      res_init
) {
    if (a_len == 0 || b_len == 0) return res_init;
    asm volatile (
        // Preload first indices
        "lhu     t0, 0(%[aidc])          \n" // t0: *a_idcs
        "lhu     t1, 0(%[bidc])          \n" // t1: *b_idcs
        // Jump to skip block if not match
        "bgtu       t0, t1, 2f              \n"
        "bltu       t0, t1, 3f              \n"
        // MATCH: Load new idx, load value of a to ft0 using tmp t5
    "1:  lhu     t0, 2(%[aidc])     \n"
        "sub        t5, %[aidc], %[aibs]    \n"
        "slli       t5, t5, 2        \n"
        "add        t5,  %[aval], t5        \n"
        "fld        ft0, 0(t5)              \n"
        // Load new idx, load value of b to ft1 using tmp t5
        "sub        t5, %[bidc], %[bibs]    \n"
        "slli       t5, t5, 2        \n"
        "lhu     t1, 2(%[bidc])     \n" // Moved here to avoid load stalls
        "add        t5,  %[bval], t5        \n"
        "fld        ft1, 0(t5)              \n"
        // Increment indices and MAC
        "addi       %[aidc], %[aidc], 2\n"
        "addi       %[bidc], %[bidc], 2\n"
        "fmadd.d    %[acc], ft0, ft1, %[acc]\n"
        // Check if either index stream over (can then be rearranged below)
        "bgeu       %[aidc], %[aipt], 9f    \n"
        "bgeu       %[bidc], %[bipt], 9f    \n"
        // Branch to skip loop unless another match (assumed less likely)
        "bgtu       t0, t1, 2f              \n"
        "bltu       t0, t1, 3f              \n"
        "j          1b                      \n"
        // Advance b while a_idx > b_idx
    "2: lhu      t1, 2(%[bidc])     \n" // Never speculative as checked in block 1
        "addi       %[bidc], %[bidc], 2\n"
        "beq        %[bidc], %[bipt], 9f    \n"
        "bgtu       t0, t1, 2b              \n"
        "beq        t0, t1, 1b              \n" // Jump to block 1 if match
        // Advance a while a_idx < b_idx
    "3: lhu      t0, 2(%[aidc])     \n" // Never speculative as checked in block 1
        "addi       %[aidc], %[aidc], 2\n"
        "beq        %[aidc], %[aipt], 9f    \n"
        "bltu       t0, t1, 3b              \n"
        "beq        t0, t1, 1b              \n" // Jump to block 1 if match
        "j          2b                      \n" // Jump back to block 2
        // Get out
    "9:"
        : [acc]"+&f"(res_init),
          [aidc]"+&r"(a_idcs), [bidc]"+&r"(b_idcs),
          [aibs]"+&r"(a_idcs), [bibs]"+&r"(b_idcs)
        : [aval]"r"(a_vals), [aipt]"r"(a_idcs + a_len),
          [bval]"r"(b_vals), [bipt]"r"(b_idcs + b_len)
        : "memory", "t0", "t1", "t2", "t3", "t4", "t5",
          "ft0", "ft1"
    );
    return res_init;
}

static __attribute__((always_inline)) double __sla_inl_ssr_sv16_sv16_dotp(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t    a_len,
    double*     b_vals,
    uint16_t   *  b_idcs,
    uint32_t    b_len,
    double      res_init
) {
    return __sla_inl_opt_sv16_sv16_dotp(
        a_vals, a_idcs, a_len,
        b_vals, b_idcs, b_len,
        res_init
    );
}

static __attribute__((always_inline)) double __sla_inl_sssr_sv16_sv16_dotp(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals,
    uint16_t *    b_idcs,
    uint32_t    b_len,
    double      res_init
) {
    if (a_len == 0 || b_len == 0) return res_init;
    const uint32_t idx_cfg = __RT_SSSR_IDX_CFG(1, 0, __RT_SSSR_IDX_NOMERGE);
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        "fcvt.d.w   ft3, zero                       \n"
        __RT_SSSR_SCFGWI(%[icfg], 31, __RT_SSSR_REG_IDX_CFG)
        __RT_SSSR_SCFGWI(%[aldc], 0, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 0, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[aidc], 0, __RT_SSSR_REG_RPTR_MST_NOSLV)
        __RT_SSSR_SCFGWI(%[bldc], 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[bidc], 1, __RT_SSSR_REG_RPTR_MST_NOSLV)
        // Use 5 reduction registers
        "frep.i     %[sldc], 1, 3, 0b0001    \n"
        "fmv.d      ft4, ft3                        \n"
        "frep.o     %[cm1], 0xa00 | 1, 4, 0b1001    \n"
        "fmadd.d    ft3, ft1, ft0, ft3              \n"
        SLA_REDUCE_FT3_5(%[acc])
        : [acc]"+&f"(res_init)
        : [icfg]"r"(idx_cfg), [cm1]"r"(-1), [sldc]"r"(3),
          [aval]"r"(a_vals), [aidc]"r"(a_idcs), [aldc]"r"(a_len-1),
          [bval]"r"(b_vals), [bidc]"r"(b_idcs), [bldc]"r"(b_len-1)
        : "memory", "ft3", "ft4", "ft5", "ft6", "ft7", "fs0"
    );
    __RT_SSSR_BLOCK_END
    return res_init;
}

// ===========================
//    sv16_sv16_add
// ===========================



static __attribute__((always_inline)) uint32_t __sla_inl_c_sv16_sv16_add(
    double*     a_vals,
    uint16_t *    a_idcs,
    uint32_t    a_len,
    
    double*     b_vals,
    uint16_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint16_t *    res_idcs
) {
    uint16_t* bse_res = res_idcs;
    uint16_t* a_pte = a_idcs + a_len;
    uint16_t* b_pte = b_idcs + b_len;
    uint16_t a_idx = *a_idcs;
    uint16_t b_idx = *b_idcs;
    // Both a and b not done
    while (a_idcs != a_pte && b_idcs != b_pte) {
        if (a_idx == b_idx) {
            *(res_idcs++) = a_idx;
            *(res_vals++) = *(a_vals++) + *(b_vals++);
            a_idx = *(++a_idcs);
            b_idx = *(++b_idcs);
        }
        else if (a_idx < b_idx) {
            *(res_idcs++) = a_idx;
            *(res_vals++) = *(a_vals++);
            a_idx = *(++a_idcs);
        }
        else {
            *(res_idcs++) = b_idx;
            *(res_vals++) = *(b_vals++);
            b_idx = *(++b_idcs);
        }
    }
    // b done, but not a: dump remainder of a
    while (a_idcs != a_pte) {
        *(res_idcs++) = *(a_idcs++);
        *(res_vals++) = *(a_vals++);
    }
    // a done, but not b: dump remainder of b
    while (b_idcs != b_pte) {
        *(res_idcs++) = *(b_idcs++);
        *(res_vals++) = *(b_vals++);
    }
    // Both a and b done, return lengh
    return res_idcs - bse_res;
}

static __attribute__((always_inline)) uint32_t __sla_inl_opt_sv16_sv16_add(
    double*     a_vals,
    uint16_t *    a_idcs,
    uint32_t    a_len,
    
    double*     b_vals,
    uint16_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint16_t *    res_idcs
) {
    uint16_t* bse_res = res_idcs;
    asm volatile (
        // PREAMBLE: preload first indices
        "lhu     t0, 0(%[aidc])          \n"
        "lhu     t1, 0(%[bidc])          \n"
        // if one done: skip both-not-done loop
        "beq        %[aidc], %[aipt], 14f   \n"
        "beq        %[bidc], %[bipt], 15f   \n"
        // BOTH NOT DONE REENTRY
    "1:  addi       %[ridc], %[ridc], 2\n"
        "addi       %[rval], %[rval], 8     \n"
        // jump to right single-side path or stay if equal
        "bltu       t0, t1, 2f              \n"
        "bgtu       t0, t1, 3f              \n"
        // INDICES EQUAL: write back index
        "sh     t0, -2(%[ridc])    \n"
        // advance a
        "lhu     t0, 2(%[aidc])     \n"
        "fld        ft0, 0(%[aval])         \n"
        "addi       %[aidc], %[aidc], 2\n"
        "addi       %[aval], %[aval], 8     \n"
        // advance b
        "lhu     t1, 2(%[bidc])     \n"
        "fld        ft1, 0(%[bval])         \n"
        "addi       %[bidc], %[bidc], 2\n"
        "addi       %[bval], %[bval], 8     \n"
        // write back res
        "fadd.d     ft2, ft0, ft1           \n"
        "fsd        ft2, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto correct one-sided loop
        "beq        %[aidc], %[aipt], 15f   \n"
        "bne        %[bidc], %[bipt], 1b    \n"
        "j          4f                      \n"
        // B AHEAD OF A: write a value
    "2:  sh     t0, -2(%[ridc])    \n"
        "lhu     t0, 2(%[aidc])     \n"
        "fld        ft0, 0(%[aval])         \n"
        "addi       %[aidc], %[aidc], 2\n"
        "addi       %[aval], %[aval], 8     \n"
        "fsd        ft0, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], %[aipt], 15f   \n"
        "bne        %[bidc], %[bipt], 1b    \n"
        "j          4f                      \n"
        // A AHEAD OF B: write b value
    "3:  sh     t1, -2(%[ridc])   \n"
        "lhu     t1, 2(%[bidc])     \n"
        "fld        ft1, 0(%[bval])         \n"
        "addi       %[bidc], %[bidc], 2\n"
        "addi       %[bval], %[bval], 8     \n"
        "fsd        ft1, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], %[aipt], 15f   \n"
        "bne        %[bidc], %[bipt], 1b    \n"
        "j          4f                      \n"
        // B DONE, BUT NOT A: guard check whether a done
    "14: beq        %[aidc], %[aipt], 9f    \n"
        // dump remainder of a
    "4:  sh     t0, 0(%[ridc])          \n"
        "lhu     t0, 2(%[aidc])     \n"
        "fld        ft0, 0(%[aval])         \n"
        "addi       %[ridc], %[ridc], 2\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[aidc], %[aidc], 2\n"
        "addi       %[aval], %[aval], 8     \n"
        "fsd        ft0, -8(%[rval])        \n"
        "bne        %[aidc], %[aipt], 4b    \n"
        "j          9f                      \n"
        // A DONE, BUT NOT B: guard check whether b done
    "15: beq        %[bidc], %[bipt], 9f    \n"
        // dump remainder of b
    "5:  sh     t1, 0(%[ridc])          \n"
        "lhu     t1, 2(%[bidc])     \n"
        "fld        ft1, 0(%[bval])         \n"
        "addi       %[ridc], %[ridc], 2\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[bidc], %[bidc], 2\n"
        "addi       %[bval], %[bval], 8     \n"
        "fsd        ft1, -8(%[rval])        \n"
        "bne        %[bidc], %[bipt], 5b    \n"
        // GET OUT
    "9:"
        : [aval]"+&r"(a_vals), [aidc]"+&r"(a_idcs),
          [bval]"+&r"(b_vals), [bidc]"+&r"(b_idcs),
          [rval]"+&r"(res_vals), [ridc]"+&r"(res_idcs)
        : [aipt]"r"(a_idcs + a_len),  [bipt]"r"(b_idcs + b_len)
        : "memory", "t0", "t1", "ft0", "ft1", "ft2"
    );
    return res_idcs - bse_res;
}

static __attribute__((always_inline)) uint32_t __sla_inl_ssr_sv16_sv16_add(
    double*     a_vals,
    uint16_t *    a_idcs,
    uint32_t    a_len,
    
    double*     b_vals,
    uint16_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint16_t *    res_idcs
) {
    uint16_t* bse_res = res_idcs;
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        // PREAMBLE: set up SSRs
        "li         t0, 8                   \n"
        __RT_SSSR_SCFGWI(t0, 31, __RT_SSSR_REG_STRIDE_0)
        "addi       t0, %[alen], -1         \n"
        __RT_SSSR_SCFGWI(t0, 0, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 0, __RT_SSSR_REG_RPTR_0)
        "addi       t0, %[blen], -1         \n"
        __RT_SSSR_SCFGWI(t0, 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_RPTR_0)
        // compute aipt (t2), bipt (t3)
        "slli       t2, %[alen], 1     \n"
        "add        t2, %[aidc], t2         \n"
        "slli       t3, %[blen], 1     \n"
        "add        t3, %[bidc], t3         \n"
        // preload first indices
        "lhu     t0, 0(%[aidc])          \n"
        "lhu     t1, 0(%[bidc])          \n"
        // if one done: skip both-not-done loop
        "beq        %[aidc], t2, 14f        \n"
        "beq        %[bidc], t3, 15f        \n"
        // BOTH NOT DONE REENTRY
    "1:  addi       %[ridc], %[ridc], 2\n"
        "addi       %[rval], %[rval], 8     \n"
        // jump to right single-side path or stay if equal
        "bltu       t0, t1, 2f              \n"
        "bgtu       t0, t1, 3f              \n"
        // INDICES EQUAL: write back index
        "sh     t0, -2(%[ridc])    \n"
        // advance a
        "lhu     t0, 2(%[aidc])     \n"
        "addi       %[aidc], %[aidc], 2\n"
        // advance b
        "lhu     t1, 2(%[bidc])     \n"
        "addi       %[bidc], %[bidc], 2\n"
        // write back res
        "fadd.d     ft3, ft0, ft1           \n"
        "fsd        ft3, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto correct one-sided loop
        "beq        %[aidc], t2, 15f        \n"
        "bne        %[bidc], t3, 1b         \n"
        "j          4f                      \n"
        // B AHEAD OF A: write a value
    "2:  sh     t0, -2(%[ridc])    \n"
        "lhu     t0, 2(%[aidc])     \n"
        "addi       %[aidc], %[aidc], 2\n"
        "fsd        ft0, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], t2, 15f        \n"
        "bne        %[bidc], t3, 1b         \n"
        "j          4f                      \n"
        // A AHEAD OF B: write b value
    "3:  sh     t1, -2(%[ridc])    \n"
        "lhu     t1, 2(%[bidc])     \n"
        "addi       %[bidc], %[bidc], 2\n"
        "fsd        ft1, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], t2, 15f        \n"
        "bne        %[bidc], t3, 1b         \n"
        "j          4f                      \n"
        // B DONE, BUT NOT A: guard check whether a done
    "14: beq        %[aidc], t2, 9f         \n"
        // dump remainder of a
    "4:  sh     t0, 0(%[ridc])          \n"
        "lhu     t0, 2(%[aidc])     \n"
        "addi       %[ridc], %[ridc], 2\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[aidc], %[aidc], 2\n"
        "fsd        ft0, -8(%[rval])        \n"
        "bne        %[aidc], t2, 4b         \n"
        "j          9f                      \n"
        // A DONE, BUT NOT B: guard check whether b done
    "15: beq        %[bidc], t3, 9f         \n"
        // dump remainder of b
    "5:  sh     t1, 0(%[ridc])          \n"
        "lhu     t1, 2(%[bidc])     \n"
        "addi       %[ridc], %[ridc], 2\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[bidc], %[bidc], 2\n"
        "fsd        ft1, -8(%[rval])        \n"
        "bne        %[bidc], t3, 5b         \n"
        // GET OUT
    "9:"
        : [aval]"+&r"(a_vals), [aidc]"+&r"(a_idcs),
          [bval]"+&r"(b_vals), [bidc]"+&r"(b_idcs),
          [rval]"+&r"(res_vals), [ridc]"+&r"(res_idcs)
        : [alen]"r"(a_len),  [blen]"r"(b_len)
        : "memory", "t0", "t1", "t2", "t3", "ft3"
    );
    __RT_SSSR_BLOCK_END
    return res_idcs - bse_res;
}

static __attribute__((always_inline)) uint32_t __sla_inl_sssr_sv16_sv16_add(
    double*     a_vals,
    uint16_t *    a_idcs,
    uint32_t    a_len,
    
    double*     b_vals,
    uint16_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint16_t *    res_idcs
) {
    const uint32_t idx_cfg = __RT_SSSR_IDX_CFG(1, 0, __RT_SSSR_IDX_MERGE);
    uint32_t res_len;
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        __RT_SSSR_SCFGWI(%[icfg], 31, __RT_SSSR_REG_IDX_CFG)
        __RT_SSSR_SCFGWI(%[aldc], 0, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 0, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[aidc], 0, __RT_SSSR_REG_RPTR_MST_TOSLV)
        __RT_SSSR_SCFGWI(%[bldc], 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[bidc], 1, __RT_SSSR_REG_RPTR_MST_TOSLV)
        __RT_SSSR_SCFGWI(%[cm1], 2, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[rval], 2, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[ridc], 2,__RT_SSSR_REG_WPTR_SLV)
        "frep.o    %[cm1], 0xa00 | 1, 1, 0  \n"
        "fadd.d    ft2, ft1, ft0            \n"
        // Wait for FPU, read result length
        __RT_FPU_FENCE
        __RT_SSSR_SCFGRI(%[rlen], 2, __RT_SSSR_REG_IDX_ISECT)
        : [rlen]"+r"(res_len)
        : [icfg]"r"(idx_cfg), [cm1]"r"(-1),
          [aval]"r"(a_vals), [aidc]"r"(a_idcs), [aldc]"r"(a_len-1),
          
          [bval]"r"(b_vals), [bidc]"r"(b_idcs), [bldc]"r"(b_len-1),
          [rval]"r"(res_vals), [ridc]"r"(res_idcs)
        : "memory"
    );
    __RT_SSSR_BLOCK_END
    return res_len;
}



static __attribute__((always_inline)) uint32_t __sla_inl_c_sv16_sv16_add_scale(
    double*     a_vals,
    uint16_t *    a_idcs,
    uint32_t    a_len,
    double a_scale,
    double*     b_vals,
    uint16_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint16_t *    res_idcs
) {
    uint16_t* bse_res = res_idcs;
    uint16_t* a_pte = a_idcs + a_len;
    uint16_t* b_pte = b_idcs + b_len;
    uint16_t a_idx = *a_idcs;
    uint16_t b_idx = *b_idcs;
    // Both a and b not done
    while (a_idcs != a_pte && b_idcs != b_pte) {
        if (a_idx == b_idx) {
            *(res_idcs++) = a_idx;
            *(res_vals++) = a_scale * *(a_vals++) + *(b_vals++);
            a_idx = *(++a_idcs);
            b_idx = *(++b_idcs);
        }
        else if (a_idx < b_idx) {
            *(res_idcs++) = a_idx;
            *(res_vals++) = a_scale * *(a_vals++);
            a_idx = *(++a_idcs);
        }
        else {
            *(res_idcs++) = b_idx;
            *(res_vals++) = *(b_vals++);
            b_idx = *(++b_idcs);
        }
    }
    // b done, but not a: dump remainder of a
    while (a_idcs != a_pte) {
        *(res_idcs++) = *(a_idcs++);
        *(res_vals++) = a_scale * *(a_vals++);
    }
    // a done, but not b: dump remainder of b
    while (b_idcs != b_pte) {
        *(res_idcs++) = *(b_idcs++);
        *(res_vals++) = *(b_vals++);
    }
    // Both a and b done, return lengh
    return res_idcs - bse_res;
}

static __attribute__((always_inline)) uint32_t __sla_inl_opt_sv16_sv16_add_scale(
    double*     a_vals,
    uint16_t *    a_idcs,
    uint32_t    a_len,
    double a_scale,
    double*     b_vals,
    uint16_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint16_t *    res_idcs
) {
    uint16_t* bse_res = res_idcs;
    asm volatile (
        // PREAMBLE: preload first indices
        "lhu     t0, 0(%[aidc])          \n"
        "lhu     t1, 0(%[bidc])          \n"
        // if one done: skip both-not-done loop
        "beq        %[aidc], %[aipt], 14f   \n"
        "beq        %[bidc], %[bipt], 15f   \n"
        // BOTH NOT DONE REENTRY
    "1:  addi       %[ridc], %[ridc], 2\n"
        "addi       %[rval], %[rval], 8     \n"
        // jump to right single-side path or stay if equal
        "bltu       t0, t1, 2f              \n"
        "bgtu       t0, t1, 3f              \n"
        // INDICES EQUAL: write back index
        "sh     t0, -2(%[ridc])    \n"
        // advance a
        "lhu     t0, 2(%[aidc])     \n"
        "fld        ft0, 0(%[aval])         \n"
        "addi       %[aidc], %[aidc], 2\n"
        "addi       %[aval], %[aval], 8     \n"
        // advance b
        "lhu     t1, 2(%[bidc])     \n"
        "fld        ft1, 0(%[bval])         \n"
        "addi       %[bidc], %[bidc], 2\n"
        "addi       %[bval], %[bval], 8     \n"
        // write back res
        "fmadd.d    ft2, %[ascl], ft1, ft0  \n"
        "fsd        ft2, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto correct one-sided loop
        "beq        %[aidc], %[aipt], 15f   \n"
        "bne        %[bidc], %[bipt], 1b    \n"
        "j          4f                      \n"
        // B AHEAD OF A: write a value
    "2:  sh     t0, -2(%[ridc])    \n"
        "lhu     t0, 2(%[aidc])     \n"
        "fld        ft0, 0(%[aval])         \n"
        "addi       %[aidc], %[aidc], 2\n"
        "addi       %[aval], %[aval], 8     \n"
        "fmul.d     ft3, %[ascl], ft0       \n"
        "fsd        ft3, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], %[aipt], 15f   \n"
        "bne        %[bidc], %[bipt], 1b    \n"
        "j          4f                      \n"
        // A AHEAD OF B: write b value
    "3:  sh     t1, -2(%[ridc])   \n"
        "lhu     t1, 2(%[bidc])     \n"
        "fld        ft1, 0(%[bval])         \n"
        "addi       %[bidc], %[bidc], 2\n"
        "addi       %[bval], %[bval], 8     \n"
        "fsd        ft1, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], %[aipt], 15f   \n"
        "bne        %[bidc], %[bipt], 1b    \n"
        "j          4f                      \n"
        // B DONE, BUT NOT A: guard check whether a done
    "14: beq        %[aidc], %[aipt], 9f    \n"
        // dump remainder of a
    "4:  sh     t0, 0(%[ridc])          \n"
        "lhu     t0, 2(%[aidc])     \n"
        "fld        ft0, 0(%[aval])         \n"
        "addi       %[ridc], %[ridc], 2\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[aidc], %[aidc], 2\n"
        "addi       %[aval], %[aval], 8     \n"
        "fmul.d     ft3, %[ascl], ft0       \n"
        "fsd        ft3, -8(%[rval])        \n"
        "bne        %[aidc], %[aipt], 4b    \n"
        "j          9f                      \n"
        // A DONE, BUT NOT B: guard check whether b done
    "15: beq        %[bidc], %[bipt], 9f    \n"
        // dump remainder of b
    "5:  sh     t1, 0(%[ridc])          \n"
        "lhu     t1, 2(%[bidc])     \n"
        "fld        ft1, 0(%[bval])         \n"
        "addi       %[ridc], %[ridc], 2\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[bidc], %[bidc], 2\n"
        "addi       %[bval], %[bval], 8     \n"
        "fsd        ft1, -8(%[rval])        \n"
        "bne        %[bidc], %[bipt], 5b    \n"
        // GET OUT
    "9:"
        : [aval]"+&r"(a_vals), [aidc]"+&r"(a_idcs),
          [bval]"+&r"(b_vals), [bidc]"+&r"(b_idcs),
          [rval]"+&r"(res_vals), [ridc]"+&r"(res_idcs)
        : [aipt]"r"(a_idcs + a_len), [ascl]"r"(a_scale), [bipt]"r"(b_idcs + b_len)
        : "memory", "t0", "t1", "ft0", "ft1", "ft2"
    );
    return res_idcs - bse_res;
}

static __attribute__((always_inline)) uint32_t __sla_inl_ssr_sv16_sv16_add_scale(
    double*     a_vals,
    uint16_t *    a_idcs,
    uint32_t    a_len,
    double a_scale,
    double*     b_vals,
    uint16_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint16_t *    res_idcs
) {
    uint16_t* bse_res = res_idcs;
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        // PREAMBLE: set up SSRs
        "li         t0, 8                   \n"
        __RT_SSSR_SCFGWI(t0, 31, __RT_SSSR_REG_STRIDE_0)
        "addi       t0, %[alen], -1         \n"
        __RT_SSSR_SCFGWI(t0, 0, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 0, __RT_SSSR_REG_RPTR_0)
        "addi       t0, %[blen], -1         \n"
        __RT_SSSR_SCFGWI(t0, 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_RPTR_0)
        // compute aipt (t2), bipt (t3)
        "slli       t2, %[alen], 1     \n"
        "add        t2, %[aidc], t2         \n"
        "slli       t3, %[blen], 1     \n"
        "add        t3, %[bidc], t3         \n"
        // preload first indices
        "lhu     t0, 0(%[aidc])          \n"
        "lhu     t1, 0(%[bidc])          \n"
        // if one done: skip both-not-done loop
        "beq        %[aidc], t2, 14f        \n"
        "beq        %[bidc], t3, 15f        \n"
        // BOTH NOT DONE REENTRY
    "1:  addi       %[ridc], %[ridc], 2\n"
        "addi       %[rval], %[rval], 8     \n"
        // jump to right single-side path or stay if equal
        "bltu       t0, t1, 2f              \n"
        "bgtu       t0, t1, 3f              \n"
        // INDICES EQUAL: write back index
        "sh     t0, -2(%[ridc])    \n"
        // advance a
        "lhu     t0, 2(%[aidc])     \n"
        "addi       %[aidc], %[aidc], 2\n"
        // advance b
        "lhu     t1, 2(%[bidc])     \n"
        "addi       %[bidc], %[bidc], 2\n"
        // write back res
        "fmadd.d    ft3, %[ascl], ft1, ft0  \n"
        "fsd        ft3, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto correct one-sided loop
        "beq        %[aidc], t2, 15f        \n"
        "bne        %[bidc], t3, 1b         \n"
        "j          4f                      \n"
        // B AHEAD OF A: write a value
    "2:  sh     t0, -2(%[ridc])    \n"
        "lhu     t0, 2(%[aidc])     \n"
        "addi       %[aidc], %[aidc], 2\n"
        "fmul.d     ft3, %[ascl], ft0       \n"
        "fsd        ft3, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], t2, 15f        \n"
        "bne        %[bidc], t3, 1b         \n"
        "j          4f                      \n"
        // A AHEAD OF B: write b value
    "3:  sh     t1, -2(%[ridc])    \n"
        "lhu     t1, 2(%[bidc])     \n"
        "addi       %[bidc], %[bidc], 2\n"
        "fsd        ft1, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], t2, 15f        \n"
        "bne        %[bidc], t3, 1b         \n"
        "j          4f                      \n"
        // B DONE, BUT NOT A: guard check whether a done
    "14: beq        %[aidc], t2, 9f         \n"
        // dump remainder of a
    "4:  sh     t0, 0(%[ridc])          \n"
        "lhu     t0, 2(%[aidc])     \n"
        "addi       %[ridc], %[ridc], 2\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[aidc], %[aidc], 2\n"
        "fmul.d     ft3, %[ascl], ft0       \n"
        "fsd        ft3, -8(%[rval])        \n"
        "bne        %[aidc], t2, 4b         \n"
        "j          9f                      \n"
        // A DONE, BUT NOT B: guard check whether b done
    "15: beq        %[bidc], t3, 9f         \n"
        // dump remainder of b
    "5:  sh     t1, 0(%[ridc])          \n"
        "lhu     t1, 2(%[bidc])     \n"
        "addi       %[ridc], %[ridc], 2\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[bidc], %[bidc], 2\n"
        "fsd        ft1, -8(%[rval])        \n"
        "bne        %[bidc], t3, 5b         \n"
        // GET OUT
    "9:"
        : [aval]"+&r"(a_vals), [aidc]"+&r"(a_idcs),
          [bval]"+&r"(b_vals), [bidc]"+&r"(b_idcs),
          [rval]"+&r"(res_vals), [ridc]"+&r"(res_idcs)
        : [alen]"r"(a_len), [ascl]"r"(a_scale), [blen]"r"(b_len)
        : "memory", "t0", "t1", "t2", "t3", "ft3"
    );
    __RT_SSSR_BLOCK_END
    return res_idcs - bse_res;
}

static __attribute__((always_inline)) uint32_t __sla_inl_sssr_sv16_sv16_add_scale(
    double*     a_vals,
    uint16_t *    a_idcs,
    uint32_t    a_len,
    double a_scale,
    double*     b_vals,
    uint16_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint16_t *    res_idcs
) {
    const uint32_t idx_cfg = __RT_SSSR_IDX_CFG(1, 0, __RT_SSSR_IDX_MERGE);
    uint32_t res_len;
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        __RT_SSSR_SCFGWI(%[icfg], 31, __RT_SSSR_REG_IDX_CFG)
        __RT_SSSR_SCFGWI(%[aldc], 0, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 0, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[aidc], 0, __RT_SSSR_REG_RPTR_MST_TOSLV)
        __RT_SSSR_SCFGWI(%[bldc], 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[bidc], 1, __RT_SSSR_REG_RPTR_MST_TOSLV)
        __RT_SSSR_SCFGWI(%[cm1], 2, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[rval], 2, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[ridc], 2,__RT_SSSR_REG_WPTR_SLV)
        "frep.o    %[cm1], 0xa00 | 1, 1, 0  \n"
        "fmadd.d   ft2, %[ascl], ft1, ft0   \n"
        // Wait for FPU, read result length
        __RT_FPU_FENCE
        __RT_SSSR_SCFGRI(%[rlen], 2, __RT_SSSR_REG_IDX_ISECT)
        : [rlen]"+r"(res_len)
        : [icfg]"r"(idx_cfg), [cm1]"r"(-1),
          [aval]"r"(a_vals), [aidc]"r"(a_idcs), [aldc]"r"(a_len-1),
          [ascl]"r"(a_scale),
          [bval]"r"(b_vals), [bidc]"r"(b_idcs), [bldc]"r"(b_len-1),
          [rval]"r"(res_vals), [ridc]"r"(res_idcs)
        : "memory"
    );
    __RT_SSSR_BLOCK_END
    return res_len;
}


// ================================
//    sm16_sv16_innerp_d
// ================================



static __attribute__((always_inline)) void __sla_inl_c_sm16_sv16_innerp_d(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint16_t *    b_idcs,
    uint32_t    b_len,
    double *    res,
    uint32_t    res_stride,
    double *    res_init,
    uint32_t    res_init_stride
) {
    uint32_t rstart = a_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t rend = a_ptrs[r+1];
        *res = __sla_inl_c_sv16_sv16_dotp(
            a_vals + rstart, a_idcs + rstart, rend - rstart,
            b_vals, b_idcs, b_len,
            *res_init
        );
        res += res_stride;
        res_init += res_init_stride;
        rstart = rend;
    }
}


static __attribute__((always_inline)) void __sla_inl_opt_sm16_sv16_innerp_d(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint16_t *    b_idcs,
    uint32_t    b_len,
    double *    res,
    uint32_t    res_stride,
    double *    res_init,
    uint32_t    res_init_stride
) {
    uint32_t rstart = a_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t rend = a_ptrs[r+1];
        *res = __sla_inl_opt_sv16_sv16_dotp(
            a_vals + rstart, a_idcs + rstart, rend - rstart,
            b_vals, b_idcs, b_len,
            *res_init
        );
        res += res_stride;
        res_init += res_init_stride;
        rstart = rend;
    }
}


static __attribute__((always_inline)) void __sla_inl_ssr_sm16_sv16_innerp_d(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint16_t *    b_idcs,
    uint32_t    b_len,
    double *    res,
    uint32_t    res_stride,
    double *    res_init,
    uint32_t    res_init_stride
) {
    uint32_t rstart = a_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t rend = a_ptrs[r+1];
        *res = __sla_inl_ssr_sv16_sv16_dotp(
            a_vals + rstart, a_idcs + rstart, rend - rstart,
            b_vals, b_idcs, b_len,
            *res_init
        );
        res += res_stride;
        res_init += res_init_stride;
        rstart = rend;
    }
}


static __attribute__((always_inline)) void __sla_inl_sssr_sm16_sv16_innerp_d(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint16_t *    b_idcs,
    uint32_t    b_len,
    double *    res,
    uint32_t    res_stride,
    double *    res_init,
    uint32_t    res_init_stride
) {
    uint32_t rstart = a_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t rend = a_ptrs[r+1];
        *res = __sla_inl_sssr_sv16_sv16_dotp(
            a_vals + rstart, a_idcs + rstart, rend - rstart,
            b_vals, b_idcs, b_len,
            *res_init
        );
        res += res_stride;
        res_init += res_init_stride;
        rstart = rend;
    }
}


// ===========================
//    sm16_sm16_add
// ===========================



static __attribute__((always_inline)) void __sla_inl_c_sm16_sm16_add(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint16_t *    b_idcs,
    uint32_t *  b_ptrs,
    double *    c_vals,
    uint16_t *    c_idcs,
    uint32_t *  c_ptrs,
    uint32_t    c_rstart    // Usually zero
) {
    *(c_ptrs++) = c_rstart;
    uint32_t a_rstart = a_ptrs[0];
    uint32_t b_rstart = b_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t a_rend = a_ptrs[r+1];
        uint32_t b_rend = b_ptrs[r+1];
        uint32_t c_rlen = __sla_inl_c_sv16_sv16_add(
            a_vals + a_rstart, a_idcs + a_rstart, a_rend - a_rstart,
            b_vals + b_rstart, b_idcs + b_rstart, b_rend - b_rstart,
            c_vals, c_idcs
        );
        c_vals += c_rlen;
        c_idcs += c_rlen;
        c_rstart += c_rlen;
        *(c_ptrs++) = c_rstart;
        a_rstart = a_rend;
        b_rstart = b_rend;
    }
}


static __attribute__((always_inline)) void __sla_inl_opt_sm16_sm16_add(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint16_t *    b_idcs,
    uint32_t *  b_ptrs,
    double *    c_vals,
    uint16_t *    c_idcs,
    uint32_t *  c_ptrs,
    uint32_t    c_rstart    // Usually zero
) {
    *(c_ptrs++) = c_rstart;
    uint32_t a_rstart = a_ptrs[0];
    uint32_t b_rstart = b_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t a_rend = a_ptrs[r+1];
        uint32_t b_rend = b_ptrs[r+1];
        uint32_t c_rlen = __sla_inl_opt_sv16_sv16_add(
            a_vals + a_rstart, a_idcs + a_rstart, a_rend - a_rstart,
            b_vals + b_rstart, b_idcs + b_rstart, b_rend - b_rstart,
            c_vals, c_idcs
        );
        c_vals += c_rlen;
        c_idcs += c_rlen;
        c_rstart += c_rlen;
        *(c_ptrs++) = c_rstart;
        a_rstart = a_rend;
        b_rstart = b_rend;
    }
}


static __attribute__((always_inline)) void __sla_inl_ssr_sm16_sm16_add(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint16_t *    b_idcs,
    uint32_t *  b_ptrs,
    double *    c_vals,
    uint16_t *    c_idcs,
    uint32_t *  c_ptrs,
    uint32_t    c_rstart    // Usually zero
) {
    *(c_ptrs++) = c_rstart;
    uint32_t a_rstart = a_ptrs[0];
    uint32_t b_rstart = b_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t a_rend = a_ptrs[r+1];
        uint32_t b_rend = b_ptrs[r+1];
        uint32_t c_rlen = __sla_inl_ssr_sv16_sv16_add(
            a_vals + a_rstart, a_idcs + a_rstart, a_rend - a_rstart,
            b_vals + b_rstart, b_idcs + b_rstart, b_rend - b_rstart,
            c_vals, c_idcs
        );
        c_vals += c_rlen;
        c_idcs += c_rlen;
        c_rstart += c_rlen;
        *(c_ptrs++) = c_rstart;
        a_rstart = a_rend;
        b_rstart = b_rend;
    }
}


static __attribute__((always_inline)) void __sla_inl_sssr_sm16_sm16_add(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint16_t *    b_idcs,
    uint32_t *  b_ptrs,
    double *    c_vals,
    uint16_t *    c_idcs,
    uint32_t *  c_ptrs,
    uint32_t    c_rstart    // Usually zero
) {
    *(c_ptrs++) = c_rstart;
    uint32_t a_rstart = a_ptrs[0];
    uint32_t b_rstart = b_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t a_rend = a_ptrs[r+1];
        uint32_t b_rend = b_ptrs[r+1];
        uint32_t c_rlen = __sla_inl_sssr_sv16_sv16_add(
            a_vals + a_rstart, a_idcs + a_rstart, a_rend - a_rstart,
            b_vals + b_rstart, b_idcs + b_rstart, b_rend - b_rstart,
            c_vals, c_idcs
        );
        c_vals += c_rlen;
        c_idcs += c_rlen;
        c_rstart += c_rlen;
        *(c_ptrs++) = c_rstart;
        a_rstart = a_rend;
        b_rstart = b_rend;
    }
}



// ======================
//    sv32_dv_dotp
// ======================

static __attribute__((always_inline)) double __sla_inl_c_sv32_dv_dotp(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals,
    double      res_init
) {
    for (int i = 0; i < a_len; ++i) {
        res_init += a_vals[i] * b_vals[a_idcs[i]];
    }
    return res_init;
}

static __attribute__((always_inline)) double __sla_inl_opt_sv32_dv_dotp(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals,
    double      res_init
) {
    asm volatile (
        "lw t0, 0(%[aidc])          \n"
    "1:  lw t1, 4(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 4\n"
        "addi   %[aval], %[aval], 8     \n"
        "fld    ft0, -8(%[aval])        \n"
        SLA_INDIR_FMA(%[acc], 0, t0, ft0, %[bval], ft1)
        "beq    %[avpt], %[aval], 2f    \n"
        "lw t0, 4(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 4\n"
        "addi   %[aval], %[aval], 8     \n"
        "fld    ft0, -8(%[aval])        \n"
        SLA_INDIR_FMA(%[acc], 0, t1, ft0, %[bval], ft1)
        "bne    %[avpt], %[aval], 1b    \n 2:"
        : [acc]"+&f"(res_init), [aidc]"+&r"(a_idcs), [aval]"+&r"(a_vals)
        : [avpt]"r"(a_vals + a_len), [bval]"r"(b_vals)
        : "memory", "t0", "t1", "ft0", "ft1"
    );
    return res_init;
}

static __attribute__((always_inline)) double __sla_inl_ssr_sv32_dv_dotp(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals,
    double      res_init
) {
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        __RT_SSSR_SCFGWI(%[c8], 1, __RT_SSSR_REG_STRIDE_0)
        __RT_SSSR_SCFGWI(%[aldc], 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 1, __RT_SSSR_REG_RPTR_0)
        "lw t0, 0(%[aidc])          \n"
    "1:  lw t1, 4(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 4\n"
        SLA_INDIR_FMA(%[acc], 0, t0, ft1, %[bval], ft3)
        "beq    %[aipt], %[aidc], 2f    \n"
        "lw t0, 4(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 4\n"
        SLA_INDIR_FMA(%[acc], 0, t1, ft1, %[bval], ft3)
        "bne    %[aipt], %[aidc], 1b    \n 2:"
        : [acc]"+&f"(res_init), [aidc]"+&r"(a_idcs), [aval]"+&r"(a_vals)
        : [aldc]"r"(a_len - 1), [aipt]"r"(a_idcs + a_len), [bval]"r"(b_vals), [c8]"r"(8)
        : "memory", "t0", "t1", "ft3"
    );
    __RT_SSSR_BLOCK_END
    return res_init;
}

static __attribute__((always_inline)) double __sla_inl_issr_sv32_dv_dotp(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals,
    double      res_init
) {
    if (a_len == 0) return res_init;
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        "fcvt.d.w   ft3, zero               \n"
        __RT_SSSR_SCFGWI(%[bstr], 0, __RT_SSSR_REG_STRIDE_0)
        __RT_SSSR_SCFGWI(%[icfg], 1, __RT_SSSR_REG_IDX_CFG)
        __RT_SSSR_SCFGWI(%[aldc], 31, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[aidc], 1, __RT_SSSR_REG_RPTR_INDIR)
        __RT_SSSR_SCFGWI(%[aval], 0, __RT_SSSR_REG_RPTR_0)
        // Use 4 reduction registers
        "frep.i     %[sldc], 1, 2, 0b0001   \n"
        "fmv.d      ft4, ft3                \n"
        "frep.o     %[aldc], 1, 3, 0b1001   \n"
        "fmadd.d    ft3, ft1, ft0, ft3      \n"
        SLA_REDUCE_FT3_4(%[acc])
        : [acc]"+&f"(res_init)
        : [aval]"r"(a_vals), [aidc]"r"(a_idcs), [aldc]"r"(a_len-1),
          [bval]"r"(b_vals), [icfg]"r"(2), [bstr]"r"(8), [sldc]"r"(2)
        : "memory", "ft3", "ft4", "ft5", "ft6", "ft7", "fs0"
    );
    __RT_SSSR_BLOCK_END
    return res_init;
}

// ======================
//    sv32_dv_accum
// ======================

// Results will be accumulated onto b_vals.
// If the trget result is *not* b_vals, b_vals must be copied beforehand!

static __attribute__((always_inline)) void __sla_inl_c_sv32_dv_accum(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals
) {
    for (int i = 0; i < a_len; ++i) {
        double* b_val = b_vals + a_idcs[i];
        *b_val = a_vals[i] + *b_val;
    }
}

static __attribute__((always_inline)) void __sla_inl_opt_sv32_dv_accum(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals
) {
    asm volatile (
        "lw t0, 0(%[aidc])          \n"
    "1:  lw t1, 4(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 4\n"
        "addi   %[aval], %[aval], 8     \n"
        "fld    ft0, -8(%[aval])        \n"
        SLA_INDIR_FADD(ft2, 0, t0, ft0, %[bval], ft1)
        "fsd     ft2, 0(t0)             \n"
        "beq    %[avpt], %[aval], 2f    \n"
        "lw t0, 4(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 4\n"
        "addi   %[aval], %[aval], 8     \n"
        "fld    ft0, -8(%[aval])        \n"
        SLA_INDIR_FADD(ft2, 0, t1, ft0, %[bval], ft1)
        "fsd     ft2, 0(t1)             \n"
        "bne    %[avpt], %[aval], 1b    \n 2:"
        : [aidc]"+&r"(a_idcs), [aval]"+&r"(a_vals)
        : [avpt]"r"(a_vals + a_len), [bval]"r"(b_vals)
        : "memory", "t0", "t1", "ft0", "ft1", "ft2"
    );
}

static __attribute__((always_inline)) void __sla_inl_ssr_sv32_dv_accum(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals
) {
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        __RT_SSSR_SCFGWI(%[c8], 1, __RT_SSSR_REG_STRIDE_0)
        __RT_SSSR_SCFGWI(%[aldc], 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 1, __RT_SSSR_REG_RPTR_0)
        "lw t0, 0(%[aidc])          \n"
    "1:  lw t1, 4(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 4\n"
        SLA_INDIR_FADD(ft4, 0, t0, ft1, %[bval], ft3)
        "fsd     ft4, 0(t0)             \n"
        "beq    %[aipt], %[aidc], 2f    \n"
        "lw t0, 4(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 4\n"
        SLA_INDIR_FADD(ft4, 0, t1, ft1, %[bval], ft3)
        "fsd     ft4, 0(t1)             \n"
        "bne    %[aipt], %[aidc], 1b    \n 2:"
        : [aidc]"+&r"(a_idcs), [aval]"+&r"(a_vals)
        : [aldc]"r"(a_len - 1), [aipt]"r"(a_idcs + a_len), [bval]"r"(b_vals), [c8]"r"(8)
        : "memory", "t0", "t1", "ft3", "ft4"
    );
    __RT_SSSR_BLOCK_END
}

static __attribute__((always_inline)) void __sla_inl_issr_sv32_dv_accum(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals
) {
    if (a_len == 0) return;
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        __RT_SSSR_SCFGWI(%[bstr], 2, __RT_SSSR_REG_STRIDE_0)
        __RT_SSSR_SCFGWI(%[icfg], 31, __RT_SSSR_REG_IDX_CFG)
        __RT_SSSR_SCFGWI(%[aldc], 31, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[aidc], 1, __RT_SSSR_REG_RPTR_INDIR)
        __RT_SSSR_SCFGWI(%[bval], 0, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[aidc], 0, __RT_SSSR_REG_WPTR_INDIR)
        __RT_SSSR_SCFGWI(%[aval], 2, __RT_SSSR_REG_RPTR_0)
        "frep.o     %[aldc], 1, 1, 0    \n"
        "fadd.d     ft0, ft1, ft2       \n"
        ::[aval]"r"(a_vals), [aidc]"r"(a_idcs), [aldc]"r"(a_len-1),
          [bval]"r"(b_vals), [icfg]"r"(2), [bstr]"r"(8), [sldc]"r"(2)
        : "memory"
    );
    __RT_SSSR_BLOCK_END
}

// ==========================
//    sm32_dv_innerp_d
// ==========================

static __attribute__((always_inline)) void __sla_inl_c_sm32_dv_innerp_d(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_shift,
    double *    res,
    uint32_t    res_stride
) {
    //printf("b_vals_ptr* %p\n", b_vals);
    for (int r = 0; r < a_rows; ++r) {
        double acc = 0.0;
        for (int e = a_ptrs[r]; e < a_ptrs[r+1]; ++e) {
            acc += a_vals[e]*b_vals[a_idcs[e] << b_shift];
        }
        *res = acc;
        res += res_stride;
    }
}

static __attribute__((always_inline)) void __sla_inl_opt_sm32_dv_innerp_d(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_shift,
    double *    res,
    uint32_t    res_stride
) {
    if (a_rows == 0) return;
    asm volatile (
        // Make copies of result and base address, Preload first row pointer
        "lw     t3, 0(%[aptr])      \n"
        "addi   %[aptr], %[aptr], 4 \n"
        "lw     t2, 0(%[aptr])      \n"
        "slli   t4, t3, 0x3         \n"
        "slli   t1, t3, 2      \n"
        "add    t4, t4, %[aval]     \n"
        "add    t1, t1, %[aidc]     \n"
        "fmv.d  ft3, %[f0]          \n"
        "ble    t2, t3, 2f          \n"
        "j      3f                  \n"
        // Outer loop over rows (previous result store here)
    "0:  lw     t2, 4(%[aptr])      \n"
        "addi   %[aptr], %[aptr], 4 \n"
        "fsd    ft3, 0 (%[res])     \n"
        "add    %[res], %[res], %[rstr] \n"
        "fmv.d  ft3, %[f0]          \n"
        "ble    t2, t3, 2f          \n"
        // Inner loop setup: skipped on empty row
    "3:  lw t5, 0(t1)           \n"
        "mv     t3, t2              \n"
        "slli   t2, t2, 0x3         \n"
        "add    t2,  t2, %[aval]    \n"
        // Inner loop over elements in row
    "1:  addi   t1, t1, 4      \n"
        "lw t0, 0(t1)           \n"
        "addi   t4, t4, 8           \n"
        "fld    ft0, -8(t4)         \n"
        SLA_INDIR_REG_FMA(ft3, 0, t5, ft0, %[bval], ft1, %[bshf])
        "beq    t2, t4, 2f          \n"
        "addi   t1, t1, 4      \n"
        "lw t5, 0(t1)           \n"
        "addi   t4, t4, 8           \n"
        "fld    ft0, -8(t4)         \n"
        SLA_INDIR_REG_FMA(ft3, 0, t0, ft0, %[bval], ft1, %[bshf])
        "bne    t2, t4, 1b          \n"
        // Iterate row or store final value
    "2:  bne    %[aptr], %[apte], 0b\n"
        "fsd    ft3, 0 (%[res])     \n"
        : [res]"+&r"(res), [aptr]"+&r"(a_ptrs)
        : [apte]"r"(a_ptrs+a_rows), [aval]"r"(a_vals), [aidc]"r"(a_idcs), [bval]"r"(b_vals),
          [f0]"f"(0.0), [rstr]"r"(res_stride << 3), [bshf]"r"(b_shift + 3)
        : "memory", "t0", "t1", "t2", "t3", "t4", "t5", "ft0", "ft1", "ft3"
    );
}

static __attribute__((always_inline)) void __sla_inl_ssr_sm32_dv_innerp_d(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_shift,
    double *    res,
    uint32_t    res_stride
) {
    if (a_rows == 0) return;
    uint32_t a_ptrs0 = a_ptrs[0];
    uint32_t * a_ptrsl = a_ptrs + a_rows;
    uint32_t len = *a_ptrsl - a_ptrs0 - 1;
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        // If no elements in rows: skip SSR setup
        "beqz   %[len], 55f         \n"
        // Set up SSR 0
        "li     t0, 8               \n"
        __RT_SSSR_SCFGWI(t0, 1, __RT_SSSR_REG_STRIDE_0)
        __RT_SSSR_SCFGWI(%[len], 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 1, __RT_SSSR_REG_RPTR_0)
        // Make copies of result and base address, Preload first row pointer
    "55: lw     t3, 0(%[aptr])      \n"
        "addi   %[aptr], %[aptr], 4 \n"
        "lw     t2, 0(%[aptr])      \n"
        "slli   t1, t3, 2      \n"
        "add    t1, t1, %[aidc]     \n"
        "fmv.d  ft3, %[f0]          \n"
        // Enable SSRs
        "ble    t2, t3, 2f          \n"
        "j      3f                  \n"
        // Outer loop over rows (previous result store here)
    "0:  lw     t2, 4(%[aptr])      \n"
        "addi   %[aptr], %[aptr], 4 \n"
        "fsd    ft3, 0 (%[res])     \n"
        "add    %[res], %[res], %[rstr] \n"
        "fmv.d  ft3, %[f0]          \n"
        "ble    t2, t3, 2f          \n"
        // Inner loop setup: skipped on empty row
    "3:  lw t5, 0(t1)           \n"
        "mv     t3, t2              \n"
        "lw t0, 4(t1)      \n"
        "slli   t2, t2, 2      \n"
        "add    t2,  t2, %[aidc]    \n"
    "1:  addi   t1, t1, 4      \n"
        "lw t6, 4(t1)      \n"
        SLA_INDIR_REG_FMA(ft3, 0, t5, ft1, %[bval], ft4, %[bshf])
        "beq    t2, t1, 2f          \n"
        "addi   t1, t1, 4      \n"
        "lw t5, 4(t1)      \n"
        SLA_INDIR_REG_FMA(ft3, 0, t0, ft1, %[bval], ft4, %[bshf])
        "beq    t2, t1, 2f          \n"
        "addi   t1, t1, 4      \n"
        "lw t0, 4(t1)      \n"
        SLA_INDIR_REG_FMA(ft3, 0, t6, ft1, %[bval], ft4, %[bshf])
        "bne    t2, t1, 1b          \n"
        // Iterate row or store final value
    "2:  bne    %[aptr], %[aptl], 0b\n"
        "fsd    ft3, 0 (%[res])     \n"
        : [res]"+&r"(res), [aptr]"+&r"(a_ptrs)
        : [aptl]"r"(a_ptrsl), [aval]"r"(a_vals+a_ptrs0), [aidc]"r"(a_idcs), [bval]"r"(b_vals),
          [f0]"f"(0.0), [len]"r"(len), [rstr]"r"(res_stride << 3), [bshf]"r"(b_shift + 3)
        : "memory", "t0", "t1", "t2", "t3", "t5", "t6", "ft3", "ft4"
    );
    __RT_SSSR_BLOCK_END
}

static __attribute__((always_inline)) void __sla_inl_issr_sm32_dv_innerp_d(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_shift,
    double *    res,
    uint32_t    res_stride
) {
    //printf("b_vals: %p\n", b_vals);
    //printf("b_shift: %d\n", b_shift);
    const uint32_t* rlst = a_ptrs + a_rows;
    __rt_sssr_cfg_write(__RT_SSSR_IDX_CFG(2,b_shift,0), 1, __RT_SSSR_REG_IDX_CFG);
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        // Load base row pointer
        "lw         t4, 0(%[rptr])      \n"
        // Handle empty cases
        "lw         t6, 0(%[rlst])      \n"
        "beq        %[rptr], %[rlst], 10f \n"   // No rows: exit
        "beq        t4, t6, 55f         \n"     // No nonzeroes: go through motions to write zeros without SSR setup
        // SSR setup
        "sub        t6, t6, t4          \n"
        "addi       t6, t6, -1          \n"     // prestore nnz-1
        __RT_SSSR_SCFGWI(t6, 31, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_IDX_BASE)
        "li         t6, 8               \n"     // prestore 8
        __RT_SSSR_SCFGWI(t6, 0, __RT_SSSR_REG_STRIDE_0)
        "slli       t6, t4, 1           \n"
        "add        t6, %[aidc], t6     \n"     // offset indices to first row
        __RT_SSSR_SCFGWI(t6, 1, __RT_SSSR_REG_RPTR_INDIR)
        "slli       t6, t4, 3           \n"
        "add        t6, %[aval], t6     \n"     // Offset values to first row
        __RT_SSSR_SCFGWI(t6, 0, __RT_SSSR_REG_RPTR_0)
        // Prepare first iteration: load row end pointer, initialize ft3
    "55: lw         t5, 4(%[rptr])      \n"
        "fmv.d      ft3, %[f0]          \n"
        "j          11f                 \n"
        // Row loop reentry: iterate result
    "9:  add        %[res], %[res], %[rstr]\n"
        // Row loop start
    "11: addi       %[rptr], %[rptr], 4 \n"
        "ble        t5, t4, 0f          \n"     // a_ptrs[r+1] == a_ptrs[r] --> empty
        "sub        t6, t5, t4          \n"
        "mv         t4, t5              \n"
        "lw         t5, 4(%[rptr])      \n"
        "fmadd.d    ft4, ft1, ft0, %[f0]\n"
        "beq        t6, %[c1], 1f       \n"     // a_ptrs[r+1] == a_ptrs[r] + 1 --> 1 elem
        "beq        t6, %[c2], 2f       \n"     // a_ptrs[r+1] == a_ptrs[r] + 1 --> 2 elems
        "beq        t6, %[c3], 3f       \n"     // a_ptrs[r+1] == a_ptrs[r] + 1 --> 3 elems

        // Computes on ft3..ft6 (4 regs)
        "fmadd.d    ft5, ft1, ft0, %[f0]\n"
        "fmadd.d    ft6, ft1, ft0, %[f0]\n"
        "addi       t6, t6, -4          \n"
        "frep.o     t6, 1, 3, 0b1001    \n"
        "fmadd.d    ft3, ft1, ft0, ft3  \n"
        SLA_REDUCE_FT3_4(ft4)

        "fmv.d      ft3, %[f0]          \n"     // Reset reg here to relax reduction dependency
        "fsd        ft4, 0 (%[res])     \n"
        "bne        %[rptr], %[rlst], 9b\n"
        "j          10f                 \n"
        // For <4 elements, reduction not worth the overhead
    "3:  fmadd.d    ft4, ft1, ft0, ft4  \n"
    "2:  fmadd.d    ft4, ft1, ft0, ft4  \n"
    "1:  fsd        ft4, 0 (%[res])     \n"
        "bne        %[rptr], %[rlst], 9b\n"
        "j          10f                 \n"
    "0:  mv         t4, t5              \n"
        "lw         t5, 4(%[rptr])      \n"
        "fsd        %[f0], 0 (%[res])   \n"
        "bne        %[rptr], %[rlst], 9b\n"
        "j          10f                 \n"

    "10:"
        :   [rptr]"+&r"(a_ptrs), [res]"+&r"(res), [rlst]"+&r"(rlst)
        :   [c1]"r"(1), [c2]"r"(2), [c3]"r"(3), [c4]"r"(4), [c5]"r"(5),
            [aval]"r"(a_vals), [aidc]"r"(a_idcs), [bval]"r"(b_vals),
            [f0]"f"(0.0), [rstr]"r"(res_stride << 3)
        :   "memory", "t4", "t5", "t6",
            "ft3", "ft4", "ft5", "ft6", "ft7", "fs0"
    );
    __RT_SSSR_BLOCK_END
}

// ==========================
//    sm32_dm_innerp_d
// ==========================


static __attribute__((always_inline)) void __sla_inl_c_sm32_dmp2_innerp_d(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_maj_stride,   // e.g. CSR x DR -> DR: 1
    uint32_t    b_min_shift,    // e.g. CSR x DR -> DR: log2_cols_b
    double *    res,            // e.g. CSR x DR -> DR: a_rows X 2^b_min_shift
    uint32_t    res_maj_stride, // e.g. CSR x DR -> DR: 1
    uint32_t    res_min_stride, // e.g. CSR x DR -> DR: 1 << log2_cols_b
    uint32_t    res_maj_len     // e.g. CSR x DR -> DR: 1 << log2_cols_b
) {
    for (int i = 0; i < res_maj_len; ++i) {
        // Internal shiftable CsrMV loop
        __sla_inl_c_sm32_dv_innerp_d(
           a_vals, a_idcs, a_ptrs, a_rows,
           b_vals, b_min_shift,
           res, res_min_stride
        );
        // Advance result and dense column
        b_vals += b_maj_stride;
        res += res_maj_stride;
    }
}


static __attribute__((always_inline)) void __sla_inl_opt_sm32_dmp2_innerp_d(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_maj_stride,   // e.g. CSR x DR -> DR: 1
    uint32_t    b_min_shift,    // e.g. CSR x DR -> DR: log2_cols_b
    double *    res,            // e.g. CSR x DR -> DR: a_rows X 2^b_min_shift
    uint32_t    res_maj_stride, // e.g. CSR x DR -> DR: 1
    uint32_t    res_min_stride, // e.g. CSR x DR -> DR: 1 << log2_cols_b
    uint32_t    res_maj_len     // e.g. CSR x DR -> DR: 1 << log2_cols_b
) {
    for (int i = 0; i < res_maj_len; ++i) {
        // Internal shiftable CsrMV loop
        __sla_inl_opt_sm32_dv_innerp_d(
           a_vals, a_idcs, a_ptrs, a_rows,
           b_vals, b_min_shift,
           res, res_min_stride
        );
        // Advance result and dense column
        b_vals += b_maj_stride;
        res += res_maj_stride;
    }
}


static __attribute__((always_inline)) void __sla_inl_ssr_sm32_dmp2_innerp_d(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_maj_stride,   // e.g. CSR x DR -> DR: 1
    uint32_t    b_min_shift,    // e.g. CSR x DR -> DR: log2_cols_b
    double *    res,            // e.g. CSR x DR -> DR: a_rows X 2^b_min_shift
    uint32_t    res_maj_stride, // e.g. CSR x DR -> DR: 1
    uint32_t    res_min_stride, // e.g. CSR x DR -> DR: 1 << log2_cols_b
    uint32_t    res_maj_len     // e.g. CSR x DR -> DR: 1 << log2_cols_b
) {
    for (int i = 0; i < res_maj_len; ++i) {
        // Internal shiftable CsrMV loop
        __sla_inl_ssr_sm32_dv_innerp_d(
           a_vals, a_idcs, a_ptrs, a_rows,
           b_vals, b_min_shift,
           res, res_min_stride
        );
        // Advance result and dense column
        b_vals += b_maj_stride;
        res += res_maj_stride;
    }
}


static __attribute__((always_inline)) void __sla_inl_issr_sm32_dmp2_innerp_d(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_maj_stride,   // e.g. CSR x DR -> DR: 1
    uint32_t    b_min_shift,    // e.g. CSR x DR -> DR: log2_cols_b
    double *    res,            // e.g. CSR x DR -> DR: a_rows X 2^b_min_shift
    uint32_t    res_maj_stride, // e.g. CSR x DR -> DR: 1
    uint32_t    res_min_stride, // e.g. CSR x DR -> DR: 1 << log2_cols_b
    uint32_t    res_maj_len     // e.g. CSR x DR -> DR: 1 << log2_cols_b
) { 
    for (int i = 0; i < res_maj_len; ++i) {
        // Internal shiftable CsrMV loop
        __sla_inl_issr_sm32_dv_innerp_d(
           a_vals, a_idcs, a_ptrs, a_rows,
           b_vals, b_min_shift,
           res, res_min_stride
        );
        // Advance result and dense column
        b_vals += b_maj_stride;
        res += res_maj_stride;
    }
}


// ============================
//    sv32_sv32_dotp
// ============================

static __attribute__((always_inline)) double __sla_inl_c_sv32_sv32_dotp(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t    a_len,
    double*     b_vals,
    uint32_t   *  b_idcs,
    uint32_t    b_len,
    double      res_init
) {
    uint32_t* bse_a = a_idcs;
    uint32_t* bse_b = b_idcs;
    uint32_t* a_pte = a_idcs + a_len;
    uint32_t* b_pte = b_idcs + b_len;
    double acc = res_init;
    uint32_t a_idx = *a_idcs;
    uint32_t b_idx = *b_idcs;
    while (1) {
        if (a_idx == b_idx) {
            double arga = a_vals[a_idcs - bse_a];
            double argb = b_vals[b_idcs - bse_b];
            acc += arga * argb;
            ++a_idcs;
            ++b_idcs;
            if (a_idcs == a_pte || b_idcs == b_pte) return acc;
            a_idx = *a_idcs;
            b_idx = *b_idcs;
        }
        while (a_idx > b_idx) {
            ++b_idcs;
            if (b_idcs >= b_pte) return acc;
            b_idx = *b_idcs;
        }
        while (a_idx < b_idx) {
            ++a_idcs;
            if (a_idcs >= a_pte) return acc;
            a_idx = *a_idcs;
        }
    }
}

static __attribute__((always_inline)) double __sla_inl_opt_sv32_sv32_dotp(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t    a_len,
    double*     b_vals,
    uint32_t   *  b_idcs,
    uint32_t    b_len,
    double      res_init
) {
    if (a_len == 0 || b_len == 0) return res_init;
    asm volatile (
        // Preload first indices
        "lw     t0, 0(%[aidc])          \n" // t0: *a_idcs
        "lw     t1, 0(%[bidc])          \n" // t1: *b_idcs
        // Jump to skip block if not match
        "bgtu       t0, t1, 2f              \n"
        "bltu       t0, t1, 3f              \n"
        // MATCH: Load new idx, load value of a to ft0 using tmp t5
    "1:  lw     t0, 4(%[aidc])     \n"
        "sub        t5, %[aidc], %[aibs]    \n"
        "slli       t5, t5, 1        \n"
        "add        t5,  %[aval], t5        \n"
        "fld        ft0, 0(t5)              \n"
        // Load new idx, load value of b to ft1 using tmp t5
        "sub        t5, %[bidc], %[bibs]    \n"
        "slli       t5, t5, 1        \n"
        "lw     t1, 4(%[bidc])     \n" // Moved here to avoid load stalls
        "add        t5,  %[bval], t5        \n"
        "fld        ft1, 0(t5)              \n"
        // Increment indices and MAC
        "addi       %[aidc], %[aidc], 4\n"
        "addi       %[bidc], %[bidc], 4\n"
        "fmadd.d    %[acc], ft0, ft1, %[acc]\n"
        // Check if either index stream over (can then be rearranged below)
        "bgeu       %[aidc], %[aipt], 9f    \n"
        "bgeu       %[bidc], %[bipt], 9f    \n"
        // Branch to skip loop unless another match (assumed less likely)
        "bgtu       t0, t1, 2f              \n"
        "bltu       t0, t1, 3f              \n"
        "j          1b                      \n"
        // Advance b while a_idx > b_idx
    "2: lw      t1, 4(%[bidc])     \n" // Never speculative as checked in block 1
        "addi       %[bidc], %[bidc], 4\n"
        "beq        %[bidc], %[bipt], 9f    \n"
        "bgtu       t0, t1, 2b              \n"
        "beq        t0, t1, 1b              \n" // Jump to block 1 if match
        // Advance a while a_idx < b_idx
    "3: lw      t0, 4(%[aidc])     \n" // Never speculative as checked in block 1
        "addi       %[aidc], %[aidc], 4\n"
        "beq        %[aidc], %[aipt], 9f    \n"
        "bltu       t0, t1, 3b              \n"
        "beq        t0, t1, 1b              \n" // Jump to block 1 if match
        "j          2b                      \n" // Jump back to block 2
        // Get out
    "9:"
        : [acc]"+&f"(res_init),
          [aidc]"+&r"(a_idcs), [bidc]"+&r"(b_idcs),
          [aibs]"+&r"(a_idcs), [bibs]"+&r"(b_idcs)
        : [aval]"r"(a_vals), [aipt]"r"(a_idcs + a_len),
          [bval]"r"(b_vals), [bipt]"r"(b_idcs + b_len)
        : "memory", "t0", "t1", "t2", "t3", "t4", "t5",
          "ft0", "ft1"
    );
    return res_init;
}

static __attribute__((always_inline)) double __sla_inl_ssr_sv32_sv32_dotp(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t    a_len,
    double*     b_vals,
    uint32_t   *  b_idcs,
    uint32_t    b_len,
    double      res_init
) {
    return __sla_inl_opt_sv32_sv32_dotp(
        a_vals, a_idcs, a_len,
        b_vals, b_idcs, b_len,
        res_init
    );
}

static __attribute__((always_inline)) double __sla_inl_sssr_sv32_sv32_dotp(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals,
    uint32_t *    b_idcs,
    uint32_t    b_len,
    double      res_init
) {
    if (a_len == 0 || b_len == 0) return res_init;
    const uint32_t idx_cfg = __RT_SSSR_IDX_CFG(2, 0, __RT_SSSR_IDX_NOMERGE);
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        "fcvt.d.w   ft3, zero                       \n"
        __RT_SSSR_SCFGWI(%[icfg], 31, __RT_SSSR_REG_IDX_CFG)
        __RT_SSSR_SCFGWI(%[aldc], 0, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 0, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[aidc], 0, __RT_SSSR_REG_RPTR_MST_NOSLV)
        __RT_SSSR_SCFGWI(%[bldc], 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[bidc], 1, __RT_SSSR_REG_RPTR_MST_NOSLV)
        // Use 4 reduction registers
        "frep.i     %[sldc], 1, 2, 0b0001    \n"
        "fmv.d      ft4, ft3                        \n"
        "frep.o     %[cm1], 0xa00 | 1, 4, 0b1001    \n"
        "fmadd.d    ft3, ft1, ft0, ft3              \n"
        SLA_REDUCE_FT3_4(%[acc])
        : [acc]"+&f"(res_init)
        : [icfg]"r"(idx_cfg), [cm1]"r"(-1), [sldc]"r"(2),
          [aval]"r"(a_vals), [aidc]"r"(a_idcs), [aldc]"r"(a_len-1),
          [bval]"r"(b_vals), [bidc]"r"(b_idcs), [bldc]"r"(b_len-1)
        : "memory", "ft3", "ft4", "ft5", "ft6", "ft7", "fs0"
    );
    __RT_SSSR_BLOCK_END
    return res_init;
}

// ===========================
//    sv32_sv32_add
// ===========================



static __attribute__((always_inline)) uint32_t __sla_inl_c_sv32_sv32_add(
    double*     a_vals,
    uint32_t *    a_idcs,
    uint32_t    a_len,
    
    double*     b_vals,
    uint32_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint32_t *    res_idcs
) {
    uint32_t* bse_res = res_idcs;
    uint32_t* a_pte = a_idcs + a_len;
    uint32_t* b_pte = b_idcs + b_len;
    uint32_t a_idx = *a_idcs;
    uint32_t b_idx = *b_idcs;
    // Both a and b not done
    while (a_idcs != a_pte && b_idcs != b_pte) {
        if (a_idx == b_idx) {
            *(res_idcs++) = a_idx;
            *(res_vals++) = *(a_vals++) + *(b_vals++);
            a_idx = *(++a_idcs);
            b_idx = *(++b_idcs);
        }
        else if (a_idx < b_idx) {
            *(res_idcs++) = a_idx;
            *(res_vals++) = *(a_vals++);
            a_idx = *(++a_idcs);
        }
        else {
            *(res_idcs++) = b_idx;
            *(res_vals++) = *(b_vals++);
            b_idx = *(++b_idcs);
        }
    }
    // b done, but not a: dump remainder of a
    while (a_idcs != a_pte) {
        *(res_idcs++) = *(a_idcs++);
        *(res_vals++) = *(a_vals++);
    }
    // a done, but not b: dump remainder of b
    while (b_idcs != b_pte) {
        *(res_idcs++) = *(b_idcs++);
        *(res_vals++) = *(b_vals++);
    }
    // Both a and b done, return lengh
    return res_idcs - bse_res;
}

static __attribute__((always_inline)) uint32_t __sla_inl_opt_sv32_sv32_add(
    double*     a_vals,
    uint32_t *    a_idcs,
    uint32_t    a_len,
    
    double*     b_vals,
    uint32_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint32_t *    res_idcs
) {
    uint32_t* bse_res = res_idcs;
    asm volatile (
        // PREAMBLE: preload first indices
        "lw     t0, 0(%[aidc])          \n"
        "lw     t1, 0(%[bidc])          \n"
        // if one done: skip both-not-done loop
        "beq        %[aidc], %[aipt], 14f   \n"
        "beq        %[bidc], %[bipt], 15f   \n"
        // BOTH NOT DONE REENTRY
    "1:  addi       %[ridc], %[ridc], 4\n"
        "addi       %[rval], %[rval], 8     \n"
        // jump to right single-side path or stay if equal
        "bltu       t0, t1, 2f              \n"
        "bgtu       t0, t1, 3f              \n"
        // INDICES EQUAL: write back index
        "sw     t0, -4(%[ridc])    \n"
        // advance a
        "lw     t0, 4(%[aidc])     \n"
        "fld        ft0, 0(%[aval])         \n"
        "addi       %[aidc], %[aidc], 4\n"
        "addi       %[aval], %[aval], 8     \n"
        // advance b
        "lw     t1, 4(%[bidc])     \n"
        "fld        ft1, 0(%[bval])         \n"
        "addi       %[bidc], %[bidc], 4\n"
        "addi       %[bval], %[bval], 8     \n"
        // write back res
        "fadd.d     ft2, ft0, ft1           \n"
        "fsd        ft2, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto correct one-sided loop
        "beq        %[aidc], %[aipt], 15f   \n"
        "bne        %[bidc], %[bipt], 1b    \n"
        "j          4f                      \n"
        // B AHEAD OF A: write a value
    "2:  sw     t0, -4(%[ridc])    \n"
        "lw     t0, 4(%[aidc])     \n"
        "fld        ft0, 0(%[aval])         \n"
        "addi       %[aidc], %[aidc], 4\n"
        "addi       %[aval], %[aval], 8     \n"
        "fsd        ft0, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], %[aipt], 15f   \n"
        "bne        %[bidc], %[bipt], 1b    \n"
        "j          4f                      \n"
        // A AHEAD OF B: write b value
    "3:  sw     t1, -4(%[ridc])   \n"
        "lw     t1, 4(%[bidc])     \n"
        "fld        ft1, 0(%[bval])         \n"
        "addi       %[bidc], %[bidc], 4\n"
        "addi       %[bval], %[bval], 8     \n"
        "fsd        ft1, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], %[aipt], 15f   \n"
        "bne        %[bidc], %[bipt], 1b    \n"
        "j          4f                      \n"
        // B DONE, BUT NOT A: guard check whether a done
    "14: beq        %[aidc], %[aipt], 9f    \n"
        // dump remainder of a
    "4:  sw     t0, 0(%[ridc])          \n"
        "lw     t0, 4(%[aidc])     \n"
        "fld        ft0, 0(%[aval])         \n"
        "addi       %[ridc], %[ridc], 4\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[aidc], %[aidc], 4\n"
        "addi       %[aval], %[aval], 8     \n"
        "fsd        ft0, -8(%[rval])        \n"
        "bne        %[aidc], %[aipt], 4b    \n"
        "j          9f                      \n"
        // A DONE, BUT NOT B: guard check whether b done
    "15: beq        %[bidc], %[bipt], 9f    \n"
        // dump remainder of b
    "5:  sw     t1, 0(%[ridc])          \n"
        "lw     t1, 4(%[bidc])     \n"
        "fld        ft1, 0(%[bval])         \n"
        "addi       %[ridc], %[ridc], 4\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[bidc], %[bidc], 4\n"
        "addi       %[bval], %[bval], 8     \n"
        "fsd        ft1, -8(%[rval])        \n"
        "bne        %[bidc], %[bipt], 5b    \n"
        // GET OUT
    "9:"
        : [aval]"+&r"(a_vals), [aidc]"+&r"(a_idcs),
          [bval]"+&r"(b_vals), [bidc]"+&r"(b_idcs),
          [rval]"+&r"(res_vals), [ridc]"+&r"(res_idcs)
        : [aipt]"r"(a_idcs + a_len),  [bipt]"r"(b_idcs + b_len)
        : "memory", "t0", "t1", "ft0", "ft1", "ft2"
    );
    return res_idcs - bse_res;
}

static __attribute__((always_inline)) uint32_t __sla_inl_ssr_sv32_sv32_add(
    double*     a_vals,
    uint32_t *    a_idcs,
    uint32_t    a_len,
    
    double*     b_vals,
    uint32_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint32_t *    res_idcs
) {
    uint32_t* bse_res = res_idcs;
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        // PREAMBLE: set up SSRs
        "li         t0, 8                   \n"
        __RT_SSSR_SCFGWI(t0, 31, __RT_SSSR_REG_STRIDE_0)
        "addi       t0, %[alen], -1         \n"
        __RT_SSSR_SCFGWI(t0, 0, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 0, __RT_SSSR_REG_RPTR_0)
        "addi       t0, %[blen], -1         \n"
        __RT_SSSR_SCFGWI(t0, 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_RPTR_0)
        // compute aipt (t2), bipt (t3)
        "slli       t2, %[alen], 2     \n"
        "add        t2, %[aidc], t2         \n"
        "slli       t3, %[blen], 2     \n"
        "add        t3, %[bidc], t3         \n"
        // preload first indices
        "lw     t0, 0(%[aidc])          \n"
        "lw     t1, 0(%[bidc])          \n"
        // if one done: skip both-not-done loop
        "beq        %[aidc], t2, 14f        \n"
        "beq        %[bidc], t3, 15f        \n"
        // BOTH NOT DONE REENTRY
    "1:  addi       %[ridc], %[ridc], 4\n"
        "addi       %[rval], %[rval], 8     \n"
        // jump to right single-side path or stay if equal
        "bltu       t0, t1, 2f              \n"
        "bgtu       t0, t1, 3f              \n"
        // INDICES EQUAL: write back index
        "sw     t0, -4(%[ridc])    \n"
        // advance a
        "lw     t0, 4(%[aidc])     \n"
        "addi       %[aidc], %[aidc], 4\n"
        // advance b
        "lw     t1, 4(%[bidc])     \n"
        "addi       %[bidc], %[bidc], 4\n"
        // write back res
        "fadd.d     ft3, ft0, ft1           \n"
        "fsd        ft3, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto correct one-sided loop
        "beq        %[aidc], t2, 15f        \n"
        "bne        %[bidc], t3, 1b         \n"
        "j          4f                      \n"
        // B AHEAD OF A: write a value
    "2:  sw     t0, -4(%[ridc])    \n"
        "lw     t0, 4(%[aidc])     \n"
        "addi       %[aidc], %[aidc], 4\n"
        "fsd        ft0, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], t2, 15f        \n"
        "bne        %[bidc], t3, 1b         \n"
        "j          4f                      \n"
        // A AHEAD OF B: write b value
    "3:  sw     t1, -4(%[ridc])    \n"
        "lw     t1, 4(%[bidc])     \n"
        "addi       %[bidc], %[bidc], 4\n"
        "fsd        ft1, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], t2, 15f        \n"
        "bne        %[bidc], t3, 1b         \n"
        "j          4f                      \n"
        // B DONE, BUT NOT A: guard check whether a done
    "14: beq        %[aidc], t2, 9f         \n"
        // dump remainder of a
    "4:  sw     t0, 0(%[ridc])          \n"
        "lw     t0, 4(%[aidc])     \n"
        "addi       %[ridc], %[ridc], 4\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[aidc], %[aidc], 4\n"
        "fsd        ft0, -8(%[rval])        \n"
        "bne        %[aidc], t2, 4b         \n"
        "j          9f                      \n"
        // A DONE, BUT NOT B: guard check whether b done
    "15: beq        %[bidc], t3, 9f         \n"
        // dump remainder of b
    "5:  sw     t1, 0(%[ridc])          \n"
        "lw     t1, 4(%[bidc])     \n"
        "addi       %[ridc], %[ridc], 4\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[bidc], %[bidc], 4\n"
        "fsd        ft1, -8(%[rval])        \n"
        "bne        %[bidc], t3, 5b         \n"
        // GET OUT
    "9:"
        : [aval]"+&r"(a_vals), [aidc]"+&r"(a_idcs),
          [bval]"+&r"(b_vals), [bidc]"+&r"(b_idcs),
          [rval]"+&r"(res_vals), [ridc]"+&r"(res_idcs)
        : [alen]"r"(a_len),  [blen]"r"(b_len)
        : "memory", "t0", "t1", "t2", "t3", "ft3"
    );
    __RT_SSSR_BLOCK_END
    return res_idcs - bse_res;
}

static __attribute__((always_inline)) uint32_t __sla_inl_sssr_sv32_sv32_add(
    double*     a_vals,
    uint32_t *    a_idcs,
    uint32_t    a_len,
    
    double*     b_vals,
    uint32_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint32_t *    res_idcs
) {
    const uint32_t idx_cfg = __RT_SSSR_IDX_CFG(2, 0, __RT_SSSR_IDX_MERGE);
    uint32_t res_len;
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        __RT_SSSR_SCFGWI(%[icfg], 31, __RT_SSSR_REG_IDX_CFG)
        __RT_SSSR_SCFGWI(%[aldc], 0, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 0, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[aidc], 0, __RT_SSSR_REG_RPTR_MST_TOSLV)
        __RT_SSSR_SCFGWI(%[bldc], 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[bidc], 1, __RT_SSSR_REG_RPTR_MST_TOSLV)
        __RT_SSSR_SCFGWI(%[cm1], 2, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[rval], 2, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[ridc], 2,__RT_SSSR_REG_WPTR_SLV)
        "frep.o    %[cm1], 0xa00 | 1, 1, 0  \n"
        "fadd.d    ft2, ft1, ft0            \n"
        // Wait for FPU, read result length
        __RT_FPU_FENCE
        __RT_SSSR_SCFGRI(%[rlen], 2, __RT_SSSR_REG_IDX_ISECT)
        : [rlen]"+r"(res_len)
        : [icfg]"r"(idx_cfg), [cm1]"r"(-1),
          [aval]"r"(a_vals), [aidc]"r"(a_idcs), [aldc]"r"(a_len-1),
          
          [bval]"r"(b_vals), [bidc]"r"(b_idcs), [bldc]"r"(b_len-1),
          [rval]"r"(res_vals), [ridc]"r"(res_idcs)
        : "memory"
    );
    __RT_SSSR_BLOCK_END
    return res_len;
}



static __attribute__((always_inline)) uint32_t __sla_inl_c_sv32_sv32_add_scale(
    double*     a_vals,
    uint32_t *    a_idcs,
    uint32_t    a_len,
    double a_scale,
    double*     b_vals,
    uint32_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint32_t *    res_idcs
) {
    uint32_t* bse_res = res_idcs;
    uint32_t* a_pte = a_idcs + a_len;
    uint32_t* b_pte = b_idcs + b_len;
    uint32_t a_idx = *a_idcs;
    uint32_t b_idx = *b_idcs;
    // Both a and b not done
    while (a_idcs != a_pte && b_idcs != b_pte) {
        if (a_idx == b_idx) {
            *(res_idcs++) = a_idx;
            *(res_vals++) = a_scale * *(a_vals++) + *(b_vals++);
            a_idx = *(++a_idcs);
            b_idx = *(++b_idcs);
        }
        else if (a_idx < b_idx) {
            *(res_idcs++) = a_idx;
            *(res_vals++) = a_scale * *(a_vals++);
            a_idx = *(++a_idcs);
        }
        else {
            *(res_idcs++) = b_idx;
            *(res_vals++) = *(b_vals++);
            b_idx = *(++b_idcs);
        }
    }
    // b done, but not a: dump remainder of a
    while (a_idcs != a_pte) {
        *(res_idcs++) = *(a_idcs++);
        *(res_vals++) = a_scale * *(a_vals++);
    }
    // a done, but not b: dump remainder of b
    while (b_idcs != b_pte) {
        *(res_idcs++) = *(b_idcs++);
        *(res_vals++) = *(b_vals++);
    }
    // Both a and b done, return lengh
    return res_idcs - bse_res;
}

static __attribute__((always_inline)) uint32_t __sla_inl_opt_sv32_sv32_add_scale(
    double*     a_vals,
    uint32_t *    a_idcs,
    uint32_t    a_len,
    double a_scale,
    double*     b_vals,
    uint32_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint32_t *    res_idcs
) {
    uint32_t* bse_res = res_idcs;
    asm volatile (
        // PREAMBLE: preload first indices
        "lw     t0, 0(%[aidc])          \n"
        "lw     t1, 0(%[bidc])          \n"
        // if one done: skip both-not-done loop
        "beq        %[aidc], %[aipt], 14f   \n"
        "beq        %[bidc], %[bipt], 15f   \n"
        // BOTH NOT DONE REENTRY
    "1:  addi       %[ridc], %[ridc], 4\n"
        "addi       %[rval], %[rval], 8     \n"
        // jump to right single-side path or stay if equal
        "bltu       t0, t1, 2f              \n"
        "bgtu       t0, t1, 3f              \n"
        // INDICES EQUAL: write back index
        "sw     t0, -4(%[ridc])    \n"
        // advance a
        "lw     t0, 4(%[aidc])     \n"
        "fld        ft0, 0(%[aval])         \n"
        "addi       %[aidc], %[aidc], 4\n"
        "addi       %[aval], %[aval], 8     \n"
        // advance b
        "lw     t1, 4(%[bidc])     \n"
        "fld        ft1, 0(%[bval])         \n"
        "addi       %[bidc], %[bidc], 4\n"
        "addi       %[bval], %[bval], 8     \n"
        // write back res
        "fmadd.d    ft2, %[ascl], ft1, ft0  \n"
        "fsd        ft2, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto correct one-sided loop
        "beq        %[aidc], %[aipt], 15f   \n"
        "bne        %[bidc], %[bipt], 1b    \n"
        "j          4f                      \n"
        // B AHEAD OF A: write a value
    "2:  sw     t0, -4(%[ridc])    \n"
        "lw     t0, 4(%[aidc])     \n"
        "fld        ft0, 0(%[aval])         \n"
        "addi       %[aidc], %[aidc], 4\n"
        "addi       %[aval], %[aval], 8     \n"
        "fmul.d     ft3, %[ascl], ft0       \n"
        "fsd        ft3, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], %[aipt], 15f   \n"
        "bne        %[bidc], %[bipt], 1b    \n"
        "j          4f                      \n"
        // A AHEAD OF B: write b value
    "3:  sw     t1, -4(%[ridc])   \n"
        "lw     t1, 4(%[bidc])     \n"
        "fld        ft1, 0(%[bval])         \n"
        "addi       %[bidc], %[bidc], 4\n"
        "addi       %[bval], %[bval], 8     \n"
        "fsd        ft1, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], %[aipt], 15f   \n"
        "bne        %[bidc], %[bipt], 1b    \n"
        "j          4f                      \n"
        // B DONE, BUT NOT A: guard check whether a done
    "14: beq        %[aidc], %[aipt], 9f    \n"
        // dump remainder of a
    "4:  sw     t0, 0(%[ridc])          \n"
        "lw     t0, 4(%[aidc])     \n"
        "fld        ft0, 0(%[aval])         \n"
        "addi       %[ridc], %[ridc], 4\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[aidc], %[aidc], 4\n"
        "addi       %[aval], %[aval], 8     \n"
        "fmul.d     ft3, %[ascl], ft0       \n"
        "fsd        ft3, -8(%[rval])        \n"
        "bne        %[aidc], %[aipt], 4b    \n"
        "j          9f                      \n"
        // A DONE, BUT NOT B: guard check whether b done
    "15: beq        %[bidc], %[bipt], 9f    \n"
        // dump remainder of b
    "5:  sw     t1, 0(%[ridc])          \n"
        "lw     t1, 4(%[bidc])     \n"
        "fld        ft1, 0(%[bval])         \n"
        "addi       %[ridc], %[ridc], 4\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[bidc], %[bidc], 4\n"
        "addi       %[bval], %[bval], 8     \n"
        "fsd        ft1, -8(%[rval])        \n"
        "bne        %[bidc], %[bipt], 5b    \n"
        // GET OUT
    "9:"
        : [aval]"+&r"(a_vals), [aidc]"+&r"(a_idcs),
          [bval]"+&r"(b_vals), [bidc]"+&r"(b_idcs),
          [rval]"+&r"(res_vals), [ridc]"+&r"(res_idcs)
        : [aipt]"r"(a_idcs + a_len), [ascl]"r"(a_scale), [bipt]"r"(b_idcs + b_len)
        : "memory", "t0", "t1", "ft0", "ft1", "ft2"
    );
    return res_idcs - bse_res;
}

static __attribute__((always_inline)) uint32_t __sla_inl_ssr_sv32_sv32_add_scale(
    double*     a_vals,
    uint32_t *    a_idcs,
    uint32_t    a_len,
    double a_scale,
    double*     b_vals,
    uint32_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint32_t *    res_idcs
) {
    uint32_t* bse_res = res_idcs;
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        // PREAMBLE: set up SSRs
        "li         t0, 8                   \n"
        __RT_SSSR_SCFGWI(t0, 31, __RT_SSSR_REG_STRIDE_0)
        "addi       t0, %[alen], -1         \n"
        __RT_SSSR_SCFGWI(t0, 0, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 0, __RT_SSSR_REG_RPTR_0)
        "addi       t0, %[blen], -1         \n"
        __RT_SSSR_SCFGWI(t0, 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_RPTR_0)
        // compute aipt (t2), bipt (t3)
        "slli       t2, %[alen], 2     \n"
        "add        t2, %[aidc], t2         \n"
        "slli       t3, %[blen], 2     \n"
        "add        t3, %[bidc], t3         \n"
        // preload first indices
        "lw     t0, 0(%[aidc])          \n"
        "lw     t1, 0(%[bidc])          \n"
        // if one done: skip both-not-done loop
        "beq        %[aidc], t2, 14f        \n"
        "beq        %[bidc], t3, 15f        \n"
        // BOTH NOT DONE REENTRY
    "1:  addi       %[ridc], %[ridc], 4\n"
        "addi       %[rval], %[rval], 8     \n"
        // jump to right single-side path or stay if equal
        "bltu       t0, t1, 2f              \n"
        "bgtu       t0, t1, 3f              \n"
        // INDICES EQUAL: write back index
        "sw     t0, -4(%[ridc])    \n"
        // advance a
        "lw     t0, 4(%[aidc])     \n"
        "addi       %[aidc], %[aidc], 4\n"
        // advance b
        "lw     t1, 4(%[bidc])     \n"
        "addi       %[bidc], %[bidc], 4\n"
        // write back res
        "fmadd.d    ft3, %[ascl], ft1, ft0  \n"
        "fsd        ft3, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto correct one-sided loop
        "beq        %[aidc], t2, 15f        \n"
        "bne        %[bidc], t3, 1b         \n"
        "j          4f                      \n"
        // B AHEAD OF A: write a value
    "2:  sw     t0, -4(%[ridc])    \n"
        "lw     t0, 4(%[aidc])     \n"
        "addi       %[aidc], %[aidc], 4\n"
        "fmul.d     ft3, %[ascl], ft0       \n"
        "fsd        ft3, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], t2, 15f        \n"
        "bne        %[bidc], t3, 1b         \n"
        "j          4f                      \n"
        // A AHEAD OF B: write b value
    "3:  sw     t1, -4(%[ridc])    \n"
        "lw     t1, 4(%[bidc])     \n"
        "addi       %[bidc], %[bidc], 4\n"
        "fsd        ft1, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], t2, 15f        \n"
        "bne        %[bidc], t3, 1b         \n"
        "j          4f                      \n"
        // B DONE, BUT NOT A: guard check whether a done
    "14: beq        %[aidc], t2, 9f         \n"
        // dump remainder of a
    "4:  sw     t0, 0(%[ridc])          \n"
        "lw     t0, 4(%[aidc])     \n"
        "addi       %[ridc], %[ridc], 4\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[aidc], %[aidc], 4\n"
        "fmul.d     ft3, %[ascl], ft0       \n"
        "fsd        ft3, -8(%[rval])        \n"
        "bne        %[aidc], t2, 4b         \n"
        "j          9f                      \n"
        // A DONE, BUT NOT B: guard check whether b done
    "15: beq        %[bidc], t3, 9f         \n"
        // dump remainder of b
    "5:  sw     t1, 0(%[ridc])          \n"
        "lw     t1, 4(%[bidc])     \n"
        "addi       %[ridc], %[ridc], 4\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[bidc], %[bidc], 4\n"
        "fsd        ft1, -8(%[rval])        \n"
        "bne        %[bidc], t3, 5b         \n"
        // GET OUT
    "9:"
        : [aval]"+&r"(a_vals), [aidc]"+&r"(a_idcs),
          [bval]"+&r"(b_vals), [bidc]"+&r"(b_idcs),
          [rval]"+&r"(res_vals), [ridc]"+&r"(res_idcs)
        : [alen]"r"(a_len), [ascl]"r"(a_scale), [blen]"r"(b_len)
        : "memory", "t0", "t1", "t2", "t3", "ft3"
    );
    __RT_SSSR_BLOCK_END
    return res_idcs - bse_res;
}

static __attribute__((always_inline)) uint32_t __sla_inl_sssr_sv32_sv32_add_scale(
    double*     a_vals,
    uint32_t *    a_idcs,
    uint32_t    a_len,
    double a_scale,
    double*     b_vals,
    uint32_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint32_t *    res_idcs
) {
    const uint32_t idx_cfg = __RT_SSSR_IDX_CFG(2, 0, __RT_SSSR_IDX_MERGE);
    uint32_t res_len;
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        __RT_SSSR_SCFGWI(%[icfg], 31, __RT_SSSR_REG_IDX_CFG)
        __RT_SSSR_SCFGWI(%[aldc], 0, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 0, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[aidc], 0, __RT_SSSR_REG_RPTR_MST_TOSLV)
        __RT_SSSR_SCFGWI(%[bldc], 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[bidc], 1, __RT_SSSR_REG_RPTR_MST_TOSLV)
        __RT_SSSR_SCFGWI(%[cm1], 2, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[rval], 2, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[ridc], 2,__RT_SSSR_REG_WPTR_SLV)
        "frep.o    %[cm1], 0xa00 | 1, 1, 0  \n"
        "fmadd.d   ft2, %[ascl], ft1, ft0   \n"
        // Wait for FPU, read result length
        __RT_FPU_FENCE
        __RT_SSSR_SCFGRI(%[rlen], 2, __RT_SSSR_REG_IDX_ISECT)
        : [rlen]"+r"(res_len)
        : [icfg]"r"(idx_cfg), [cm1]"r"(-1),
          [aval]"r"(a_vals), [aidc]"r"(a_idcs), [aldc]"r"(a_len-1),
          [ascl]"r"(a_scale),
          [bval]"r"(b_vals), [bidc]"r"(b_idcs), [bldc]"r"(b_len-1),
          [rval]"r"(res_vals), [ridc]"r"(res_idcs)
        : "memory"
    );
    __RT_SSSR_BLOCK_END
    return res_len;
}


// ================================
//    sm32_sv32_innerp_d
// ================================



static __attribute__((always_inline)) void __sla_inl_c_sm32_sv32_innerp_d(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t *    b_idcs,
    uint32_t    b_len,
    double *    res,
    uint32_t    res_stride,
    double *    res_init,
    uint32_t    res_init_stride
) {
    uint32_t rstart = a_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t rend = a_ptrs[r+1];
        *res = __sla_inl_c_sv32_sv32_dotp(
            a_vals + rstart, a_idcs + rstart, rend - rstart,
            b_vals, b_idcs, b_len,
            *res_init
        );
        res += res_stride;
        res_init += res_init_stride;
        rstart = rend;
    }
}


static __attribute__((always_inline)) void __sla_inl_opt_sm32_sv32_innerp_d(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t *    b_idcs,
    uint32_t    b_len,
    double *    res,
    uint32_t    res_stride,
    double *    res_init,
    uint32_t    res_init_stride
) {
    uint32_t rstart = a_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t rend = a_ptrs[r+1];
        *res = __sla_inl_opt_sv32_sv32_dotp(
            a_vals + rstart, a_idcs + rstart, rend - rstart,
            b_vals, b_idcs, b_len,
            *res_init
        );
        res += res_stride;
        res_init += res_init_stride;
        rstart = rend;
    }
}


static __attribute__((always_inline)) void __sla_inl_ssr_sm32_sv32_innerp_d(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t *    b_idcs,
    uint32_t    b_len,
    double *    res,
    uint32_t    res_stride,
    double *    res_init,
    uint32_t    res_init_stride
) {
    uint32_t rstart = a_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t rend = a_ptrs[r+1];
        *res = __sla_inl_ssr_sv32_sv32_dotp(
            a_vals + rstart, a_idcs + rstart, rend - rstart,
            b_vals, b_idcs, b_len,
            *res_init
        );
        res += res_stride;
        res_init += res_init_stride;
        rstart = rend;
    }
}


static __attribute__((always_inline)) void __sla_inl_sssr_sm32_sv32_innerp_d(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t *    b_idcs,
    uint32_t    b_len,
    double *    res,
    uint32_t    res_stride,
    double *    res_init,
    uint32_t    res_init_stride
) {
    uint32_t rstart = a_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t rend = a_ptrs[r+1];
        *res = __sla_inl_sssr_sv32_sv32_dotp(
            a_vals + rstart, a_idcs + rstart, rend - rstart,
            b_vals, b_idcs, b_len,
            *res_init
        );
        res += res_stride;
        res_init += res_init_stride;
        rstart = rend;
    }
}


// ===========================
//    sm32_sm32_add
// ===========================



static __attribute__((always_inline)) void __sla_inl_c_sm32_sm32_add(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t *    b_idcs,
    uint32_t *  b_ptrs,
    double *    c_vals,
    uint32_t *    c_idcs,
    uint32_t *  c_ptrs,
    uint32_t    c_rstart    // Usually zero
) {
    *(c_ptrs++) = c_rstart;
    uint32_t a_rstart = a_ptrs[0];
    uint32_t b_rstart = b_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t a_rend = a_ptrs[r+1];
        uint32_t b_rend = b_ptrs[r+1];
        uint32_t c_rlen = __sla_inl_c_sv32_sv32_add(
            a_vals + a_rstart, a_idcs + a_rstart, a_rend - a_rstart,
            b_vals + b_rstart, b_idcs + b_rstart, b_rend - b_rstart,
            c_vals, c_idcs
        );
        c_vals += c_rlen;
        c_idcs += c_rlen;
        c_rstart += c_rlen;
        *(c_ptrs++) = c_rstart;
        a_rstart = a_rend;
        b_rstart = b_rend;
    }
}


static __attribute__((always_inline)) void __sla_inl_opt_sm32_sm32_add(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t *    b_idcs,
    uint32_t *  b_ptrs,
    double *    c_vals,
    uint32_t *    c_idcs,
    uint32_t *  c_ptrs,
    uint32_t    c_rstart    // Usually zero
) {
    *(c_ptrs++) = c_rstart;
    uint32_t a_rstart = a_ptrs[0];
    uint32_t b_rstart = b_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t a_rend = a_ptrs[r+1];
        uint32_t b_rend = b_ptrs[r+1];
        uint32_t c_rlen = __sla_inl_opt_sv32_sv32_add(
            a_vals + a_rstart, a_idcs + a_rstart, a_rend - a_rstart,
            b_vals + b_rstart, b_idcs + b_rstart, b_rend - b_rstart,
            c_vals, c_idcs
        );
        c_vals += c_rlen;
        c_idcs += c_rlen;
        c_rstart += c_rlen;
        *(c_ptrs++) = c_rstart;
        a_rstart = a_rend;
        b_rstart = b_rend;
    }
}


static __attribute__((always_inline)) void __sla_inl_ssr_sm32_sm32_add(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t *    b_idcs,
    uint32_t *  b_ptrs,
    double *    c_vals,
    uint32_t *    c_idcs,
    uint32_t *  c_ptrs,
    uint32_t    c_rstart    // Usually zero
) {
    *(c_ptrs++) = c_rstart;
    uint32_t a_rstart = a_ptrs[0];
    uint32_t b_rstart = b_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t a_rend = a_ptrs[r+1];
        uint32_t b_rend = b_ptrs[r+1];
        uint32_t c_rlen = __sla_inl_ssr_sv32_sv32_add(
            a_vals + a_rstart, a_idcs + a_rstart, a_rend - a_rstart,
            b_vals + b_rstart, b_idcs + b_rstart, b_rend - b_rstart,
            c_vals, c_idcs
        );
        c_vals += c_rlen;
        c_idcs += c_rlen;
        c_rstart += c_rlen;
        *(c_ptrs++) = c_rstart;
        a_rstart = a_rend;
        b_rstart = b_rend;
    }
}


static __attribute__((always_inline)) void __sla_inl_sssr_sm32_sm32_add(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t *    b_idcs,
    uint32_t *  b_ptrs,
    double *    c_vals,
    uint32_t *    c_idcs,
    uint32_t *  c_ptrs,
    uint32_t    c_rstart    // Usually zero
) {
    *(c_ptrs++) = c_rstart;
    uint32_t a_rstart = a_ptrs[0];
    uint32_t b_rstart = b_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t a_rend = a_ptrs[r+1];
        uint32_t b_rend = b_ptrs[r+1];
        uint32_t c_rlen = __sla_inl_sssr_sv32_sv32_add(
            a_vals + a_rstart, a_idcs + a_rstart, a_rend - a_rstart,
            b_vals + b_rstart, b_idcs + b_rstart, b_rend - b_rstart,
            c_vals, c_idcs
        );
        c_vals += c_rlen;
        c_idcs += c_rlen;
        c_rstart += c_rlen;
        *(c_ptrs++) = c_rstart;
        a_rstart = a_rend;
        b_rstart = b_rend;
    }
}




// ======================
//    sv8_dv_dotp
// ======================

static __attribute__((always_inline)) double __sla_noblk_inl_c_sv8_dv_dotp(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals,
    double      res_init
) {
    for (int i = 0; i < a_len; ++i) {
        res_init += a_vals[i] * b_vals[a_idcs[i]];
    }
    return res_init;
}

static __attribute__((always_inline)) double __sla_noblk_inl_opt_sv8_dv_dotp(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals,
    double      res_init
) {
    asm volatile (
        "lbu t0, 0(%[aidc])          \n"
    "1:  lbu t1, 1(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 1\n"
        "addi   %[aval], %[aval], 8     \n"
        "fld    ft0, -8(%[aval])        \n"
        SLA_INDIR_FMA(%[acc], 0, t0, ft0, %[bval], ft1)
        "beq    %[avpt], %[aval], 2f    \n"
        "lbu t0, 1(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 1\n"
        "addi   %[aval], %[aval], 8     \n"
        "fld    ft0, -8(%[aval])        \n"
        SLA_INDIR_FMA(%[acc], 0, t1, ft0, %[bval], ft1)
        "bne    %[avpt], %[aval], 1b    \n 2:"
        : [acc]"+&f"(res_init), [aidc]"+&r"(a_idcs), [aval]"+&r"(a_vals)
        : [avpt]"r"(a_vals + a_len), [bval]"r"(b_vals)
        : "memory", "t0", "t1", "ft0", "ft1"
    );
    return res_init;
}

static __attribute__((always_inline)) double __sla_noblk_inl_ssr_sv8_dv_dotp(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals,
    double      res_init
) {
    
    asm volatile (
        __RT_SSSR_SCFGWI(%[c8], 1, __RT_SSSR_REG_STRIDE_0)
        __RT_SSSR_SCFGWI(%[aldc], 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 1, __RT_SSSR_REG_RPTR_0)
        "lbu t0, 0(%[aidc])          \n"
    "1:  lbu t1, 1(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 1\n"
        SLA_INDIR_FMA(%[acc], 0, t0, ft1, %[bval], ft3)
        "beq    %[aipt], %[aidc], 2f    \n"
        "lbu t0, 1(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 1\n"
        SLA_INDIR_FMA(%[acc], 0, t1, ft1, %[bval], ft3)
        "bne    %[aipt], %[aidc], 1b    \n 2:"
        : [acc]"+&f"(res_init), [aidc]"+&r"(a_idcs), [aval]"+&r"(a_vals)
        : [aldc]"r"(a_len - 1), [aipt]"r"(a_idcs + a_len), [bval]"r"(b_vals), [c8]"r"(8)
        : "memory", "t0", "t1", "ft3"
    );
    
    return res_init;
}

static __attribute__((always_inline)) double __sla_noblk_inl_issr_sv8_dv_dotp(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals,
    double      res_init
) {
    if (a_len == 0) return res_init;
    
    asm volatile (
        "fcvt.d.w   ft3, zero               \n"
        __RT_SSSR_SCFGWI(%[bstr], 0, __RT_SSSR_REG_STRIDE_0)
        __RT_SSSR_SCFGWI(%[icfg], 1, __RT_SSSR_REG_IDX_CFG)
        __RT_SSSR_SCFGWI(%[aldc], 31, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[aidc], 1, __RT_SSSR_REG_RPTR_INDIR)
        __RT_SSSR_SCFGWI(%[aval], 0, __RT_SSSR_REG_RPTR_0)
        // Use 6 reduction registers
        "frep.i     %[sldc], 1, 4, 0b0001   \n"
        "fmv.d      ft4, ft3                \n"
        "frep.o     %[aldc], 1, 5, 0b1001   \n"
        "fmadd.d    ft3, ft1, ft0, ft3      \n"
        SLA_REDUCE_FT3_6(%[acc])
        : [acc]"+&f"(res_init)
        : [aval]"r"(a_vals), [aidc]"r"(a_idcs), [aldc]"r"(a_len-1),
          [bval]"r"(b_vals), [icfg]"r"(0), [bstr]"r"(8), [sldc]"r"(4)
        : "memory", "ft3", "ft4", "ft5", "ft6", "ft7", "fs0"
    );
    
    return res_init;
}

// ======================
//    sv8_dv_accum
// ======================

// Results will be accumulated onto b_vals.
// If the trget result is *not* b_vals, b_vals must be copied beforehand!

static __attribute__((always_inline)) void __sla_noblk_inl_c_sv8_dv_accum(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals
) {
    for (int i = 0; i < a_len; ++i) {
        double* b_val = b_vals + a_idcs[i];
        *b_val = a_vals[i] + *b_val;
    }
}

static __attribute__((always_inline)) void __sla_noblk_inl_opt_sv8_dv_accum(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals
) {
    asm volatile (
        "lbu t0, 0(%[aidc])          \n"
    "1:  lbu t1, 1(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 1\n"
        "addi   %[aval], %[aval], 8     \n"
        "fld    ft0, -8(%[aval])        \n"
        SLA_INDIR_FADD(ft2, 0, t0, ft0, %[bval], ft1)
        "fsd     ft2, 0(t0)             \n"
        "beq    %[avpt], %[aval], 2f    \n"
        "lbu t0, 1(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 1\n"
        "addi   %[aval], %[aval], 8     \n"
        "fld    ft0, -8(%[aval])        \n"
        SLA_INDIR_FADD(ft2, 0, t1, ft0, %[bval], ft1)
        "fsd     ft2, 0(t1)             \n"
        "bne    %[avpt], %[aval], 1b    \n 2:"
        : [aidc]"+&r"(a_idcs), [aval]"+&r"(a_vals)
        : [avpt]"r"(a_vals + a_len), [bval]"r"(b_vals)
        : "memory", "t0", "t1", "ft0", "ft1", "ft2"
    );
}

static __attribute__((always_inline)) void __sla_noblk_inl_ssr_sv8_dv_accum(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals
) {
    
    asm volatile (
        __RT_SSSR_SCFGWI(%[c8], 1, __RT_SSSR_REG_STRIDE_0)
        __RT_SSSR_SCFGWI(%[aldc], 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 1, __RT_SSSR_REG_RPTR_0)
        "lbu t0, 0(%[aidc])          \n"
    "1:  lbu t1, 1(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 1\n"
        SLA_INDIR_FADD(ft4, 0, t0, ft1, %[bval], ft3)
        "fsd     ft4, 0(t0)             \n"
        "beq    %[aipt], %[aidc], 2f    \n"
        "lbu t0, 1(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 1\n"
        SLA_INDIR_FADD(ft4, 0, t1, ft1, %[bval], ft3)
        "fsd     ft4, 0(t1)             \n"
        "bne    %[aipt], %[aidc], 1b    \n 2:"
        : [aidc]"+&r"(a_idcs), [aval]"+&r"(a_vals)
        : [aldc]"r"(a_len - 1), [aipt]"r"(a_idcs + a_len), [bval]"r"(b_vals), [c8]"r"(8)
        : "memory", "t0", "t1", "ft3", "ft4"
    );
    
}

static __attribute__((always_inline)) void __sla_noblk_inl_issr_sv8_dv_accum(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals
) {
    if (a_len == 0) return;
    
    asm volatile (
        __RT_SSSR_SCFGWI(%[bstr], 2, __RT_SSSR_REG_STRIDE_0)
        __RT_SSSR_SCFGWI(%[icfg], 31, __RT_SSSR_REG_IDX_CFG)
        __RT_SSSR_SCFGWI(%[aldc], 31, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[aidc], 1, __RT_SSSR_REG_RPTR_INDIR)
        __RT_SSSR_SCFGWI(%[bval], 0, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[aidc], 0, __RT_SSSR_REG_WPTR_INDIR)
        __RT_SSSR_SCFGWI(%[aval], 2, __RT_SSSR_REG_RPTR_0)
        "frep.o     %[aldc], 1, 1, 0    \n"
        "fadd.d     ft0, ft1, ft2       \n"
        ::[aval]"r"(a_vals), [aidc]"r"(a_idcs), [aldc]"r"(a_len-1),
          [bval]"r"(b_vals), [icfg]"r"(0), [bstr]"r"(8), [sldc]"r"(4)
        : "memory"
    );
    
}

// ==========================
//    sm8_dv_innerp_d
// ==========================

static __attribute__((always_inline)) void __sla_noblk_inl_c_sm8_dv_innerp_d(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_shift,
    double *    res,
    uint32_t    res_stride
) {
    for (int r = 0; r < a_rows; ++r) {
        double acc = 0.0;
        for (int e = a_ptrs[r]; e < a_ptrs[r+1]; ++e) {
            acc += a_vals[e]*b_vals[a_idcs[e] << b_shift];
        }
        *res = acc;
        res += res_stride;
    }
}

static __attribute__((always_inline)) void __sla_noblk_inl_opt_sm8_dv_innerp_d(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_shift,
    double *    res,
    uint32_t    res_stride
) {
    if (a_rows == 0) return;
    asm volatile (
        // Make copies of result and base address, Preload first row pointer
        "lw     t3, 0(%[aptr])      \n"
        "addi   %[aptr], %[aptr], 4 \n"
        "lw     t2, 0(%[aptr])      \n"
        "slli   t4, t3, 0x3         \n"
        "slli   t1, t3, 0      \n"
        "add    t4, t4, %[aval]     \n"
        "add    t1, t1, %[aidc]     \n"
        "fmv.d  ft3, %[f0]          \n"
        "ble    t2, t3, 2f          \n"
        "j      3f                  \n"
        // Outer loop over rows (previous result store here)
    "0:  lw     t2, 4(%[aptr])      \n"
        "addi   %[aptr], %[aptr], 4 \n"
        "fsd    ft3, 0 (%[res])     \n"
        "add    %[res], %[res], %[rstr] \n"
        "fmv.d  ft3, %[f0]          \n"
        "ble    t2, t3, 2f          \n"
        // Inner loop setup: skipped on empty row
    "3:  lbu t5, 0(t1)           \n"
        "mv     t3, t2              \n"
        "slli   t2, t2, 0x3         \n"
        "add    t2,  t2, %[aval]    \n"
        // Inner loop over elements in row
    "1:  addi   t1, t1, 1      \n"
        "lbu t0, 0(t1)           \n"
        "addi   t4, t4, 8           \n"
        "fld    ft0, -8(t4)         \n"
        SLA_INDIR_REG_FMA(ft3, 0, t5, ft0, %[bval], ft1, %[bshf])
        "beq    t2, t4, 2f          \n"
        "addi   t1, t1, 1      \n"
        "lbu t5, 0(t1)           \n"
        "addi   t4, t4, 8           \n"
        "fld    ft0, -8(t4)         \n"
        SLA_INDIR_REG_FMA(ft3, 0, t0, ft0, %[bval], ft1, %[bshf])
        "bne    t2, t4, 1b          \n"
        // Iterate row or store final value
    "2:  bne    %[aptr], %[apte], 0b\n"
        "fsd    ft3, 0 (%[res])     \n"
        : [res]"+&r"(res), [aptr]"+&r"(a_ptrs)
        : [apte]"r"(a_ptrs+a_rows), [aval]"r"(a_vals), [aidc]"r"(a_idcs), [bval]"r"(b_vals),
          [f0]"f"(0.0), [rstr]"r"(res_stride << 3), [bshf]"r"(b_shift + 3)
        : "memory", "t0", "t1", "t2", "t3", "t4", "t5", "ft0", "ft1", "ft3"
    );
}

static __attribute__((always_inline)) void __sla_noblk_inl_ssr_sm8_dv_innerp_d(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_shift,
    double *    res,
    uint32_t    res_stride
) {
    if (a_rows == 0) return;
    uint32_t a_ptrs0 = a_ptrs[0];
    uint32_t * a_ptrsl = a_ptrs + a_rows;
    uint32_t len = *a_ptrsl - a_ptrs0 - 1;
    
    asm volatile (
        // If no elements in rows: skip SSR setup
        "beqz   %[len], 55f         \n"
        // Set up SSR 0
        "li     t0, 8               \n"
        __RT_SSSR_SCFGWI(t0, 1, __RT_SSSR_REG_STRIDE_0)
        __RT_SSSR_SCFGWI(%[len], 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 1, __RT_SSSR_REG_RPTR_0)
        // Make copies of result and base address, Preload first row pointer
    "55: lw     t3, 0(%[aptr])      \n"
        "addi   %[aptr], %[aptr], 4 \n"
        "lw     t2, 0(%[aptr])      \n"
        "slli   t1, t3, 0      \n"
        "add    t1, t1, %[aidc]     \n"
        "fmv.d  ft3, %[f0]          \n"
        // Enable SSRs
        "ble    t2, t3, 2f          \n"
        "j      3f                  \n"
        // Outer loop over rows (previous result store here)
    "0:  lw     t2, 4(%[aptr])      \n"
        "addi   %[aptr], %[aptr], 4 \n"
        "fsd    ft3, 0 (%[res])     \n"
        "add    %[res], %[res], %[rstr] \n"
        "fmv.d  ft3, %[f0]          \n"
        "ble    t2, t3, 2f          \n"
        // Inner loop setup: skipped on empty row
    "3:  lbu t5, 0(t1)           \n"
        "mv     t3, t2              \n"
        "lbu t0, 1(t1)      \n"
        "slli   t2, t2, 0      \n"
        "add    t2,  t2, %[aidc]    \n"
    "1:  addi   t1, t1, 1      \n"
        "lbu t6, 1(t1)      \n"
        SLA_INDIR_REG_FMA(ft3, 0, t5, ft1, %[bval], ft4, %[bshf])
        "beq    t2, t1, 2f          \n"
        "addi   t1, t1, 1      \n"
        "lbu t5, 1(t1)      \n"
        SLA_INDIR_REG_FMA(ft3, 0, t0, ft1, %[bval], ft4, %[bshf])
        "beq    t2, t1, 2f          \n"
        "addi   t1, t1, 1      \n"
        "lbu t0, 1(t1)      \n"
        SLA_INDIR_REG_FMA(ft3, 0, t6, ft1, %[bval], ft4, %[bshf])
        "bne    t2, t1, 1b          \n"
        // Iterate row or store final value
    "2:  bne    %[aptr], %[aptl], 0b\n"
        "fsd    ft3, 0 (%[res])     \n"
        : [res]"+&r"(res), [aptr]"+&r"(a_ptrs)
        : [aptl]"r"(a_ptrsl), [aval]"r"(a_vals+a_ptrs0), [aidc]"r"(a_idcs), [bval]"r"(b_vals),
          [f0]"f"(0.0), [len]"r"(len), [rstr]"r"(res_stride << 3), [bshf]"r"(b_shift + 3)
        : "memory", "t0", "t1", "t2", "t3", "t5", "t6", "ft3", "ft4"
    );
    
}

static __attribute__((always_inline)) void __sla_noblk_inl_issr_sm8_dv_innerp_d(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_shift,
    double *    res,
    uint32_t    res_stride
) {
    const uint32_t* rlst = a_ptrs + a_rows;
    __rt_sssr_cfg_write(__RT_SSSR_IDX_CFG(0,b_shift,0), 1, __RT_SSSR_REG_IDX_CFG);
    
    asm volatile (
        // Load base row pointer
        "lw         t4, 0(%[rptr])      \n"
        // Handle empty cases
        "lw         t6, 0(%[rlst])      \n"
        "beq        %[rptr], %[rlst], 10f \n"   // No rows: exit
        "beq        t4, t6, 55f         \n"     // No nonzeroes: go through motions to write zeros without SSR setup
        // SSR setup
        "sub        t6, t6, t4          \n"
        "addi       t6, t6, -1          \n"     // prestore nnz-1
        __RT_SSSR_SCFGWI(t6, 31, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_IDX_BASE)
        "li         t6, 8               \n"     // prestore 8
        __RT_SSSR_SCFGWI(t6, 0, __RT_SSSR_REG_STRIDE_0)
        "slli       t6, t4, 1           \n"
        "add        t6, %[aidc], t6     \n"     // offset indices to first row
        __RT_SSSR_SCFGWI(t6, 1, __RT_SSSR_REG_RPTR_INDIR)
        "slli       t6, t4, 3           \n"
        "add        t6, %[aval], t6     \n"     // Offset values to first row
        __RT_SSSR_SCFGWI(t6, 0, __RT_SSSR_REG_RPTR_0)
        // Prepare first iteration: load row end pointer, initialize ft3
    "55: lw         t5, 4(%[rptr])      \n"
        "fmv.d      ft3, %[f0]          \n"
        "j          11f                 \n"
        // Row loop reentry: iterate result
    "9:  add        %[res], %[res], %[rstr]\n"
        // Row loop start
    "11: addi       %[rptr], %[rptr], 4 \n"
        "ble        t5, t4, 0f          \n"     // a_ptrs[r+1] == a_ptrs[r] --> empty
        "sub        t6, t5, t4          \n"
        "mv         t4, t5              \n"
        "lw         t5, 4(%[rptr])      \n"
        "fmadd.d    ft4, ft1, ft0, %[f0]\n"
        "beq        t6, %[c1], 1f       \n"     // a_ptrs[r+1] == a_ptrs[r] + 1 --> 1 elem
        "beq        t6, %[c2], 2f       \n"     // a_ptrs[r+1] == a_ptrs[r] + 1 --> 2 elems
        "beq        t6, %[c3], 3f       \n"     // a_ptrs[r+1] == a_ptrs[r] + 1 --> 3 elems

        // Computes on ft3..fs0 (6 regs)
        "frep.i     %[c2], 1, 3, 0b001  \n"
        "fmadd.d    ft5, ft1, ft0, %[f0]\n"
        "beq        t6, %[c4], 4f       \n"     // a_ptrs[r+1] == a_ptrs[r] + 1 --> 4 elems
        "fmadd.d    fs0, ft1, ft0, %[f0]\n"
        "beq        t6, %[c5], 5f       \n"     // a_ptrs[r+1] == a_ptrs[r] + 1 --> 5 elems
        "addi       t6, t6, -6          \n"
        "frep.o     t6, 1, 5, 0b1001    \n"
        "fmadd.d    ft3, ft1, ft0, ft3  \n"
        SLA_REDUCE_FT3_6(ft4)

        "fmv.d      ft3, %[f0]          \n"     // Reset reg here to relax reduction dependency
        "fsd        ft4, 0 (%[res])     \n"
        "bne        %[rptr], %[rlst], 9b\n"
        "j          10f                 \n"
        // For <4 elements, reduction not worth the overhead
    "3:  fmadd.d    ft4, ft1, ft0, ft4  \n"
    "2:  fmadd.d    ft4, ft1, ft0, ft4  \n"
    "1:  fsd        ft4, 0 (%[res])     \n"
        "bne        %[rptr], %[rlst], 9b\n"
        "j          10f                 \n"
    "0:  mv         t4, t5              \n"
        "lw         t5, 4(%[rptr])      \n"
        "fsd        %[f0], 0 (%[res])   \n"
        "bne        %[rptr], %[rlst], 9b\n"
        "j          10f                 \n"

        // For 4+ elements, reduce
    "4:" SLA_REDUCE_FT4_4(ft4)
        "fsd        ft4, 0 (%[res])     \n"
        "bne        %[rptr], %[rlst], 9b\n"
        "j          10f                 \n"
    "5:" SLA_REDUCE_FT4_5(ft4)
        "fsd        ft4, 0 (%[res])     \n"
        "bne        %[rptr], %[rlst], 9b\n"
        "j          10f                 \n"
    "10:"
        :   [rptr]"+&r"(a_ptrs), [res]"+&r"(res), [rlst]"+&r"(rlst)
        :   [c1]"r"(1), [c2]"r"(2), [c3]"r"(3), [c4]"r"(4), [c5]"r"(5),
            [aval]"r"(a_vals), [aidc]"r"(a_idcs), [bval]"r"(b_vals),
            [f0]"f"(0.0), [rstr]"r"(res_stride << 3)
        :   "memory", "t4", "t5", "t6",
            "ft3", "ft4", "ft5", "ft6", "ft7", "fs0"
    );
    
}

// ==========================
//    sm8_dm_innerp_d
// ==========================


static __attribute__((always_inline)) void __sla_noblk_inl_c_sm8_dmp2_innerp_d(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_maj_stride,   // e.g. CSR x DR -> DR: 1
    uint32_t    b_min_shift,    // e.g. CSR x DR -> DR: log2_cols_b
    double *    res,            // e.g. CSR x DR -> DR: a_rows X 2^b_min_shift
    uint32_t    res_maj_stride, // e.g. CSR x DR -> DR: 1
    uint32_t    res_min_stride, // e.g. CSR x DR -> DR: 1 << log2_cols_b
    uint32_t    res_maj_len     // e.g. CSR x DR -> DR: 1 << log2_cols_b
) {
    for (int i = 0; i < res_maj_len; ++i) {
        // Internal shiftable CsrMV loop
        __sla_inl_c_sm8_dv_innerp_d(
           a_vals, a_idcs, a_ptrs, a_rows,
           b_vals, b_min_shift,
           res, res_min_stride
        );
        // Advance result and dense column
        b_vals += b_maj_stride;
        res += res_maj_stride;
    }
}


static __attribute__((always_inline)) void __sla_noblk_inl_opt_sm8_dmp2_innerp_d(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_maj_stride,   // e.g. CSR x DR -> DR: 1
    uint32_t    b_min_shift,    // e.g. CSR x DR -> DR: log2_cols_b
    double *    res,            // e.g. CSR x DR -> DR: a_rows X 2^b_min_shift
    uint32_t    res_maj_stride, // e.g. CSR x DR -> DR: 1
    uint32_t    res_min_stride, // e.g. CSR x DR -> DR: 1 << log2_cols_b
    uint32_t    res_maj_len     // e.g. CSR x DR -> DR: 1 << log2_cols_b
) {
    for (int i = 0; i < res_maj_len; ++i) {
        // Internal shiftable CsrMV loop
        __sla_inl_opt_sm8_dv_innerp_d(
           a_vals, a_idcs, a_ptrs, a_rows,
           b_vals, b_min_shift,
           res, res_min_stride
        );
        // Advance result and dense column
        b_vals += b_maj_stride;
        res += res_maj_stride;
    }
}


static __attribute__((always_inline)) void __sla_noblk_inl_ssr_sm8_dmp2_innerp_d(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_maj_stride,   // e.g. CSR x DR -> DR: 1
    uint32_t    b_min_shift,    // e.g. CSR x DR -> DR: log2_cols_b
    double *    res,            // e.g. CSR x DR -> DR: a_rows X 2^b_min_shift
    uint32_t    res_maj_stride, // e.g. CSR x DR -> DR: 1
    uint32_t    res_min_stride, // e.g. CSR x DR -> DR: 1 << log2_cols_b
    uint32_t    res_maj_len     // e.g. CSR x DR -> DR: 1 << log2_cols_b
) {
    for (int i = 0; i < res_maj_len; ++i) {
        // Internal shiftable CsrMV loop
        __sla_inl_ssr_sm8_dv_innerp_d(
           a_vals, a_idcs, a_ptrs, a_rows,
           b_vals, b_min_shift,
           res, res_min_stride
        );
        // Advance result and dense column
        b_vals += b_maj_stride;
        res += res_maj_stride;
    }
}


static __attribute__((always_inline)) void __sla_noblk_inl_issr_sm8_dmp2_innerp_d(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_maj_stride,   // e.g. CSR x DR -> DR: 1
    uint32_t    b_min_shift,    // e.g. CSR x DR -> DR: log2_cols_b
    double *    res,            // e.g. CSR x DR -> DR: a_rows X 2^b_min_shift
    uint32_t    res_maj_stride, // e.g. CSR x DR -> DR: 1
    uint32_t    res_min_stride, // e.g. CSR x DR -> DR: 1 << log2_cols_b
    uint32_t    res_maj_len     // e.g. CSR x DR -> DR: 1 << log2_cols_b
) {
    for (int i = 0; i < res_maj_len; ++i) {
        // Internal shiftable CsrMV loop
        __sla_inl_issr_sm8_dv_innerp_d(
           a_vals, a_idcs, a_ptrs, a_rows,
           b_vals, b_min_shift,
           res, res_min_stride
        );
        // Advance result and dense column
        b_vals += b_maj_stride;
        res += res_maj_stride;
    }
}


// ============================
//    sv8_sv8_dotp
// ============================

static __attribute__((always_inline)) double __sla_noblk_inl_c_sv8_sv8_dotp(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t    a_len,
    double*     b_vals,
    uint8_t   *  b_idcs,
    uint32_t    b_len,
    double      res_init
) {
    uint8_t* bse_a = a_idcs;
    uint8_t* bse_b = b_idcs;
    uint8_t* a_pte = a_idcs + a_len;
    uint8_t* b_pte = b_idcs + b_len;
    double acc = res_init;
    uint8_t a_idx = *a_idcs;
    uint8_t b_idx = *b_idcs;
    while (1) {
        if (a_idx == b_idx) {
            double arga = a_vals[a_idcs - bse_a];
            double argb = b_vals[b_idcs - bse_b];
            acc += arga * argb;
            ++a_idcs;
            ++b_idcs;
            if (a_idcs == a_pte || b_idcs == b_pte) return acc;
            a_idx = *a_idcs;
            b_idx = *b_idcs;
        }
        while (a_idx > b_idx) {
            ++b_idcs;
            if (b_idcs >= b_pte) return acc;
            b_idx = *b_idcs;
        }
        while (a_idx < b_idx) {
            ++a_idcs;
            if (a_idcs >= a_pte) return acc;
            a_idx = *a_idcs;
        }
    }
}

static __attribute__((always_inline)) double __sla_noblk_inl_opt_sv8_sv8_dotp(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t    a_len,
    double*     b_vals,
    uint8_t   *  b_idcs,
    uint32_t    b_len,
    double      res_init
) {
    if (a_len == 0 || b_len == 0) return res_init;
    asm volatile (
        // Preload first indices
        "lbu     t0, 0(%[aidc])          \n" // t0: *a_idcs
        "lbu     t1, 0(%[bidc])          \n" // t1: *b_idcs
        // Jump to skip block if not match
        "bgtu       t0, t1, 2f              \n"
        "bltu       t0, t1, 3f              \n"
        // MATCH: Load new idx, load value of a to ft0 using tmp t5
    "1:  lbu     t0, 1(%[aidc])     \n"
        "sub        t5, %[aidc], %[aibs]    \n"
        "slli       t5, t5, 3        \n"
        "add        t5,  %[aval], t5        \n"
        "fld        ft0, 0(t5)              \n"
        // Load new idx, load value of b to ft1 using tmp t5
        "sub        t5, %[bidc], %[bibs]    \n"
        "slli       t5, t5, 3        \n"
        "lbu     t1, 1(%[bidc])     \n" // Moved here to avoid load stalls
        "add        t5,  %[bval], t5        \n"
        "fld        ft1, 0(t5)              \n"
        // Increment indices and MAC
        "addi       %[aidc], %[aidc], 1\n"
        "addi       %[bidc], %[bidc], 1\n"
        "fmadd.d    %[acc], ft0, ft1, %[acc]\n"
        // Check if either index stream over (can then be rearranged below)
        "bgeu       %[aidc], %[aipt], 9f    \n"
        "bgeu       %[bidc], %[bipt], 9f    \n"
        // Branch to skip loop unless another match (assumed less likely)
        "bgtu       t0, t1, 2f              \n"
        "bltu       t0, t1, 3f              \n"
        "j          1b                      \n"
        // Advance b while a_idx > b_idx
    "2: lbu      t1, 1(%[bidc])     \n" // Never speculative as checked in block 1
        "addi       %[bidc], %[bidc], 1\n"
        "beq        %[bidc], %[bipt], 9f    \n"
        "bgtu       t0, t1, 2b              \n"
        "beq        t0, t1, 1b              \n" // Jump to block 1 if match
        // Advance a while a_idx < b_idx
    "3: lbu      t0, 1(%[aidc])     \n" // Never speculative as checked in block 1
        "addi       %[aidc], %[aidc], 1\n"
        "beq        %[aidc], %[aipt], 9f    \n"
        "bltu       t0, t1, 3b              \n"
        "beq        t0, t1, 1b              \n" // Jump to block 1 if match
        "j          2b                      \n" // Jump back to block 2
        // Get out
    "9:"
        : [acc]"+&f"(res_init),
          [aidc]"+&r"(a_idcs), [bidc]"+&r"(b_idcs),
          [aibs]"+&r"(a_idcs), [bibs]"+&r"(b_idcs)
        : [aval]"r"(a_vals), [aipt]"r"(a_idcs + a_len),
          [bval]"r"(b_vals), [bipt]"r"(b_idcs + b_len)
        : "memory", "t0", "t1", "t2", "t3", "t4", "t5",
          "ft0", "ft1"
    );
    return res_init;
}

static __attribute__((always_inline)) double __sla_noblk_inl_ssr_sv8_sv8_dotp(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t    a_len,
    double*     b_vals,
    uint8_t   *  b_idcs,
    uint32_t    b_len,
    double      res_init
) {
    return __sla_inl_opt_sv8_sv8_dotp(
        a_vals, a_idcs, a_len,
        b_vals, b_idcs, b_len,
        res_init
    );
}

static __attribute__((always_inline)) double __sla_noblk_inl_sssr_sv8_sv8_dotp(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals,
    uint8_t *    b_idcs,
    uint32_t    b_len,
    double      res_init
) {
    if (a_len == 0 || b_len == 0) return res_init;
    const uint32_t idx_cfg = __RT_SSSR_IDX_CFG(0, 0, __RT_SSSR_IDX_NOMERGE);
    
    asm volatile (
        "fcvt.d.w   ft3, zero                       \n"
        __RT_SSSR_SCFGWI(%[icfg], 31, __RT_SSSR_REG_IDX_CFG)
        __RT_SSSR_SCFGWI(%[aldc], 0, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 0, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[aidc], 0, __RT_SSSR_REG_RPTR_MST_NOSLV)
        __RT_SSSR_SCFGWI(%[bldc], 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[bidc], 1, __RT_SSSR_REG_RPTR_MST_NOSLV)
        // Use 6 reduction registers
        "frep.i     %[sldc], 1, 4, 0b0001    \n"
        "fmv.d      ft4, ft3                        \n"
        "frep.o     %[cm1], 0xa00 | 1, 4, 0b1001    \n"
        "fmadd.d    ft3, ft1, ft0, ft3              \n"
        SLA_REDUCE_FT3_6(%[acc])
        : [acc]"+&f"(res_init)
        : [icfg]"r"(idx_cfg), [cm1]"r"(-1), [sldc]"r"(4),
          [aval]"r"(a_vals), [aidc]"r"(a_idcs), [aldc]"r"(a_len-1),
          [bval]"r"(b_vals), [bidc]"r"(b_idcs), [bldc]"r"(b_len-1)
        : "memory", "ft3", "ft4", "ft5", "ft6", "ft7", "fs0"
    );
    
    return res_init;
}

// ===========================
//    sv8_sv8_add
// ===========================



static __attribute__((always_inline)) uint32_t __sla_noblk_inl_c_sv8_sv8_add(
    double*     a_vals,
    uint8_t *    a_idcs,
    uint32_t    a_len,
    
    double*     b_vals,
    uint8_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint8_t *    res_idcs
) {
    uint8_t* bse_res = res_idcs;
    uint8_t* a_pte = a_idcs + a_len;
    uint8_t* b_pte = b_idcs + b_len;
    uint8_t a_idx = *a_idcs;
    uint8_t b_idx = *b_idcs;
    // Both a and b not done
    while (a_idcs != a_pte && b_idcs != b_pte) {
        if (a_idx == b_idx) {
            *(res_idcs++) = a_idx;
            *(res_vals++) = *(a_vals++) + *(b_vals++);
            a_idx = *(++a_idcs);
            b_idx = *(++b_idcs);
        }
        else if (a_idx < b_idx) {
            *(res_idcs++) = a_idx;
            *(res_vals++) = *(a_vals++);
            a_idx = *(++a_idcs);
        }
        else {
            *(res_idcs++) = b_idx;
            *(res_vals++) = *(b_vals++);
            b_idx = *(++b_idcs);
        }
    }
    // b done, but not a: dump remainder of a
    while (a_idcs != a_pte) {
        *(res_idcs++) = *(a_idcs++);
        *(res_vals++) = *(a_vals++);
    }
    // a done, but not b: dump remainder of b
    while (b_idcs != b_pte) {
        *(res_idcs++) = *(b_idcs++);
        *(res_vals++) = *(b_vals++);
    }
    // Both a and b done, return lengh
    return res_idcs - bse_res;
}

static __attribute__((always_inline)) uint32_t __sla_noblk_inl_opt_sv8_sv8_add(
    double*     a_vals,
    uint8_t *    a_idcs,
    uint32_t    a_len,
    
    double*     b_vals,
    uint8_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint8_t *    res_idcs
) {
    uint8_t* bse_res = res_idcs;
    asm volatile (
        // PREAMBLE: preload first indices
        "lbu     t0, 0(%[aidc])          \n"
        "lbu     t1, 0(%[bidc])          \n"
        // if one done: skip both-not-done loop
        "beq        %[aidc], %[aipt], 14f   \n"
        "beq        %[bidc], %[bipt], 15f   \n"
        // BOTH NOT DONE REENTRY
    "1:  addi       %[ridc], %[ridc], 1\n"
        "addi       %[rval], %[rval], 8     \n"
        // jump to right single-side path or stay if equal
        "bltu       t0, t1, 2f              \n"
        "bgtu       t0, t1, 3f              \n"
        // INDICES EQUAL: write back index
        "sb     t0, -1(%[ridc])    \n"
        // advance a
        "lbu     t0, 1(%[aidc])     \n"
        "fld        ft0, 0(%[aval])         \n"
        "addi       %[aidc], %[aidc], 1\n"
        "addi       %[aval], %[aval], 8     \n"
        // advance b
        "lbu     t1, 1(%[bidc])     \n"
        "fld        ft1, 0(%[bval])         \n"
        "addi       %[bidc], %[bidc], 1\n"
        "addi       %[bval], %[bval], 8     \n"
        // write back res
        "fadd.d     ft2, ft0, ft1           \n"
        "fsd        ft2, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto correct one-sided loop
        "beq        %[aidc], %[aipt], 15f   \n"
        "bne        %[bidc], %[bipt], 1b    \n"
        "j          4f                      \n"
        // B AHEAD OF A: write a value
    "2:  sb     t0, -1(%[ridc])    \n"
        "lbu     t0, 1(%[aidc])     \n"
        "fld        ft0, 0(%[aval])         \n"
        "addi       %[aidc], %[aidc], 1\n"
        "addi       %[aval], %[aval], 8     \n"
        "fsd        ft0, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], %[aipt], 15f   \n"
        "bne        %[bidc], %[bipt], 1b    \n"
        "j          4f                      \n"
        // A AHEAD OF B: write b value
    "3:  sb     t1, -1(%[ridc])   \n"
        "lbu     t1, 1(%[bidc])     \n"
        "fld        ft1, 0(%[bval])         \n"
        "addi       %[bidc], %[bidc], 1\n"
        "addi       %[bval], %[bval], 8     \n"
        "fsd        ft1, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], %[aipt], 15f   \n"
        "bne        %[bidc], %[bipt], 1b    \n"
        "j          4f                      \n"
        // B DONE, BUT NOT A: guard check whether a done
    "14: beq        %[aidc], %[aipt], 9f    \n"
        // dump remainder of a
    "4:  sb     t0, 0(%[ridc])          \n"
        "lbu     t0, 1(%[aidc])     \n"
        "fld        ft0, 0(%[aval])         \n"
        "addi       %[ridc], %[ridc], 1\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[aidc], %[aidc], 1\n"
        "addi       %[aval], %[aval], 8     \n"
        "fsd        ft0, -8(%[rval])        \n"
        "bne        %[aidc], %[aipt], 4b    \n"
        "j          9f                      \n"
        // A DONE, BUT NOT B: guard check whether b done
    "15: beq        %[bidc], %[bipt], 9f    \n"
        // dump remainder of b
    "5:  sb     t1, 0(%[ridc])          \n"
        "lbu     t1, 1(%[bidc])     \n"
        "fld        ft1, 0(%[bval])         \n"
        "addi       %[ridc], %[ridc], 1\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[bidc], %[bidc], 1\n"
        "addi       %[bval], %[bval], 8     \n"
        "fsd        ft1, -8(%[rval])        \n"
        "bne        %[bidc], %[bipt], 5b    \n"
        // GET OUT
    "9:"
        : [aval]"+&r"(a_vals), [aidc]"+&r"(a_idcs),
          [bval]"+&r"(b_vals), [bidc]"+&r"(b_idcs),
          [rval]"+&r"(res_vals), [ridc]"+&r"(res_idcs)
        : [aipt]"r"(a_idcs + a_len),  [bipt]"r"(b_idcs + b_len)
        : "memory", "t0", "t1", "ft0", "ft1", "ft2"
    );
    return res_idcs - bse_res;
}

static __attribute__((always_inline)) uint32_t __sla_noblk_inl_ssr_sv8_sv8_add(
    double*     a_vals,
    uint8_t *    a_idcs,
    uint32_t    a_len,
    
    double*     b_vals,
    uint8_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint8_t *    res_idcs
) {
    uint8_t* bse_res = res_idcs;
    
    asm volatile (
        // PREAMBLE: set up SSRs
        "li         t0, 8                   \n"
        __RT_SSSR_SCFGWI(t0, 31, __RT_SSSR_REG_STRIDE_0)
        "addi       t0, %[alen], -1         \n"
        __RT_SSSR_SCFGWI(t0, 0, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 0, __RT_SSSR_REG_RPTR_0)
        "addi       t0, %[blen], -1         \n"
        __RT_SSSR_SCFGWI(t0, 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_RPTR_0)
        // compute aipt (t2), bipt (t3)
        "slli       t2, %[alen], 0     \n"
        "add        t2, %[aidc], t2         \n"
        "slli       t3, %[blen], 0     \n"
        "add        t3, %[bidc], t3         \n"
        // preload first indices
        "lbu     t0, 0(%[aidc])          \n"
        "lbu     t1, 0(%[bidc])          \n"
        // if one done: skip both-not-done loop
        "beq        %[aidc], t2, 14f        \n"
        "beq        %[bidc], t3, 15f        \n"
        // BOTH NOT DONE REENTRY
    "1:  addi       %[ridc], %[ridc], 1\n"
        "addi       %[rval], %[rval], 8     \n"
        // jump to right single-side path or stay if equal
        "bltu       t0, t1, 2f              \n"
        "bgtu       t0, t1, 3f              \n"
        // INDICES EQUAL: write back index
        "sb     t0, -1(%[ridc])    \n"
        // advance a
        "lbu     t0, 1(%[aidc])     \n"
        "addi       %[aidc], %[aidc], 1\n"
        // advance b
        "lbu     t1, 1(%[bidc])     \n"
        "addi       %[bidc], %[bidc], 1\n"
        // write back res
        "fadd.d     ft3, ft0, ft1           \n"
        "fsd        ft3, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto correct one-sided loop
        "beq        %[aidc], t2, 15f        \n"
        "bne        %[bidc], t3, 1b         \n"
        "j          4f                      \n"
        // B AHEAD OF A: write a value
    "2:  sb     t0, -1(%[ridc])    \n"
        "lbu     t0, 1(%[aidc])     \n"
        "addi       %[aidc], %[aidc], 1\n"
        "fsd        ft0, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], t2, 15f        \n"
        "bne        %[bidc], t3, 1b         \n"
        "j          4f                      \n"
        // A AHEAD OF B: write b value
    "3:  sb     t1, -1(%[ridc])    \n"
        "lbu     t1, 1(%[bidc])     \n"
        "addi       %[bidc], %[bidc], 1\n"
        "fsd        ft1, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], t2, 15f        \n"
        "bne        %[bidc], t3, 1b         \n"
        "j          4f                      \n"
        // B DONE, BUT NOT A: guard check whether a done
    "14: beq        %[aidc], t2, 9f         \n"
        // dump remainder of a
    "4:  sb     t0, 0(%[ridc])          \n"
        "lbu     t0, 1(%[aidc])     \n"
        "addi       %[ridc], %[ridc], 1\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[aidc], %[aidc], 1\n"
        "fsd        ft0, -8(%[rval])        \n"
        "bne        %[aidc], t2, 4b         \n"
        "j          9f                      \n"
        // A DONE, BUT NOT B: guard check whether b done
    "15: beq        %[bidc], t3, 9f         \n"
        // dump remainder of b
    "5:  sb     t1, 0(%[ridc])          \n"
        "lbu     t1, 1(%[bidc])     \n"
        "addi       %[ridc], %[ridc], 1\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[bidc], %[bidc], 1\n"
        "fsd        ft1, -8(%[rval])        \n"
        "bne        %[bidc], t3, 5b         \n"
        // GET OUT
    "9:"
        : [aval]"+&r"(a_vals), [aidc]"+&r"(a_idcs),
          [bval]"+&r"(b_vals), [bidc]"+&r"(b_idcs),
          [rval]"+&r"(res_vals), [ridc]"+&r"(res_idcs)
        : [alen]"r"(a_len),  [blen]"r"(b_len)
        : "memory", "t0", "t1", "t2", "t3", "ft3"
    );
    
    return res_idcs - bse_res;
}

static __attribute__((always_inline)) uint32_t __sla_noblk_inl_sssr_sv8_sv8_add(
    double*     a_vals,
    uint8_t *    a_idcs,
    uint32_t    a_len,
    
    double*     b_vals,
    uint8_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint8_t *    res_idcs
) {
    const uint32_t idx_cfg = __RT_SSSR_IDX_CFG(0, 0, __RT_SSSR_IDX_MERGE);
    uint32_t res_len;
    
    asm volatile (
        __RT_SSSR_SCFGWI(%[icfg], 31, __RT_SSSR_REG_IDX_CFG)
        __RT_SSSR_SCFGWI(%[aldc], 0, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 0, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[aidc], 0, __RT_SSSR_REG_RPTR_MST_TOSLV)
        __RT_SSSR_SCFGWI(%[bldc], 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[bidc], 1, __RT_SSSR_REG_RPTR_MST_TOSLV)
        __RT_SSSR_SCFGWI(%[cm1], 2, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[rval], 2, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[ridc], 2,__RT_SSSR_REG_WPTR_SLV)
        "frep.o    %[cm1], 0xa00 | 1, 1, 0  \n"
        "fadd.d    ft2, ft1, ft0            \n"
        // Wait for FPU, read result length
        __RT_FPU_FENCE
        __RT_SSSR_SCFGRI(%[rlen], 2, __RT_SSSR_REG_IDX_ISECT)
        : [rlen]"+r"(res_len)
        : [icfg]"r"(idx_cfg), [cm1]"r"(-1),
          [aval]"r"(a_vals), [aidc]"r"(a_idcs), [aldc]"r"(a_len-1),
          
          [bval]"r"(b_vals), [bidc]"r"(b_idcs), [bldc]"r"(b_len-1),
          [rval]"r"(res_vals), [ridc]"r"(res_idcs)
        : "memory"
    );
    
    return res_len;
}



static __attribute__((always_inline)) uint32_t __sla_noblk_inl_c_sv8_sv8_add_scale(
    double*     a_vals,
    uint8_t *    a_idcs,
    uint32_t    a_len,
    double a_scale,
    double*     b_vals,
    uint8_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint8_t *    res_idcs
) {
    uint8_t* bse_res = res_idcs;
    uint8_t* a_pte = a_idcs + a_len;
    uint8_t* b_pte = b_idcs + b_len;
    uint8_t a_idx = *a_idcs;
    uint8_t b_idx = *b_idcs;
    // Both a and b not done
    while (a_idcs != a_pte && b_idcs != b_pte) {
        if (a_idx == b_idx) {
            *(res_idcs++) = a_idx;
            *(res_vals++) = a_scale * *(a_vals++) + *(b_vals++);
            a_idx = *(++a_idcs);
            b_idx = *(++b_idcs);
        }
        else if (a_idx < b_idx) {
            *(res_idcs++) = a_idx;
            *(res_vals++) = a_scale * *(a_vals++);
            a_idx = *(++a_idcs);
        }
        else {
            *(res_idcs++) = b_idx;
            *(res_vals++) = *(b_vals++);
            b_idx = *(++b_idcs);
        }
    }
    // b done, but not a: dump remainder of a
    while (a_idcs != a_pte) {
        *(res_idcs++) = *(a_idcs++);
        *(res_vals++) = a_scale * *(a_vals++);
    }
    // a done, but not b: dump remainder of b
    while (b_idcs != b_pte) {
        *(res_idcs++) = *(b_idcs++);
        *(res_vals++) = *(b_vals++);
    }
    // Both a and b done, return lengh
    return res_idcs - bse_res;
}

static __attribute__((always_inline)) uint32_t __sla_noblk_inl_opt_sv8_sv8_add_scale(
    double*     a_vals,
    uint8_t *    a_idcs,
    uint32_t    a_len,
    double a_scale,
    double*     b_vals,
    uint8_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint8_t *    res_idcs
) {
    uint8_t* bse_res = res_idcs;
    asm volatile (
        // PREAMBLE: preload first indices
        "lbu     t0, 0(%[aidc])          \n"
        "lbu     t1, 0(%[bidc])          \n"
        // if one done: skip both-not-done loop
        "beq        %[aidc], %[aipt], 14f   \n"
        "beq        %[bidc], %[bipt], 15f   \n"
        // BOTH NOT DONE REENTRY
    "1:  addi       %[ridc], %[ridc], 1\n"
        "addi       %[rval], %[rval], 8     \n"
        // jump to right single-side path or stay if equal
        "bltu       t0, t1, 2f              \n"
        "bgtu       t0, t1, 3f              \n"
        // INDICES EQUAL: write back index
        "sb     t0, -1(%[ridc])    \n"
        // advance a
        "lbu     t0, 1(%[aidc])     \n"
        "fld        ft0, 0(%[aval])         \n"
        "addi       %[aidc], %[aidc], 1\n"
        "addi       %[aval], %[aval], 8     \n"
        // advance b
        "lbu     t1, 1(%[bidc])     \n"
        "fld        ft1, 0(%[bval])         \n"
        "addi       %[bidc], %[bidc], 1\n"
        "addi       %[bval], %[bval], 8     \n"
        // write back res
        "fmadd.d    ft2, %[ascl], ft1, ft0  \n"
        "fsd        ft2, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto correct one-sided loop
        "beq        %[aidc], %[aipt], 15f   \n"
        "bne        %[bidc], %[bipt], 1b    \n"
        "j          4f                      \n"
        // B AHEAD OF A: write a value
    "2:  sb     t0, -1(%[ridc])    \n"
        "lbu     t0, 1(%[aidc])     \n"
        "fld        ft0, 0(%[aval])         \n"
        "addi       %[aidc], %[aidc], 1\n"
        "addi       %[aval], %[aval], 8     \n"
        "fmul.d     ft3, %[ascl], ft0       \n"
        "fsd        ft3, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], %[aipt], 15f   \n"
        "bne        %[bidc], %[bipt], 1b    \n"
        "j          4f                      \n"
        // A AHEAD OF B: write b value
    "3:  sb     t1, -1(%[ridc])   \n"
        "lbu     t1, 1(%[bidc])     \n"
        "fld        ft1, 0(%[bval])         \n"
        "addi       %[bidc], %[bidc], 1\n"
        "addi       %[bval], %[bval], 8     \n"
        "fsd        ft1, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], %[aipt], 15f   \n"
        "bne        %[bidc], %[bipt], 1b    \n"
        "j          4f                      \n"
        // B DONE, BUT NOT A: guard check whether a done
    "14: beq        %[aidc], %[aipt], 9f    \n"
        // dump remainder of a
    "4:  sb     t0, 0(%[ridc])          \n"
        "lbu     t0, 1(%[aidc])     \n"
        "fld        ft0, 0(%[aval])         \n"
        "addi       %[ridc], %[ridc], 1\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[aidc], %[aidc], 1\n"
        "addi       %[aval], %[aval], 8     \n"
        "fmul.d     ft3, %[ascl], ft0       \n"
        "fsd        ft3, -8(%[rval])        \n"
        "bne        %[aidc], %[aipt], 4b    \n"
        "j          9f                      \n"
        // A DONE, BUT NOT B: guard check whether b done
    "15: beq        %[bidc], %[bipt], 9f    \n"
        // dump remainder of b
    "5:  sb     t1, 0(%[ridc])          \n"
        "lbu     t1, 1(%[bidc])     \n"
        "fld        ft1, 0(%[bval])         \n"
        "addi       %[ridc], %[ridc], 1\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[bidc], %[bidc], 1\n"
        "addi       %[bval], %[bval], 8     \n"
        "fsd        ft1, -8(%[rval])        \n"
        "bne        %[bidc], %[bipt], 5b    \n"
        // GET OUT
    "9:"
        : [aval]"+&r"(a_vals), [aidc]"+&r"(a_idcs),
          [bval]"+&r"(b_vals), [bidc]"+&r"(b_idcs),
          [rval]"+&r"(res_vals), [ridc]"+&r"(res_idcs)
        : [aipt]"r"(a_idcs + a_len), [ascl]"r"(a_scale), [bipt]"r"(b_idcs + b_len)
        : "memory", "t0", "t1", "ft0", "ft1", "ft2"
    );
    return res_idcs - bse_res;
}

static __attribute__((always_inline)) uint32_t __sla_noblk_inl_ssr_sv8_sv8_add_scale(
    double*     a_vals,
    uint8_t *    a_idcs,
    uint32_t    a_len,
    double a_scale,
    double*     b_vals,
    uint8_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint8_t *    res_idcs
) {
    uint8_t* bse_res = res_idcs;
    
    asm volatile (
        // PREAMBLE: set up SSRs
        "li         t0, 8                   \n"
        __RT_SSSR_SCFGWI(t0, 31, __RT_SSSR_REG_STRIDE_0)
        "addi       t0, %[alen], -1         \n"
        __RT_SSSR_SCFGWI(t0, 0, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 0, __RT_SSSR_REG_RPTR_0)
        "addi       t0, %[blen], -1         \n"
        __RT_SSSR_SCFGWI(t0, 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_RPTR_0)
        // compute aipt (t2), bipt (t3)
        "slli       t2, %[alen], 0     \n"
        "add        t2, %[aidc], t2         \n"
        "slli       t3, %[blen], 0     \n"
        "add        t3, %[bidc], t3         \n"
        // preload first indices
        "lbu     t0, 0(%[aidc])          \n"
        "lbu     t1, 0(%[bidc])          \n"
        // if one done: skip both-not-done loop
        "beq        %[aidc], t2, 14f        \n"
        "beq        %[bidc], t3, 15f        \n"
        // BOTH NOT DONE REENTRY
    "1:  addi       %[ridc], %[ridc], 1\n"
        "addi       %[rval], %[rval], 8     \n"
        // jump to right single-side path or stay if equal
        "bltu       t0, t1, 2f              \n"
        "bgtu       t0, t1, 3f              \n"
        // INDICES EQUAL: write back index
        "sb     t0, -1(%[ridc])    \n"
        // advance a
        "lbu     t0, 1(%[aidc])     \n"
        "addi       %[aidc], %[aidc], 1\n"
        // advance b
        "lbu     t1, 1(%[bidc])     \n"
        "addi       %[bidc], %[bidc], 1\n"
        // write back res
        "fmadd.d    ft3, %[ascl], ft1, ft0  \n"
        "fsd        ft3, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto correct one-sided loop
        "beq        %[aidc], t2, 15f        \n"
        "bne        %[bidc], t3, 1b         \n"
        "j          4f                      \n"
        // B AHEAD OF A: write a value
    "2:  sb     t0, -1(%[ridc])    \n"
        "lbu     t0, 1(%[aidc])     \n"
        "addi       %[aidc], %[aidc], 1\n"
        "fmul.d     ft3, %[ascl], ft0       \n"
        "fsd        ft3, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], t2, 15f        \n"
        "bne        %[bidc], t3, 1b         \n"
        "j          4f                      \n"
        // A AHEAD OF B: write b value
    "3:  sb     t1, -1(%[ridc])    \n"
        "lbu     t1, 1(%[bidc])     \n"
        "addi       %[bidc], %[bidc], 1\n"
        "fsd        ft1, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], t2, 15f        \n"
        "bne        %[bidc], t3, 1b         \n"
        "j          4f                      \n"
        // B DONE, BUT NOT A: guard check whether a done
    "14: beq        %[aidc], t2, 9f         \n"
        // dump remainder of a
    "4:  sb     t0, 0(%[ridc])          \n"
        "lbu     t0, 1(%[aidc])     \n"
        "addi       %[ridc], %[ridc], 1\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[aidc], %[aidc], 1\n"
        "fmul.d     ft3, %[ascl], ft0       \n"
        "fsd        ft3, -8(%[rval])        \n"
        "bne        %[aidc], t2, 4b         \n"
        "j          9f                      \n"
        // A DONE, BUT NOT B: guard check whether b done
    "15: beq        %[bidc], t3, 9f         \n"
        // dump remainder of b
    "5:  sb     t1, 0(%[ridc])          \n"
        "lbu     t1, 1(%[bidc])     \n"
        "addi       %[ridc], %[ridc], 1\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[bidc], %[bidc], 1\n"
        "fsd        ft1, -8(%[rval])        \n"
        "bne        %[bidc], t3, 5b         \n"
        // GET OUT
    "9:"
        : [aval]"+&r"(a_vals), [aidc]"+&r"(a_idcs),
          [bval]"+&r"(b_vals), [bidc]"+&r"(b_idcs),
          [rval]"+&r"(res_vals), [ridc]"+&r"(res_idcs)
        : [alen]"r"(a_len), [ascl]"r"(a_scale), [blen]"r"(b_len)
        : "memory", "t0", "t1", "t2", "t3", "ft3"
    );
    
    return res_idcs - bse_res;
}

static __attribute__((always_inline)) uint32_t __sla_noblk_inl_sssr_sv8_sv8_add_scale(
    double*     a_vals,
    uint8_t *    a_idcs,
    uint32_t    a_len,
    double a_scale,
    double*     b_vals,
    uint8_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint8_t *    res_idcs
) {
    const uint32_t idx_cfg = __RT_SSSR_IDX_CFG(0, 0, __RT_SSSR_IDX_MERGE);
    uint32_t res_len;
    
    asm volatile (
        __RT_SSSR_SCFGWI(%[icfg], 31, __RT_SSSR_REG_IDX_CFG)
        __RT_SSSR_SCFGWI(%[aldc], 0, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 0, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[aidc], 0, __RT_SSSR_REG_RPTR_MST_TOSLV)
        __RT_SSSR_SCFGWI(%[bldc], 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[bidc], 1, __RT_SSSR_REG_RPTR_MST_TOSLV)
        __RT_SSSR_SCFGWI(%[cm1], 2, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[rval], 2, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[ridc], 2,__RT_SSSR_REG_WPTR_SLV)
        "frep.o    %[cm1], 0xa00 | 1, 1, 0  \n"
        "fmadd.d   ft2, %[ascl], ft1, ft0   \n"
        // Wait for FPU, read result length
        __RT_FPU_FENCE
        __RT_SSSR_SCFGRI(%[rlen], 2, __RT_SSSR_REG_IDX_ISECT)
        : [rlen]"+r"(res_len)
        : [icfg]"r"(idx_cfg), [cm1]"r"(-1),
          [aval]"r"(a_vals), [aidc]"r"(a_idcs), [aldc]"r"(a_len-1),
          [ascl]"r"(a_scale),
          [bval]"r"(b_vals), [bidc]"r"(b_idcs), [bldc]"r"(b_len-1),
          [rval]"r"(res_vals), [ridc]"r"(res_idcs)
        : "memory"
    );
    
    return res_len;
}


// ================================
//    sm8_sv8_innerp_d
// ================================



static __attribute__((always_inline)) void __sla_noblk_inl_c_sm8_sv8_innerp_d(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint8_t *    b_idcs,
    uint32_t    b_len,
    double *    res,
    uint32_t    res_stride,
    double *    res_init,
    uint32_t    res_init_stride
) {
    uint32_t rstart = a_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t rend = a_ptrs[r+1];
        *res = __sla_inl_c_sv8_sv8_dotp(
            a_vals + rstart, a_idcs + rstart, rend - rstart,
            b_vals, b_idcs, b_len,
            *res_init
        );
        res += res_stride;
        res_init += res_init_stride;
        rstart = rend;
    }
}


static __attribute__((always_inline)) void __sla_noblk_inl_opt_sm8_sv8_innerp_d(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint8_t *    b_idcs,
    uint32_t    b_len,
    double *    res,
    uint32_t    res_stride,
    double *    res_init,
    uint32_t    res_init_stride
) {
    uint32_t rstart = a_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t rend = a_ptrs[r+1];
        *res = __sla_inl_opt_sv8_sv8_dotp(
            a_vals + rstart, a_idcs + rstart, rend - rstart,
            b_vals, b_idcs, b_len,
            *res_init
        );
        res += res_stride;
        res_init += res_init_stride;
        rstart = rend;
    }
}


static __attribute__((always_inline)) void __sla_noblk_inl_ssr_sm8_sv8_innerp_d(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint8_t *    b_idcs,
    uint32_t    b_len,
    double *    res,
    uint32_t    res_stride,
    double *    res_init,
    uint32_t    res_init_stride
) {
    uint32_t rstart = a_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t rend = a_ptrs[r+1];
        *res = __sla_inl_ssr_sv8_sv8_dotp(
            a_vals + rstart, a_idcs + rstart, rend - rstart,
            b_vals, b_idcs, b_len,
            *res_init
        );
        res += res_stride;
        res_init += res_init_stride;
        rstart = rend;
    }
}


static __attribute__((always_inline)) void __sla_noblk_inl_sssr_sm8_sv8_innerp_d(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint8_t *    b_idcs,
    uint32_t    b_len,
    double *    res,
    uint32_t    res_stride,
    double *    res_init,
    uint32_t    res_init_stride
) {
    uint32_t rstart = a_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t rend = a_ptrs[r+1];
        *res = __sla_inl_sssr_sv8_sv8_dotp(
            a_vals + rstart, a_idcs + rstart, rend - rstart,
            b_vals, b_idcs, b_len,
            *res_init
        );
        res += res_stride;
        res_init += res_init_stride;
        rstart = rend;
    }
}


// ===========================
//    sm8_sm8_add
// ===========================



static __attribute__((always_inline)) void __sla_noblk_inl_c_sm8_sm8_add(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint8_t *    b_idcs,
    uint32_t *  b_ptrs,
    double *    c_vals,
    uint8_t *    c_idcs,
    uint32_t *  c_ptrs,
    uint32_t    c_rstart    // Usually zero
) {
    *(c_ptrs++) = c_rstart;
    uint32_t a_rstart = a_ptrs[0];
    uint32_t b_rstart = b_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t a_rend = a_ptrs[r+1];
        uint32_t b_rend = b_ptrs[r+1];
        uint32_t c_rlen = __sla_inl_c_sv8_sv8_add(
            a_vals + a_rstart, a_idcs + a_rstart, a_rend - a_rstart,
            b_vals + b_rstart, b_idcs + b_rstart, b_rend - b_rstart,
            c_vals, c_idcs
        );
        c_vals += c_rlen;
        c_idcs += c_rlen;
        c_rstart += c_rlen;
        *(c_ptrs++) = c_rstart;
        a_rstart = a_rend;
        b_rstart = b_rend;
    }
}


static __attribute__((always_inline)) void __sla_noblk_inl_opt_sm8_sm8_add(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint8_t *    b_idcs,
    uint32_t *  b_ptrs,
    double *    c_vals,
    uint8_t *    c_idcs,
    uint32_t *  c_ptrs,
    uint32_t    c_rstart    // Usually zero
) {
    *(c_ptrs++) = c_rstart;
    uint32_t a_rstart = a_ptrs[0];
    uint32_t b_rstart = b_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t a_rend = a_ptrs[r+1];
        uint32_t b_rend = b_ptrs[r+1];
        uint32_t c_rlen = __sla_inl_opt_sv8_sv8_add(
            a_vals + a_rstart, a_idcs + a_rstart, a_rend - a_rstart,
            b_vals + b_rstart, b_idcs + b_rstart, b_rend - b_rstart,
            c_vals, c_idcs
        );
        c_vals += c_rlen;
        c_idcs += c_rlen;
        c_rstart += c_rlen;
        *(c_ptrs++) = c_rstart;
        a_rstart = a_rend;
        b_rstart = b_rend;
    }
}


static __attribute__((always_inline)) void __sla_noblk_inl_ssr_sm8_sm8_add(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint8_t *    b_idcs,
    uint32_t *  b_ptrs,
    double *    c_vals,
    uint8_t *    c_idcs,
    uint32_t *  c_ptrs,
    uint32_t    c_rstart    // Usually zero
) {
    *(c_ptrs++) = c_rstart;
    uint32_t a_rstart = a_ptrs[0];
    uint32_t b_rstart = b_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t a_rend = a_ptrs[r+1];
        uint32_t b_rend = b_ptrs[r+1];
        uint32_t c_rlen = __sla_inl_ssr_sv8_sv8_add(
            a_vals + a_rstart, a_idcs + a_rstart, a_rend - a_rstart,
            b_vals + b_rstart, b_idcs + b_rstart, b_rend - b_rstart,
            c_vals, c_idcs
        );
        c_vals += c_rlen;
        c_idcs += c_rlen;
        c_rstart += c_rlen;
        *(c_ptrs++) = c_rstart;
        a_rstart = a_rend;
        b_rstart = b_rend;
    }
}


static __attribute__((always_inline)) void __sla_noblk_inl_sssr_sm8_sm8_add(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint8_t *    b_idcs,
    uint32_t *  b_ptrs,
    double *    c_vals,
    uint8_t *    c_idcs,
    uint32_t *  c_ptrs,
    uint32_t    c_rstart    // Usually zero
) {
    *(c_ptrs++) = c_rstart;
    uint32_t a_rstart = a_ptrs[0];
    uint32_t b_rstart = b_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t a_rend = a_ptrs[r+1];
        uint32_t b_rend = b_ptrs[r+1];
        uint32_t c_rlen = __sla_inl_sssr_sv8_sv8_add(
            a_vals + a_rstart, a_idcs + a_rstart, a_rend - a_rstart,
            b_vals + b_rstart, b_idcs + b_rstart, b_rend - b_rstart,
            c_vals, c_idcs
        );
        c_vals += c_rlen;
        c_idcs += c_rlen;
        c_rstart += c_rlen;
        *(c_ptrs++) = c_rstart;
        a_rstart = a_rend;
        b_rstart = b_rend;
    }
}



// ======================
//    sv16_dv_dotp
// ======================

static __attribute__((always_inline)) double __sla_noblk_inl_c_sv16_dv_dotp(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals,
    double      res_init
) {
    for (int i = 0; i < a_len; ++i) {
        res_init += a_vals[i] * b_vals[a_idcs[i]];
    }
    return res_init;
}

static __attribute__((always_inline)) double __sla_noblk_inl_opt_sv16_dv_dotp(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals,
    double      res_init
) {
    asm volatile (
        "lhu t0, 0(%[aidc])          \n"
    "1:  lhu t1, 2(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 2\n"
        "addi   %[aval], %[aval], 8     \n"
        "fld    ft0, -8(%[aval])        \n"
        SLA_INDIR_FMA(%[acc], 0, t0, ft0, %[bval], ft1)
        "beq    %[avpt], %[aval], 2f    \n"
        "lhu t0, 2(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 2\n"
        "addi   %[aval], %[aval], 8     \n"
        "fld    ft0, -8(%[aval])        \n"
        SLA_INDIR_FMA(%[acc], 0, t1, ft0, %[bval], ft1)
        "bne    %[avpt], %[aval], 1b    \n 2:"
        : [acc]"+&f"(res_init), [aidc]"+&r"(a_idcs), [aval]"+&r"(a_vals)
        : [avpt]"r"(a_vals + a_len), [bval]"r"(b_vals)
        : "memory", "t0", "t1", "ft0", "ft1"
    );
    return res_init;
}

static __attribute__((always_inline)) double __sla_noblk_inl_ssr_sv16_dv_dotp(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals,
    double      res_init
) {
    
    asm volatile (
        __RT_SSSR_SCFGWI(%[c8], 1, __RT_SSSR_REG_STRIDE_0)
        __RT_SSSR_SCFGWI(%[aldc], 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 1, __RT_SSSR_REG_RPTR_0)
        "lhu t0, 0(%[aidc])          \n"
    "1:  lhu t1, 2(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 2\n"
        SLA_INDIR_FMA(%[acc], 0, t0, ft1, %[bval], ft3)
        "beq    %[aipt], %[aidc], 2f    \n"
        "lhu t0, 2(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 2\n"
        SLA_INDIR_FMA(%[acc], 0, t1, ft1, %[bval], ft3)
        "bne    %[aipt], %[aidc], 1b    \n 2:"
        : [acc]"+&f"(res_init), [aidc]"+&r"(a_idcs), [aval]"+&r"(a_vals)
        : [aldc]"r"(a_len - 1), [aipt]"r"(a_idcs + a_len), [bval]"r"(b_vals), [c8]"r"(8)
        : "memory", "t0", "t1", "ft3"
    );
    
    return res_init;
}

static __attribute__((always_inline)) double __sla_noblk_inl_issr_sv16_dv_dotp(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals,
    double      res_init
) {
    if (a_len == 0) return res_init;
    
    asm volatile (
        "fcvt.d.w   ft3, zero               \n"
        __RT_SSSR_SCFGWI(%[bstr], 0, __RT_SSSR_REG_STRIDE_0)
        __RT_SSSR_SCFGWI(%[icfg], 1, __RT_SSSR_REG_IDX_CFG)
        __RT_SSSR_SCFGWI(%[aldc], 31, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[aidc], 1, __RT_SSSR_REG_RPTR_INDIR)
        __RT_SSSR_SCFGWI(%[aval], 0, __RT_SSSR_REG_RPTR_0)
        // Use 5 reduction registers
        "frep.i     %[sldc], 1, 3, 0b0001   \n"
        "fmv.d      ft4, ft3                \n"
        "frep.o     %[aldc], 1, 4, 0b1001   \n"
        "fmadd.d    ft3, ft1, ft0, ft3      \n"
        SLA_REDUCE_FT3_5(%[acc])
        : [acc]"+&f"(res_init)
        : [aval]"r"(a_vals), [aidc]"r"(a_idcs), [aldc]"r"(a_len-1),
          [bval]"r"(b_vals), [icfg]"r"(1), [bstr]"r"(8), [sldc]"r"(3)
        : "memory", "ft3", "ft4", "ft5", "ft6", "ft7", "fs0"
    );
    
    return res_init;
}

// ======================
//    sv16_dv_accum
// ======================

// Results will be accumulated onto b_vals.
// If the trget result is *not* b_vals, b_vals must be copied beforehand!

static __attribute__((always_inline)) void __sla_noblk_inl_c_sv16_dv_accum(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals
) {
    for (int i = 0; i < a_len; ++i) {
        double* b_val = b_vals + a_idcs[i];
        *b_val = a_vals[i] + *b_val;
    }
}

static __attribute__((always_inline)) void __sla_noblk_inl_opt_sv16_dv_accum(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals
) {
    asm volatile (
        "lhu t0, 0(%[aidc])          \n"
    "1:  lhu t1, 2(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 2\n"
        "addi   %[aval], %[aval], 8     \n"
        "fld    ft0, -8(%[aval])        \n"
        SLA_INDIR_FADD(ft2, 0, t0, ft0, %[bval], ft1)
        "fsd     ft2, 0(t0)             \n"
        "beq    %[avpt], %[aval], 2f    \n"
        "lhu t0, 2(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 2\n"
        "addi   %[aval], %[aval], 8     \n"
        "fld    ft0, -8(%[aval])        \n"
        SLA_INDIR_FADD(ft2, 0, t1, ft0, %[bval], ft1)
        "fsd     ft2, 0(t1)             \n"
        "bne    %[avpt], %[aval], 1b    \n 2:"
        : [aidc]"+&r"(a_idcs), [aval]"+&r"(a_vals)
        : [avpt]"r"(a_vals + a_len), [bval]"r"(b_vals)
        : "memory", "t0", "t1", "ft0", "ft1", "ft2"
    );
}

static __attribute__((always_inline)) void __sla_noblk_inl_ssr_sv16_dv_accum(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals
) {
    
    asm volatile (
        __RT_SSSR_SCFGWI(%[c8], 1, __RT_SSSR_REG_STRIDE_0)
        __RT_SSSR_SCFGWI(%[aldc], 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 1, __RT_SSSR_REG_RPTR_0)
        "lhu t0, 0(%[aidc])          \n"
    "1:  lhu t1, 2(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 2\n"
        SLA_INDIR_FADD(ft4, 0, t0, ft1, %[bval], ft3)
        "fsd     ft4, 0(t0)             \n"
        "beq    %[aipt], %[aidc], 2f    \n"
        "lhu t0, 2(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 2\n"
        SLA_INDIR_FADD(ft4, 0, t1, ft1, %[bval], ft3)
        "fsd     ft4, 0(t1)             \n"
        "bne    %[aipt], %[aidc], 1b    \n 2:"
        : [aidc]"+&r"(a_idcs), [aval]"+&r"(a_vals)
        : [aldc]"r"(a_len - 1), [aipt]"r"(a_idcs + a_len), [bval]"r"(b_vals), [c8]"r"(8)
        : "memory", "t0", "t1", "ft3", "ft4"
    );
    
}

static __attribute__((always_inline)) void __sla_noblk_inl_issr_sv16_dv_accum(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals
) {
    if (a_len == 0) return;
    
    asm volatile (
        __RT_SSSR_SCFGWI(%[bstr], 2, __RT_SSSR_REG_STRIDE_0)
        __RT_SSSR_SCFGWI(%[icfg], 31, __RT_SSSR_REG_IDX_CFG)
        __RT_SSSR_SCFGWI(%[aldc], 31, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[aidc], 1, __RT_SSSR_REG_RPTR_INDIR)
        __RT_SSSR_SCFGWI(%[bval], 0, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[aidc], 0, __RT_SSSR_REG_WPTR_INDIR)
        __RT_SSSR_SCFGWI(%[aval], 2, __RT_SSSR_REG_RPTR_0)
        "frep.o     %[aldc], 1, 1, 0    \n"
        "fadd.d     ft0, ft1, ft2       \n"
        ::[aval]"r"(a_vals), [aidc]"r"(a_idcs), [aldc]"r"(a_len-1),
          [bval]"r"(b_vals), [icfg]"r"(1), [bstr]"r"(8), [sldc]"r"(3)
        : "memory"
    );
    
}

// ==========================
//    sm16_dv_innerp_d
// ==========================

static __attribute__((always_inline)) void __sla_noblk_inl_c_sm16_dv_innerp_d(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_shift,
    double *    res,
    uint32_t    res_stride
) {
    for (int r = 0; r < a_rows; ++r) {
        double acc = 0.0;
        for (int e = a_ptrs[r]; e < a_ptrs[r+1]; ++e) {
            acc += a_vals[e]*b_vals[a_idcs[e] << b_shift];
        }
        *res = acc;
        res += res_stride;
    }
}

static __attribute__((always_inline)) void __sla_noblk_inl_opt_sm16_dv_innerp_d(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_shift,
    double *    res,
    uint32_t    res_stride
) {
    if (a_rows == 0) return;
    asm volatile (
        // Make copies of result and base address, Preload first row pointer
        "lw     t3, 0(%[aptr])      \n"
        "addi   %[aptr], %[aptr], 4 \n"
        "lw     t2, 0(%[aptr])      \n"
        "slli   t4, t3, 0x3         \n"
        "slli   t1, t3, 1      \n"
        "add    t4, t4, %[aval]     \n"
        "add    t1, t1, %[aidc]     \n"
        "fmv.d  ft3, %[f0]          \n"
        "ble    t2, t3, 2f          \n"
        "j      3f                  \n"
        // Outer loop over rows (previous result store here)
    "0:  lw     t2, 4(%[aptr])      \n"
        "addi   %[aptr], %[aptr], 4 \n"
        "fsd    ft3, 0 (%[res])     \n"
        "add    %[res], %[res], %[rstr] \n"
        "fmv.d  ft3, %[f0]          \n"
        "ble    t2, t3, 2f          \n"
        // Inner loop setup: skipped on empty row
    "3:  lhu t5, 0(t1)           \n"
        "mv     t3, t2              \n"
        "slli   t2, t2, 0x3         \n"
        "add    t2,  t2, %[aval]    \n"
        // Inner loop over elements in row
    "1:  addi   t1, t1, 2      \n"
        "lhu t0, 0(t1)           \n"
        "addi   t4, t4, 8           \n"
        "fld    ft0, -8(t4)         \n"
        SLA_INDIR_REG_FMA(ft3, 0, t5, ft0, %[bval], ft1, %[bshf])
        "beq    t2, t4, 2f          \n"
        "addi   t1, t1, 2      \n"
        "lhu t5, 0(t1)           \n"
        "addi   t4, t4, 8           \n"
        "fld    ft0, -8(t4)         \n"
        SLA_INDIR_REG_FMA(ft3, 0, t0, ft0, %[bval], ft1, %[bshf])
        "bne    t2, t4, 1b          \n"
        // Iterate row or store final value
    "2:  bne    %[aptr], %[apte], 0b\n"
        "fsd    ft3, 0 (%[res])     \n"
        : [res]"+&r"(res), [aptr]"+&r"(a_ptrs)
        : [apte]"r"(a_ptrs+a_rows), [aval]"r"(a_vals), [aidc]"r"(a_idcs), [bval]"r"(b_vals),
          [f0]"f"(0.0), [rstr]"r"(res_stride << 3), [bshf]"r"(b_shift + 3)
        : "memory", "t0", "t1", "t2", "t3", "t4", "t5", "ft0", "ft1", "ft3"
    );
}

static __attribute__((always_inline)) void __sla_noblk_inl_ssr_sm16_dv_innerp_d(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_shift,
    double *    res,
    uint32_t    res_stride
) {
    if (a_rows == 0) return;
    uint32_t a_ptrs0 = a_ptrs[0];
    uint32_t * a_ptrsl = a_ptrs + a_rows;
    uint32_t len = *a_ptrsl - a_ptrs0 - 1;
    
    asm volatile (
        // If no elements in rows: skip SSR setup
        "beqz   %[len], 55f         \n"
        // Set up SSR 0
        "li     t0, 8               \n"
        __RT_SSSR_SCFGWI(t0, 1, __RT_SSSR_REG_STRIDE_0)
        __RT_SSSR_SCFGWI(%[len], 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 1, __RT_SSSR_REG_RPTR_0)
        // Make copies of result and base address, Preload first row pointer
    "55: lw     t3, 0(%[aptr])      \n"
        "addi   %[aptr], %[aptr], 4 \n"
        "lw     t2, 0(%[aptr])      \n"
        "slli   t1, t3, 1      \n"
        "add    t1, t1, %[aidc]     \n"
        "fmv.d  ft3, %[f0]          \n"
        // Enable SSRs
        "ble    t2, t3, 2f          \n"
        "j      3f                  \n"
        // Outer loop over rows (previous result store here)
    "0:  lw     t2, 4(%[aptr])      \n"
        "addi   %[aptr], %[aptr], 4 \n"
        "fsd    ft3, 0 (%[res])     \n"
        "add    %[res], %[res], %[rstr] \n"
        "fmv.d  ft3, %[f0]          \n"
        "ble    t2, t3, 2f          \n"
        // Inner loop setup: skipped on empty row
    "3:  lhu t5, 0(t1)           \n"
        "mv     t3, t2              \n"
        "lhu t0, 2(t1)      \n"
        "slli   t2, t2, 1      \n"
        "add    t2,  t2, %[aidc]    \n"
    "1:  addi   t1, t1, 2      \n"
        "lhu t6, 2(t1)      \n"
        SLA_INDIR_REG_FMA(ft3, 0, t5, ft1, %[bval], ft4, %[bshf])
        "beq    t2, t1, 2f          \n"
        "addi   t1, t1, 2      \n"
        "lhu t5, 2(t1)      \n"
        SLA_INDIR_REG_FMA(ft3, 0, t0, ft1, %[bval], ft4, %[bshf])
        "beq    t2, t1, 2f          \n"
        "addi   t1, t1, 2      \n"
        "lhu t0, 2(t1)      \n"
        SLA_INDIR_REG_FMA(ft3, 0, t6, ft1, %[bval], ft4, %[bshf])
        "bne    t2, t1, 1b          \n"
        // Iterate row or store final value
    "2:  bne    %[aptr], %[aptl], 0b\n"
        "fsd    ft3, 0 (%[res])     \n"
        : [res]"+&r"(res), [aptr]"+&r"(a_ptrs)
        : [aptl]"r"(a_ptrsl), [aval]"r"(a_vals+a_ptrs0), [aidc]"r"(a_idcs), [bval]"r"(b_vals),
          [f0]"f"(0.0), [len]"r"(len), [rstr]"r"(res_stride << 3), [bshf]"r"(b_shift + 3)
        : "memory", "t0", "t1", "t2", "t3", "t5", "t6", "ft3", "ft4"
    );
    
}

static __attribute__((always_inline)) void __sla_noblk_inl_issr_sm16_dv_innerp_d(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_shift,
    double *    res,
    uint32_t    res_stride
) {
    const uint32_t* rlst = a_ptrs + a_rows;
    __rt_sssr_cfg_write(__RT_SSSR_IDX_CFG(1,b_shift,0), 1, __RT_SSSR_REG_IDX_CFG);
    
    asm volatile (
        // Load base row pointer
        "lw         t4, 0(%[rptr])      \n"
        // Handle empty cases
        "lw         t6, 0(%[rlst])      \n"
        "beq        %[rptr], %[rlst], 10f \n"   // No rows: exit
        "beq        t4, t6, 55f         \n"     // No nonzeroes: go through motions to write zeros without SSR setup
        // SSR setup
        "sub        t6, t6, t4          \n"
        "addi       t6, t6, -1          \n"     // prestore nnz-1
        __RT_SSSR_SCFGWI(t6, 31, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_IDX_BASE)
        "li         t6, 8               \n"     // prestore 8
        __RT_SSSR_SCFGWI(t6, 0, __RT_SSSR_REG_STRIDE_0)
        "slli       t6, t4, 1           \n"
        "add        t6, %[aidc], t6     \n"     // offset indices to first row
        __RT_SSSR_SCFGWI(t6, 1, __RT_SSSR_REG_RPTR_INDIR)
        "slli       t6, t4, 3           \n"
        "add        t6, %[aval], t6     \n"     // Offset values to first row
        __RT_SSSR_SCFGWI(t6, 0, __RT_SSSR_REG_RPTR_0)
        // Prepare first iteration: load row end pointer, initialize ft3
    "55: lw         t5, 4(%[rptr])      \n"
        "fmv.d      ft3, %[f0]          \n"
        "j          11f                 \n"
        // Row loop reentry: iterate result
    "9:  add        %[res], %[res], %[rstr]\n"
        // Row loop start
    "11: addi       %[rptr], %[rptr], 4 \n"
        "ble        t5, t4, 0f          \n"     // a_ptrs[r+1] == a_ptrs[r] --> empty
        "sub        t6, t5, t4          \n"
        "mv         t4, t5              \n"
        "lw         t5, 4(%[rptr])      \n"
        "fmadd.d    ft4, ft1, ft0, %[f0]\n"
        "beq        t6, %[c1], 1f       \n"     // a_ptrs[r+1] == a_ptrs[r] + 1 --> 1 elem
        "beq        t6, %[c2], 2f       \n"     // a_ptrs[r+1] == a_ptrs[r] + 1 --> 2 elems
        "beq        t6, %[c3], 3f       \n"     // a_ptrs[r+1] == a_ptrs[r] + 1 --> 3 elems

        // Computes on ft3..ft7 (5 regs)
        "frep.i     %[c2], 1, 3, 0b001  \n"
        "fmadd.d    ft5, ft1, ft0, %[f0]\n"
        "beq        t6, %[c4], 4f       \n"     // a_ptrs[r+1] == a_ptrs[r] + 1 --> 4 elems
        "addi       t6, t6, -5          \n"
        "frep.o     t6, 1, 4, 0b1001    \n"
        "fmadd.d    ft3, ft1, ft0, ft3  \n"
        SLA_REDUCE_FT3_5(ft4)

        "fmv.d      ft3, %[f0]          \n"     // Reset reg here to relax reduction dependency
        "fsd        ft4, 0 (%[res])     \n"
        "bne        %[rptr], %[rlst], 9b\n"
        "j          10f                 \n"
        // For <4 elements, reduction not worth the overhead
    "3:  fmadd.d    ft4, ft1, ft0, ft4  \n"
    "2:  fmadd.d    ft4, ft1, ft0, ft4  \n"
    "1:  fsd        ft4, 0 (%[res])     \n"
        "bne        %[rptr], %[rlst], 9b\n"
        "j          10f                 \n"
    "0:  mv         t4, t5              \n"
        "lw         t5, 4(%[rptr])      \n"
        "fsd        %[f0], 0 (%[res])   \n"
        "bne        %[rptr], %[rlst], 9b\n"
        "j          10f                 \n"

        // For 4+ elements, reduce
    "4:" SLA_REDUCE_FT4_4(ft4)
        "fsd        ft4, 0 (%[res])     \n"
        "bne        %[rptr], %[rlst], 9b\n"
        "j          10f                 \n"
    "10:"
        :   [rptr]"+&r"(a_ptrs), [res]"+&r"(res), [rlst]"+&r"(rlst)
        :   [c1]"r"(1), [c2]"r"(2), [c3]"r"(3), [c4]"r"(4), [c5]"r"(5),
            [aval]"r"(a_vals), [aidc]"r"(a_idcs), [bval]"r"(b_vals),
            [f0]"f"(0.0), [rstr]"r"(res_stride << 3)
        :   "memory", "t4", "t5", "t6",
            "ft3", "ft4", "ft5", "ft6", "ft7", "fs0"
    );
    
}

// ==========================
//    sm16_dm_innerp_d
// ==========================


static __attribute__((always_inline)) void __sla_noblk_inl_c_sm16_dmp2_innerp_d(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_maj_stride,   // e.g. CSR x DR -> DR: 1
    uint32_t    b_min_shift,    // e.g. CSR x DR -> DR: log2_cols_b
    double *    res,            // e.g. CSR x DR -> DR: a_rows X 2^b_min_shift
    uint32_t    res_maj_stride, // e.g. CSR x DR -> DR: 1
    uint32_t    res_min_stride, // e.g. CSR x DR -> DR: 1 << log2_cols_b
    uint32_t    res_maj_len     // e.g. CSR x DR -> DR: 1 << log2_cols_b
) {
    for (int i = 0; i < res_maj_len; ++i) {
        // Internal shiftable CsrMV loop
        __sla_inl_c_sm16_dv_innerp_d(
           a_vals, a_idcs, a_ptrs, a_rows,
           b_vals, b_min_shift,
           res, res_min_stride
        );
        // Advance result and dense column
        b_vals += b_maj_stride;
        res += res_maj_stride;
    }
}


static __attribute__((always_inline)) void __sla_noblk_inl_opt_sm16_dmp2_innerp_d(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_maj_stride,   // e.g. CSR x DR -> DR: 1
    uint32_t    b_min_shift,    // e.g. CSR x DR -> DR: log2_cols_b
    double *    res,            // e.g. CSR x DR -> DR: a_rows X 2^b_min_shift
    uint32_t    res_maj_stride, // e.g. CSR x DR -> DR: 1
    uint32_t    res_min_stride, // e.g. CSR x DR -> DR: 1 << log2_cols_b
    uint32_t    res_maj_len     // e.g. CSR x DR -> DR: 1 << log2_cols_b
) {
    for (int i = 0; i < res_maj_len; ++i) {
        // Internal shiftable CsrMV loop
        __sla_inl_opt_sm16_dv_innerp_d(
           a_vals, a_idcs, a_ptrs, a_rows,
           b_vals, b_min_shift,
           res, res_min_stride
        );
        // Advance result and dense column
        b_vals += b_maj_stride;
        res += res_maj_stride;
    }
}


static __attribute__((always_inline)) void __sla_noblk_inl_ssr_sm16_dmp2_innerp_d(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_maj_stride,   // e.g. CSR x DR -> DR: 1
    uint32_t    b_min_shift,    // e.g. CSR x DR -> DR: log2_cols_b
    double *    res,            // e.g. CSR x DR -> DR: a_rows X 2^b_min_shift
    uint32_t    res_maj_stride, // e.g. CSR x DR -> DR: 1
    uint32_t    res_min_stride, // e.g. CSR x DR -> DR: 1 << log2_cols_b
    uint32_t    res_maj_len     // e.g. CSR x DR -> DR: 1 << log2_cols_b
) {
    for (int i = 0; i < res_maj_len; ++i) {
        // Internal shiftable CsrMV loop
        __sla_inl_ssr_sm16_dv_innerp_d(
           a_vals, a_idcs, a_ptrs, a_rows,
           b_vals, b_min_shift,
           res, res_min_stride
        );
        // Advance result and dense column
        b_vals += b_maj_stride;
        res += res_maj_stride;
    }
}


static __attribute__((always_inline)) void __sla_noblk_inl_issr_sm16_dmp2_innerp_d(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_maj_stride,   // e.g. CSR x DR -> DR: 1
    uint32_t    b_min_shift,    // e.g. CSR x DR -> DR: log2_cols_b
    double *    res,            // e.g. CSR x DR -> DR: a_rows X 2^b_min_shift
    uint32_t    res_maj_stride, // e.g. CSR x DR -> DR: 1
    uint32_t    res_min_stride, // e.g. CSR x DR -> DR: 1 << log2_cols_b
    uint32_t    res_maj_len     // e.g. CSR x DR -> DR: 1 << log2_cols_b
) {
    for (int i = 0; i < res_maj_len; ++i) {
        // Internal shiftable CsrMV loop
        __sla_inl_issr_sm16_dv_innerp_d(
           a_vals, a_idcs, a_ptrs, a_rows,
           b_vals, b_min_shift,
           res, res_min_stride
        );
        // Advance result and dense column
        b_vals += b_maj_stride;
        res += res_maj_stride;
    }
}


// ============================
//    sv16_sv16_dotp
// ============================

static __attribute__((always_inline)) double __sla_noblk_inl_c_sv16_sv16_dotp(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t    a_len,
    double*     b_vals,
    uint16_t   *  b_idcs,
    uint32_t    b_len,
    double      res_init
) {
    uint16_t* bse_a = a_idcs;
    uint16_t* bse_b = b_idcs;
    uint16_t* a_pte = a_idcs + a_len;
    uint16_t* b_pte = b_idcs + b_len;
    double acc = res_init;
    uint16_t a_idx = *a_idcs;
    uint16_t b_idx = *b_idcs;
    while (1) {
        if (a_idx == b_idx) {
            double arga = a_vals[a_idcs - bse_a];
            double argb = b_vals[b_idcs - bse_b];
            acc += arga * argb;
            ++a_idcs;
            ++b_idcs;
            if (a_idcs == a_pte || b_idcs == b_pte) return acc;
            a_idx = *a_idcs;
            b_idx = *b_idcs;
        }
        while (a_idx > b_idx) {
            ++b_idcs;
            if (b_idcs >= b_pte) return acc;
            b_idx = *b_idcs;
        }
        while (a_idx < b_idx) {
            ++a_idcs;
            if (a_idcs >= a_pte) return acc;
            a_idx = *a_idcs;
        }
    }
}

static __attribute__((always_inline)) double __sla_noblk_inl_opt_sv16_sv16_dotp(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t    a_len,
    double*     b_vals,
    uint16_t   *  b_idcs,
    uint32_t    b_len,
    double      res_init
) {
    if (a_len == 0 || b_len == 0) return res_init;
    asm volatile (
        // Preload first indices
        "lhu     t0, 0(%[aidc])          \n" // t0: *a_idcs
        "lhu     t1, 0(%[bidc])          \n" // t1: *b_idcs
        // Jump to skip block if not match
        "bgtu       t0, t1, 2f              \n"
        "bltu       t0, t1, 3f              \n"
        // MATCH: Load new idx, load value of a to ft0 using tmp t5
    "1:  lhu     t0, 2(%[aidc])     \n"
        "sub        t5, %[aidc], %[aibs]    \n"
        "slli       t5, t5, 2        \n"
        "add        t5,  %[aval], t5        \n"
        "fld        ft0, 0(t5)              \n"
        // Load new idx, load value of b to ft1 using tmp t5
        "sub        t5, %[bidc], %[bibs]    \n"
        "slli       t5, t5, 2        \n"
        "lhu     t1, 2(%[bidc])     \n" // Moved here to avoid load stalls
        "add        t5,  %[bval], t5        \n"
        "fld        ft1, 0(t5)              \n"
        // Increment indices and MAC
        "addi       %[aidc], %[aidc], 2\n"
        "addi       %[bidc], %[bidc], 2\n"
        "fmadd.d    %[acc], ft0, ft1, %[acc]\n"
        // Check if either index stream over (can then be rearranged below)
        "bgeu       %[aidc], %[aipt], 9f    \n"
        "bgeu       %[bidc], %[bipt], 9f    \n"
        // Branch to skip loop unless another match (assumed less likely)
        "bgtu       t0, t1, 2f              \n"
        "bltu       t0, t1, 3f              \n"
        "j          1b                      \n"
        // Advance b while a_idx > b_idx
    "2: lhu      t1, 2(%[bidc])     \n" // Never speculative as checked in block 1
        "addi       %[bidc], %[bidc], 2\n"
        "beq        %[bidc], %[bipt], 9f    \n"
        "bgtu       t0, t1, 2b              \n"
        "beq        t0, t1, 1b              \n" // Jump to block 1 if match
        // Advance a while a_idx < b_idx
    "3: lhu      t0, 2(%[aidc])     \n" // Never speculative as checked in block 1
        "addi       %[aidc], %[aidc], 2\n"
        "beq        %[aidc], %[aipt], 9f    \n"
        "bltu       t0, t1, 3b              \n"
        "beq        t0, t1, 1b              \n" // Jump to block 1 if match
        "j          2b                      \n" // Jump back to block 2
        // Get out
    "9:"
        : [acc]"+&f"(res_init),
          [aidc]"+&r"(a_idcs), [bidc]"+&r"(b_idcs),
          [aibs]"+&r"(a_idcs), [bibs]"+&r"(b_idcs)
        : [aval]"r"(a_vals), [aipt]"r"(a_idcs + a_len),
          [bval]"r"(b_vals), [bipt]"r"(b_idcs + b_len)
        : "memory", "t0", "t1", "t2", "t3", "t4", "t5",
          "ft0", "ft1"
    );
    return res_init;
}

static __attribute__((always_inline)) double __sla_noblk_inl_ssr_sv16_sv16_dotp(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t    a_len,
    double*     b_vals,
    uint16_t   *  b_idcs,
    uint32_t    b_len,
    double      res_init
) {
    return __sla_inl_opt_sv16_sv16_dotp(
        a_vals, a_idcs, a_len,
        b_vals, b_idcs, b_len,
        res_init
    );
}

static __attribute__((always_inline)) double __sla_noblk_inl_sssr_sv16_sv16_dotp(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals,
    uint16_t *    b_idcs,
    uint32_t    b_len,
    double      res_init
) {
    if (a_len == 0 || b_len == 0) return res_init;
    const uint32_t idx_cfg = __RT_SSSR_IDX_CFG(1, 0, __RT_SSSR_IDX_NOMERGE);
    
    asm volatile (
        "fcvt.d.w   ft3, zero                       \n"
        __RT_SSSR_SCFGWI(%[icfg], 31, __RT_SSSR_REG_IDX_CFG)
        __RT_SSSR_SCFGWI(%[aldc], 0, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 0, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[aidc], 0, __RT_SSSR_REG_RPTR_MST_NOSLV)
        __RT_SSSR_SCFGWI(%[bldc], 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[bidc], 1, __RT_SSSR_REG_RPTR_MST_NOSLV)
        // Use 5 reduction registers
        "frep.i     %[sldc], 1, 3, 0b0001    \n"
        "fmv.d      ft4, ft3                        \n"
        "frep.o     %[cm1], 0xa00 | 1, 4, 0b1001    \n"
        "fmadd.d    ft3, ft1, ft0, ft3              \n"
        SLA_REDUCE_FT3_5(%[acc])
        : [acc]"+&f"(res_init)
        : [icfg]"r"(idx_cfg), [cm1]"r"(-1), [sldc]"r"(3),
          [aval]"r"(a_vals), [aidc]"r"(a_idcs), [aldc]"r"(a_len-1),
          [bval]"r"(b_vals), [bidc]"r"(b_idcs), [bldc]"r"(b_len-1)
        : "memory", "ft3", "ft4", "ft5", "ft6", "ft7", "fs0"
    );
    
    return res_init;
}

// ===========================
//    sv16_sv16_add
// ===========================



static __attribute__((always_inline)) uint32_t __sla_noblk_inl_c_sv16_sv16_add(
    double*     a_vals,
    uint16_t *    a_idcs,
    uint32_t    a_len,
    
    double*     b_vals,
    uint16_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint16_t *    res_idcs
) {
    uint16_t* bse_res = res_idcs;
    uint16_t* a_pte = a_idcs + a_len;
    uint16_t* b_pte = b_idcs + b_len;
    uint16_t a_idx = *a_idcs;
    uint16_t b_idx = *b_idcs;
    // Both a and b not done
    while (a_idcs != a_pte && b_idcs != b_pte) {
        if (a_idx == b_idx) {
            *(res_idcs++) = a_idx;
            *(res_vals++) = *(a_vals++) + *(b_vals++);
            a_idx = *(++a_idcs);
            b_idx = *(++b_idcs);
        }
        else if (a_idx < b_idx) {
            *(res_idcs++) = a_idx;
            *(res_vals++) = *(a_vals++);
            a_idx = *(++a_idcs);
        }
        else {
            *(res_idcs++) = b_idx;
            *(res_vals++) = *(b_vals++);
            b_idx = *(++b_idcs);
        }
    }
    // b done, but not a: dump remainder of a
    while (a_idcs != a_pte) {
        *(res_idcs++) = *(a_idcs++);
        *(res_vals++) = *(a_vals++);
    }
    // a done, but not b: dump remainder of b
    while (b_idcs != b_pte) {
        *(res_idcs++) = *(b_idcs++);
        *(res_vals++) = *(b_vals++);
    }
    // Both a and b done, return lengh
    return res_idcs - bse_res;
}

static __attribute__((always_inline)) uint32_t __sla_noblk_inl_opt_sv16_sv16_add(
    double*     a_vals,
    uint16_t *    a_idcs,
    uint32_t    a_len,
    
    double*     b_vals,
    uint16_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint16_t *    res_idcs
) {
    uint16_t* bse_res = res_idcs;
    asm volatile (
        // PREAMBLE: preload first indices
        "lhu     t0, 0(%[aidc])          \n"
        "lhu     t1, 0(%[bidc])          \n"
        // if one done: skip both-not-done loop
        "beq        %[aidc], %[aipt], 14f   \n"
        "beq        %[bidc], %[bipt], 15f   \n"
        // BOTH NOT DONE REENTRY
    "1:  addi       %[ridc], %[ridc], 2\n"
        "addi       %[rval], %[rval], 8     \n"
        // jump to right single-side path or stay if equal
        "bltu       t0, t1, 2f              \n"
        "bgtu       t0, t1, 3f              \n"
        // INDICES EQUAL: write back index
        "sh     t0, -2(%[ridc])    \n"
        // advance a
        "lhu     t0, 2(%[aidc])     \n"
        "fld        ft0, 0(%[aval])         \n"
        "addi       %[aidc], %[aidc], 2\n"
        "addi       %[aval], %[aval], 8     \n"
        // advance b
        "lhu     t1, 2(%[bidc])     \n"
        "fld        ft1, 0(%[bval])         \n"
        "addi       %[bidc], %[bidc], 2\n"
        "addi       %[bval], %[bval], 8     \n"
        // write back res
        "fadd.d     ft2, ft0, ft1           \n"
        "fsd        ft2, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto correct one-sided loop
        "beq        %[aidc], %[aipt], 15f   \n"
        "bne        %[bidc], %[bipt], 1b    \n"
        "j          4f                      \n"
        // B AHEAD OF A: write a value
    "2:  sh     t0, -2(%[ridc])    \n"
        "lhu     t0, 2(%[aidc])     \n"
        "fld        ft0, 0(%[aval])         \n"
        "addi       %[aidc], %[aidc], 2\n"
        "addi       %[aval], %[aval], 8     \n"
        "fsd        ft0, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], %[aipt], 15f   \n"
        "bne        %[bidc], %[bipt], 1b    \n"
        "j          4f                      \n"
        // A AHEAD OF B: write b value
    "3:  sh     t1, -2(%[ridc])   \n"
        "lhu     t1, 2(%[bidc])     \n"
        "fld        ft1, 0(%[bval])         \n"
        "addi       %[bidc], %[bidc], 2\n"
        "addi       %[bval], %[bval], 8     \n"
        "fsd        ft1, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], %[aipt], 15f   \n"
        "bne        %[bidc], %[bipt], 1b    \n"
        "j          4f                      \n"
        // B DONE, BUT NOT A: guard check whether a done
    "14: beq        %[aidc], %[aipt], 9f    \n"
        // dump remainder of a
    "4:  sh     t0, 0(%[ridc])          \n"
        "lhu     t0, 2(%[aidc])     \n"
        "fld        ft0, 0(%[aval])         \n"
        "addi       %[ridc], %[ridc], 2\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[aidc], %[aidc], 2\n"
        "addi       %[aval], %[aval], 8     \n"
        "fsd        ft0, -8(%[rval])        \n"
        "bne        %[aidc], %[aipt], 4b    \n"
        "j          9f                      \n"
        // A DONE, BUT NOT B: guard check whether b done
    "15: beq        %[bidc], %[bipt], 9f    \n"
        // dump remainder of b
    "5:  sh     t1, 0(%[ridc])          \n"
        "lhu     t1, 2(%[bidc])     \n"
        "fld        ft1, 0(%[bval])         \n"
        "addi       %[ridc], %[ridc], 2\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[bidc], %[bidc], 2\n"
        "addi       %[bval], %[bval], 8     \n"
        "fsd        ft1, -8(%[rval])        \n"
        "bne        %[bidc], %[bipt], 5b    \n"
        // GET OUT
    "9:"
        : [aval]"+&r"(a_vals), [aidc]"+&r"(a_idcs),
          [bval]"+&r"(b_vals), [bidc]"+&r"(b_idcs),
          [rval]"+&r"(res_vals), [ridc]"+&r"(res_idcs)
        : [aipt]"r"(a_idcs + a_len),  [bipt]"r"(b_idcs + b_len)
        : "memory", "t0", "t1", "ft0", "ft1", "ft2"
    );
    return res_idcs - bse_res;
}

static __attribute__((always_inline)) uint32_t __sla_noblk_inl_ssr_sv16_sv16_add(
    double*     a_vals,
    uint16_t *    a_idcs,
    uint32_t    a_len,
    
    double*     b_vals,
    uint16_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint16_t *    res_idcs
) {
    uint16_t* bse_res = res_idcs;
    
    asm volatile (
        // PREAMBLE: set up SSRs
        "li         t0, 8                   \n"
        __RT_SSSR_SCFGWI(t0, 31, __RT_SSSR_REG_STRIDE_0)
        "addi       t0, %[alen], -1         \n"
        __RT_SSSR_SCFGWI(t0, 0, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 0, __RT_SSSR_REG_RPTR_0)
        "addi       t0, %[blen], -1         \n"
        __RT_SSSR_SCFGWI(t0, 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_RPTR_0)
        // compute aipt (t2), bipt (t3)
        "slli       t2, %[alen], 1     \n"
        "add        t2, %[aidc], t2         \n"
        "slli       t3, %[blen], 1     \n"
        "add        t3, %[bidc], t3         \n"
        // preload first indices
        "lhu     t0, 0(%[aidc])          \n"
        "lhu     t1, 0(%[bidc])          \n"
        // if one done: skip both-not-done loop
        "beq        %[aidc], t2, 14f        \n"
        "beq        %[bidc], t3, 15f        \n"
        // BOTH NOT DONE REENTRY
    "1:  addi       %[ridc], %[ridc], 2\n"
        "addi       %[rval], %[rval], 8     \n"
        // jump to right single-side path or stay if equal
        "bltu       t0, t1, 2f              \n"
        "bgtu       t0, t1, 3f              \n"
        // INDICES EQUAL: write back index
        "sh     t0, -2(%[ridc])    \n"
        // advance a
        "lhu     t0, 2(%[aidc])     \n"
        "addi       %[aidc], %[aidc], 2\n"
        // advance b
        "lhu     t1, 2(%[bidc])     \n"
        "addi       %[bidc], %[bidc], 2\n"
        // write back res
        "fadd.d     ft3, ft0, ft1           \n"
        "fsd        ft3, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto correct one-sided loop
        "beq        %[aidc], t2, 15f        \n"
        "bne        %[bidc], t3, 1b         \n"
        "j          4f                      \n"
        // B AHEAD OF A: write a value
    "2:  sh     t0, -2(%[ridc])    \n"
        "lhu     t0, 2(%[aidc])     \n"
        "addi       %[aidc], %[aidc], 2\n"
        "fsd        ft0, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], t2, 15f        \n"
        "bne        %[bidc], t3, 1b         \n"
        "j          4f                      \n"
        // A AHEAD OF B: write b value
    "3:  sh     t1, -2(%[ridc])    \n"
        "lhu     t1, 2(%[bidc])     \n"
        "addi       %[bidc], %[bidc], 2\n"
        "fsd        ft1, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], t2, 15f        \n"
        "bne        %[bidc], t3, 1b         \n"
        "j          4f                      \n"
        // B DONE, BUT NOT A: guard check whether a done
    "14: beq        %[aidc], t2, 9f         \n"
        // dump remainder of a
    "4:  sh     t0, 0(%[ridc])          \n"
        "lhu     t0, 2(%[aidc])     \n"
        "addi       %[ridc], %[ridc], 2\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[aidc], %[aidc], 2\n"
        "fsd        ft0, -8(%[rval])        \n"
        "bne        %[aidc], t2, 4b         \n"
        "j          9f                      \n"
        // A DONE, BUT NOT B: guard check whether b done
    "15: beq        %[bidc], t3, 9f         \n"
        // dump remainder of b
    "5:  sh     t1, 0(%[ridc])          \n"
        "lhu     t1, 2(%[bidc])     \n"
        "addi       %[ridc], %[ridc], 2\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[bidc], %[bidc], 2\n"
        "fsd        ft1, -8(%[rval])        \n"
        "bne        %[bidc], t3, 5b         \n"
        // GET OUT
    "9:"
        : [aval]"+&r"(a_vals), [aidc]"+&r"(a_idcs),
          [bval]"+&r"(b_vals), [bidc]"+&r"(b_idcs),
          [rval]"+&r"(res_vals), [ridc]"+&r"(res_idcs)
        : [alen]"r"(a_len),  [blen]"r"(b_len)
        : "memory", "t0", "t1", "t2", "t3", "ft3"
    );
    
    return res_idcs - bse_res;
}

static __attribute__((always_inline)) uint32_t __sla_noblk_inl_sssr_sv16_sv16_add(
    double*     a_vals,
    uint16_t *    a_idcs,
    uint32_t    a_len,
    
    double*     b_vals,
    uint16_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint16_t *    res_idcs
) {
    const uint32_t idx_cfg = __RT_SSSR_IDX_CFG(1, 0, __RT_SSSR_IDX_MERGE);
    uint32_t res_len;
    
    asm volatile (
        __RT_SSSR_SCFGWI(%[icfg], 31, __RT_SSSR_REG_IDX_CFG)
        __RT_SSSR_SCFGWI(%[aldc], 0, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 0, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[aidc], 0, __RT_SSSR_REG_RPTR_MST_TOSLV)
        __RT_SSSR_SCFGWI(%[bldc], 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[bidc], 1, __RT_SSSR_REG_RPTR_MST_TOSLV)
        __RT_SSSR_SCFGWI(%[cm1], 2, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[rval], 2, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[ridc], 2,__RT_SSSR_REG_WPTR_SLV)
        "frep.o    %[cm1], 0xa00 | 1, 1, 0  \n"
        "fadd.d    ft2, ft1, ft0            \n"
        // Wait for FPU, read result length
        __RT_FPU_FENCE
        __RT_SSSR_SCFGRI(%[rlen], 2, __RT_SSSR_REG_IDX_ISECT)
        : [rlen]"+r"(res_len)
        : [icfg]"r"(idx_cfg), [cm1]"r"(-1),
          [aval]"r"(a_vals), [aidc]"r"(a_idcs), [aldc]"r"(a_len-1),
          
          [bval]"r"(b_vals), [bidc]"r"(b_idcs), [bldc]"r"(b_len-1),
          [rval]"r"(res_vals), [ridc]"r"(res_idcs)
        : "memory"
    );
    
    return res_len;
}



static __attribute__((always_inline)) uint32_t __sla_noblk_inl_c_sv16_sv16_add_scale(
    double*     a_vals,
    uint16_t *    a_idcs,
    uint32_t    a_len,
    double a_scale,
    double*     b_vals,
    uint16_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint16_t *    res_idcs
) {
    uint16_t* bse_res = res_idcs;
    uint16_t* a_pte = a_idcs + a_len;
    uint16_t* b_pte = b_idcs + b_len;
    uint16_t a_idx = *a_idcs;
    uint16_t b_idx = *b_idcs;
    // Both a and b not done
    while (a_idcs != a_pte && b_idcs != b_pte) {
        if (a_idx == b_idx) {
            *(res_idcs++) = a_idx;
            *(res_vals++) = a_scale * *(a_vals++) + *(b_vals++);
            a_idx = *(++a_idcs);
            b_idx = *(++b_idcs);
        }
        else if (a_idx < b_idx) {
            *(res_idcs++) = a_idx;
            *(res_vals++) = a_scale * *(a_vals++);
            a_idx = *(++a_idcs);
        }
        else {
            *(res_idcs++) = b_idx;
            *(res_vals++) = *(b_vals++);
            b_idx = *(++b_idcs);
        }
    }
    // b done, but not a: dump remainder of a
    while (a_idcs != a_pte) {
        *(res_idcs++) = *(a_idcs++);
        *(res_vals++) = a_scale * *(a_vals++);
    }
    // a done, but not b: dump remainder of b
    while (b_idcs != b_pte) {
        *(res_idcs++) = *(b_idcs++);
        *(res_vals++) = *(b_vals++);
    }
    // Both a and b done, return lengh
    return res_idcs - bse_res;
}

static __attribute__((always_inline)) uint32_t __sla_noblk_inl_opt_sv16_sv16_add_scale(
    double*     a_vals,
    uint16_t *    a_idcs,
    uint32_t    a_len,
    double a_scale,
    double*     b_vals,
    uint16_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint16_t *    res_idcs
) {
    uint16_t* bse_res = res_idcs;
    asm volatile (
        // PREAMBLE: preload first indices
        "lhu     t0, 0(%[aidc])          \n"
        "lhu     t1, 0(%[bidc])          \n"
        // if one done: skip both-not-done loop
        "beq        %[aidc], %[aipt], 14f   \n"
        "beq        %[bidc], %[bipt], 15f   \n"
        // BOTH NOT DONE REENTRY
    "1:  addi       %[ridc], %[ridc], 2\n"
        "addi       %[rval], %[rval], 8     \n"
        // jump to right single-side path or stay if equal
        "bltu       t0, t1, 2f              \n"
        "bgtu       t0, t1, 3f              \n"
        // INDICES EQUAL: write back index
        "sh     t0, -2(%[ridc])    \n"
        // advance a
        "lhu     t0, 2(%[aidc])     \n"
        "fld        ft0, 0(%[aval])         \n"
        "addi       %[aidc], %[aidc], 2\n"
        "addi       %[aval], %[aval], 8     \n"
        // advance b
        "lhu     t1, 2(%[bidc])     \n"
        "fld        ft1, 0(%[bval])         \n"
        "addi       %[bidc], %[bidc], 2\n"
        "addi       %[bval], %[bval], 8     \n"
        // write back res
        "fmadd.d    ft2, %[ascl], ft1, ft0  \n"
        "fsd        ft2, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto correct one-sided loop
        "beq        %[aidc], %[aipt], 15f   \n"
        "bne        %[bidc], %[bipt], 1b    \n"
        "j          4f                      \n"
        // B AHEAD OF A: write a value
    "2:  sh     t0, -2(%[ridc])    \n"
        "lhu     t0, 2(%[aidc])     \n"
        "fld        ft0, 0(%[aval])         \n"
        "addi       %[aidc], %[aidc], 2\n"
        "addi       %[aval], %[aval], 8     \n"
        "fmul.d     ft3, %[ascl], ft0       \n"
        "fsd        ft3, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], %[aipt], 15f   \n"
        "bne        %[bidc], %[bipt], 1b    \n"
        "j          4f                      \n"
        // A AHEAD OF B: write b value
    "3:  sh     t1, -2(%[ridc])   \n"
        "lhu     t1, 2(%[bidc])     \n"
        "fld        ft1, 0(%[bval])         \n"
        "addi       %[bidc], %[bidc], 2\n"
        "addi       %[bval], %[bval], 8     \n"
        "fsd        ft1, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], %[aipt], 15f   \n"
        "bne        %[bidc], %[bipt], 1b    \n"
        "j          4f                      \n"
        // B DONE, BUT NOT A: guard check whether a done
    "14: beq        %[aidc], %[aipt], 9f    \n"
        // dump remainder of a
    "4:  sh     t0, 0(%[ridc])          \n"
        "lhu     t0, 2(%[aidc])     \n"
        "fld        ft0, 0(%[aval])         \n"
        "addi       %[ridc], %[ridc], 2\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[aidc], %[aidc], 2\n"
        "addi       %[aval], %[aval], 8     \n"
        "fmul.d     ft3, %[ascl], ft0       \n"
        "fsd        ft3, -8(%[rval])        \n"
        "bne        %[aidc], %[aipt], 4b    \n"
        "j          9f                      \n"
        // A DONE, BUT NOT B: guard check whether b done
    "15: beq        %[bidc], %[bipt], 9f    \n"
        // dump remainder of b
    "5:  sh     t1, 0(%[ridc])          \n"
        "lhu     t1, 2(%[bidc])     \n"
        "fld        ft1, 0(%[bval])         \n"
        "addi       %[ridc], %[ridc], 2\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[bidc], %[bidc], 2\n"
        "addi       %[bval], %[bval], 8     \n"
        "fsd        ft1, -8(%[rval])        \n"
        "bne        %[bidc], %[bipt], 5b    \n"
        // GET OUT
    "9:"
        : [aval]"+&r"(a_vals), [aidc]"+&r"(a_idcs),
          [bval]"+&r"(b_vals), [bidc]"+&r"(b_idcs),
          [rval]"+&r"(res_vals), [ridc]"+&r"(res_idcs)
        : [aipt]"r"(a_idcs + a_len), [ascl]"r"(a_scale), [bipt]"r"(b_idcs + b_len)
        : "memory", "t0", "t1", "ft0", "ft1", "ft2"
    );
    return res_idcs - bse_res;
}

static __attribute__((always_inline)) uint32_t __sla_noblk_inl_ssr_sv16_sv16_add_scale(
    double*     a_vals,
    uint16_t *    a_idcs,
    uint32_t    a_len,
    double a_scale,
    double*     b_vals,
    uint16_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint16_t *    res_idcs
) {
    uint16_t* bse_res = res_idcs;
    
    asm volatile (
        // PREAMBLE: set up SSRs
        "li         t0, 8                   \n"
        __RT_SSSR_SCFGWI(t0, 31, __RT_SSSR_REG_STRIDE_0)
        "addi       t0, %[alen], -1         \n"
        __RT_SSSR_SCFGWI(t0, 0, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 0, __RT_SSSR_REG_RPTR_0)
        "addi       t0, %[blen], -1         \n"
        __RT_SSSR_SCFGWI(t0, 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_RPTR_0)
        // compute aipt (t2), bipt (t3)
        "slli       t2, %[alen], 1     \n"
        "add        t2, %[aidc], t2         \n"
        "slli       t3, %[blen], 1     \n"
        "add        t3, %[bidc], t3         \n"
        // preload first indices
        "lhu     t0, 0(%[aidc])          \n"
        "lhu     t1, 0(%[bidc])          \n"
        // if one done: skip both-not-done loop
        "beq        %[aidc], t2, 14f        \n"
        "beq        %[bidc], t3, 15f        \n"
        // BOTH NOT DONE REENTRY
    "1:  addi       %[ridc], %[ridc], 2\n"
        "addi       %[rval], %[rval], 8     \n"
        // jump to right single-side path or stay if equal
        "bltu       t0, t1, 2f              \n"
        "bgtu       t0, t1, 3f              \n"
        // INDICES EQUAL: write back index
        "sh     t0, -2(%[ridc])    \n"
        // advance a
        "lhu     t0, 2(%[aidc])     \n"
        "addi       %[aidc], %[aidc], 2\n"
        // advance b
        "lhu     t1, 2(%[bidc])     \n"
        "addi       %[bidc], %[bidc], 2\n"
        // write back res
        "fmadd.d    ft3, %[ascl], ft1, ft0  \n"
        "fsd        ft3, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto correct one-sided loop
        "beq        %[aidc], t2, 15f        \n"
        "bne        %[bidc], t3, 1b         \n"
        "j          4f                      \n"
        // B AHEAD OF A: write a value
    "2:  sh     t0, -2(%[ridc])    \n"
        "lhu     t0, 2(%[aidc])     \n"
        "addi       %[aidc], %[aidc], 2\n"
        "fmul.d     ft3, %[ascl], ft0       \n"
        "fsd        ft3, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], t2, 15f        \n"
        "bne        %[bidc], t3, 1b         \n"
        "j          4f                      \n"
        // A AHEAD OF B: write b value
    "3:  sh     t1, -2(%[ridc])    \n"
        "lhu     t1, 2(%[bidc])     \n"
        "addi       %[bidc], %[bidc], 2\n"
        "fsd        ft1, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], t2, 15f        \n"
        "bne        %[bidc], t3, 1b         \n"
        "j          4f                      \n"
        // B DONE, BUT NOT A: guard check whether a done
    "14: beq        %[aidc], t2, 9f         \n"
        // dump remainder of a
    "4:  sh     t0, 0(%[ridc])          \n"
        "lhu     t0, 2(%[aidc])     \n"
        "addi       %[ridc], %[ridc], 2\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[aidc], %[aidc], 2\n"
        "fmul.d     ft3, %[ascl], ft0       \n"
        "fsd        ft3, -8(%[rval])        \n"
        "bne        %[aidc], t2, 4b         \n"
        "j          9f                      \n"
        // A DONE, BUT NOT B: guard check whether b done
    "15: beq        %[bidc], t3, 9f         \n"
        // dump remainder of b
    "5:  sh     t1, 0(%[ridc])          \n"
        "lhu     t1, 2(%[bidc])     \n"
        "addi       %[ridc], %[ridc], 2\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[bidc], %[bidc], 2\n"
        "fsd        ft1, -8(%[rval])        \n"
        "bne        %[bidc], t3, 5b         \n"
        // GET OUT
    "9:"
        : [aval]"+&r"(a_vals), [aidc]"+&r"(a_idcs),
          [bval]"+&r"(b_vals), [bidc]"+&r"(b_idcs),
          [rval]"+&r"(res_vals), [ridc]"+&r"(res_idcs)
        : [alen]"r"(a_len), [ascl]"r"(a_scale), [blen]"r"(b_len)
        : "memory", "t0", "t1", "t2", "t3", "ft3"
    );
    
    return res_idcs - bse_res;
}

static __attribute__((always_inline)) uint32_t __sla_noblk_inl_sssr_sv16_sv16_add_scale(
    double*     a_vals,
    uint16_t *    a_idcs,
    uint32_t    a_len,
    double a_scale,
    double*     b_vals,
    uint16_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint16_t *    res_idcs
) {
    const uint32_t idx_cfg = __RT_SSSR_IDX_CFG(1, 0, __RT_SSSR_IDX_MERGE);
    uint32_t res_len;
    
    asm volatile (
        __RT_SSSR_SCFGWI(%[icfg], 31, __RT_SSSR_REG_IDX_CFG)
        __RT_SSSR_SCFGWI(%[aldc], 0, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 0, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[aidc], 0, __RT_SSSR_REG_RPTR_MST_TOSLV)
        __RT_SSSR_SCFGWI(%[bldc], 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[bidc], 1, __RT_SSSR_REG_RPTR_MST_TOSLV)
        __RT_SSSR_SCFGWI(%[cm1], 2, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[rval], 2, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[ridc], 2,__RT_SSSR_REG_WPTR_SLV)
        "frep.o    %[cm1], 0xa00 | 1, 1, 0  \n"
        "fmadd.d   ft2, %[ascl], ft1, ft0   \n"
        // Wait for FPU, read result length
        __RT_FPU_FENCE
        __RT_SSSR_SCFGRI(%[rlen], 2, __RT_SSSR_REG_IDX_ISECT)
        : [rlen]"+r"(res_len)
        : [icfg]"r"(idx_cfg), [cm1]"r"(-1),
          [aval]"r"(a_vals), [aidc]"r"(a_idcs), [aldc]"r"(a_len-1),
          [ascl]"r"(a_scale),
          [bval]"r"(b_vals), [bidc]"r"(b_idcs), [bldc]"r"(b_len-1),
          [rval]"r"(res_vals), [ridc]"r"(res_idcs)
        : "memory"
    );
    
    return res_len;
}


// ================================
//    sm16_sv16_innerp_d
// ================================



static __attribute__((always_inline)) void __sla_noblk_inl_c_sm16_sv16_innerp_d(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint16_t *    b_idcs,
    uint32_t    b_len,
    double *    res,
    uint32_t    res_stride,
    double *    res_init,
    uint32_t    res_init_stride
) {
    uint32_t rstart = a_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t rend = a_ptrs[r+1];
        *res = __sla_inl_c_sv16_sv16_dotp(
            a_vals + rstart, a_idcs + rstart, rend - rstart,
            b_vals, b_idcs, b_len,
            *res_init
        );
        res += res_stride;
        res_init += res_init_stride;
        rstart = rend;
    }
}


static __attribute__((always_inline)) void __sla_noblk_inl_opt_sm16_sv16_innerp_d(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint16_t *    b_idcs,
    uint32_t    b_len,
    double *    res,
    uint32_t    res_stride,
    double *    res_init,
    uint32_t    res_init_stride
) {
    uint32_t rstart = a_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t rend = a_ptrs[r+1];
        *res = __sla_inl_opt_sv16_sv16_dotp(
            a_vals + rstart, a_idcs + rstart, rend - rstart,
            b_vals, b_idcs, b_len,
            *res_init
        );
        res += res_stride;
        res_init += res_init_stride;
        rstart = rend;
    }
}


static __attribute__((always_inline)) void __sla_noblk_inl_ssr_sm16_sv16_innerp_d(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint16_t *    b_idcs,
    uint32_t    b_len,
    double *    res,
    uint32_t    res_stride,
    double *    res_init,
    uint32_t    res_init_stride
) {
    uint32_t rstart = a_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t rend = a_ptrs[r+1];
        *res = __sla_inl_ssr_sv16_sv16_dotp(
            a_vals + rstart, a_idcs + rstart, rend - rstart,
            b_vals, b_idcs, b_len,
            *res_init
        );
        res += res_stride;
        res_init += res_init_stride;
        rstart = rend;
    }
}


static __attribute__((always_inline)) void __sla_noblk_inl_sssr_sm16_sv16_innerp_d(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint16_t *    b_idcs,
    uint32_t    b_len,
    double *    res,
    uint32_t    res_stride,
    double *    res_init,
    uint32_t    res_init_stride
) {
    uint32_t rstart = a_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t rend = a_ptrs[r+1];
        *res = __sla_inl_sssr_sv16_sv16_dotp(
            a_vals + rstart, a_idcs + rstart, rend - rstart,
            b_vals, b_idcs, b_len,
            *res_init
        );
        res += res_stride;
        res_init += res_init_stride;
        rstart = rend;
    }
}


// ===========================
//    sm16_sm16_add
// ===========================



static __attribute__((always_inline)) void __sla_noblk_inl_c_sm16_sm16_add(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint16_t *    b_idcs,
    uint32_t *  b_ptrs,
    double *    c_vals,
    uint16_t *    c_idcs,
    uint32_t *  c_ptrs,
    uint32_t    c_rstart    // Usually zero
) {
    *(c_ptrs++) = c_rstart;
    uint32_t a_rstart = a_ptrs[0];
    uint32_t b_rstart = b_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t a_rend = a_ptrs[r+1];
        uint32_t b_rend = b_ptrs[r+1];
        uint32_t c_rlen = __sla_inl_c_sv16_sv16_add(
            a_vals + a_rstart, a_idcs + a_rstart, a_rend - a_rstart,
            b_vals + b_rstart, b_idcs + b_rstart, b_rend - b_rstart,
            c_vals, c_idcs
        );
        c_vals += c_rlen;
        c_idcs += c_rlen;
        c_rstart += c_rlen;
        *(c_ptrs++) = c_rstart;
        a_rstart = a_rend;
        b_rstart = b_rend;
    }
}


static __attribute__((always_inline)) void __sla_noblk_inl_opt_sm16_sm16_add(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint16_t *    b_idcs,
    uint32_t *  b_ptrs,
    double *    c_vals,
    uint16_t *    c_idcs,
    uint32_t *  c_ptrs,
    uint32_t    c_rstart    // Usually zero
) {
    *(c_ptrs++) = c_rstart;
    uint32_t a_rstart = a_ptrs[0];
    uint32_t b_rstart = b_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t a_rend = a_ptrs[r+1];
        uint32_t b_rend = b_ptrs[r+1];
        uint32_t c_rlen = __sla_inl_opt_sv16_sv16_add(
            a_vals + a_rstart, a_idcs + a_rstart, a_rend - a_rstart,
            b_vals + b_rstart, b_idcs + b_rstart, b_rend - b_rstart,
            c_vals, c_idcs
        );
        c_vals += c_rlen;
        c_idcs += c_rlen;
        c_rstart += c_rlen;
        *(c_ptrs++) = c_rstart;
        a_rstart = a_rend;
        b_rstart = b_rend;
    }
}


static __attribute__((always_inline)) void __sla_noblk_inl_ssr_sm16_sm16_add(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint16_t *    b_idcs,
    uint32_t *  b_ptrs,
    double *    c_vals,
    uint16_t *    c_idcs,
    uint32_t *  c_ptrs,
    uint32_t    c_rstart    // Usually zero
) {
    *(c_ptrs++) = c_rstart;
    uint32_t a_rstart = a_ptrs[0];
    uint32_t b_rstart = b_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t a_rend = a_ptrs[r+1];
        uint32_t b_rend = b_ptrs[r+1];
        uint32_t c_rlen = __sla_inl_ssr_sv16_sv16_add(
            a_vals + a_rstart, a_idcs + a_rstart, a_rend - a_rstart,
            b_vals + b_rstart, b_idcs + b_rstart, b_rend - b_rstart,
            c_vals, c_idcs
        );
        c_vals += c_rlen;
        c_idcs += c_rlen;
        c_rstart += c_rlen;
        *(c_ptrs++) = c_rstart;
        a_rstart = a_rend;
        b_rstart = b_rend;
    }
}


static __attribute__((always_inline)) void __sla_noblk_inl_sssr_sm16_sm16_add(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint16_t *    b_idcs,
    uint32_t *  b_ptrs,
    double *    c_vals,
    uint16_t *    c_idcs,
    uint32_t *  c_ptrs,
    uint32_t    c_rstart    // Usually zero
) {
    *(c_ptrs++) = c_rstart;
    uint32_t a_rstart = a_ptrs[0];
    uint32_t b_rstart = b_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t a_rend = a_ptrs[r+1];
        uint32_t b_rend = b_ptrs[r+1];
        uint32_t c_rlen = __sla_inl_sssr_sv16_sv16_add(
            a_vals + a_rstart, a_idcs + a_rstart, a_rend - a_rstart,
            b_vals + b_rstart, b_idcs + b_rstart, b_rend - b_rstart,
            c_vals, c_idcs
        );
        c_vals += c_rlen;
        c_idcs += c_rlen;
        c_rstart += c_rlen;
        *(c_ptrs++) = c_rstart;
        a_rstart = a_rend;
        b_rstart = b_rend;
    }
}



// ======================
//    sv32_dv_dotp
// ======================

static __attribute__((always_inline)) double __sla_noblk_inl_c_sv32_dv_dotp(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals,
    double      res_init
) {
    for (int i = 0; i < a_len; ++i) {
        res_init += a_vals[i] * b_vals[a_idcs[i]];
    }
    return res_init;
}

static __attribute__((always_inline)) double __sla_noblk_inl_opt_sv32_dv_dotp(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals,
    double      res_init
) {
    asm volatile (
        "lw t0, 0(%[aidc])          \n"
    "1:  lw t1, 4(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 4\n"
        "addi   %[aval], %[aval], 8     \n"
        "fld    ft0, -8(%[aval])        \n"
        SLA_INDIR_FMA(%[acc], 0, t0, ft0, %[bval], ft1)
        "beq    %[avpt], %[aval], 2f    \n"
        "lw t0, 4(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 4\n"
        "addi   %[aval], %[aval], 8     \n"
        "fld    ft0, -8(%[aval])        \n"
        SLA_INDIR_FMA(%[acc], 0, t1, ft0, %[bval], ft1)
        "bne    %[avpt], %[aval], 1b    \n 2:"
        : [acc]"+&f"(res_init), [aidc]"+&r"(a_idcs), [aval]"+&r"(a_vals)
        : [avpt]"r"(a_vals + a_len), [bval]"r"(b_vals)
        : "memory", "t0", "t1", "ft0", "ft1"
    );
    return res_init;
}

static __attribute__((always_inline)) double __sla_noblk_inl_ssr_sv32_dv_dotp(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals,
    double      res_init
) {
    
    asm volatile (
        __RT_SSSR_SCFGWI(%[c8], 1, __RT_SSSR_REG_STRIDE_0)
        __RT_SSSR_SCFGWI(%[aldc], 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 1, __RT_SSSR_REG_RPTR_0)
        "lw t0, 0(%[aidc])          \n"
    "1:  lw t1, 4(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 4\n"
        SLA_INDIR_FMA(%[acc], 0, t0, ft1, %[bval], ft3)
        "beq    %[aipt], %[aidc], 2f    \n"
        "lw t0, 4(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 4\n"
        SLA_INDIR_FMA(%[acc], 0, t1, ft1, %[bval], ft3)
        "bne    %[aipt], %[aidc], 1b    \n 2:"
        : [acc]"+&f"(res_init), [aidc]"+&r"(a_idcs), [aval]"+&r"(a_vals)
        : [aldc]"r"(a_len - 1), [aipt]"r"(a_idcs + a_len), [bval]"r"(b_vals), [c8]"r"(8)
        : "memory", "t0", "t1", "ft3"
    );
    
    return res_init;
}

static __attribute__((always_inline)) double __sla_noblk_inl_issr_sv32_dv_dotp(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals,
    double      res_init
) {
    if (a_len == 0) return res_init;
    
    asm volatile (
        "fcvt.d.w   ft3, zero               \n"
        __RT_SSSR_SCFGWI(%[bstr], 0, __RT_SSSR_REG_STRIDE_0)
        __RT_SSSR_SCFGWI(%[icfg], 1, __RT_SSSR_REG_IDX_CFG)
        __RT_SSSR_SCFGWI(%[aldc], 31, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[aidc], 1, __RT_SSSR_REG_RPTR_INDIR)
        __RT_SSSR_SCFGWI(%[aval], 0, __RT_SSSR_REG_RPTR_0)
        // Use 4 reduction registers
        "frep.i     %[sldc], 1, 2, 0b0001   \n"
        "fmv.d      ft4, ft3                \n"
        "frep.o     %[aldc], 1, 3, 0b1001   \n"
        "fmadd.d    ft3, ft1, ft0, ft3      \n"
        SLA_REDUCE_FT3_4(%[acc])
        : [acc]"+&f"(res_init)
        : [aval]"r"(a_vals), [aidc]"r"(a_idcs), [aldc]"r"(a_len-1),
          [bval]"r"(b_vals), [icfg]"r"(2), [bstr]"r"(8), [sldc]"r"(2)
        : "memory", "ft3", "ft4", "ft5", "ft6", "ft7", "fs0"
    );
    
    return res_init;
}

// ======================
//    sv32_dv_accum
// ======================

// Results will be accumulated onto b_vals.
// If the trget result is *not* b_vals, b_vals must be copied beforehand!

static __attribute__((always_inline)) void __sla_noblk_inl_c_sv32_dv_accum(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals
) {
    for (int i = 0; i < a_len; ++i) {
        double* b_val = b_vals + a_idcs[i];
        *b_val = a_vals[i] + *b_val;
    }
}

static __attribute__((always_inline)) void __sla_noblk_inl_opt_sv32_dv_accum(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals
) {
    asm volatile (
        "lw t0, 0(%[aidc])          \n"
    "1:  lw t1, 4(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 4\n"
        "addi   %[aval], %[aval], 8     \n"
        "fld    ft0, -8(%[aval])        \n"
        SLA_INDIR_FADD(ft2, 0, t0, ft0, %[bval], ft1)
        "fsd     ft2, 0(t0)             \n"
        "beq    %[avpt], %[aval], 2f    \n"
        "lw t0, 4(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 4\n"
        "addi   %[aval], %[aval], 8     \n"
        "fld    ft0, -8(%[aval])        \n"
        SLA_INDIR_FADD(ft2, 0, t1, ft0, %[bval], ft1)
        "fsd     ft2, 0(t1)             \n"
        "bne    %[avpt], %[aval], 1b    \n 2:"
        : [aidc]"+&r"(a_idcs), [aval]"+&r"(a_vals)
        : [avpt]"r"(a_vals + a_len), [bval]"r"(b_vals)
        : "memory", "t0", "t1", "ft0", "ft1", "ft2"
    );
}

static __attribute__((always_inline)) void __sla_noblk_inl_ssr_sv32_dv_accum(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals
) {
    
    asm volatile (
        __RT_SSSR_SCFGWI(%[c8], 1, __RT_SSSR_REG_STRIDE_0)
        __RT_SSSR_SCFGWI(%[aldc], 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 1, __RT_SSSR_REG_RPTR_0)
        "lw t0, 0(%[aidc])          \n"
    "1:  lw t1, 4(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 4\n"
        SLA_INDIR_FADD(ft4, 0, t0, ft1, %[bval], ft3)
        "fsd     ft4, 0(t0)             \n"
        "beq    %[aipt], %[aidc], 2f    \n"
        "lw t0, 4(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 4\n"
        SLA_INDIR_FADD(ft4, 0, t1, ft1, %[bval], ft3)
        "fsd     ft4, 0(t1)             \n"
        "bne    %[aipt], %[aidc], 1b    \n 2:"
        : [aidc]"+&r"(a_idcs), [aval]"+&r"(a_vals)
        : [aldc]"r"(a_len - 1), [aipt]"r"(a_idcs + a_len), [bval]"r"(b_vals), [c8]"r"(8)
        : "memory", "t0", "t1", "ft3", "ft4"
    );
    
}

static __attribute__((always_inline)) void __sla_noblk_inl_issr_sv32_dv_accum(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals
) {
    if (a_len == 0) return;
    
    asm volatile (
        __RT_SSSR_SCFGWI(%[bstr], 2, __RT_SSSR_REG_STRIDE_0)
        __RT_SSSR_SCFGWI(%[icfg], 31, __RT_SSSR_REG_IDX_CFG)
        __RT_SSSR_SCFGWI(%[aldc], 31, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[aidc], 1, __RT_SSSR_REG_RPTR_INDIR)
        __RT_SSSR_SCFGWI(%[bval], 0, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[aidc], 0, __RT_SSSR_REG_WPTR_INDIR)
        __RT_SSSR_SCFGWI(%[aval], 2, __RT_SSSR_REG_RPTR_0)
        "frep.o     %[aldc], 1, 1, 0    \n"
        "fadd.d     ft0, ft1, ft2       \n"
        ::[aval]"r"(a_vals), [aidc]"r"(a_idcs), [aldc]"r"(a_len-1),
          [bval]"r"(b_vals), [icfg]"r"(2), [bstr]"r"(8), [sldc]"r"(2)
        : "memory"
    );
    
}

// ==========================
//    sm32_dv_innerp_d
// ==========================

static __attribute__((always_inline)) void __sla_noblk_inl_c_sm32_dv_innerp_d(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_shift,
    double *    res,
    uint32_t    res_stride
) {
    for (int r = 0; r < a_rows; ++r) {
        double acc = 0.0;
        for (int e = a_ptrs[r]; e < a_ptrs[r+1]; ++e) {
            acc += a_vals[e]*b_vals[a_idcs[e] << b_shift];
        }
        *res = acc;
        res += res_stride;
    }
}

static __attribute__((always_inline)) void __sla_noblk_inl_opt_sm32_dv_innerp_d(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_shift,
    double *    res,
    uint32_t    res_stride
) {
    if (a_rows == 0) return;
    asm volatile (
        // Make copies of result and base address, Preload first row pointer
        "lw     t3, 0(%[aptr])      \n"
        "addi   %[aptr], %[aptr], 4 \n"
        "lw     t2, 0(%[aptr])      \n"
        "slli   t4, t3, 0x3         \n"
        "slli   t1, t3, 2      \n"
        "add    t4, t4, %[aval]     \n"
        "add    t1, t1, %[aidc]     \n"
        "fmv.d  ft3, %[f0]          \n"
        "ble    t2, t3, 2f          \n"
        "j      3f                  \n"
        // Outer loop over rows (previous result store here)
    "0:  lw     t2, 4(%[aptr])      \n"
        "addi   %[aptr], %[aptr], 4 \n"
        "fsd    ft3, 0 (%[res])     \n"
        "add    %[res], %[res], %[rstr] \n"
        "fmv.d  ft3, %[f0]          \n"
        "ble    t2, t3, 2f          \n"
        // Inner loop setup: skipped on empty row
    "3:  lw t5, 0(t1)           \n"
        "mv     t3, t2              \n"
        "slli   t2, t2, 0x3         \n"
        "add    t2,  t2, %[aval]    \n"
        // Inner loop over elements in row
    "1:  addi   t1, t1, 4      \n"
        "lw t0, 0(t1)           \n"
        "addi   t4, t4, 8           \n"
        "fld    ft0, -8(t4)         \n"
        SLA_INDIR_REG_FMA(ft3, 0, t5, ft0, %[bval], ft1, %[bshf])
        "beq    t2, t4, 2f          \n"
        "addi   t1, t1, 4      \n"
        "lw t5, 0(t1)           \n"
        "addi   t4, t4, 8           \n"
        "fld    ft0, -8(t4)         \n"
        SLA_INDIR_REG_FMA(ft3, 0, t0, ft0, %[bval], ft1, %[bshf])
        "bne    t2, t4, 1b          \n"
        // Iterate row or store final value
    "2:  bne    %[aptr], %[apte], 0b\n"
        "fsd    ft3, 0 (%[res])     \n"
        : [res]"+&r"(res), [aptr]"+&r"(a_ptrs)
        : [apte]"r"(a_ptrs+a_rows), [aval]"r"(a_vals), [aidc]"r"(a_idcs), [bval]"r"(b_vals),
          [f0]"f"(0.0), [rstr]"r"(res_stride << 3), [bshf]"r"(b_shift + 3)
        : "memory", "t0", "t1", "t2", "t3", "t4", "t5", "ft0", "ft1", "ft3"
    );
}

static __attribute__((always_inline)) void __sla_noblk_inl_ssr_sm32_dv_innerp_d(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_shift,
    double *    res,
    uint32_t    res_stride
) {
    if (a_rows == 0) return;
    uint32_t a_ptrs0 = a_ptrs[0];
    uint32_t * a_ptrsl = a_ptrs + a_rows;
    uint32_t len = *a_ptrsl - a_ptrs0 - 1;
    
    asm volatile (
        // If no elements in rows: skip SSR setup
        "beqz   %[len], 55f         \n"
        // Set up SSR 0
        "li     t0, 8               \n"
        __RT_SSSR_SCFGWI(t0, 1, __RT_SSSR_REG_STRIDE_0)
        __RT_SSSR_SCFGWI(%[len], 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 1, __RT_SSSR_REG_RPTR_0)
        // Make copies of result and base address, Preload first row pointer
    "55: lw     t3, 0(%[aptr])      \n"
        "addi   %[aptr], %[aptr], 4 \n"
        "lw     t2, 0(%[aptr])      \n"
        "slli   t1, t3, 2      \n"
        "add    t1, t1, %[aidc]     \n"
        "fmv.d  ft3, %[f0]          \n"
        // Enable SSRs
        "ble    t2, t3, 2f          \n"
        "j      3f                  \n"
        // Outer loop over rows (previous result store here)
    "0:  lw     t2, 4(%[aptr])      \n"
        "addi   %[aptr], %[aptr], 4 \n"
        "fsd    ft3, 0 (%[res])     \n"
        "add    %[res], %[res], %[rstr] \n"
        "fmv.d  ft3, %[f0]          \n"
        "ble    t2, t3, 2f          \n"
        // Inner loop setup: skipped on empty row
    "3:  lw t5, 0(t1)           \n"
        "mv     t3, t2              \n"
        "lw t0, 4(t1)      \n"
        "slli   t2, t2, 2      \n"
        "add    t2,  t2, %[aidc]    \n"
    "1:  addi   t1, t1, 4      \n"
        "lw t6, 4(t1)      \n"
        SLA_INDIR_REG_FMA(ft3, 0, t5, ft1, %[bval], ft4, %[bshf])
        "beq    t2, t1, 2f          \n"
        "addi   t1, t1, 4      \n"
        "lw t5, 4(t1)      \n"
        SLA_INDIR_REG_FMA(ft3, 0, t0, ft1, %[bval], ft4, %[bshf])
        "beq    t2, t1, 2f          \n"
        "addi   t1, t1, 4      \n"
        "lw t0, 4(t1)      \n"
        SLA_INDIR_REG_FMA(ft3, 0, t6, ft1, %[bval], ft4, %[bshf])
        "bne    t2, t1, 1b          \n"
        // Iterate row or store final value
    "2:  bne    %[aptr], %[aptl], 0b\n"
        "fsd    ft3, 0 (%[res])     \n"
        : [res]"+&r"(res), [aptr]"+&r"(a_ptrs)
        : [aptl]"r"(a_ptrsl), [aval]"r"(a_vals+a_ptrs0), [aidc]"r"(a_idcs), [bval]"r"(b_vals),
          [f0]"f"(0.0), [len]"r"(len), [rstr]"r"(res_stride << 3), [bshf]"r"(b_shift + 3)
        : "memory", "t0", "t1", "t2", "t3", "t5", "t6", "ft3", "ft4"
    );
    
}

static __attribute__((always_inline)) void __sla_noblk_inl_issr_sm32_dv_innerp_d(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_shift,
    double *    res,
    uint32_t    res_stride
) {
    const uint32_t* rlst = a_ptrs + a_rows;
    __rt_sssr_cfg_write(__RT_SSSR_IDX_CFG(2,b_shift,0), 1, __RT_SSSR_REG_IDX_CFG);
    
    asm volatile (
        // Load base row pointer
        "lw         t4, 0(%[rptr])      \n"
        // Handle empty cases
        "lw         t6, 0(%[rlst])      \n"
        "beq        %[rptr], %[rlst], 10f \n"   // No rows: exit
        "beq        t4, t6, 55f         \n"     // No nonzeroes: go through motions to write zeros without SSR setup
        // SSR setup
        "sub        t6, t6, t4          \n"
        "addi       t6, t6, -1          \n"     // prestore nnz-1
        __RT_SSSR_SCFGWI(t6, 31, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_IDX_BASE)
        "li         t6, 8               \n"     // prestore 8
        __RT_SSSR_SCFGWI(t6, 0, __RT_SSSR_REG_STRIDE_0)
        "slli       t6, t4, 1           \n"
        "add        t6, %[aidc], t6     \n"     // offset indices to first row
        __RT_SSSR_SCFGWI(t6, 1, __RT_SSSR_REG_RPTR_INDIR)
        "slli       t6, t4, 3           \n"
        "add        t6, %[aval], t6     \n"     // Offset values to first row
        __RT_SSSR_SCFGWI(t6, 0, __RT_SSSR_REG_RPTR_0)
        // Prepare first iteration: load row end pointer, initialize ft3
    "55: lw         t5, 4(%[rptr])      \n"
        "fmv.d      ft3, %[f0]          \n"
        "j          11f                 \n"
        // Row loop reentry: iterate result
    "9:  add        %[res], %[res], %[rstr]\n"
        // Row loop start
    "11: addi       %[rptr], %[rptr], 4 \n"
        "ble        t5, t4, 0f          \n"     // a_ptrs[r+1] == a_ptrs[r] --> empty
        "sub        t6, t5, t4          \n"
        "mv         t4, t5              \n"
        "lw         t5, 4(%[rptr])      \n"
        "fmadd.d    ft4, ft1, ft0, %[f0]\n"
        "beq        t6, %[c1], 1f       \n"     // a_ptrs[r+1] == a_ptrs[r] + 1 --> 1 elem
        "beq        t6, %[c2], 2f       \n"     // a_ptrs[r+1] == a_ptrs[r] + 1 --> 2 elems
        "beq        t6, %[c3], 3f       \n"     // a_ptrs[r+1] == a_ptrs[r] + 1 --> 3 elems

        // Computes on ft3..ft6 (4 regs)
        "fmadd.d    ft5, ft1, ft0, %[f0]\n"
        "fmadd.d    ft6, ft1, ft0, %[f0]\n"
        "addi       t6, t6, -4          \n"
        "frep.o     t6, 1, 3, 0b1001    \n"
        "fmadd.d    ft3, ft1, ft0, ft3  \n"
        SLA_REDUCE_FT3_4(ft4)

        "fmv.d      ft3, %[f0]          \n"     // Reset reg here to relax reduction dependency
        "fsd        ft4, 0 (%[res])     \n"
        "bne        %[rptr], %[rlst], 9b\n"
        "j          10f                 \n"
        // For <4 elements, reduction not worth the overhead
    "3:  fmadd.d    ft4, ft1, ft0, ft4  \n"
    "2:  fmadd.d    ft4, ft1, ft0, ft4  \n"
    "1:  fsd        ft4, 0 (%[res])     \n"
        "bne        %[rptr], %[rlst], 9b\n"
        "j          10f                 \n"
    "0:  mv         t4, t5              \n"
        "lw         t5, 4(%[rptr])      \n"
        "fsd        %[f0], 0 (%[res])   \n"
        "bne        %[rptr], %[rlst], 9b\n"
        "j          10f                 \n"

    "10:"
        :   [rptr]"+&r"(a_ptrs), [res]"+&r"(res), [rlst]"+&r"(rlst)
        :   [c1]"r"(1), [c2]"r"(2), [c3]"r"(3), [c4]"r"(4), [c5]"r"(5),
            [aval]"r"(a_vals), [aidc]"r"(a_idcs), [bval]"r"(b_vals),
            [f0]"f"(0.0), [rstr]"r"(res_stride << 3)
        :   "memory", "t4", "t5", "t6",
            "ft3", "ft4", "ft5", "ft6", "ft7", "fs0"
    );
    
}

// ==========================
//    sm32_dm_innerp_d
// ==========================


static __attribute__((always_inline)) void __sla_noblk_inl_c_sm32_dmp2_innerp_d(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_maj_stride,   // e.g. CSR x DR -> DR: 1
    uint32_t    b_min_shift,    // e.g. CSR x DR -> DR: log2_cols_b
    double *    res,            // e.g. CSR x DR -> DR: a_rows X 2^b_min_shift
    uint32_t    res_maj_stride, // e.g. CSR x DR -> DR: 1
    uint32_t    res_min_stride, // e.g. CSR x DR -> DR: 1 << log2_cols_b
    uint32_t    res_maj_len     // e.g. CSR x DR -> DR: 1 << log2_cols_b
) {
    for (int i = 0; i < res_maj_len; ++i) {
        // Internal shiftable CsrMV loop
        __sla_inl_c_sm32_dv_innerp_d(
           a_vals, a_idcs, a_ptrs, a_rows,
           b_vals, b_min_shift,
           res, res_min_stride
        );
        // Advance result and dense column
        b_vals += b_maj_stride;
        res += res_maj_stride;
    }
}


static __attribute__((always_inline)) void __sla_noblk_inl_opt_sm32_dmp2_innerp_d(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_maj_stride,   // e.g. CSR x DR -> DR: 1
    uint32_t    b_min_shift,    // e.g. CSR x DR -> DR: log2_cols_b
    double *    res,            // e.g. CSR x DR -> DR: a_rows X 2^b_min_shift
    uint32_t    res_maj_stride, // e.g. CSR x DR -> DR: 1
    uint32_t    res_min_stride, // e.g. CSR x DR -> DR: 1 << log2_cols_b
    uint32_t    res_maj_len     // e.g. CSR x DR -> DR: 1 << log2_cols_b
) {
    for (int i = 0; i < res_maj_len; ++i) {
        // Internal shiftable CsrMV loop
        __sla_inl_opt_sm32_dv_innerp_d(
           a_vals, a_idcs, a_ptrs, a_rows,
           b_vals, b_min_shift,
           res, res_min_stride
        );
        // Advance result and dense column
        b_vals += b_maj_stride;
        res += res_maj_stride;
    }
}


static __attribute__((always_inline)) void __sla_noblk_inl_ssr_sm32_dmp2_innerp_d(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_maj_stride,   // e.g. CSR x DR -> DR: 1
    uint32_t    b_min_shift,    // e.g. CSR x DR -> DR: log2_cols_b
    double *    res,            // e.g. CSR x DR -> DR: a_rows X 2^b_min_shift
    uint32_t    res_maj_stride, // e.g. CSR x DR -> DR: 1
    uint32_t    res_min_stride, // e.g. CSR x DR -> DR: 1 << log2_cols_b
    uint32_t    res_maj_len     // e.g. CSR x DR -> DR: 1 << log2_cols_b
) {
    for (int i = 0; i < res_maj_len; ++i) {
        // Internal shiftable CsrMV loop
        __sla_inl_ssr_sm32_dv_innerp_d(
           a_vals, a_idcs, a_ptrs, a_rows,
           b_vals, b_min_shift,
           res, res_min_stride
        );
        // Advance result and dense column
        b_vals += b_maj_stride;
        res += res_maj_stride;
    }
}


static __attribute__((always_inline)) void __sla_noblk_inl_issr_sm32_dmp2_innerp_d(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_maj_stride,   // e.g. CSR x DR -> DR: 1
    uint32_t    b_min_shift,    // e.g. CSR x DR -> DR: log2_cols_b
    double *    res,            // e.g. CSR x DR -> DR: a_rows X 2^b_min_shift
    uint32_t    res_maj_stride, // e.g. CSR x DR -> DR: 1
    uint32_t    res_min_stride, // e.g. CSR x DR -> DR: 1 << log2_cols_b
    uint32_t    res_maj_len     // e.g. CSR x DR -> DR: 1 << log2_cols_b
) {
    for (int i = 0; i < res_maj_len; ++i) {
        // Internal shiftable CsrMV loop
        __sla_inl_issr_sm32_dv_innerp_d(
           a_vals, a_idcs, a_ptrs, a_rows,
           b_vals, b_min_shift,
           res, res_min_stride
        );
        // Advance result and dense column
        b_vals += b_maj_stride;
        res += res_maj_stride;
    }
}


// ============================
//    sv32_sv32_dotp
// ============================

static __attribute__((always_inline)) double __sla_noblk_inl_c_sv32_sv32_dotp(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t    a_len,
    double*     b_vals,
    uint32_t   *  b_idcs,
    uint32_t    b_len,
    double      res_init
) {
    uint32_t* bse_a = a_idcs;
    uint32_t* bse_b = b_idcs;
    uint32_t* a_pte = a_idcs + a_len;
    uint32_t* b_pte = b_idcs + b_len;
    double acc = res_init;
    uint32_t a_idx = *a_idcs;
    uint32_t b_idx = *b_idcs;
    while (1) {
        if (a_idx == b_idx) {
            double arga = a_vals[a_idcs - bse_a];
            double argb = b_vals[b_idcs - bse_b];
            acc += arga * argb;
            ++a_idcs;
            ++b_idcs;
            if (a_idcs == a_pte || b_idcs == b_pte) return acc;
            a_idx = *a_idcs;
            b_idx = *b_idcs;
        }
        while (a_idx > b_idx) {
            ++b_idcs;
            if (b_idcs >= b_pte) return acc;
            b_idx = *b_idcs;
        }
        while (a_idx < b_idx) {
            ++a_idcs;
            if (a_idcs >= a_pte) return acc;
            a_idx = *a_idcs;
        }
    }
}

static __attribute__((always_inline)) double __sla_noblk_inl_opt_sv32_sv32_dotp(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t    a_len,
    double*     b_vals,
    uint32_t   *  b_idcs,
    uint32_t    b_len,
    double      res_init
) {
    if (a_len == 0 || b_len == 0) return res_init;
    asm volatile (
        // Preload first indices
        "lw     t0, 0(%[aidc])          \n" // t0: *a_idcs
        "lw     t1, 0(%[bidc])          \n" // t1: *b_idcs
        // Jump to skip block if not match
        "bgtu       t0, t1, 2f              \n"
        "bltu       t0, t1, 3f              \n"
        // MATCH: Load new idx, load value of a to ft0 using tmp t5
    "1:  lw     t0, 4(%[aidc])     \n"
        "sub        t5, %[aidc], %[aibs]    \n"
        "slli       t5, t5, 1        \n"
        "add        t5,  %[aval], t5        \n"
        "fld        ft0, 0(t5)              \n"
        // Load new idx, load value of b to ft1 using tmp t5
        "sub        t5, %[bidc], %[bibs]    \n"
        "slli       t5, t5, 1        \n"
        "lw     t1, 4(%[bidc])     \n" // Moved here to avoid load stalls
        "add        t5,  %[bval], t5        \n"
        "fld        ft1, 0(t5)              \n"
        // Increment indices and MAC
        "addi       %[aidc], %[aidc], 4\n"
        "addi       %[bidc], %[bidc], 4\n"
        "fmadd.d    %[acc], ft0, ft1, %[acc]\n"
        // Check if either index stream over (can then be rearranged below)
        "bgeu       %[aidc], %[aipt], 9f    \n"
        "bgeu       %[bidc], %[bipt], 9f    \n"
        // Branch to skip loop unless another match (assumed less likely)
        "bgtu       t0, t1, 2f              \n"
        "bltu       t0, t1, 3f              \n"
        "j          1b                      \n"
        // Advance b while a_idx > b_idx
    "2: lw      t1, 4(%[bidc])     \n" // Never speculative as checked in block 1
        "addi       %[bidc], %[bidc], 4\n"
        "beq        %[bidc], %[bipt], 9f    \n"
        "bgtu       t0, t1, 2b              \n"
        "beq        t0, t1, 1b              \n" // Jump to block 1 if match
        // Advance a while a_idx < b_idx
    "3: lw      t0, 4(%[aidc])     \n" // Never speculative as checked in block 1
        "addi       %[aidc], %[aidc], 4\n"
        "beq        %[aidc], %[aipt], 9f    \n"
        "bltu       t0, t1, 3b              \n"
        "beq        t0, t1, 1b              \n" // Jump to block 1 if match
        "j          2b                      \n" // Jump back to block 2
        // Get out
    "9:"
        : [acc]"+&f"(res_init),
          [aidc]"+&r"(a_idcs), [bidc]"+&r"(b_idcs),
          [aibs]"+&r"(a_idcs), [bibs]"+&r"(b_idcs)
        : [aval]"r"(a_vals), [aipt]"r"(a_idcs + a_len),
          [bval]"r"(b_vals), [bipt]"r"(b_idcs + b_len)
        : "memory", "t0", "t1", "t2", "t3", "t4", "t5",
          "ft0", "ft1"
    );
    return res_init;
}

static __attribute__((always_inline)) double __sla_noblk_inl_ssr_sv32_sv32_dotp(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t    a_len,
    double*     b_vals,
    uint32_t   *  b_idcs,
    uint32_t    b_len,
    double      res_init
) {
    return __sla_inl_opt_sv32_sv32_dotp(
        a_vals, a_idcs, a_len,
        b_vals, b_idcs, b_len,
        res_init
    );
}

static __attribute__((always_inline)) double __sla_noblk_inl_sssr_sv32_sv32_dotp(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals,
    uint32_t *    b_idcs,
    uint32_t    b_len,
    double      res_init
) {
    if (a_len == 0 || b_len == 0) return res_init;
    const uint32_t idx_cfg = __RT_SSSR_IDX_CFG(2, 0, __RT_SSSR_IDX_NOMERGE);
    
    asm volatile (
        "fcvt.d.w   ft3, zero                       \n"
        __RT_SSSR_SCFGWI(%[icfg], 31, __RT_SSSR_REG_IDX_CFG)
        __RT_SSSR_SCFGWI(%[aldc], 0, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 0, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[aidc], 0, __RT_SSSR_REG_RPTR_MST_NOSLV)
        __RT_SSSR_SCFGWI(%[bldc], 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[bidc], 1, __RT_SSSR_REG_RPTR_MST_NOSLV)
        // Use 4 reduction registers
        "frep.i     %[sldc], 1, 2, 0b0001    \n"
        "fmv.d      ft4, ft3                        \n"
        "frep.o     %[cm1], 0xa00 | 1, 4, 0b1001    \n"
        "fmadd.d    ft3, ft1, ft0, ft3              \n"
        SLA_REDUCE_FT3_4(%[acc])
        : [acc]"+&f"(res_init)
        : [icfg]"r"(idx_cfg), [cm1]"r"(-1), [sldc]"r"(2),
          [aval]"r"(a_vals), [aidc]"r"(a_idcs), [aldc]"r"(a_len-1),
          [bval]"r"(b_vals), [bidc]"r"(b_idcs), [bldc]"r"(b_len-1)
        : "memory", "ft3", "ft4", "ft5", "ft6", "ft7", "fs0"
    );
    
    return res_init;
}

// ===========================
//    sv32_sv32_add
// ===========================



static __attribute__((always_inline)) uint32_t __sla_noblk_inl_c_sv32_sv32_add(
    double*     a_vals,
    uint32_t *    a_idcs,
    uint32_t    a_len,
    
    double*     b_vals,
    uint32_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint32_t *    res_idcs
) {
    uint32_t* bse_res = res_idcs;
    uint32_t* a_pte = a_idcs + a_len;
    uint32_t* b_pte = b_idcs + b_len;
    uint32_t a_idx = *a_idcs;
    uint32_t b_idx = *b_idcs;
    // Both a and b not done
    while (a_idcs != a_pte && b_idcs != b_pte) {
        if (a_idx == b_idx) {
            *(res_idcs++) = a_idx;
            *(res_vals++) = *(a_vals++) + *(b_vals++);
            a_idx = *(++a_idcs);
            b_idx = *(++b_idcs);
        }
        else if (a_idx < b_idx) {
            *(res_idcs++) = a_idx;
            *(res_vals++) = *(a_vals++);
            a_idx = *(++a_idcs);
        }
        else {
            *(res_idcs++) = b_idx;
            *(res_vals++) = *(b_vals++);
            b_idx = *(++b_idcs);
        }
    }
    // b done, but not a: dump remainder of a
    while (a_idcs != a_pte) {
        *(res_idcs++) = *(a_idcs++);
        *(res_vals++) = *(a_vals++);
    }
    // a done, but not b: dump remainder of b
    while (b_idcs != b_pte) {
        *(res_idcs++) = *(b_idcs++);
        *(res_vals++) = *(b_vals++);
    }
    // Both a and b done, return lengh
    return res_idcs - bse_res;
}

static __attribute__((always_inline)) uint32_t __sla_noblk_inl_opt_sv32_sv32_add(
    double*     a_vals,
    uint32_t *    a_idcs,
    uint32_t    a_len,
    
    double*     b_vals,
    uint32_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint32_t *    res_idcs
) {
    uint32_t* bse_res = res_idcs;
    asm volatile (
        // PREAMBLE: preload first indices
        "lw     t0, 0(%[aidc])          \n"
        "lw     t1, 0(%[bidc])          \n"
        // if one done: skip both-not-done loop
        "beq        %[aidc], %[aipt], 14f   \n"
        "beq        %[bidc], %[bipt], 15f   \n"
        // BOTH NOT DONE REENTRY
    "1:  addi       %[ridc], %[ridc], 4\n"
        "addi       %[rval], %[rval], 8     \n"
        // jump to right single-side path or stay if equal
        "bltu       t0, t1, 2f              \n"
        "bgtu       t0, t1, 3f              \n"
        // INDICES EQUAL: write back index
        "sw     t0, -4(%[ridc])    \n"
        // advance a
        "lw     t0, 4(%[aidc])     \n"
        "fld        ft0, 0(%[aval])         \n"
        "addi       %[aidc], %[aidc], 4\n"
        "addi       %[aval], %[aval], 8     \n"
        // advance b
        "lw     t1, 4(%[bidc])     \n"
        "fld        ft1, 0(%[bval])         \n"
        "addi       %[bidc], %[bidc], 4\n"
        "addi       %[bval], %[bval], 8     \n"
        // write back res
        "fadd.d     ft2, ft0, ft1           \n"
        "fsd        ft2, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto correct one-sided loop
        "beq        %[aidc], %[aipt], 15f   \n"
        "bne        %[bidc], %[bipt], 1b    \n"
        "j          4f                      \n"
        // B AHEAD OF A: write a value
    "2:  sw     t0, -4(%[ridc])    \n"
        "lw     t0, 4(%[aidc])     \n"
        "fld        ft0, 0(%[aval])         \n"
        "addi       %[aidc], %[aidc], 4\n"
        "addi       %[aval], %[aval], 8     \n"
        "fsd        ft0, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], %[aipt], 15f   \n"
        "bne        %[bidc], %[bipt], 1b    \n"
        "j          4f                      \n"
        // A AHEAD OF B: write b value
    "3:  sw     t1, -4(%[ridc])   \n"
        "lw     t1, 4(%[bidc])     \n"
        "fld        ft1, 0(%[bval])         \n"
        "addi       %[bidc], %[bidc], 4\n"
        "addi       %[bval], %[bval], 8     \n"
        "fsd        ft1, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], %[aipt], 15f   \n"
        "bne        %[bidc], %[bipt], 1b    \n"
        "j          4f                      \n"
        // B DONE, BUT NOT A: guard check whether a done
    "14: beq        %[aidc], %[aipt], 9f    \n"
        // dump remainder of a
    "4:  sw     t0, 0(%[ridc])          \n"
        "lw     t0, 4(%[aidc])     \n"
        "fld        ft0, 0(%[aval])         \n"
        "addi       %[ridc], %[ridc], 4\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[aidc], %[aidc], 4\n"
        "addi       %[aval], %[aval], 8     \n"
        "fsd        ft0, -8(%[rval])        \n"
        "bne        %[aidc], %[aipt], 4b    \n"
        "j          9f                      \n"
        // A DONE, BUT NOT B: guard check whether b done
    "15: beq        %[bidc], %[bipt], 9f    \n"
        // dump remainder of b
    "5:  sw     t1, 0(%[ridc])          \n"
        "lw     t1, 4(%[bidc])     \n"
        "fld        ft1, 0(%[bval])         \n"
        "addi       %[ridc], %[ridc], 4\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[bidc], %[bidc], 4\n"
        "addi       %[bval], %[bval], 8     \n"
        "fsd        ft1, -8(%[rval])        \n"
        "bne        %[bidc], %[bipt], 5b    \n"
        // GET OUT
    "9:"
        : [aval]"+&r"(a_vals), [aidc]"+&r"(a_idcs),
          [bval]"+&r"(b_vals), [bidc]"+&r"(b_idcs),
          [rval]"+&r"(res_vals), [ridc]"+&r"(res_idcs)
        : [aipt]"r"(a_idcs + a_len),  [bipt]"r"(b_idcs + b_len)
        : "memory", "t0", "t1", "ft0", "ft1", "ft2"
    );
    return res_idcs - bse_res;
}

static __attribute__((always_inline)) uint32_t __sla_noblk_inl_ssr_sv32_sv32_add(
    double*     a_vals,
    uint32_t *    a_idcs,
    uint32_t    a_len,
    
    double*     b_vals,
    uint32_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint32_t *    res_idcs
) {
    uint32_t* bse_res = res_idcs;
    
    asm volatile (
        // PREAMBLE: set up SSRs
        "li         t0, 8                   \n"
        __RT_SSSR_SCFGWI(t0, 31, __RT_SSSR_REG_STRIDE_0)
        "addi       t0, %[alen], -1         \n"
        __RT_SSSR_SCFGWI(t0, 0, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 0, __RT_SSSR_REG_RPTR_0)
        "addi       t0, %[blen], -1         \n"
        __RT_SSSR_SCFGWI(t0, 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_RPTR_0)
        // compute aipt (t2), bipt (t3)
        "slli       t2, %[alen], 2     \n"
        "add        t2, %[aidc], t2         \n"
        "slli       t3, %[blen], 2     \n"
        "add        t3, %[bidc], t3         \n"
        // preload first indices
        "lw     t0, 0(%[aidc])          \n"
        "lw     t1, 0(%[bidc])          \n"
        // if one done: skip both-not-done loop
        "beq        %[aidc], t2, 14f        \n"
        "beq        %[bidc], t3, 15f        \n"
        // BOTH NOT DONE REENTRY
    "1:  addi       %[ridc], %[ridc], 4\n"
        "addi       %[rval], %[rval], 8     \n"
        // jump to right single-side path or stay if equal
        "bltu       t0, t1, 2f              \n"
        "bgtu       t0, t1, 3f              \n"
        // INDICES EQUAL: write back index
        "sw     t0, -4(%[ridc])    \n"
        // advance a
        "lw     t0, 4(%[aidc])     \n"
        "addi       %[aidc], %[aidc], 4\n"
        // advance b
        "lw     t1, 4(%[bidc])     \n"
        "addi       %[bidc], %[bidc], 4\n"
        // write back res
        "fadd.d     ft3, ft0, ft1           \n"
        "fsd        ft3, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto correct one-sided loop
        "beq        %[aidc], t2, 15f        \n"
        "bne        %[bidc], t3, 1b         \n"
        "j          4f                      \n"
        // B AHEAD OF A: write a value
    "2:  sw     t0, -4(%[ridc])    \n"
        "lw     t0, 4(%[aidc])     \n"
        "addi       %[aidc], %[aidc], 4\n"
        "fsd        ft0, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], t2, 15f        \n"
        "bne        %[bidc], t3, 1b         \n"
        "j          4f                      \n"
        // A AHEAD OF B: write b value
    "3:  sw     t1, -4(%[ridc])    \n"
        "lw     t1, 4(%[bidc])     \n"
        "addi       %[bidc], %[bidc], 4\n"
        "fsd        ft1, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], t2, 15f        \n"
        "bne        %[bidc], t3, 1b         \n"
        "j          4f                      \n"
        // B DONE, BUT NOT A: guard check whether a done
    "14: beq        %[aidc], t2, 9f         \n"
        // dump remainder of a
    "4:  sw     t0, 0(%[ridc])          \n"
        "lw     t0, 4(%[aidc])     \n"
        "addi       %[ridc], %[ridc], 4\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[aidc], %[aidc], 4\n"
        "fsd        ft0, -8(%[rval])        \n"
        "bne        %[aidc], t2, 4b         \n"
        "j          9f                      \n"
        // A DONE, BUT NOT B: guard check whether b done
    "15: beq        %[bidc], t3, 9f         \n"
        // dump remainder of b
    "5:  sw     t1, 0(%[ridc])          \n"
        "lw     t1, 4(%[bidc])     \n"
        "addi       %[ridc], %[ridc], 4\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[bidc], %[bidc], 4\n"
        "fsd        ft1, -8(%[rval])        \n"
        "bne        %[bidc], t3, 5b         \n"
        // GET OUT
    "9:"
        : [aval]"+&r"(a_vals), [aidc]"+&r"(a_idcs),
          [bval]"+&r"(b_vals), [bidc]"+&r"(b_idcs),
          [rval]"+&r"(res_vals), [ridc]"+&r"(res_idcs)
        : [alen]"r"(a_len),  [blen]"r"(b_len)
        : "memory", "t0", "t1", "t2", "t3", "ft3"
    );
    
    return res_idcs - bse_res;
}

static __attribute__((always_inline)) uint32_t __sla_noblk_inl_sssr_sv32_sv32_add(
    double*     a_vals,
    uint32_t *    a_idcs,
    uint32_t    a_len,
    
    double*     b_vals,
    uint32_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint32_t *    res_idcs
) {
    const uint32_t idx_cfg = __RT_SSSR_IDX_CFG(2, 0, __RT_SSSR_IDX_MERGE);
    uint32_t res_len;
    
    asm volatile (
        __RT_SSSR_SCFGWI(%[icfg], 31, __RT_SSSR_REG_IDX_CFG)
        __RT_SSSR_SCFGWI(%[aldc], 0, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 0, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[aidc], 0, __RT_SSSR_REG_RPTR_MST_TOSLV)
        __RT_SSSR_SCFGWI(%[bldc], 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[bidc], 1, __RT_SSSR_REG_RPTR_MST_TOSLV)
        __RT_SSSR_SCFGWI(%[cm1], 2, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[rval], 2, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[ridc], 2,__RT_SSSR_REG_WPTR_SLV)
        "frep.o    %[cm1], 0xa00 | 1, 1, 0  \n"
        "fadd.d    ft2, ft1, ft0            \n"
        // Wait for FPU, read result length
        __RT_FPU_FENCE
        __RT_SSSR_SCFGRI(%[rlen], 2, __RT_SSSR_REG_IDX_ISECT)
        : [rlen]"+r"(res_len)
        : [icfg]"r"(idx_cfg), [cm1]"r"(-1),
          [aval]"r"(a_vals), [aidc]"r"(a_idcs), [aldc]"r"(a_len-1),
          
          [bval]"r"(b_vals), [bidc]"r"(b_idcs), [bldc]"r"(b_len-1),
          [rval]"r"(res_vals), [ridc]"r"(res_idcs)
        : "memory"
    );
    
    return res_len;
}



static __attribute__((always_inline)) uint32_t __sla_noblk_inl_c_sv32_sv32_add_scale(
    double*     a_vals,
    uint32_t *    a_idcs,
    uint32_t    a_len,
    double a_scale,
    double*     b_vals,
    uint32_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint32_t *    res_idcs
) {
    uint32_t* bse_res = res_idcs;
    uint32_t* a_pte = a_idcs + a_len;
    uint32_t* b_pte = b_idcs + b_len;
    uint32_t a_idx = *a_idcs;
    uint32_t b_idx = *b_idcs;
    // Both a and b not done
    while (a_idcs != a_pte && b_idcs != b_pte) {
        if (a_idx == b_idx) {
            *(res_idcs++) = a_idx;
            *(res_vals++) = a_scale * *(a_vals++) + *(b_vals++);
            a_idx = *(++a_idcs);
            b_idx = *(++b_idcs);
        }
        else if (a_idx < b_idx) {
            *(res_idcs++) = a_idx;
            *(res_vals++) = a_scale * *(a_vals++);
            a_idx = *(++a_idcs);
        }
        else {
            *(res_idcs++) = b_idx;
            *(res_vals++) = *(b_vals++);
            b_idx = *(++b_idcs);
        }
    }
    // b done, but not a: dump remainder of a
    while (a_idcs != a_pte) {
        *(res_idcs++) = *(a_idcs++);
        *(res_vals++) = a_scale * *(a_vals++);
    }
    // a done, but not b: dump remainder of b
    while (b_idcs != b_pte) {
        *(res_idcs++) = *(b_idcs++);
        *(res_vals++) = *(b_vals++);
    }
    // Both a and b done, return lengh
    return res_idcs - bse_res;
}

static __attribute__((always_inline)) uint32_t __sla_noblk_inl_opt_sv32_sv32_add_scale(
    double*     a_vals,
    uint32_t *    a_idcs,
    uint32_t    a_len,
    double a_scale,
    double*     b_vals,
    uint32_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint32_t *    res_idcs
) {
    uint32_t* bse_res = res_idcs;
    asm volatile (
        // PREAMBLE: preload first indices
        "lw     t0, 0(%[aidc])          \n"
        "lw     t1, 0(%[bidc])          \n"
        // if one done: skip both-not-done loop
        "beq        %[aidc], %[aipt], 14f   \n"
        "beq        %[bidc], %[bipt], 15f   \n"
        // BOTH NOT DONE REENTRY
    "1:  addi       %[ridc], %[ridc], 4\n"
        "addi       %[rval], %[rval], 8     \n"
        // jump to right single-side path or stay if equal
        "bltu       t0, t1, 2f              \n"
        "bgtu       t0, t1, 3f              \n"
        // INDICES EQUAL: write back index
        "sw     t0, -4(%[ridc])    \n"
        // advance a
        "lw     t0, 4(%[aidc])     \n"
        "fld        ft0, 0(%[aval])         \n"
        "addi       %[aidc], %[aidc], 4\n"
        "addi       %[aval], %[aval], 8     \n"
        // advance b
        "lw     t1, 4(%[bidc])     \n"
        "fld        ft1, 0(%[bval])         \n"
        "addi       %[bidc], %[bidc], 4\n"
        "addi       %[bval], %[bval], 8     \n"
        // write back res
        "fmadd.d    ft2, %[ascl], ft1, ft0  \n"
        "fsd        ft2, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto correct one-sided loop
        "beq        %[aidc], %[aipt], 15f   \n"
        "bne        %[bidc], %[bipt], 1b    \n"
        "j          4f                      \n"
        // B AHEAD OF A: write a value
    "2:  sw     t0, -4(%[ridc])    \n"
        "lw     t0, 4(%[aidc])     \n"
        "fld        ft0, 0(%[aval])         \n"
        "addi       %[aidc], %[aidc], 4\n"
        "addi       %[aval], %[aval], 8     \n"
        "fmul.d     ft3, %[ascl], ft0       \n"
        "fsd        ft3, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], %[aipt], 15f   \n"
        "bne        %[bidc], %[bipt], 1b    \n"
        "j          4f                      \n"
        // A AHEAD OF B: write b value
    "3:  sw     t1, -4(%[ridc])   \n"
        "lw     t1, 4(%[bidc])     \n"
        "fld        ft1, 0(%[bval])         \n"
        "addi       %[bidc], %[bidc], 4\n"
        "addi       %[bval], %[bval], 8     \n"
        "fsd        ft1, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], %[aipt], 15f   \n"
        "bne        %[bidc], %[bipt], 1b    \n"
        "j          4f                      \n"
        // B DONE, BUT NOT A: guard check whether a done
    "14: beq        %[aidc], %[aipt], 9f    \n"
        // dump remainder of a
    "4:  sw     t0, 0(%[ridc])          \n"
        "lw     t0, 4(%[aidc])     \n"
        "fld        ft0, 0(%[aval])         \n"
        "addi       %[ridc], %[ridc], 4\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[aidc], %[aidc], 4\n"
        "addi       %[aval], %[aval], 8     \n"
        "fmul.d     ft3, %[ascl], ft0       \n"
        "fsd        ft3, -8(%[rval])        \n"
        "bne        %[aidc], %[aipt], 4b    \n"
        "j          9f                      \n"
        // A DONE, BUT NOT B: guard check whether b done
    "15: beq        %[bidc], %[bipt], 9f    \n"
        // dump remainder of b
    "5:  sw     t1, 0(%[ridc])          \n"
        "lw     t1, 4(%[bidc])     \n"
        "fld        ft1, 0(%[bval])         \n"
        "addi       %[ridc], %[ridc], 4\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[bidc], %[bidc], 4\n"
        "addi       %[bval], %[bval], 8     \n"
        "fsd        ft1, -8(%[rval])        \n"
        "bne        %[bidc], %[bipt], 5b    \n"
        // GET OUT
    "9:"
        : [aval]"+&r"(a_vals), [aidc]"+&r"(a_idcs),
          [bval]"+&r"(b_vals), [bidc]"+&r"(b_idcs),
          [rval]"+&r"(res_vals), [ridc]"+&r"(res_idcs)
        : [aipt]"r"(a_idcs + a_len), [ascl]"r"(a_scale), [bipt]"r"(b_idcs + b_len)
        : "memory", "t0", "t1", "ft0", "ft1", "ft2"
    );
    return res_idcs - bse_res;
}

static __attribute__((always_inline)) uint32_t __sla_noblk_inl_ssr_sv32_sv32_add_scale(
    double*     a_vals,
    uint32_t *    a_idcs,
    uint32_t    a_len,
    double a_scale,
    double*     b_vals,
    uint32_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint32_t *    res_idcs
) {
    uint32_t* bse_res = res_idcs;
    
    asm volatile (
        // PREAMBLE: set up SSRs
        "li         t0, 8                   \n"
        __RT_SSSR_SCFGWI(t0, 31, __RT_SSSR_REG_STRIDE_0)
        "addi       t0, %[alen], -1         \n"
        __RT_SSSR_SCFGWI(t0, 0, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 0, __RT_SSSR_REG_RPTR_0)
        "addi       t0, %[blen], -1         \n"
        __RT_SSSR_SCFGWI(t0, 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_RPTR_0)
        // compute aipt (t2), bipt (t3)
        "slli       t2, %[alen], 2     \n"
        "add        t2, %[aidc], t2         \n"
        "slli       t3, %[blen], 2     \n"
        "add        t3, %[bidc], t3         \n"
        // preload first indices
        "lw     t0, 0(%[aidc])          \n"
        "lw     t1, 0(%[bidc])          \n"
        // if one done: skip both-not-done loop
        "beq        %[aidc], t2, 14f        \n"
        "beq        %[bidc], t3, 15f        \n"
        // BOTH NOT DONE REENTRY
    "1:  addi       %[ridc], %[ridc], 4\n"
        "addi       %[rval], %[rval], 8     \n"
        // jump to right single-side path or stay if equal
        "bltu       t0, t1, 2f              \n"
        "bgtu       t0, t1, 3f              \n"
        // INDICES EQUAL: write back index
        "sw     t0, -4(%[ridc])    \n"
        // advance a
        "lw     t0, 4(%[aidc])     \n"
        "addi       %[aidc], %[aidc], 4\n"
        // advance b
        "lw     t1, 4(%[bidc])     \n"
        "addi       %[bidc], %[bidc], 4\n"
        // write back res
        "fmadd.d    ft3, %[ascl], ft1, ft0  \n"
        "fsd        ft3, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto correct one-sided loop
        "beq        %[aidc], t2, 15f        \n"
        "bne        %[bidc], t3, 1b         \n"
        "j          4f                      \n"
        // B AHEAD OF A: write a value
    "2:  sw     t0, -4(%[ridc])    \n"
        "lw     t0, 4(%[aidc])     \n"
        "addi       %[aidc], %[aidc], 4\n"
        "fmul.d     ft3, %[ascl], ft0       \n"
        "fsd        ft3, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], t2, 15f        \n"
        "bne        %[bidc], t3, 1b         \n"
        "j          4f                      \n"
        // A AHEAD OF B: write b value
    "3:  sw     t1, -4(%[ridc])    \n"
        "lw     t1, 4(%[bidc])     \n"
        "addi       %[bidc], %[bidc], 4\n"
        "fsd        ft1, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], t2, 15f        \n"
        "bne        %[bidc], t3, 1b         \n"
        "j          4f                      \n"
        // B DONE, BUT NOT A: guard check whether a done
    "14: beq        %[aidc], t2, 9f         \n"
        // dump remainder of a
    "4:  sw     t0, 0(%[ridc])          \n"
        "lw     t0, 4(%[aidc])     \n"
        "addi       %[ridc], %[ridc], 4\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[aidc], %[aidc], 4\n"
        "fmul.d     ft3, %[ascl], ft0       \n"
        "fsd        ft3, -8(%[rval])        \n"
        "bne        %[aidc], t2, 4b         \n"
        "j          9f                      \n"
        // A DONE, BUT NOT B: guard check whether b done
    "15: beq        %[bidc], t3, 9f         \n"
        // dump remainder of b
    "5:  sw     t1, 0(%[ridc])          \n"
        "lw     t1, 4(%[bidc])     \n"
        "addi       %[ridc], %[ridc], 4\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[bidc], %[bidc], 4\n"
        "fsd        ft1, -8(%[rval])        \n"
        "bne        %[bidc], t3, 5b         \n"
        // GET OUT
    "9:"
        : [aval]"+&r"(a_vals), [aidc]"+&r"(a_idcs),
          [bval]"+&r"(b_vals), [bidc]"+&r"(b_idcs),
          [rval]"+&r"(res_vals), [ridc]"+&r"(res_idcs)
        : [alen]"r"(a_len), [ascl]"r"(a_scale), [blen]"r"(b_len)
        : "memory", "t0", "t1", "t2", "t3", "ft3"
    );
    
    return res_idcs - bse_res;
}

static __attribute__((always_inline)) uint32_t __sla_noblk_inl_sssr_sv32_sv32_add_scale(
    double*     a_vals,
    uint32_t *    a_idcs,
    uint32_t    a_len,
    double a_scale,
    double*     b_vals,
    uint32_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint32_t *    res_idcs
) {
    const uint32_t idx_cfg = __RT_SSSR_IDX_CFG(2, 0, __RT_SSSR_IDX_MERGE);
    uint32_t res_len;
    
    asm volatile (
        __RT_SSSR_SCFGWI(%[icfg], 31, __RT_SSSR_REG_IDX_CFG)
        __RT_SSSR_SCFGWI(%[aldc], 0, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 0, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[aidc], 0, __RT_SSSR_REG_RPTR_MST_TOSLV)
        __RT_SSSR_SCFGWI(%[bldc], 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[bidc], 1, __RT_SSSR_REG_RPTR_MST_TOSLV)
        __RT_SSSR_SCFGWI(%[cm1], 2, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[rval], 2, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[ridc], 2,__RT_SSSR_REG_WPTR_SLV)
        "frep.o    %[cm1], 0xa00 | 1, 1, 0  \n"
        "fmadd.d   ft2, %[ascl], ft1, ft0   \n"
        // Wait for FPU, read result length
        __RT_FPU_FENCE
        __RT_SSSR_SCFGRI(%[rlen], 2, __RT_SSSR_REG_IDX_ISECT)
        : [rlen]"+r"(res_len)
        : [icfg]"r"(idx_cfg), [cm1]"r"(-1),
          [aval]"r"(a_vals), [aidc]"r"(a_idcs), [aldc]"r"(a_len-1),
          [ascl]"r"(a_scale),
          [bval]"r"(b_vals), [bidc]"r"(b_idcs), [bldc]"r"(b_len-1),
          [rval]"r"(res_vals), [ridc]"r"(res_idcs)
        : "memory"
    );
    
    return res_len;
}


// ================================
//    sm32_sv32_innerp_d
// ================================



static __attribute__((always_inline)) void __sla_noblk_inl_c_sm32_sv32_innerp_d(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t *    b_idcs,
    uint32_t    b_len,
    double *    res,
    uint32_t    res_stride,
    double *    res_init,
    uint32_t    res_init_stride
) {
    uint32_t rstart = a_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t rend = a_ptrs[r+1];
        *res = __sla_inl_c_sv32_sv32_dotp(
            a_vals + rstart, a_idcs + rstart, rend - rstart,
            b_vals, b_idcs, b_len,
            *res_init
        );
        res += res_stride;
        res_init += res_init_stride;
        rstart = rend;
    }
}


static __attribute__((always_inline)) void __sla_noblk_inl_opt_sm32_sv32_innerp_d(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t *    b_idcs,
    uint32_t    b_len,
    double *    res,
    uint32_t    res_stride,
    double *    res_init,
    uint32_t    res_init_stride
) {
    uint32_t rstart = a_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t rend = a_ptrs[r+1];
        *res = __sla_inl_opt_sv32_sv32_dotp(
            a_vals + rstart, a_idcs + rstart, rend - rstart,
            b_vals, b_idcs, b_len,
            *res_init
        );
        res += res_stride;
        res_init += res_init_stride;
        rstart = rend;
    }
}


static __attribute__((always_inline)) void __sla_noblk_inl_ssr_sm32_sv32_innerp_d(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t *    b_idcs,
    uint32_t    b_len,
    double *    res,
    uint32_t    res_stride,
    double *    res_init,
    uint32_t    res_init_stride
) {
    uint32_t rstart = a_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t rend = a_ptrs[r+1];
        *res = __sla_inl_ssr_sv32_sv32_dotp(
            a_vals + rstart, a_idcs + rstart, rend - rstart,
            b_vals, b_idcs, b_len,
            *res_init
        );
        res += res_stride;
        res_init += res_init_stride;
        rstart = rend;
    }
}


static __attribute__((always_inline)) void __sla_noblk_inl_sssr_sm32_sv32_innerp_d(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t *    b_idcs,
    uint32_t    b_len,
    double *    res,
    uint32_t    res_stride,
    double *    res_init,
    uint32_t    res_init_stride
) {
    uint32_t rstart = a_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t rend = a_ptrs[r+1];
        *res = __sla_inl_sssr_sv32_sv32_dotp(
            a_vals + rstart, a_idcs + rstart, rend - rstart,
            b_vals, b_idcs, b_len,
            *res_init
        );
        res += res_stride;
        res_init += res_init_stride;
        rstart = rend;
    }
}


// ===========================
//    sm32_sm32_add
// ===========================



static __attribute__((always_inline)) void __sla_noblk_inl_c_sm32_sm32_add(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t *    b_idcs,
    uint32_t *  b_ptrs,
    double *    c_vals,
    uint32_t *    c_idcs,
    uint32_t *  c_ptrs,
    uint32_t    c_rstart    // Usually zero
) {
    *(c_ptrs++) = c_rstart;
    uint32_t a_rstart = a_ptrs[0];
    uint32_t b_rstart = b_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t a_rend = a_ptrs[r+1];
        uint32_t b_rend = b_ptrs[r+1];
        uint32_t c_rlen = __sla_inl_c_sv32_sv32_add(
            a_vals + a_rstart, a_idcs + a_rstart, a_rend - a_rstart,
            b_vals + b_rstart, b_idcs + b_rstart, b_rend - b_rstart,
            c_vals, c_idcs
        );
        c_vals += c_rlen;
        c_idcs += c_rlen;
        c_rstart += c_rlen;
        *(c_ptrs++) = c_rstart;
        a_rstart = a_rend;
        b_rstart = b_rend;
    }
}


static __attribute__((always_inline)) void __sla_noblk_inl_opt_sm32_sm32_add(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t *    b_idcs,
    uint32_t *  b_ptrs,
    double *    c_vals,
    uint32_t *    c_idcs,
    uint32_t *  c_ptrs,
    uint32_t    c_rstart    // Usually zero
) {
    *(c_ptrs++) = c_rstart;
    uint32_t a_rstart = a_ptrs[0];
    uint32_t b_rstart = b_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t a_rend = a_ptrs[r+1];
        uint32_t b_rend = b_ptrs[r+1];
        uint32_t c_rlen = __sla_inl_opt_sv32_sv32_add(
            a_vals + a_rstart, a_idcs + a_rstart, a_rend - a_rstart,
            b_vals + b_rstart, b_idcs + b_rstart, b_rend - b_rstart,
            c_vals, c_idcs
        );
        c_vals += c_rlen;
        c_idcs += c_rlen;
        c_rstart += c_rlen;
        *(c_ptrs++) = c_rstart;
        a_rstart = a_rend;
        b_rstart = b_rend;
    }
}


static __attribute__((always_inline)) void __sla_noblk_inl_ssr_sm32_sm32_add(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t *    b_idcs,
    uint32_t *  b_ptrs,
    double *    c_vals,
    uint32_t *    c_idcs,
    uint32_t *  c_ptrs,
    uint32_t    c_rstart    // Usually zero
) {
    *(c_ptrs++) = c_rstart;
    uint32_t a_rstart = a_ptrs[0];
    uint32_t b_rstart = b_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t a_rend = a_ptrs[r+1];
        uint32_t b_rend = b_ptrs[r+1];
        uint32_t c_rlen = __sla_inl_ssr_sv32_sv32_add(
            a_vals + a_rstart, a_idcs + a_rstart, a_rend - a_rstart,
            b_vals + b_rstart, b_idcs + b_rstart, b_rend - b_rstart,
            c_vals, c_idcs
        );
        c_vals += c_rlen;
        c_idcs += c_rlen;
        c_rstart += c_rlen;
        *(c_ptrs++) = c_rstart;
        a_rstart = a_rend;
        b_rstart = b_rend;
    }
}


static __attribute__((always_inline)) void __sla_noblk_inl_sssr_sm32_sm32_add(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t *    b_idcs,
    uint32_t *  b_ptrs,
    double *    c_vals,
    uint32_t *    c_idcs,
    uint32_t *  c_ptrs,
    uint32_t    c_rstart    // Usually zero
) {
    *(c_ptrs++) = c_rstart;
    uint32_t a_rstart = a_ptrs[0];
    uint32_t b_rstart = b_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t a_rend = a_ptrs[r+1];
        uint32_t b_rend = b_ptrs[r+1];
        uint32_t c_rlen = __sla_inl_sssr_sv32_sv32_add(
            a_vals + a_rstart, a_idcs + a_rstart, a_rend - a_rstart,
            b_vals + b_rstart, b_idcs + b_rstart, b_rend - b_rstart,
            c_vals, c_idcs
        );
        c_vals += c_rlen;
        c_idcs += c_rlen;
        c_rstart += c_rlen;
        *(c_ptrs++) = c_rstart;
        a_rstart = a_rend;
        b_rstart = b_rend;
    }
}


// ======================
//    sv8_dv_dotp
// ======================

static __attribute__((noinline)) double sla_c_sv8_dv_dotp(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals,
    double      res_init
) {
    for (int i = 0; i < a_len; ++i) {
        res_init += a_vals[i] * b_vals[a_idcs[i]];
    }
    return res_init;
}

static __attribute__((noinline)) double sla_opt_sv8_dv_dotp(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals,
    double      res_init
) {
    asm volatile (
        "lbu t0, 0(%[aidc])          \n"
    "1:  lbu t1, 1(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 1\n"
        "addi   %[aval], %[aval], 8     \n"
        "fld    ft0, -8(%[aval])        \n"
        SLA_INDIR_FMA(%[acc], 0, t0, ft0, %[bval], ft1)
        "beq    %[avpt], %[aval], 2f    \n"
        "lbu t0, 1(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 1\n"
        "addi   %[aval], %[aval], 8     \n"
        "fld    ft0, -8(%[aval])        \n"
        SLA_INDIR_FMA(%[acc], 0, t1, ft0, %[bval], ft1)
        "bne    %[avpt], %[aval], 1b    \n 2:"
        : [acc]"+&f"(res_init), [aidc]"+&r"(a_idcs), [aval]"+&r"(a_vals)
        : [avpt]"r"(a_vals + a_len), [bval]"r"(b_vals)
        : "memory", "t0", "t1", "ft0", "ft1"
    );
    return res_init;
}

static __attribute__((noinline)) double sla_ssr_sv8_dv_dotp(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals,
    double      res_init
) {
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        __RT_SSSR_SCFGWI(%[c8], 1, __RT_SSSR_REG_STRIDE_0)
        __RT_SSSR_SCFGWI(%[aldc], 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 1, __RT_SSSR_REG_RPTR_0)
        "lbu t0, 0(%[aidc])          \n"
    "1:  lbu t1, 1(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 1\n"
        SLA_INDIR_FMA(%[acc], 0, t0, ft1, %[bval], ft3)
        "beq    %[aipt], %[aidc], 2f    \n"
        "lbu t0, 1(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 1\n"
        SLA_INDIR_FMA(%[acc], 0, t1, ft1, %[bval], ft3)
        "bne    %[aipt], %[aidc], 1b    \n 2:"
        : [acc]"+&f"(res_init), [aidc]"+&r"(a_idcs), [aval]"+&r"(a_vals)
        : [aldc]"r"(a_len - 1), [aipt]"r"(a_idcs + a_len), [bval]"r"(b_vals), [c8]"r"(8)
        : "memory", "t0", "t1", "ft3"
    );
    __RT_SSSR_BLOCK_END
    return res_init;
}

static __attribute__((noinline)) double sla_issr_sv8_dv_dotp(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals,
    double      res_init
) {
    if (a_len == 0) return res_init;
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        "fcvt.d.w   ft3, zero               \n"
        __RT_SSSR_SCFGWI(%[bstr], 0, __RT_SSSR_REG_STRIDE_0)
        __RT_SSSR_SCFGWI(%[icfg], 1, __RT_SSSR_REG_IDX_CFG)
        __RT_SSSR_SCFGWI(%[aldc], 31, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[aidc], 1, __RT_SSSR_REG_RPTR_INDIR)
        __RT_SSSR_SCFGWI(%[aval], 0, __RT_SSSR_REG_RPTR_0)
        // Use 6 reduction registers
        "frep.i     %[sldc], 1, 4, 0b0001   \n"
        "fmv.d      ft4, ft3                \n"
        "frep.o     %[aldc], 1, 5, 0b1001   \n"
        "fmadd.d    ft3, ft1, ft0, ft3      \n"
        SLA_REDUCE_FT3_6(%[acc])
        : [acc]"+&f"(res_init)
        : [aval]"r"(a_vals), [aidc]"r"(a_idcs), [aldc]"r"(a_len-1),
          [bval]"r"(b_vals), [icfg]"r"(0), [bstr]"r"(8), [sldc]"r"(4)
        : "memory", "ft3", "ft4", "ft5", "ft6", "ft7", "fs0"
    );
    __RT_SSSR_BLOCK_END
    return res_init;
}

// ======================
//    sv8_dv_accum
// ======================

// Results will be accumulated onto b_vals.
// If the trget result is *not* b_vals, b_vals must be copied beforehand!

static __attribute__((noinline)) void sla_c_sv8_dv_accum(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals
) {
    for (int i = 0; i < a_len; ++i) {
        double* b_val = b_vals + a_idcs[i];
        *b_val = a_vals[i] + *b_val;
    }
}

static __attribute__((noinline)) void sla_opt_sv8_dv_accum(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals
) {
    asm volatile (
        "lbu t0, 0(%[aidc])          \n"
    "1:  lbu t1, 1(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 1\n"
        "addi   %[aval], %[aval], 8     \n"
        "fld    ft0, -8(%[aval])        \n"
        SLA_INDIR_FADD(ft2, 0, t0, ft0, %[bval], ft1)
        "fsd     ft2, 0(t0)             \n"
        "beq    %[avpt], %[aval], 2f    \n"
        "lbu t0, 1(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 1\n"
        "addi   %[aval], %[aval], 8     \n"
        "fld    ft0, -8(%[aval])        \n"
        SLA_INDIR_FADD(ft2, 0, t1, ft0, %[bval], ft1)
        "fsd     ft2, 0(t1)             \n"
        "bne    %[avpt], %[aval], 1b    \n 2:"
        : [aidc]"+&r"(a_idcs), [aval]"+&r"(a_vals)
        : [avpt]"r"(a_vals + a_len), [bval]"r"(b_vals)
        : "memory", "t0", "t1", "ft0", "ft1", "ft2"
    );
}

static __attribute__((noinline)) void sla_ssr_sv8_dv_accum(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals
) {
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        __RT_SSSR_SCFGWI(%[c8], 1, __RT_SSSR_REG_STRIDE_0)
        __RT_SSSR_SCFGWI(%[aldc], 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 1, __RT_SSSR_REG_RPTR_0)
        "lbu t0, 0(%[aidc])          \n"
    "1:  lbu t1, 1(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 1\n"
        SLA_INDIR_FADD(ft4, 0, t0, ft1, %[bval], ft3)
        "fsd     ft4, 0(t0)             \n"
        "beq    %[aipt], %[aidc], 2f    \n"
        "lbu t0, 1(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 1\n"
        SLA_INDIR_FADD(ft4, 0, t1, ft1, %[bval], ft3)
        "fsd     ft4, 0(t1)             \n"
        "bne    %[aipt], %[aidc], 1b    \n 2:"
        : [aidc]"+&r"(a_idcs), [aval]"+&r"(a_vals)
        : [aldc]"r"(a_len - 1), [aipt]"r"(a_idcs + a_len), [bval]"r"(b_vals), [c8]"r"(8)
        : "memory", "t0", "t1", "ft3", "ft4"
    );
    __RT_SSSR_BLOCK_END
}

static __attribute__((noinline)) void sla_issr_sv8_dv_accum(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals
) {
    if (a_len == 0) return;
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        __RT_SSSR_SCFGWI(%[bstr], 2, __RT_SSSR_REG_STRIDE_0)
        __RT_SSSR_SCFGWI(%[icfg], 31, __RT_SSSR_REG_IDX_CFG)
        __RT_SSSR_SCFGWI(%[aldc], 31, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[aidc], 1, __RT_SSSR_REG_RPTR_INDIR)
        __RT_SSSR_SCFGWI(%[bval], 0, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[aidc], 0, __RT_SSSR_REG_WPTR_INDIR)
        __RT_SSSR_SCFGWI(%[aval], 2, __RT_SSSR_REG_RPTR_0)
        "frep.o     %[aldc], 1, 1, 0    \n"
        "fadd.d     ft0, ft1, ft2       \n"
        ::[aval]"r"(a_vals), [aidc]"r"(a_idcs), [aldc]"r"(a_len-1),
          [bval]"r"(b_vals), [icfg]"r"(0), [bstr]"r"(8), [sldc]"r"(4)
        : "memory"
    );
    __RT_SSSR_BLOCK_END
}

// ==========================
//    sm8_dv_innerp_d
// ==========================

static __attribute__((noinline)) void sla_c_sm8_dv_innerp_d(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_shift,
    double *    res,
    uint32_t    res_stride
) {
    for (int r = 0; r < a_rows; ++r) {
        double acc = 0.0;
        for (int e = a_ptrs[r]; e < a_ptrs[r+1]; ++e) {
            acc += a_vals[e]*b_vals[a_idcs[e] << b_shift];
        }
        *res = acc;
        res += res_stride;
    }
}

static __attribute__((noinline)) void sla_opt_sm8_dv_innerp_d(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_shift,
    double *    res,
    uint32_t    res_stride
) {
    if (a_rows == 0) return;
    asm volatile (
        // Make copies of result and base address, Preload first row pointer
        "lw     t3, 0(%[aptr])      \n"
        "addi   %[aptr], %[aptr], 4 \n"
        "lw     t2, 0(%[aptr])      \n"
        "slli   t4, t3, 0x3         \n"
        "slli   t1, t3, 0      \n"
        "add    t4, t4, %[aval]     \n"
        "add    t1, t1, %[aidc]     \n"
        "fmv.d  ft3, %[f0]          \n"
        "ble    t2, t3, 2f          \n"
        "j      3f                  \n"
        // Outer loop over rows (previous result store here)
    "0:  lw     t2, 4(%[aptr])      \n"
        "addi   %[aptr], %[aptr], 4 \n"
        "fsd    ft3, 0 (%[res])     \n"
        "add    %[res], %[res], %[rstr] \n"
        "fmv.d  ft3, %[f0]          \n"
        "ble    t2, t3, 2f          \n"
        // Inner loop setup: skipped on empty row
    "3:  lbu t5, 0(t1)           \n"
        "mv     t3, t2              \n"
        "slli   t2, t2, 0x3         \n"
        "add    t2,  t2, %[aval]    \n"
        // Inner loop over elements in row
    "1:  addi   t1, t1, 1      \n"
        "lbu t0, 0(t1)           \n"
        "addi   t4, t4, 8           \n"
        "fld    ft0, -8(t4)         \n"
        SLA_INDIR_REG_FMA(ft3, 0, t5, ft0, %[bval], ft1, %[bshf])
        "beq    t2, t4, 2f          \n"
        "addi   t1, t1, 1      \n"
        "lbu t5, 0(t1)           \n"
        "addi   t4, t4, 8           \n"
        "fld    ft0, -8(t4)         \n"
        SLA_INDIR_REG_FMA(ft3, 0, t0, ft0, %[bval], ft1, %[bshf])
        "bne    t2, t4, 1b          \n"
        // Iterate row or store final value
    "2:  bne    %[aptr], %[apte], 0b\n"
        "fsd    ft3, 0 (%[res])     \n"
        : [res]"+&r"(res), [aptr]"+&r"(a_ptrs)
        : [apte]"r"(a_ptrs+a_rows), [aval]"r"(a_vals), [aidc]"r"(a_idcs), [bval]"r"(b_vals),
          [f0]"f"(0.0), [rstr]"r"(res_stride << 3), [bshf]"r"(b_shift + 3)
        : "memory", "t0", "t1", "t2", "t3", "t4", "t5", "ft0", "ft1", "ft3"
    );
}

static __attribute__((noinline)) void sla_ssr_sm8_dv_innerp_d(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_shift,
    double *    res,
    uint32_t    res_stride
) {
    if (a_rows == 0) return;
    uint32_t a_ptrs0 = a_ptrs[0];
    uint32_t * a_ptrsl = a_ptrs + a_rows;
    uint32_t len = *a_ptrsl - a_ptrs0 - 1;
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        // If no elements in rows: skip SSR setup
        "beqz   %[len], 55f         \n"
        // Set up SSR 0
        "li     t0, 8               \n"
        __RT_SSSR_SCFGWI(t0, 1, __RT_SSSR_REG_STRIDE_0)
        __RT_SSSR_SCFGWI(%[len], 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 1, __RT_SSSR_REG_RPTR_0)
        // Make copies of result and base address, Preload first row pointer
    "55: lw     t3, 0(%[aptr])      \n"
        "addi   %[aptr], %[aptr], 4 \n"
        "lw     t2, 0(%[aptr])      \n"
        "slli   t1, t3, 0      \n"
        "add    t1, t1, %[aidc]     \n"
        "fmv.d  ft3, %[f0]          \n"
        // Enable SSRs
        "ble    t2, t3, 2f          \n"
        "j      3f                  \n"
        // Outer loop over rows (previous result store here)
    "0:  lw     t2, 4(%[aptr])      \n"
        "addi   %[aptr], %[aptr], 4 \n"
        "fsd    ft3, 0 (%[res])     \n"
        "add    %[res], %[res], %[rstr] \n"
        "fmv.d  ft3, %[f0]          \n"
        "ble    t2, t3, 2f          \n"
        // Inner loop setup: skipped on empty row
    "3:  lbu t5, 0(t1)           \n"
        "mv     t3, t2              \n"
        "lbu t0, 1(t1)      \n"
        "slli   t2, t2, 0      \n"
        "add    t2,  t2, %[aidc]    \n"
    "1:  addi   t1, t1, 1      \n"
        "lbu t6, 1(t1)      \n"
        SLA_INDIR_REG_FMA(ft3, 0, t5, ft1, %[bval], ft4, %[bshf])
        "beq    t2, t1, 2f          \n"
        "addi   t1, t1, 1      \n"
        "lbu t5, 1(t1)      \n"
        SLA_INDIR_REG_FMA(ft3, 0, t0, ft1, %[bval], ft4, %[bshf])
        "beq    t2, t1, 2f          \n"
        "addi   t1, t1, 1      \n"
        "lbu t0, 1(t1)      \n"
        SLA_INDIR_REG_FMA(ft3, 0, t6, ft1, %[bval], ft4, %[bshf])
        "bne    t2, t1, 1b          \n"
        // Iterate row or store final value
    "2:  bne    %[aptr], %[aptl], 0b\n"
        "fsd    ft3, 0 (%[res])     \n"
        : [res]"+&r"(res), [aptr]"+&r"(a_ptrs)
        : [aptl]"r"(a_ptrsl), [aval]"r"(a_vals+a_ptrs0), [aidc]"r"(a_idcs), [bval]"r"(b_vals),
          [f0]"f"(0.0), [len]"r"(len), [rstr]"r"(res_stride << 3), [bshf]"r"(b_shift + 3)
        : "memory", "t0", "t1", "t2", "t3", "t5", "t6", "ft3", "ft4"
    );
    __RT_SSSR_BLOCK_END
}

static __attribute__((noinline)) void sla_issr_sm8_dv_innerp_d(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_shift,
    double *    res,
    uint32_t    res_stride
) {
    const uint32_t* rlst = a_ptrs + a_rows;
    __rt_sssr_cfg_write(__RT_SSSR_IDX_CFG(0,b_shift,0), 1, __RT_SSSR_REG_IDX_CFG);
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        // Load base row pointer
        "lw         t4, 0(%[rptr])      \n"     // load in t4 di row_ptr
        // Handle empty cases
        "lw         t6, 0(%[rlst])      \n"     // load in t6 di rlst (che è quante righe ho in totale)
        "beq        %[rptr], %[rlst], 10f \n"   // No rows: exit (faccio un chek)
        "beq        t4, t6, 55f         \n"     // No nonzeroes: go through motions to write zeros without SSR setup
        // SSR setup
        "sub        t6, t6, t4          \n"
        "addi       t6, t6, -1          \n"     // prestore nnz-1
        __RT_SSSR_SCFGWI(t6, 31, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_IDX_BASE)
        "li         t6, 8               \n"     // prestore 8
        __RT_SSSR_SCFGWI(t6, 0, __RT_SSSR_REG_STRIDE_0)
        "slli       t6, t4, 1           \n"
        "add        t6, %[aidc], t6     \n"     // offset indices to first row
        __RT_SSSR_SCFGWI(t6, 1, __RT_SSSR_REG_RPTR_INDIR)
        "slli       t6, t4, 3           \n"
        "add        t6, %[aval], t6     \n"     // Offset values to first row
        __RT_SSSR_SCFGWI(t6, 0, __RT_SSSR_REG_RPTR_0)
        // Prepare first iteration: load row end pointer, initialize ft3
    "55: lw         t5, 4(%[rptr])      \n"
        "fmv.d      ft3, %[f0]          \n"
        "j          11f                 \n"
        // Row loop reentry: iterate result
    "9:  add        %[res], %[res], %[rstr]\n"
        // Row loop start
    "11: addi       %[rptr], %[rptr], 4 \n"
        "ble        t5, t4, 0f          \n"     // a_ptrs[r+1] == a_ptrs[r] --> empty
        "sub        t6, t5, t4          \n"
        "mv         t4, t5              \n"
        "lw         t5, 4(%[rptr])      \n"
        "fmadd.d    ft4, ft1, ft0, %[f0]\n"
        "beq        t6, %[c1], 1f       \n"     // a_ptrs[r+1] == a_ptrs[r] + 1 --> 1 elem
        "beq        t6, %[c2], 2f       \n"     // a_ptrs[r+1] == a_ptrs[r] + 1 --> 2 elems
        "beq        t6, %[c3], 3f       \n"     // a_ptrs[r+1] == a_ptrs[r] + 1 --> 3 elems

        // Computes on ft3..fs0 (6 regs)
        "frep.i     %[c2], 1, 3, 0b001  \n"
        "fmadd.d    ft5, ft1, ft0, %[f0]\n"
        "beq        t6, %[c4], 4f       \n"     // a_ptrs[r+1] == a_ptrs[r] + 1 --> 4 elems
        "fmadd.d    fs0, ft1, ft0, %[f0]\n"
        "beq        t6, %[c5], 5f       \n"     // a_ptrs[r+1] == a_ptrs[r] + 1 --> 5 elems
        "addi       t6, t6, -6          \n"
        "frep.o     t6, 1, 5, 0b1001    \n"
        "fmadd.d    ft3, ft1, ft0, ft3  \n"
        SLA_REDUCE_FT3_6(ft4)

        "fmv.d      ft3, %[f0]          \n"     // Reset reg here to relax reduction dependency
        "fsd        ft4, 0 (%[res])     \n"
        "bne        %[rptr], %[rlst], 9b\n"
        "j          10f                 \n"
        // For <4 elements, reduction not worth the overhead
    "3:  fmadd.d    ft4, ft1, ft0, ft4  \n"
    "2:  fmadd.d    ft4, ft1, ft0, ft4  \n"
    "1:  fsd        ft4, 0 (%[res])     \n"
        "bne        %[rptr], %[rlst], 9b\n"
        "j          10f                 \n"
    "0:  mv         t4, t5              \n"
        "lw         t5, 4(%[rptr])      \n"
        "fsd        %[f0], 0 (%[res])   \n"
        "bne        %[rptr], %[rlst], 9b\n"
        "j          10f                 \n"

        // For 4+ elements, reduce
    "4:" SLA_REDUCE_FT4_4(ft4)
        "fsd        ft4, 0 (%[res])     \n"
        "bne        %[rptr], %[rlst], 9b\n"
        "j          10f                 \n"
    "5:" SLA_REDUCE_FT4_5(ft4)
        "fsd        ft4, 0 (%[res])     \n"
        "bne        %[rptr], %[rlst], 9b\n"
        "j          10f                 \n"
    "10:"
        :   [rptr]"+&r"(a_ptrs), [res]"+&r"(res), [rlst]"+&r"(rlst)
        :   [c1]"r"(1), [c2]"r"(2), [c3]"r"(3), [c4]"r"(4), [c5]"r"(5),
            [aval]"r"(a_vals), [aidc]"r"(a_idcs), [bval]"r"(b_vals),
            [f0]"f"(0.0), [rstr]"r"(res_stride << 3)
        :   "memory", "t4", "t5", "t6",
            "ft3", "ft4", "ft5", "ft6", "ft7", "fs0"
    );
    __RT_SSSR_BLOCK_END
}

// ==========================
//    sm8_dm_innerp_d
// ==========================


static __attribute__((noinline)) void sla_c_sm8_dmp2_innerp_d(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_maj_stride,   // e.g. CSR x DR -> DR: 1
    uint32_t    b_min_shift,    // e.g. CSR x DR -> DR: log2_cols_b
    double *    res,            // e.g. CSR x DR -> DR: a_rows X 2^b_min_shift
    uint32_t    res_maj_stride, // e.g. CSR x DR -> DR: 1
    uint32_t    res_min_stride, // e.g. CSR x DR -> DR: 1 << log2_cols_b
    uint32_t    res_maj_len     // e.g. CSR x DR -> DR: 1 << log2_cols_b
) {
    for (int i = 0; i < res_maj_len; ++i) {
        // Internal shiftable CsrMV loop
        __sla_inl_c_sm8_dv_innerp_d(
           a_vals, a_idcs, a_ptrs, a_rows,
           b_vals, b_min_shift,
           res, res_min_stride
        );
        // Advance result and dense column
        b_vals += b_maj_stride;
        res += res_maj_stride;
    }
}


static __attribute__((noinline)) void sla_opt_sm8_dmp2_innerp_d(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_maj_stride,   // e.g. CSR x DR -> DR: 1
    uint32_t    b_min_shift,    // e.g. CSR x DR -> DR: log2_cols_b
    double *    res,            // e.g. CSR x DR -> DR: a_rows X 2^b_min_shift
    uint32_t    res_maj_stride, // e.g. CSR x DR -> DR: 1
    uint32_t    res_min_stride, // e.g. CSR x DR -> DR: 1 << log2_cols_b
    uint32_t    res_maj_len     // e.g. CSR x DR -> DR: 1 << log2_cols_b
) {
    for (int i = 0; i < res_maj_len; ++i) {
        // Internal shiftable CsrMV loop
        __sla_inl_opt_sm8_dv_innerp_d(
           a_vals, a_idcs, a_ptrs, a_rows,
           b_vals, b_min_shift,
           res, res_min_stride
        );
        // Advance result and dense column
        b_vals += b_maj_stride;
        res += res_maj_stride;
    }
}


static __attribute__((noinline)) void sla_ssr_sm8_dmp2_innerp_d(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_maj_stride,   // e.g. CSR x DR -> DR: 1
    uint32_t    b_min_shift,    // e.g. CSR x DR -> DR: log2_cols_b
    double *    res,            // e.g. CSR x DR -> DR: a_rows X 2^b_min_shift
    uint32_t    res_maj_stride, // e.g. CSR x DR -> DR: 1
    uint32_t    res_min_stride, // e.g. CSR x DR -> DR: 1 << log2_cols_b
    uint32_t    res_maj_len     // e.g. CSR x DR -> DR: 1 << log2_cols_b
) {
    for (int i = 0; i < res_maj_len; ++i) {
        // Internal shiftable CsrMV loop
        __sla_inl_ssr_sm8_dv_innerp_d(
           a_vals, a_idcs, a_ptrs, a_rows,
           b_vals, b_min_shift,
           res, res_min_stride
        );
        // Advance result and dense column
        b_vals += b_maj_stride;
        res += res_maj_stride;
    }
}


static __attribute__((noinline)) void sla_issr_sm8_dmp2_innerp_d(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_maj_stride,   // e.g. CSR x DR -> DR: 1
    uint32_t    b_min_shift,    // e.g. CSR x DR -> DR: log2_cols_b
    double *    res,            // e.g. CSR x DR -> DR: a_rows X 2^b_min_shift
    uint32_t    res_maj_stride, // e.g. CSR x DR -> DR: 1
    uint32_t    res_min_stride, // e.g. CSR x DR -> DR: 1 << log2_cols_b
    uint32_t    res_maj_len     // e.g. CSR x DR -> DR: 1 << log2_cols_b
) {
    for (int i = 0; i < res_maj_len; ++i) {
        // Internal shiftable CsrMV loop
        __sla_inl_issr_sm8_dv_innerp_d(
           a_vals, a_idcs, a_ptrs, a_rows,
           b_vals, b_min_shift,
           res, res_min_stride
        );
        // Advance result and dense column
        b_vals += b_maj_stride;
        res += res_maj_stride;
    }
}


// ============================
//    sv8_sv8_dotp
// ============================

static __attribute__((noinline)) double sla_c_sv8_sv8_dotp(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t    a_len,
    double*     b_vals,
    uint8_t   *  b_idcs,
    uint32_t    b_len,
    double      res_init
) {
    uint8_t* bse_a = a_idcs;
    uint8_t* bse_b = b_idcs;
    uint8_t* a_pte = a_idcs + a_len;
    uint8_t* b_pte = b_idcs + b_len;
    double acc = res_init;
    uint8_t a_idx = *a_idcs;
    uint8_t b_idx = *b_idcs;
    while (1) {
        if (a_idx == b_idx) {
            double arga = a_vals[a_idcs - bse_a];
            double argb = b_vals[b_idcs - bse_b];
            acc += arga * argb;
            ++a_idcs;
            ++b_idcs;
            if (a_idcs == a_pte || b_idcs == b_pte) return acc;
            a_idx = *a_idcs;
            b_idx = *b_idcs;
        }
        while (a_idx > b_idx) {
            ++b_idcs;
            if (b_idcs >= b_pte) return acc;
            b_idx = *b_idcs;
        }
        while (a_idx < b_idx) {
            ++a_idcs;
            if (a_idcs >= a_pte) return acc;
            a_idx = *a_idcs;
        }
    }
}

static __attribute__((noinline)) double sla_opt_sv8_sv8_dotp(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t    a_len,
    double*     b_vals,
    uint8_t   *  b_idcs,
    uint32_t    b_len,
    double      res_init
) {
    if (a_len == 0 || b_len == 0) return res_init;
    asm volatile (
        // Preload first indices
        "lbu     t0, 0(%[aidc])          \n" // t0: *a_idcs
        "lbu     t1, 0(%[bidc])          \n" // t1: *b_idcs
        // Jump to skip block if not match
        "bgtu       t0, t1, 2f              \n"
        "bltu       t0, t1, 3f              \n"
        // MATCH: Load new idx, load value of a to ft0 using tmp t5
    "1:  lbu     t0, 1(%[aidc])     \n"
        "sub        t5, %[aidc], %[aibs]    \n"
        "slli       t5, t5, 3        \n"
        "add        t5,  %[aval], t5        \n"
        "fld        ft0, 0(t5)              \n"
        // Load new idx, load value of b to ft1 using tmp t5
        "sub        t5, %[bidc], %[bibs]    \n"
        "slli       t5, t5, 3        \n"
        "lbu     t1, 1(%[bidc])     \n" // Moved here to avoid load stalls
        "add        t5,  %[bval], t5        \n"
        "fld        ft1, 0(t5)              \n"
        // Increment indices and MAC
        "addi       %[aidc], %[aidc], 1\n"
        "addi       %[bidc], %[bidc], 1\n"
        "fmadd.d    %[acc], ft0, ft1, %[acc]\n"
        // Check if either index stream over (can then be rearranged below)
        "bgeu       %[aidc], %[aipt], 9f    \n"
        "bgeu       %[bidc], %[bipt], 9f    \n"
        // Branch to skip loop unless another match (assumed less likely)
        "bgtu       t0, t1, 2f              \n"
        "bltu       t0, t1, 3f              \n"
        "j          1b                      \n"
        // Advance b while a_idx > b_idx
    "2: lbu      t1, 1(%[bidc])     \n" // Never speculative as checked in block 1
        "addi       %[bidc], %[bidc], 1\n"
        "beq        %[bidc], %[bipt], 9f    \n"
        "bgtu       t0, t1, 2b              \n"
        "beq        t0, t1, 1b              \n" // Jump to block 1 if match
        // Advance a while a_idx < b_idx
    "3: lbu      t0, 1(%[aidc])     \n" // Never speculative as checked in block 1
        "addi       %[aidc], %[aidc], 1\n"
        "beq        %[aidc], %[aipt], 9f    \n"
        "bltu       t0, t1, 3b              \n"
        "beq        t0, t1, 1b              \n" // Jump to block 1 if match
        "j          2b                      \n" // Jump back to block 2
        // Get out
    "9:"
        : [acc]"+&f"(res_init),
          [aidc]"+&r"(a_idcs), [bidc]"+&r"(b_idcs),
          [aibs]"+&r"(a_idcs), [bibs]"+&r"(b_idcs)
        : [aval]"r"(a_vals), [aipt]"r"(a_idcs + a_len),
          [bval]"r"(b_vals), [bipt]"r"(b_idcs + b_len)
        : "memory", "t0", "t1", "t2", "t3", "t4", "t5",
          "ft0", "ft1"
    );
    return res_init;
}

static __attribute__((noinline)) double sla_ssr_sv8_sv8_dotp(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t    a_len,
    double*     b_vals,
    uint8_t   *  b_idcs,
    uint32_t    b_len,
    double      res_init
) {
    return __sla_inl_opt_sv8_sv8_dotp(
        a_vals, a_idcs, a_len,
        b_vals, b_idcs, b_len,
        res_init
    );
}

static __attribute__((noinline)) double sla_sssr_sv8_sv8_dotp(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals,
    uint8_t *    b_idcs,
    uint32_t    b_len,
    double      res_init
) {
    if (a_len == 0 || b_len == 0) return res_init;
    const uint32_t idx_cfg = __RT_SSSR_IDX_CFG(0, 0, __RT_SSSR_IDX_NOMERGE);
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        "fcvt.d.w   ft3, zero                       \n"
        __RT_SSSR_SCFGWI(%[icfg], 31, __RT_SSSR_REG_IDX_CFG)
        __RT_SSSR_SCFGWI(%[aldc], 0, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 0, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[aidc], 0, __RT_SSSR_REG_RPTR_MST_NOSLV)
        __RT_SSSR_SCFGWI(%[bldc], 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[bidc], 1, __RT_SSSR_REG_RPTR_MST_NOSLV)
        // Use 6 reduction registers
        "frep.i     %[sldc], 1, 4, 0b0001    \n"
        "fmv.d      ft4, ft3                        \n"
        "frep.o     %[cm1], 0xa00 | 1, 4, 0b1001    \n"
        "fmadd.d    ft3, ft1, ft0, ft3              \n"
        SLA_REDUCE_FT3_6(%[acc])
        : [acc]"+&f"(res_init)
        : [icfg]"r"(idx_cfg), [cm1]"r"(-1), [sldc]"r"(4),
          [aval]"r"(a_vals), [aidc]"r"(a_idcs), [aldc]"r"(a_len-1),
          [bval]"r"(b_vals), [bidc]"r"(b_idcs), [bldc]"r"(b_len-1)
        : "memory", "ft3", "ft4", "ft5", "ft6", "ft7", "fs0"
    );
    __RT_SSSR_BLOCK_END
    return res_init;
}

// ===========================
//    sv8_sv8_add
// ===========================



static __attribute__((noinline)) uint32_t sla_c_sv8_sv8_add(
    double*     a_vals,
    uint8_t *    a_idcs,
    uint32_t    a_len,
    
    double*     b_vals,
    uint8_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint8_t *    res_idcs
) {
    uint8_t* bse_res = res_idcs;
    uint8_t* a_pte = a_idcs + a_len;
    uint8_t* b_pte = b_idcs + b_len;
    uint8_t a_idx = *a_idcs;
    uint8_t b_idx = *b_idcs;
    // Both a and b not done
    while (a_idcs != a_pte && b_idcs != b_pte) {
        if (a_idx == b_idx) {
            *(res_idcs++) = a_idx;
            *(res_vals++) = *(a_vals++) + *(b_vals++);
            a_idx = *(++a_idcs);
            b_idx = *(++b_idcs);
        }
        else if (a_idx < b_idx) {
            *(res_idcs++) = a_idx;
            *(res_vals++) = *(a_vals++);
            a_idx = *(++a_idcs);
        }
        else {
            *(res_idcs++) = b_idx;
            *(res_vals++) = *(b_vals++);
            b_idx = *(++b_idcs);
        }
    }
    // b done, but not a: dump remainder of a
    while (a_idcs != a_pte) {
        *(res_idcs++) = *(a_idcs++);
        *(res_vals++) = *(a_vals++);
    }
    // a done, but not b: dump remainder of b
    while (b_idcs != b_pte) {
        *(res_idcs++) = *(b_idcs++);
        *(res_vals++) = *(b_vals++);
    }
    // Both a and b done, return lengh
    return res_idcs - bse_res;
}

static __attribute__((noinline)) uint32_t sla_opt_sv8_sv8_add(
    double*     a_vals,
    uint8_t *    a_idcs,
    uint32_t    a_len,
    
    double*     b_vals,
    uint8_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint8_t *    res_idcs
) {
    uint8_t* bse_res = res_idcs;
    asm volatile (
        // PREAMBLE: preload first indices
        "lbu     t0, 0(%[aidc])          \n"
        "lbu     t1, 0(%[bidc])          \n"
        // if one done: skip both-not-done loop
        "beq        %[aidc], %[aipt], 14f   \n"
        "beq        %[bidc], %[bipt], 15f   \n"
        // BOTH NOT DONE REENTRY
    "1:  addi       %[ridc], %[ridc], 1\n"
        "addi       %[rval], %[rval], 8     \n"
        // jump to right single-side path or stay if equal
        "bltu       t0, t1, 2f              \n"
        "bgtu       t0, t1, 3f              \n"
        // INDICES EQUAL: write back index
        "sb     t0, -1(%[ridc])    \n"
        // advance a
        "lbu     t0, 1(%[aidc])     \n"
        "fld        ft0, 0(%[aval])         \n"
        "addi       %[aidc], %[aidc], 1\n"
        "addi       %[aval], %[aval], 8     \n"
        // advance b
        "lbu     t1, 1(%[bidc])     \n"
        "fld        ft1, 0(%[bval])         \n"
        "addi       %[bidc], %[bidc], 1\n"
        "addi       %[bval], %[bval], 8     \n"
        // write back res
        "fadd.d     ft2, ft0, ft1           \n"
        "fsd        ft2, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto correct one-sided loop
        "beq        %[aidc], %[aipt], 15f   \n"
        "bne        %[bidc], %[bipt], 1b    \n"
        "j          4f                      \n"
        // B AHEAD OF A: write a value
    "2:  sb     t0, -1(%[ridc])    \n"
        "lbu     t0, 1(%[aidc])     \n"
        "fld        ft0, 0(%[aval])         \n"
        "addi       %[aidc], %[aidc], 1\n"
        "addi       %[aval], %[aval], 8     \n"
        "fsd        ft0, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], %[aipt], 15f   \n"
        "bne        %[bidc], %[bipt], 1b    \n"
        "j          4f                      \n"
        // A AHEAD OF B: write b value
    "3:  sb     t1, -1(%[ridc])   \n"
        "lbu     t1, 1(%[bidc])     \n"
        "fld        ft1, 0(%[bval])         \n"
        "addi       %[bidc], %[bidc], 1\n"
        "addi       %[bval], %[bval], 8     \n"
        "fsd        ft1, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], %[aipt], 15f   \n"
        "bne        %[bidc], %[bipt], 1b    \n"
        "j          4f                      \n"
        // B DONE, BUT NOT A: guard check whether a done
    "14: beq        %[aidc], %[aipt], 9f    \n"
        // dump remainder of a
    "4:  sb     t0, 0(%[ridc])          \n"
        "lbu     t0, 1(%[aidc])     \n"
        "fld        ft0, 0(%[aval])         \n"
        "addi       %[ridc], %[ridc], 1\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[aidc], %[aidc], 1\n"
        "addi       %[aval], %[aval], 8     \n"
        "fsd        ft0, -8(%[rval])        \n"
        "bne        %[aidc], %[aipt], 4b    \n"
        "j          9f                      \n"
        // A DONE, BUT NOT B: guard check whether b done
    "15: beq        %[bidc], %[bipt], 9f    \n"
        // dump remainder of b
    "5:  sb     t1, 0(%[ridc])          \n"
        "lbu     t1, 1(%[bidc])     \n"
        "fld        ft1, 0(%[bval])         \n"
        "addi       %[ridc], %[ridc], 1\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[bidc], %[bidc], 1\n"
        "addi       %[bval], %[bval], 8     \n"
        "fsd        ft1, -8(%[rval])        \n"
        "bne        %[bidc], %[bipt], 5b    \n"
        // GET OUT
    "9:"
        : [aval]"+&r"(a_vals), [aidc]"+&r"(a_idcs),
          [bval]"+&r"(b_vals), [bidc]"+&r"(b_idcs),
          [rval]"+&r"(res_vals), [ridc]"+&r"(res_idcs)
        : [aipt]"r"(a_idcs + a_len),  [bipt]"r"(b_idcs + b_len)
        : "memory", "t0", "t1", "ft0", "ft1", "ft2"
    );
    return res_idcs - bse_res;
}

static __attribute__((noinline)) uint32_t sla_ssr_sv8_sv8_add(
    double*     a_vals,
    uint8_t *    a_idcs,
    uint32_t    a_len,
    
    double*     b_vals,
    uint8_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint8_t *    res_idcs
) {
    uint8_t* bse_res = res_idcs;
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        // PREAMBLE: set up SSRs
        "li         t0, 8                   \n"
        __RT_SSSR_SCFGWI(t0, 31, __RT_SSSR_REG_STRIDE_0)
        "addi       t0, %[alen], -1         \n"
        __RT_SSSR_SCFGWI(t0, 0, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 0, __RT_SSSR_REG_RPTR_0)
        "addi       t0, %[blen], -1         \n"
        __RT_SSSR_SCFGWI(t0, 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_RPTR_0)
        // compute aipt (t2), bipt (t3)
        "slli       t2, %[alen], 0     \n"
        "add        t2, %[aidc], t2         \n"
        "slli       t3, %[blen], 0     \n"
        "add        t3, %[bidc], t3         \n"
        // preload first indices
        "lbu     t0, 0(%[aidc])          \n"
        "lbu     t1, 0(%[bidc])          \n"
        // if one done: skip both-not-done loop
        "beq        %[aidc], t2, 14f        \n"
        "beq        %[bidc], t3, 15f        \n"
        // BOTH NOT DONE REENTRY
    "1:  addi       %[ridc], %[ridc], 1\n"
        "addi       %[rval], %[rval], 8     \n"
        // jump to right single-side path or stay if equal
        "bltu       t0, t1, 2f              \n"
        "bgtu       t0, t1, 3f              \n"
        // INDICES EQUAL: write back index
        "sb     t0, -1(%[ridc])    \n"
        // advance a
        "lbu     t0, 1(%[aidc])     \n"
        "addi       %[aidc], %[aidc], 1\n"
        // advance b
        "lbu     t1, 1(%[bidc])     \n"
        "addi       %[bidc], %[bidc], 1\n"
        // write back res
        "fadd.d     ft3, ft0, ft1           \n"
        "fsd        ft3, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto correct one-sided loop
        "beq        %[aidc], t2, 15f        \n"
        "bne        %[bidc], t3, 1b         \n"
        "j          4f                      \n"
        // B AHEAD OF A: write a value
    "2:  sb     t0, -1(%[ridc])    \n"
        "lbu     t0, 1(%[aidc])     \n"
        "addi       %[aidc], %[aidc], 1\n"
        "fsd        ft0, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], t2, 15f        \n"
        "bne        %[bidc], t3, 1b         \n"
        "j          4f                      \n"
        // A AHEAD OF B: write b value
    "3:  sb     t1, -1(%[ridc])    \n"
        "lbu     t1, 1(%[bidc])     \n"
        "addi       %[bidc], %[bidc], 1\n"
        "fsd        ft1, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], t2, 15f        \n"
        "bne        %[bidc], t3, 1b         \n"
        "j          4f                      \n"
        // B DONE, BUT NOT A: guard check whether a done
    "14: beq        %[aidc], t2, 9f         \n"
        // dump remainder of a
    "4:  sb     t0, 0(%[ridc])          \n"
        "lbu     t0, 1(%[aidc])     \n"
        "addi       %[ridc], %[ridc], 1\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[aidc], %[aidc], 1\n"
        "fsd        ft0, -8(%[rval])        \n"
        "bne        %[aidc], t2, 4b         \n"
        "j          9f                      \n"
        // A DONE, BUT NOT B: guard check whether b done
    "15: beq        %[bidc], t3, 9f         \n"
        // dump remainder of b
    "5:  sb     t1, 0(%[ridc])          \n"
        "lbu     t1, 1(%[bidc])     \n"
        "addi       %[ridc], %[ridc], 1\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[bidc], %[bidc], 1\n"
        "fsd        ft1, -8(%[rval])        \n"
        "bne        %[bidc], t3, 5b         \n"
        // GET OUT
    "9:"
        : [aval]"+&r"(a_vals), [aidc]"+&r"(a_idcs),
          [bval]"+&r"(b_vals), [bidc]"+&r"(b_idcs),
          [rval]"+&r"(res_vals), [ridc]"+&r"(res_idcs)
        : [alen]"r"(a_len),  [blen]"r"(b_len)
        : "memory", "t0", "t1", "t2", "t3", "ft3"
    );
    __RT_SSSR_BLOCK_END
    return res_idcs - bse_res;
}

static __attribute__((noinline)) uint32_t sla_sssr_sv8_sv8_add(
    double*     a_vals,
    uint8_t *    a_idcs,
    uint32_t    a_len,
    
    double*     b_vals,
    uint8_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint8_t *    res_idcs
) {
    const uint32_t idx_cfg = __RT_SSSR_IDX_CFG(0, 0, __RT_SSSR_IDX_MERGE);
    uint32_t res_len;
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        __RT_SSSR_SCFGWI(%[icfg], 31, __RT_SSSR_REG_IDX_CFG)
        __RT_SSSR_SCFGWI(%[aldc], 0, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 0, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[aidc], 0, __RT_SSSR_REG_RPTR_MST_TOSLV)
        __RT_SSSR_SCFGWI(%[bldc], 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[bidc], 1, __RT_SSSR_REG_RPTR_MST_TOSLV)
        __RT_SSSR_SCFGWI(%[cm1], 2, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[rval], 2, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[ridc], 2,__RT_SSSR_REG_WPTR_SLV)
        "frep.o    %[cm1], 0xa00 | 1, 1, 0  \n"
        "fadd.d    ft2, ft1, ft0            \n"
        // Wait for FPU, read result length
        __RT_FPU_FENCE
        __RT_SSSR_SCFGRI(%[rlen], 2, __RT_SSSR_REG_IDX_ISECT)
        : [rlen]"+r"(res_len)
        : [icfg]"r"(idx_cfg), [cm1]"r"(-1),
          [aval]"r"(a_vals), [aidc]"r"(a_idcs), [aldc]"r"(a_len-1),
          
          [bval]"r"(b_vals), [bidc]"r"(b_idcs), [bldc]"r"(b_len-1),
          [rval]"r"(res_vals), [ridc]"r"(res_idcs)
        : "memory"
    );
    __RT_SSSR_BLOCK_END
    return res_len;
}



static __attribute__((noinline)) uint32_t sla_c_sv8_sv8_add_scale(
    double*     a_vals,
    uint8_t *    a_idcs,
    uint32_t    a_len,
    double a_scale,
    double*     b_vals,
    uint8_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint8_t *    res_idcs
) {
    uint8_t* bse_res = res_idcs;
    uint8_t* a_pte = a_idcs + a_len;
    uint8_t* b_pte = b_idcs + b_len;
    uint8_t a_idx = *a_idcs;
    uint8_t b_idx = *b_idcs;
    // Both a and b not done
    while (a_idcs != a_pte && b_idcs != b_pte) {
        if (a_idx == b_idx) {
            *(res_idcs++) = a_idx;
            *(res_vals++) = a_scale * *(a_vals++) + *(b_vals++);
            a_idx = *(++a_idcs);
            b_idx = *(++b_idcs);
        }
        else if (a_idx < b_idx) {
            *(res_idcs++) = a_idx;
            *(res_vals++) = a_scale * *(a_vals++);
            a_idx = *(++a_idcs);
        }
        else {
            *(res_idcs++) = b_idx;
            *(res_vals++) = *(b_vals++);
            b_idx = *(++b_idcs);
        }
    }
    // b done, but not a: dump remainder of a
    while (a_idcs != a_pte) {
        *(res_idcs++) = *(a_idcs++);
        *(res_vals++) = a_scale * *(a_vals++);
    }
    // a done, but not b: dump remainder of b
    while (b_idcs != b_pte) {
        *(res_idcs++) = *(b_idcs++);
        *(res_vals++) = *(b_vals++);
    }
    // Both a and b done, return lengh
    return res_idcs - bse_res;
}

static __attribute__((noinline)) uint32_t sla_opt_sv8_sv8_add_scale(
    double*     a_vals,
    uint8_t *    a_idcs,
    uint32_t    a_len,
    double a_scale,
    double*     b_vals,
    uint8_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint8_t *    res_idcs
) {
    uint8_t* bse_res = res_idcs;
    asm volatile (
        // PREAMBLE: preload first indices
        "lbu     t0, 0(%[aidc])          \n"
        "lbu     t1, 0(%[bidc])          \n"
        // if one done: skip both-not-done loop
        "beq        %[aidc], %[aipt], 14f   \n"
        "beq        %[bidc], %[bipt], 15f   \n"
        // BOTH NOT DONE REENTRY
    "1:  addi       %[ridc], %[ridc], 1\n"
        "addi       %[rval], %[rval], 8     \n"
        // jump to right single-side path or stay if equal
        "bltu       t0, t1, 2f              \n"
        "bgtu       t0, t1, 3f              \n"
        // INDICES EQUAL: write back index
        "sb     t0, -1(%[ridc])    \n"
        // advance a
        "lbu     t0, 1(%[aidc])     \n"
        "fld        ft0, 0(%[aval])         \n"
        "addi       %[aidc], %[aidc], 1\n"
        "addi       %[aval], %[aval], 8     \n"
        // advance b
        "lbu     t1, 1(%[bidc])     \n"
        "fld        ft1, 0(%[bval])         \n"
        "addi       %[bidc], %[bidc], 1\n"
        "addi       %[bval], %[bval], 8     \n"
        // write back res
        "fmadd.d    ft2, %[ascl], ft1, ft0  \n"
        "fsd        ft2, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto correct one-sided loop
        "beq        %[aidc], %[aipt], 15f   \n"
        "bne        %[bidc], %[bipt], 1b    \n"
        "j          4f                      \n"
        // B AHEAD OF A: write a value
    "2:  sb     t0, -1(%[ridc])    \n"
        "lbu     t0, 1(%[aidc])     \n"
        "fld        ft0, 0(%[aval])         \n"
        "addi       %[aidc], %[aidc], 1\n"
        "addi       %[aval], %[aval], 8     \n"
        "fmul.d     ft3, %[ascl], ft0       \n"
        "fsd        ft3, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], %[aipt], 15f   \n"
        "bne        %[bidc], %[bipt], 1b    \n"
        "j          4f                      \n"
        // A AHEAD OF B: write b value
    "3:  sb     t1, -1(%[ridc])   \n"
        "lbu     t1, 1(%[bidc])     \n"
        "fld        ft1, 0(%[bval])         \n"
        "addi       %[bidc], %[bidc], 1\n"
        "addi       %[bval], %[bval], 8     \n"
        "fsd        ft1, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], %[aipt], 15f   \n"
        "bne        %[bidc], %[bipt], 1b    \n"
        "j          4f                      \n"
        // B DONE, BUT NOT A: guard check whether a done
    "14: beq        %[aidc], %[aipt], 9f    \n"
        // dump remainder of a
    "4:  sb     t0, 0(%[ridc])          \n"
        "lbu     t0, 1(%[aidc])     \n"
        "fld        ft0, 0(%[aval])         \n"
        "addi       %[ridc], %[ridc], 1\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[aidc], %[aidc], 1\n"
        "addi       %[aval], %[aval], 8     \n"
        "fmul.d     ft3, %[ascl], ft0       \n"
        "fsd        ft3, -8(%[rval])        \n"
        "bne        %[aidc], %[aipt], 4b    \n"
        "j          9f                      \n"
        // A DONE, BUT NOT B: guard check whether b done
    "15: beq        %[bidc], %[bipt], 9f    \n"
        // dump remainder of b
    "5:  sb     t1, 0(%[ridc])          \n"
        "lbu     t1, 1(%[bidc])     \n"
        "fld        ft1, 0(%[bval])         \n"
        "addi       %[ridc], %[ridc], 1\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[bidc], %[bidc], 1\n"
        "addi       %[bval], %[bval], 8     \n"
        "fsd        ft1, -8(%[rval])        \n"
        "bne        %[bidc], %[bipt], 5b    \n"
        // GET OUT
    "9:"
        : [aval]"+&r"(a_vals), [aidc]"+&r"(a_idcs),
          [bval]"+&r"(b_vals), [bidc]"+&r"(b_idcs),
          [rval]"+&r"(res_vals), [ridc]"+&r"(res_idcs)
        : [aipt]"r"(a_idcs + a_len), [ascl]"r"(a_scale), [bipt]"r"(b_idcs + b_len)
        : "memory", "t0", "t1", "ft0", "ft1", "ft2"
    );
    return res_idcs - bse_res;
}

static __attribute__((noinline)) uint32_t sla_ssr_sv8_sv8_add_scale(
    double*     a_vals,
    uint8_t *    a_idcs,
    uint32_t    a_len,
    double a_scale,
    double*     b_vals,
    uint8_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint8_t *    res_idcs
) {
    uint8_t* bse_res = res_idcs;
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        // PREAMBLE: set up SSRs
        "li         t0, 8                   \n"
        __RT_SSSR_SCFGWI(t0, 31, __RT_SSSR_REG_STRIDE_0)
        "addi       t0, %[alen], -1         \n"
        __RT_SSSR_SCFGWI(t0, 0, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 0, __RT_SSSR_REG_RPTR_0)
        "addi       t0, %[blen], -1         \n"
        __RT_SSSR_SCFGWI(t0, 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_RPTR_0)
        // compute aipt (t2), bipt (t3)
        "slli       t2, %[alen], 0     \n"
        "add        t2, %[aidc], t2         \n"
        "slli       t3, %[blen], 0     \n"
        "add        t3, %[bidc], t3         \n"
        // preload first indices
        "lbu     t0, 0(%[aidc])          \n"
        "lbu     t1, 0(%[bidc])          \n"
        // if one done: skip both-not-done loop
        "beq        %[aidc], t2, 14f        \n"
        "beq        %[bidc], t3, 15f        \n"
        // BOTH NOT DONE REENTRY
    "1:  addi       %[ridc], %[ridc], 1\n"
        "addi       %[rval], %[rval], 8     \n"
        // jump to right single-side path or stay if equal
        "bltu       t0, t1, 2f              \n"
        "bgtu       t0, t1, 3f              \n"
        // INDICES EQUAL: write back index
        "sb     t0, -1(%[ridc])    \n"
        // advance a
        "lbu     t0, 1(%[aidc])     \n"
        "addi       %[aidc], %[aidc], 1\n"
        // advance b
        "lbu     t1, 1(%[bidc])     \n"
        "addi       %[bidc], %[bidc], 1\n"
        // write back res
        "fmadd.d    ft3, %[ascl], ft1, ft0  \n"
        "fsd        ft3, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto correct one-sided loop
        "beq        %[aidc], t2, 15f        \n"
        "bne        %[bidc], t3, 1b         \n"
        "j          4f                      \n"
        // B AHEAD OF A: write a value
    "2:  sb     t0, -1(%[ridc])    \n"
        "lbu     t0, 1(%[aidc])     \n"
        "addi       %[aidc], %[aidc], 1\n"
        "fmul.d     ft3, %[ascl], ft0       \n"
        "fsd        ft3, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], t2, 15f        \n"
        "bne        %[bidc], t3, 1b         \n"
        "j          4f                      \n"
        // A AHEAD OF B: write b value
    "3:  sb     t1, -1(%[ridc])    \n"
        "lbu     t1, 1(%[bidc])     \n"
        "addi       %[bidc], %[bidc], 1\n"
        "fsd        ft1, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], t2, 15f        \n"
        "bne        %[bidc], t3, 1b         \n"
        "j          4f                      \n"
        // B DONE, BUT NOT A: guard check whether a done
    "14: beq        %[aidc], t2, 9f         \n"
        // dump remainder of a
    "4:  sb     t0, 0(%[ridc])          \n"
        "lbu     t0, 1(%[aidc])     \n"
        "addi       %[ridc], %[ridc], 1\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[aidc], %[aidc], 1\n"
        "fmul.d     ft3, %[ascl], ft0       \n"
        "fsd        ft3, -8(%[rval])        \n"
        "bne        %[aidc], t2, 4b         \n"
        "j          9f                      \n"
        // A DONE, BUT NOT B: guard check whether b done
    "15: beq        %[bidc], t3, 9f         \n"
        // dump remainder of b
    "5:  sb     t1, 0(%[ridc])          \n"
        "lbu     t1, 1(%[bidc])     \n"
        "addi       %[ridc], %[ridc], 1\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[bidc], %[bidc], 1\n"
        "fsd        ft1, -8(%[rval])        \n"
        "bne        %[bidc], t3, 5b         \n"
        // GET OUT
    "9:"
        : [aval]"+&r"(a_vals), [aidc]"+&r"(a_idcs),
          [bval]"+&r"(b_vals), [bidc]"+&r"(b_idcs),
          [rval]"+&r"(res_vals), [ridc]"+&r"(res_idcs)
        : [alen]"r"(a_len), [ascl]"r"(a_scale), [blen]"r"(b_len)
        : "memory", "t0", "t1", "t2", "t3", "ft3"
    );
    __RT_SSSR_BLOCK_END
    return res_idcs - bse_res;
}

static __attribute__((noinline)) uint32_t sla_sssr_sv8_sv8_add_scale(
    double*     a_vals,
    uint8_t *    a_idcs,
    uint32_t    a_len,
    double a_scale,
    double*     b_vals,
    uint8_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint8_t *    res_idcs
) {
    const uint32_t idx_cfg = __RT_SSSR_IDX_CFG(0, 0, __RT_SSSR_IDX_MERGE);
    uint32_t res_len;
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        __RT_SSSR_SCFGWI(%[icfg], 31, __RT_SSSR_REG_IDX_CFG)
        __RT_SSSR_SCFGWI(%[aldc], 0, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 0, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[aidc], 0, __RT_SSSR_REG_RPTR_MST_TOSLV)
        __RT_SSSR_SCFGWI(%[bldc], 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[bidc], 1, __RT_SSSR_REG_RPTR_MST_TOSLV)
        __RT_SSSR_SCFGWI(%[cm1], 2, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[rval], 2, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[ridc], 2,__RT_SSSR_REG_WPTR_SLV)
        "frep.o    %[cm1], 0xa00 | 1, 1, 0  \n"
        "fmadd.d   ft2, %[ascl], ft1, ft0   \n"
        // Wait for FPU, read result length
        __RT_FPU_FENCE
        __RT_SSSR_SCFGRI(%[rlen], 2, __RT_SSSR_REG_IDX_ISECT)
        : [rlen]"+r"(res_len)
        : [icfg]"r"(idx_cfg), [cm1]"r"(-1),
          [aval]"r"(a_vals), [aidc]"r"(a_idcs), [aldc]"r"(a_len-1),
          [ascl]"r"(a_scale),
          [bval]"r"(b_vals), [bidc]"r"(b_idcs), [bldc]"r"(b_len-1),
          [rval]"r"(res_vals), [ridc]"r"(res_idcs)
        : "memory"
    );
    __RT_SSSR_BLOCK_END
    return res_len;
}


// ================================
//    sm8_sv8_innerp_d
// ================================



static __attribute__((noinline)) void sla_c_sm8_sv8_innerp_d(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint8_t *    b_idcs,
    uint32_t    b_len,
    double *    res,
    uint32_t    res_stride,
    double *    res_init,
    uint32_t    res_init_stride
) {
    uint32_t rstart = a_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t rend = a_ptrs[r+1];
        *res = __sla_inl_c_sv8_sv8_dotp(
            a_vals + rstart, a_idcs + rstart, rend - rstart,
            b_vals, b_idcs, b_len,
            *res_init
        );
        res += res_stride;
        res_init += res_init_stride;
        rstart = rend;
    }
}


static __attribute__((noinline)) void sla_opt_sm8_sv8_innerp_d(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint8_t *    b_idcs,
    uint32_t    b_len,
    double *    res,
    uint32_t    res_stride,
    double *    res_init,
    uint32_t    res_init_stride
) {
    uint32_t rstart = a_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t rend = a_ptrs[r+1];
        *res = __sla_inl_opt_sv8_sv8_dotp(
            a_vals + rstart, a_idcs + rstart, rend - rstart,
            b_vals, b_idcs, b_len,
            *res_init
        );
        res += res_stride;
        res_init += res_init_stride;
        rstart = rend;
    }
}


static __attribute__((noinline)) void sla_ssr_sm8_sv8_innerp_d(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint8_t *    b_idcs,
    uint32_t    b_len,
    double *    res,
    uint32_t    res_stride,
    double *    res_init,
    uint32_t    res_init_stride
) {
    uint32_t rstart = a_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t rend = a_ptrs[r+1];
        *res = __sla_inl_ssr_sv8_sv8_dotp(
            a_vals + rstart, a_idcs + rstart, rend - rstart,
            b_vals, b_idcs, b_len,
            *res_init
        );
        res += res_stride;
        res_init += res_init_stride;
        rstart = rend;
    }
}


static __attribute__((noinline)) void sla_sssr_sm8_sv8_innerp_d(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint8_t *    b_idcs,
    uint32_t    b_len,
    double *    res,
    uint32_t    res_stride,
    double *    res_init,
    uint32_t    res_init_stride
) {
    uint32_t rstart = a_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t rend = a_ptrs[r+1];
        *res = __sla_inl_sssr_sv8_sv8_dotp(
            a_vals + rstart, a_idcs + rstart, rend - rstart,
            b_vals, b_idcs, b_len,
            *res_init
        );
        res += res_stride;
        res_init += res_init_stride;
        rstart = rend;
    }
}


// ===========================
//    sm8_sm8_add
// ===========================



static __attribute__((noinline)) void sla_c_sm8_sm8_add(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint8_t *    b_idcs,
    uint32_t *  b_ptrs,
    double *    c_vals,
    uint8_t *    c_idcs,
    uint32_t *  c_ptrs,
    uint32_t    c_rstart    // Usually zero
) {
    *(c_ptrs++) = c_rstart;
    uint32_t a_rstart = a_ptrs[0];
    uint32_t b_rstart = b_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t a_rend = a_ptrs[r+1];
        uint32_t b_rend = b_ptrs[r+1];
        uint32_t c_rlen = __sla_inl_c_sv8_sv8_add(
            a_vals + a_rstart, a_idcs + a_rstart, a_rend - a_rstart,
            b_vals + b_rstart, b_idcs + b_rstart, b_rend - b_rstart,
            c_vals, c_idcs
        );
        c_vals += c_rlen;
        c_idcs += c_rlen;
        c_rstart += c_rlen;
        *(c_ptrs++) = c_rstart;
        a_rstart = a_rend;
        b_rstart = b_rend;
    }
}


static __attribute__((noinline)) void sla_opt_sm8_sm8_add(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint8_t *    b_idcs,
    uint32_t *  b_ptrs,
    double *    c_vals,
    uint8_t *    c_idcs,
    uint32_t *  c_ptrs,
    uint32_t    c_rstart    // Usually zero
) {
    *(c_ptrs++) = c_rstart;
    uint32_t a_rstart = a_ptrs[0];
    uint32_t b_rstart = b_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t a_rend = a_ptrs[r+1];
        uint32_t b_rend = b_ptrs[r+1];
        uint32_t c_rlen = __sla_inl_opt_sv8_sv8_add(
            a_vals + a_rstart, a_idcs + a_rstart, a_rend - a_rstart,
            b_vals + b_rstart, b_idcs + b_rstart, b_rend - b_rstart,
            c_vals, c_idcs
        );
        c_vals += c_rlen;
        c_idcs += c_rlen;
        c_rstart += c_rlen;
        *(c_ptrs++) = c_rstart;
        a_rstart = a_rend;
        b_rstart = b_rend;
    }
}


static __attribute__((noinline)) void sla_ssr_sm8_sm8_add(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint8_t *    b_idcs,
    uint32_t *  b_ptrs,
    double *    c_vals,
    uint8_t *    c_idcs,
    uint32_t *  c_ptrs,
    uint32_t    c_rstart    // Usually zero
) {
    *(c_ptrs++) = c_rstart;
    uint32_t a_rstart = a_ptrs[0];
    uint32_t b_rstart = b_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t a_rend = a_ptrs[r+1];
        uint32_t b_rend = b_ptrs[r+1];
        uint32_t c_rlen = __sla_inl_ssr_sv8_sv8_add(
            a_vals + a_rstart, a_idcs + a_rstart, a_rend - a_rstart,
            b_vals + b_rstart, b_idcs + b_rstart, b_rend - b_rstart,
            c_vals, c_idcs
        );
        c_vals += c_rlen;
        c_idcs += c_rlen;
        c_rstart += c_rlen;
        *(c_ptrs++) = c_rstart;
        a_rstart = a_rend;
        b_rstart = b_rend;
    }
}


static __attribute__((noinline)) void sla_sssr_sm8_sm8_add(
    double *    a_vals,
    uint8_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint8_t *    b_idcs,
    uint32_t *  b_ptrs,
    double *    c_vals,
    uint8_t *    c_idcs,
    uint32_t *  c_ptrs,
    uint32_t    c_rstart    // Usually zero
) {
    *(c_ptrs++) = c_rstart;
    uint32_t a_rstart = a_ptrs[0];
    uint32_t b_rstart = b_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t a_rend = a_ptrs[r+1];
        uint32_t b_rend = b_ptrs[r+1];
        uint32_t c_rlen = __sla_inl_sssr_sv8_sv8_add(
            a_vals + a_rstart, a_idcs + a_rstart, a_rend - a_rstart,
            b_vals + b_rstart, b_idcs + b_rstart, b_rend - b_rstart,
            c_vals, c_idcs
        );
        c_vals += c_rlen;
        c_idcs += c_rlen;
        c_rstart += c_rlen;
        *(c_ptrs++) = c_rstart;
        a_rstart = a_rend;
        b_rstart = b_rend;
    }
}



// ======================
//    sv16_dv_dotp
// ======================

static __attribute__((noinline)) double sla_c_sv16_dv_dotp(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals,
    double      res_init
) {
    for (int i = 0; i < a_len; ++i) {
        res_init += a_vals[i] * b_vals[a_idcs[i]];
    }
    return res_init;
}

static __attribute__((noinline)) double sla_opt_sv16_dv_dotp(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals,
    double      res_init
) {
    asm volatile (
        "lhu t0, 0(%[aidc])          \n"
    "1:  lhu t1, 2(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 2\n"
        "addi   %[aval], %[aval], 8     \n"
        "fld    ft0, -8(%[aval])        \n"
        SLA_INDIR_FMA(%[acc], 0, t0, ft0, %[bval], ft1)
        "beq    %[avpt], %[aval], 2f    \n"
        "lhu t0, 2(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 2\n"
        "addi   %[aval], %[aval], 8     \n"
        "fld    ft0, -8(%[aval])        \n"
        SLA_INDIR_FMA(%[acc], 0, t1, ft0, %[bval], ft1)
        "bne    %[avpt], %[aval], 1b    \n 2:"
        : [acc]"+&f"(res_init), [aidc]"+&r"(a_idcs), [aval]"+&r"(a_vals)
        : [avpt]"r"(a_vals + a_len), [bval]"r"(b_vals)
        : "memory", "t0", "t1", "ft0", "ft1"
    );
    return res_init;
}

static __attribute__((noinline)) double sla_ssr_sv16_dv_dotp(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals,
    double      res_init
) {
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        __RT_SSSR_SCFGWI(%[c8], 1, __RT_SSSR_REG_STRIDE_0)
        __RT_SSSR_SCFGWI(%[aldc], 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 1, __RT_SSSR_REG_RPTR_0)
        "lhu t0, 0(%[aidc])          \n"
    "1:  lhu t1, 2(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 2\n"
        SLA_INDIR_FMA(%[acc], 0, t0, ft1, %[bval], ft3)
        "beq    %[aipt], %[aidc], 2f    \n"
        "lhu t0, 2(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 2\n"
        SLA_INDIR_FMA(%[acc], 0, t1, ft1, %[bval], ft3)
        "bne    %[aipt], %[aidc], 1b    \n 2:"
        : [acc]"+&f"(res_init), [aidc]"+&r"(a_idcs), [aval]"+&r"(a_vals)
        : [aldc]"r"(a_len - 1), [aipt]"r"(a_idcs + a_len), [bval]"r"(b_vals), [c8]"r"(8)
        : "memory", "t0", "t1", "ft3"
    );
    __RT_SSSR_BLOCK_END
    return res_init;
}

static __attribute__((noinline)) double sla_issr_sv16_dv_dotp(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals,
    double      res_init
) {
    if (a_len == 0) return res_init;
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        "fcvt.d.w   ft3, zero               \n"
        __RT_SSSR_SCFGWI(%[bstr], 0, __RT_SSSR_REG_STRIDE_0)
        __RT_SSSR_SCFGWI(%[icfg], 1, __RT_SSSR_REG_IDX_CFG)
        __RT_SSSR_SCFGWI(%[aldc], 31, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[aidc], 1, __RT_SSSR_REG_RPTR_INDIR)
        __RT_SSSR_SCFGWI(%[aval], 0, __RT_SSSR_REG_RPTR_0)
        // Use 5 reduction registers
        "frep.i     %[sldc], 1, 3, 0b0001   \n"
        "fmv.d      ft4, ft3                \n"
        "frep.o     %[aldc], 1, 4, 0b1001   \n"
        "fmadd.d    ft3, ft1, ft0, ft3      \n"
        SLA_REDUCE_FT3_5(%[acc])
        : [acc]"+&f"(res_init)
        : [aval]"r"(a_vals), [aidc]"r"(a_idcs), [aldc]"r"(a_len-1),
          [bval]"r"(b_vals), [icfg]"r"(1), [bstr]"r"(8), [sldc]"r"(3)
        : "memory", "ft3", "ft4", "ft5", "ft6", "ft7", "fs0"
    );
    __RT_SSSR_BLOCK_END
    return res_init;
}

// ======================
//    sv16_dv_accum
// ======================

// Results will be accumulated onto b_vals.
// If the trget result is *not* b_vals, b_vals must be copied beforehand!

static __attribute__((noinline)) void sla_c_sv16_dv_accum(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals
) {
    for (int i = 0; i < a_len; ++i) {
        double* b_val = b_vals + a_idcs[i];
        *b_val = a_vals[i] + *b_val;
    }
}

static __attribute__((noinline)) void sla_opt_sv16_dv_accum(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals
) {
    asm volatile (
        "lhu t0, 0(%[aidc])          \n"
    "1:  lhu t1, 2(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 2\n"
        "addi   %[aval], %[aval], 8     \n"
        "fld    ft0, -8(%[aval])        \n"
        SLA_INDIR_FADD(ft2, 0, t0, ft0, %[bval], ft1)
        "fsd     ft2, 0(t0)             \n"
        "beq    %[avpt], %[aval], 2f    \n"
        "lhu t0, 2(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 2\n"
        "addi   %[aval], %[aval], 8     \n"
        "fld    ft0, -8(%[aval])        \n"
        SLA_INDIR_FADD(ft2, 0, t1, ft0, %[bval], ft1)
        "fsd     ft2, 0(t1)             \n"
        "bne    %[avpt], %[aval], 1b    \n 2:"
        : [aidc]"+&r"(a_idcs), [aval]"+&r"(a_vals)
        : [avpt]"r"(a_vals + a_len), [bval]"r"(b_vals)
        : "memory", "t0", "t1", "ft0", "ft1", "ft2"
    );
}

static __attribute__((noinline)) void sla_ssr_sv16_dv_accum(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals
) {
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        __RT_SSSR_SCFGWI(%[c8], 1, __RT_SSSR_REG_STRIDE_0)
        __RT_SSSR_SCFGWI(%[aldc], 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 1, __RT_SSSR_REG_RPTR_0)
        "lhu t0, 0(%[aidc])          \n"
    "1:  lhu t1, 2(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 2\n"
        SLA_INDIR_FADD(ft4, 0, t0, ft1, %[bval], ft3)
        "fsd     ft4, 0(t0)             \n"
        "beq    %[aipt], %[aidc], 2f    \n"
        "lhu t0, 2(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 2\n"
        SLA_INDIR_FADD(ft4, 0, t1, ft1, %[bval], ft3)
        "fsd     ft4, 0(t1)             \n"
        "bne    %[aipt], %[aidc], 1b    \n 2:"
        : [aidc]"+&r"(a_idcs), [aval]"+&r"(a_vals)
        : [aldc]"r"(a_len - 1), [aipt]"r"(a_idcs + a_len), [bval]"r"(b_vals), [c8]"r"(8)
        : "memory", "t0", "t1", "ft3", "ft4"
    );
    __RT_SSSR_BLOCK_END
}

static __attribute__((noinline)) void sla_issr_sv16_dv_accum(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals
) {
    if (a_len == 0) return;
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        __RT_SSSR_SCFGWI(%[bstr], 2, __RT_SSSR_REG_STRIDE_0)
        __RT_SSSR_SCFGWI(%[icfg], 31, __RT_SSSR_REG_IDX_CFG)
        __RT_SSSR_SCFGWI(%[aldc], 31, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[aidc], 1, __RT_SSSR_REG_RPTR_INDIR)
        __RT_SSSR_SCFGWI(%[bval], 0, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[aidc], 0, __RT_SSSR_REG_WPTR_INDIR)
        __RT_SSSR_SCFGWI(%[aval], 2, __RT_SSSR_REG_RPTR_0)
        "frep.o     %[aldc], 1, 1, 0    \n"
        "fadd.d     ft0, ft1, ft2       \n"
        ::[aval]"r"(a_vals), [aidc]"r"(a_idcs), [aldc]"r"(a_len-1),
          [bval]"r"(b_vals), [icfg]"r"(1), [bstr]"r"(8), [sldc]"r"(3)
        : "memory"
    );
    __RT_SSSR_BLOCK_END
}

// ==========================
//    sm16_dv_innerp_d
// ==========================

static __attribute__((noinline)) void sla_c_sm16_dv_innerp_d(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_shift,
    double *    res,
    uint32_t    res_stride
) {
    for (int r = 0; r < a_rows; ++r) {
        double acc = 0.0;
        for (int e = a_ptrs[r]; e < a_ptrs[r+1]; ++e) {
            acc += a_vals[e]*b_vals[a_idcs[e] << b_shift];
        }
        *res = acc;
        res += res_stride;
    }
}

static __attribute__((noinline)) void sla_opt_sm16_dv_innerp_d(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_shift,
    double *    res,
    uint32_t    res_stride
) {
    if (a_rows == 0) return;
    asm volatile (
        // Make copies of result and base address, Preload first row pointer
        "lw     t3, 0(%[aptr])      \n"
        "addi   %[aptr], %[aptr], 4 \n"
        "lw     t2, 0(%[aptr])      \n"
        "slli   t4, t3, 0x3         \n"
        "slli   t1, t3, 1      \n"
        "add    t4, t4, %[aval]     \n"
        "add    t1, t1, %[aidc]     \n"
        "fmv.d  ft3, %[f0]          \n"
        "ble    t2, t3, 2f          \n"
        "j      3f                  \n"
        // Outer loop over rows (previous result store here)
    "0:  lw     t2, 4(%[aptr])      \n"
        "addi   %[aptr], %[aptr], 4 \n"
        "fsd    ft3, 0 (%[res])     \n"
        "add    %[res], %[res], %[rstr] \n"
        "fmv.d  ft3, %[f0]          \n"
        "ble    t2, t3, 2f          \n"
        // Inner loop setup: skipped on empty row
    "3:  lhu t5, 0(t1)           \n"
        "mv     t3, t2              \n"
        "slli   t2, t2, 0x3         \n"
        "add    t2,  t2, %[aval]    \n"
        // Inner loop over elements in row
    "1:  addi   t1, t1, 2      \n"
        "lhu t0, 0(t1)           \n"
        "addi   t4, t4, 8           \n"
        "fld    ft0, -8(t4)         \n"
        SLA_INDIR_REG_FMA(ft3, 0, t5, ft0, %[bval], ft1, %[bshf])
        "beq    t2, t4, 2f          \n"
        "addi   t1, t1, 2      \n"
        "lhu t5, 0(t1)           \n"
        "addi   t4, t4, 8           \n"
        "fld    ft0, -8(t4)         \n"
        SLA_INDIR_REG_FMA(ft3, 0, t0, ft0, %[bval], ft1, %[bshf])
        "bne    t2, t4, 1b          \n"
        // Iterate row or store final value
    "2:  bne    %[aptr], %[apte], 0b\n"
        "fsd    ft3, 0 (%[res])     \n"
        : [res]"+&r"(res), [aptr]"+&r"(a_ptrs)
        : [apte]"r"(a_ptrs+a_rows), [aval]"r"(a_vals), [aidc]"r"(a_idcs), [bval]"r"(b_vals),
          [f0]"f"(0.0), [rstr]"r"(res_stride << 3), [bshf]"r"(b_shift + 3)
        : "memory", "t0", "t1", "t2", "t3", "t4", "t5", "ft0", "ft1", "ft3"
    );
}

static __attribute__((noinline)) void sla_ssr_sm16_dv_innerp_d(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_shift,
    double *    res,
    uint32_t    res_stride
) {
    if (a_rows == 0) return;
    uint32_t a_ptrs0 = a_ptrs[0];
    uint32_t * a_ptrsl = a_ptrs + a_rows;
    uint32_t len = *a_ptrsl - a_ptrs0 - 1;
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        // If no elements in rows: skip SSR setup
        "beqz   %[len], 55f         \n"
        // Set up SSR 0
        "li     t0, 8               \n"
        __RT_SSSR_SCFGWI(t0, 1, __RT_SSSR_REG_STRIDE_0)
        __RT_SSSR_SCFGWI(%[len], 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 1, __RT_SSSR_REG_RPTR_0)
        // Make copies of result and base address, Preload first row pointer
    "55: lw     t3, 0(%[aptr])      \n"
        "addi   %[aptr], %[aptr], 4 \n"
        "lw     t2, 0(%[aptr])      \n"
        "slli   t1, t3, 1      \n"
        "add    t1, t1, %[aidc]     \n"
        "fmv.d  ft3, %[f0]          \n"
        // Enable SSRs
        "ble    t2, t3, 2f          \n"
        "j      3f                  \n"
        // Outer loop over rows (previous result store here)
    "0:  lw     t2, 4(%[aptr])      \n"
        "addi   %[aptr], %[aptr], 4 \n"
        "fsd    ft3, 0 (%[res])     \n"
        "add    %[res], %[res], %[rstr] \n"
        "fmv.d  ft3, %[f0]          \n"
        "ble    t2, t3, 2f          \n"
        // Inner loop setup: skipped on empty row
    "3:  lhu t5, 0(t1)           \n"
        "mv     t3, t2              \n"
        "lhu t0, 2(t1)      \n"
        "slli   t2, t2, 1      \n"
        "add    t2,  t2, %[aidc]    \n"
    "1:  addi   t1, t1, 2      \n"
        "lhu t6, 2(t1)      \n"
        SLA_INDIR_REG_FMA(ft3, 0, t5, ft1, %[bval], ft4, %[bshf])
        "beq    t2, t1, 2f          \n"
        "addi   t1, t1, 2      \n"
        "lhu t5, 2(t1)      \n"
        SLA_INDIR_REG_FMA(ft3, 0, t0, ft1, %[bval], ft4, %[bshf])
        "beq    t2, t1, 2f          \n"
        "addi   t1, t1, 2      \n"
        "lhu t0, 2(t1)      \n"
        SLA_INDIR_REG_FMA(ft3, 0, t6, ft1, %[bval], ft4, %[bshf])
        "bne    t2, t1, 1b          \n"
        // Iterate row or store final value
    "2:  bne    %[aptr], %[aptl], 0b\n"
        "fsd    ft3, 0 (%[res])     \n"
        : [res]"+&r"(res), [aptr]"+&r"(a_ptrs)
        : [aptl]"r"(a_ptrsl), [aval]"r"(a_vals+a_ptrs0), [aidc]"r"(a_idcs), [bval]"r"(b_vals),
          [f0]"f"(0.0), [len]"r"(len), [rstr]"r"(res_stride << 3), [bshf]"r"(b_shift + 3)
        : "memory", "t0", "t1", "t2", "t3", "t5", "t6", "ft3", "ft4"
    );
    __RT_SSSR_BLOCK_END
}

static __attribute__((noinline)) void sla_issr_sm16_dv_innerp_d(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_shift,
    double *    res,
    uint32_t    res_stride
) {
    const uint32_t* rlst = a_ptrs + a_rows;
    __rt_sssr_cfg_write(__RT_SSSR_IDX_CFG(1,b_shift,0), 1, __RT_SSSR_REG_IDX_CFG);
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        // Load base row pointer
        "lw         t4, 0(%[rptr])      \n"
        // Handle empty cases
        "lw         t6, 0(%[rlst])      \n"
        "beq        %[rptr], %[rlst], 10f \n"   // No rows: exit
        "beq        t4, t6, 55f         \n"     // No nonzeroes: go through motions to write zeros without SSR setup
        // SSR setup
        "sub        t6, t6, t4          \n"
        "addi       t6, t6, -1          \n"     // prestore nnz-1
        __RT_SSSR_SCFGWI(t6, 31, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_IDX_BASE)
        "li         t6, 8               \n"     // prestore 8
        __RT_SSSR_SCFGWI(t6, 0, __RT_SSSR_REG_STRIDE_0)
        "slli       t6, t4, 1           \n"
        "add        t6, %[aidc], t6     \n"     // offset indices to first row
        __RT_SSSR_SCFGWI(t6, 1, __RT_SSSR_REG_RPTR_INDIR)
        "slli       t6, t4, 3           \n"
        "add        t6, %[aval], t6     \n"     // Offset values to first row
        __RT_SSSR_SCFGWI(t6, 0, __RT_SSSR_REG_RPTR_0)
        // Prepare first iteration: load row end pointer, initialize ft3
    "55: lw         t5, 4(%[rptr])      \n"
        "fmv.d      ft3, %[f0]          \n"
        "j          11f                 \n"
        // Row loop reentry: iterate result
    "9:  add        %[res], %[res], %[rstr]\n"
        // Row loop start
    "11: addi       %[rptr], %[rptr], 4 \n"
        "ble        t5, t4, 0f          \n"     // a_ptrs[r+1] == a_ptrs[r] --> empty
        "sub        t6, t5, t4          \n"
        "mv         t4, t5              \n"
        "lw         t5, 4(%[rptr])      \n"
        "fmadd.d    ft4, ft1, ft0, %[f0]\n"
        "beq        t6, %[c1], 1f       \n"     // a_ptrs[r+1] == a_ptrs[r] + 1 --> 1 elem
        "beq        t6, %[c2], 2f       \n"     // a_ptrs[r+1] == a_ptrs[r] + 1 --> 2 elems
        "beq        t6, %[c3], 3f       \n"     // a_ptrs[r+1] == a_ptrs[r] + 1 --> 3 elems

        // Computes on ft3..ft7 (5 regs)
        "frep.i     %[c2], 1, 3, 0b001  \n"
        "fmadd.d    ft5, ft1, ft0, %[f0]\n"
        "beq        t6, %[c4], 4f       \n"     // a_ptrs[r+1] == a_ptrs[r] + 1 --> 4 elems
        "addi       t6, t6, -5          \n"
        "frep.o     t6, 1, 4, 0b1001    \n"
        "fmadd.d    ft3, ft1, ft0, ft3  \n"
        SLA_REDUCE_FT3_5(ft4)

        "fmv.d      ft3, %[f0]          \n"     // Reset reg here to relax reduction dependency
        "fsd        ft4, 0 (%[res])     \n"
        "bne        %[rptr], %[rlst], 9b\n"
        "j          10f                 \n"
        // For <4 elements, reduction not worth the overhead
    "3:  fmadd.d    ft4, ft1, ft0, ft4  \n"
    "2:  fmadd.d    ft4, ft1, ft0, ft4  \n"
    "1:  fsd        ft4, 0 (%[res])     \n"
        "bne        %[rptr], %[rlst], 9b\n"
        "j          10f                 \n"
    "0:  mv         t4, t5              \n"
        "lw         t5, 4(%[rptr])      \n"
        "fsd        %[f0], 0 (%[res])   \n"
        "bne        %[rptr], %[rlst], 9b\n"
        "j          10f                 \n"

        // For 4+ elements, reduce
    "4:" SLA_REDUCE_FT4_4(ft4)
        "fsd        ft4, 0 (%[res])     \n"
        "bne        %[rptr], %[rlst], 9b\n"
        "j          10f                 \n"
    "10:"
        :   [rptr]"+&r"(a_ptrs), [res]"+&r"(res), [rlst]"+&r"(rlst)
        :   [c1]"r"(1), [c2]"r"(2), [c3]"r"(3), [c4]"r"(4), [c5]"r"(5),
            [aval]"r"(a_vals), [aidc]"r"(a_idcs), [bval]"r"(b_vals),
            [f0]"f"(0.0), [rstr]"r"(res_stride << 3)
        :   "memory", "t4", "t5", "t6",
            "ft3", "ft4", "ft5", "ft6", "ft7", "fs0"
    );
    __RT_SSSR_BLOCK_END
}

// ==========================
//    sm16_dm_innerp_d
// ==========================


static __attribute__((noinline)) void sla_c_sm16_dmp2_innerp_d(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_maj_stride,   // e.g. CSR x DR -> DR: 1
    uint32_t    b_min_shift,    // e.g. CSR x DR -> DR: log2_cols_b
    double *    res,            // e.g. CSR x DR -> DR: a_rows X 2^b_min_shift
    uint32_t    res_maj_stride, // e.g. CSR x DR -> DR: 1
    uint32_t    res_min_stride, // e.g. CSR x DR -> DR: 1 << log2_cols_b
    uint32_t    res_maj_len     // e.g. CSR x DR -> DR: 1 << log2_cols_b
) {
    for (int i = 0; i < res_maj_len; ++i) {
        // Internal shiftable CsrMV loop
        __sla_inl_c_sm16_dv_innerp_d(
           a_vals, a_idcs, a_ptrs, a_rows,
           b_vals, b_min_shift,
           res, res_min_stride
        );
        // Advance result and dense column
        b_vals += b_maj_stride;
        res += res_maj_stride;
    }
}


static __attribute__((noinline)) void sla_opt_sm16_dmp2_innerp_d(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_maj_stride,   // e.g. CSR x DR -> DR: 1
    uint32_t    b_min_shift,    // e.g. CSR x DR -> DR: log2_cols_b
    double *    res,            // e.g. CSR x DR -> DR: a_rows X 2^b_min_shift
    uint32_t    res_maj_stride, // e.g. CSR x DR -> DR: 1
    uint32_t    res_min_stride, // e.g. CSR x DR -> DR: 1 << log2_cols_b
    uint32_t    res_maj_len     // e.g. CSR x DR -> DR: 1 << log2_cols_b
) {
    for (int i = 0; i < res_maj_len; ++i) {
        // Internal shiftable CsrMV loop
        __sla_inl_opt_sm16_dv_innerp_d(
           a_vals, a_idcs, a_ptrs, a_rows,
           b_vals, b_min_shift,
           res, res_min_stride
        );
        // Advance result and dense column
        b_vals += b_maj_stride;
        res += res_maj_stride;
    }
}


static __attribute__((noinline)) void sla_ssr_sm16_dmp2_innerp_d(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_maj_stride,   // e.g. CSR x DR -> DR: 1
    uint32_t    b_min_shift,    // e.g. CSR x DR -> DR: log2_cols_b
    double *    res,            // e.g. CSR x DR -> DR: a_rows X 2^b_min_shift
    uint32_t    res_maj_stride, // e.g. CSR x DR -> DR: 1
    uint32_t    res_min_stride, // e.g. CSR x DR -> DR: 1 << log2_cols_b
    uint32_t    res_maj_len     // e.g. CSR x DR -> DR: 1 << log2_cols_b
) {
    for (int i = 0; i < res_maj_len; ++i) {
        // Internal shiftable CsrMV loop
        __sla_inl_ssr_sm16_dv_innerp_d(
           a_vals, a_idcs, a_ptrs, a_rows,
           b_vals, b_min_shift,
           res, res_min_stride
        );
        // Advance result and dense column
        b_vals += b_maj_stride;
        res += res_maj_stride;
    }
}


static __attribute__((noinline)) void sla_issr_sm16_dmp2_innerp_d(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_maj_stride,   // e.g. CSR x DR -> DR: 1
    uint32_t    b_min_shift,    // e.g. CSR x DR -> DR: log2_cols_b
    double *    res,            // e.g. CSR x DR -> DR: a_rows X 2^b_min_shift
    uint32_t    res_maj_stride, // e.g. CSR x DR -> DR: 1
    uint32_t    res_min_stride, // e.g. CSR x DR -> DR: 1 << log2_cols_b
    uint32_t    res_maj_len     // e.g. CSR x DR -> DR: 1 << log2_cols_b
) {
    for (int i = 0; i < res_maj_len; ++i) {
        // Internal shiftable CsrMV loop
        __sla_inl_issr_sm16_dv_innerp_d(
           a_vals, a_idcs, a_ptrs, a_rows,
           b_vals, b_min_shift,
           res, res_min_stride
        );
        // Advance result and dense column
        b_vals += b_maj_stride;
        res += res_maj_stride;
    }
}


// ============================
//    sv16_sv16_dotp
// ============================

static __attribute__((noinline)) double sla_c_sv16_sv16_dotp(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t    a_len,
    double*     b_vals,
    uint16_t   *  b_idcs,
    uint32_t    b_len,
    double      res_init
) {
    uint16_t* bse_a = a_idcs;
    uint16_t* bse_b = b_idcs;
    uint16_t* a_pte = a_idcs + a_len;
    uint16_t* b_pte = b_idcs + b_len;
    double acc = res_init;
    uint16_t a_idx = *a_idcs;
    uint16_t b_idx = *b_idcs;
    while (1) {
        if (a_idx == b_idx) {
            double arga = a_vals[a_idcs - bse_a];
            double argb = b_vals[b_idcs - bse_b];
            acc += arga * argb;
            ++a_idcs;
            ++b_idcs;
            if (a_idcs == a_pte || b_idcs == b_pte) return acc;
            a_idx = *a_idcs;
            b_idx = *b_idcs;
        }
        while (a_idx > b_idx) {
            ++b_idcs;
            if (b_idcs >= b_pte) return acc;
            b_idx = *b_idcs;
        }
        while (a_idx < b_idx) {
            ++a_idcs;
            if (a_idcs >= a_pte) return acc;
            a_idx = *a_idcs;
        }
    }
}

static __attribute__((noinline)) double sla_opt_sv16_sv16_dotp(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t    a_len,
    double*     b_vals,
    uint16_t   *  b_idcs,
    uint32_t    b_len,
    double      res_init
) {
    if (a_len == 0 || b_len == 0) return res_init;
    asm volatile (
        // Preload first indices
        "lhu     t0, 0(%[aidc])          \n" // t0: *a_idcs
        "lhu     t1, 0(%[bidc])          \n" // t1: *b_idcs
        // Jump to skip block if not match
        "bgtu       t0, t1, 2f              \n"
        "bltu       t0, t1, 3f              \n"
        // MATCH: Load new idx, load value of a to ft0 using tmp t5
    "1:  lhu     t0, 2(%[aidc])     \n"
        "sub        t5, %[aidc], %[aibs]    \n"
        "slli       t5, t5, 2        \n"
        "add        t5,  %[aval], t5        \n"
        "fld        ft0, 0(t5)              \n"
        // Load new idx, load value of b to ft1 using tmp t5
        "sub        t5, %[bidc], %[bibs]    \n"
        "slli       t5, t5, 2        \n"
        "lhu     t1, 2(%[bidc])     \n" // Moved here to avoid load stalls
        "add        t5,  %[bval], t5        \n"
        "fld        ft1, 0(t5)              \n"
        // Increment indices and MAC
        "addi       %[aidc], %[aidc], 2\n"
        "addi       %[bidc], %[bidc], 2\n"
        "fmadd.d    %[acc], ft0, ft1, %[acc]\n"
        // Check if either index stream over (can then be rearranged below)
        "bgeu       %[aidc], %[aipt], 9f    \n"
        "bgeu       %[bidc], %[bipt], 9f    \n"
        // Branch to skip loop unless another match (assumed less likely)
        "bgtu       t0, t1, 2f              \n"
        "bltu       t0, t1, 3f              \n"
        "j          1b                      \n"
        // Advance b while a_idx > b_idx
    "2: lhu      t1, 2(%[bidc])     \n" // Never speculative as checked in block 1
        "addi       %[bidc], %[bidc], 2\n"
        "beq        %[bidc], %[bipt], 9f    \n"
        "bgtu       t0, t1, 2b              \n"
        "beq        t0, t1, 1b              \n" // Jump to block 1 if match
        // Advance a while a_idx < b_idx
    "3: lhu      t0, 2(%[aidc])     \n" // Never speculative as checked in block 1
        "addi       %[aidc], %[aidc], 2\n"
        "beq        %[aidc], %[aipt], 9f    \n"
        "bltu       t0, t1, 3b              \n"
        "beq        t0, t1, 1b              \n" // Jump to block 1 if match
        "j          2b                      \n" // Jump back to block 2
        // Get out
    "9:"
        : [acc]"+&f"(res_init),
          [aidc]"+&r"(a_idcs), [bidc]"+&r"(b_idcs),
          [aibs]"+&r"(a_idcs), [bibs]"+&r"(b_idcs)
        : [aval]"r"(a_vals), [aipt]"r"(a_idcs + a_len),
          [bval]"r"(b_vals), [bipt]"r"(b_idcs + b_len)
        : "memory", "t0", "t1", "t2", "t3", "t4", "t5",
          "ft0", "ft1"
    );
    return res_init;
}

static __attribute__((noinline)) double sla_ssr_sv16_sv16_dotp(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t    a_len,
    double*     b_vals,
    uint16_t   *  b_idcs,
    uint32_t    b_len,
    double      res_init
) {
    return __sla_inl_opt_sv16_sv16_dotp(
        a_vals, a_idcs, a_len,
        b_vals, b_idcs, b_len,
        res_init
    );
}

static __attribute__((noinline)) double sla_sssr_sv16_sv16_dotp(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals,
    uint16_t *    b_idcs,
    uint32_t    b_len,
    double      res_init
) {
    if (a_len == 0 || b_len == 0) return res_init;
    const uint32_t idx_cfg = __RT_SSSR_IDX_CFG(1, 0, __RT_SSSR_IDX_NOMERGE);
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        "fcvt.d.w   ft3, zero                       \n"
        __RT_SSSR_SCFGWI(%[icfg], 31, __RT_SSSR_REG_IDX_CFG)
        __RT_SSSR_SCFGWI(%[aldc], 0, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 0, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[aidc], 0, __RT_SSSR_REG_RPTR_MST_NOSLV)
        __RT_SSSR_SCFGWI(%[bldc], 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[bidc], 1, __RT_SSSR_REG_RPTR_MST_NOSLV)
        // Use 5 reduction registers
        "frep.i     %[sldc], 1, 3, 0b0001    \n"
        "fmv.d      ft4, ft3                        \n"
        "frep.o     %[cm1], 0xa00 | 1, 4, 0b1001    \n"
        "fmadd.d    ft3, ft1, ft0, ft3              \n"
        SLA_REDUCE_FT3_5(%[acc])
        : [acc]"+&f"(res_init)
        : [icfg]"r"(idx_cfg), [cm1]"r"(-1), [sldc]"r"(3),
          [aval]"r"(a_vals), [aidc]"r"(a_idcs), [aldc]"r"(a_len-1),
          [bval]"r"(b_vals), [bidc]"r"(b_idcs), [bldc]"r"(b_len-1)
        : "memory", "ft3", "ft4", "ft5", "ft6", "ft7", "fs0"
    );
    __RT_SSSR_BLOCK_END
    return res_init;
}

// ===========================
//    sv16_sv16_add
// ===========================



static __attribute__((noinline)) uint32_t sla_c_sv16_sv16_add(
    double*     a_vals,
    uint16_t *    a_idcs,
    uint32_t    a_len,
    
    double*     b_vals,
    uint16_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint16_t *    res_idcs
) {
    uint16_t* bse_res = res_idcs;
    uint16_t* a_pte = a_idcs + a_len;
    uint16_t* b_pte = b_idcs + b_len;
    uint16_t a_idx = *a_idcs;
    uint16_t b_idx = *b_idcs;
    // Both a and b not done
    while (a_idcs != a_pte && b_idcs != b_pte) {
        if (a_idx == b_idx) {
            *(res_idcs++) = a_idx;
            *(res_vals++) = *(a_vals++) + *(b_vals++);
            a_idx = *(++a_idcs);
            b_idx = *(++b_idcs);
        }
        else if (a_idx < b_idx) {
            *(res_idcs++) = a_idx;
            *(res_vals++) = *(a_vals++);
            a_idx = *(++a_idcs);
        }
        else {
            *(res_idcs++) = b_idx;
            *(res_vals++) = *(b_vals++);
            b_idx = *(++b_idcs);
        }
    }
    // b done, but not a: dump remainder of a
    while (a_idcs != a_pte) {
        *(res_idcs++) = *(a_idcs++);
        *(res_vals++) = *(a_vals++);
    }
    // a done, but not b: dump remainder of b
    while (b_idcs != b_pte) {
        *(res_idcs++) = *(b_idcs++);
        *(res_vals++) = *(b_vals++);
    }
    // Both a and b done, return lengh
    return res_idcs - bse_res;
}

static __attribute__((noinline)) uint32_t sla_opt_sv16_sv16_add(
    double*     a_vals,
    uint16_t *    a_idcs,
    uint32_t    a_len,
    
    double*     b_vals,
    uint16_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint16_t *    res_idcs
) {
    uint16_t* bse_res = res_idcs;
    asm volatile (
        // PREAMBLE: preload first indices
        "lhu     t0, 0(%[aidc])          \n"
        "lhu     t1, 0(%[bidc])          \n"
        // if one done: skip both-not-done loop
        "beq        %[aidc], %[aipt], 14f   \n"
        "beq        %[bidc], %[bipt], 15f   \n"
        // BOTH NOT DONE REENTRY
    "1:  addi       %[ridc], %[ridc], 2\n"
        "addi       %[rval], %[rval], 8     \n"
        // jump to right single-side path or stay if equal
        "bltu       t0, t1, 2f              \n"
        "bgtu       t0, t1, 3f              \n"
        // INDICES EQUAL: write back index
        "sh     t0, -2(%[ridc])    \n"
        // advance a
        "lhu     t0, 2(%[aidc])     \n"
        "fld        ft0, 0(%[aval])         \n"
        "addi       %[aidc], %[aidc], 2\n"
        "addi       %[aval], %[aval], 8     \n"
        // advance b
        "lhu     t1, 2(%[bidc])     \n"
        "fld        ft1, 0(%[bval])         \n"
        "addi       %[bidc], %[bidc], 2\n"
        "addi       %[bval], %[bval], 8     \n"
        // write back res
        "fadd.d     ft2, ft0, ft1           \n"
        "fsd        ft2, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto correct one-sided loop
        "beq        %[aidc], %[aipt], 15f   \n"
        "bne        %[bidc], %[bipt], 1b    \n"
        "j          4f                      \n"
        // B AHEAD OF A: write a value
    "2:  sh     t0, -2(%[ridc])    \n"
        "lhu     t0, 2(%[aidc])     \n"
        "fld        ft0, 0(%[aval])         \n"
        "addi       %[aidc], %[aidc], 2\n"
        "addi       %[aval], %[aval], 8     \n"
        "fsd        ft0, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], %[aipt], 15f   \n"
        "bne        %[bidc], %[bipt], 1b    \n"
        "j          4f                      \n"
        // A AHEAD OF B: write b value
    "3:  sh     t1, -2(%[ridc])   \n"
        "lhu     t1, 2(%[bidc])     \n"
        "fld        ft1, 0(%[bval])         \n"
        "addi       %[bidc], %[bidc], 2\n"
        "addi       %[bval], %[bval], 8     \n"
        "fsd        ft1, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], %[aipt], 15f   \n"
        "bne        %[bidc], %[bipt], 1b    \n"
        "j          4f                      \n"
        // B DONE, BUT NOT A: guard check whether a done
    "14: beq        %[aidc], %[aipt], 9f    \n"
        // dump remainder of a
    "4:  sh     t0, 0(%[ridc])          \n"
        "lhu     t0, 2(%[aidc])     \n"
        "fld        ft0, 0(%[aval])         \n"
        "addi       %[ridc], %[ridc], 2\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[aidc], %[aidc], 2\n"
        "addi       %[aval], %[aval], 8     \n"
        "fsd        ft0, -8(%[rval])        \n"
        "bne        %[aidc], %[aipt], 4b    \n"
        "j          9f                      \n"
        // A DONE, BUT NOT B: guard check whether b done
    "15: beq        %[bidc], %[bipt], 9f    \n"
        // dump remainder of b
    "5:  sh     t1, 0(%[ridc])          \n"
        "lhu     t1, 2(%[bidc])     \n"
        "fld        ft1, 0(%[bval])         \n"
        "addi       %[ridc], %[ridc], 2\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[bidc], %[bidc], 2\n"
        "addi       %[bval], %[bval], 8     \n"
        "fsd        ft1, -8(%[rval])        \n"
        "bne        %[bidc], %[bipt], 5b    \n"
        // GET OUT
    "9:"
        : [aval]"+&r"(a_vals), [aidc]"+&r"(a_idcs),
          [bval]"+&r"(b_vals), [bidc]"+&r"(b_idcs),
          [rval]"+&r"(res_vals), [ridc]"+&r"(res_idcs)
        : [aipt]"r"(a_idcs + a_len),  [bipt]"r"(b_idcs + b_len)
        : "memory", "t0", "t1", "ft0", "ft1", "ft2"
    );
    return res_idcs - bse_res;
}

static __attribute__((noinline)) uint32_t sla_ssr_sv16_sv16_add(
    double*     a_vals,
    uint16_t *    a_idcs,
    uint32_t    a_len,
    
    double*     b_vals,
    uint16_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint16_t *    res_idcs
) {
    uint16_t* bse_res = res_idcs;
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        // PREAMBLE: set up SSRs
        "li         t0, 8                   \n"
        __RT_SSSR_SCFGWI(t0, 31, __RT_SSSR_REG_STRIDE_0)
        "addi       t0, %[alen], -1         \n"
        __RT_SSSR_SCFGWI(t0, 0, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 0, __RT_SSSR_REG_RPTR_0)
        "addi       t0, %[blen], -1         \n"
        __RT_SSSR_SCFGWI(t0, 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_RPTR_0)
        // compute aipt (t2), bipt (t3)
        "slli       t2, %[alen], 1     \n"
        "add        t2, %[aidc], t2         \n"
        "slli       t3, %[blen], 1     \n"
        "add        t3, %[bidc], t3         \n"
        // preload first indices
        "lhu     t0, 0(%[aidc])          \n"
        "lhu     t1, 0(%[bidc])          \n"
        // if one done: skip both-not-done loop
        "beq        %[aidc], t2, 14f        \n"
        "beq        %[bidc], t3, 15f        \n"
        // BOTH NOT DONE REENTRY
    "1:  addi       %[ridc], %[ridc], 2\n"
        "addi       %[rval], %[rval], 8     \n"
        // jump to right single-side path or stay if equal
        "bltu       t0, t1, 2f              \n"
        "bgtu       t0, t1, 3f              \n"
        // INDICES EQUAL: write back index
        "sh     t0, -2(%[ridc])    \n"
        // advance a
        "lhu     t0, 2(%[aidc])     \n"
        "addi       %[aidc], %[aidc], 2\n"
        // advance b
        "lhu     t1, 2(%[bidc])     \n"
        "addi       %[bidc], %[bidc], 2\n"
        // write back res
        "fadd.d     ft3, ft0, ft1           \n"
        "fsd        ft3, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto correct one-sided loop
        "beq        %[aidc], t2, 15f        \n"
        "bne        %[bidc], t3, 1b         \n"
        "j          4f                      \n"
        // B AHEAD OF A: write a value
    "2:  sh     t0, -2(%[ridc])    \n"
        "lhu     t0, 2(%[aidc])     \n"
        "addi       %[aidc], %[aidc], 2\n"
        "fsd        ft0, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], t2, 15f        \n"
        "bne        %[bidc], t3, 1b         \n"
        "j          4f                      \n"
        // A AHEAD OF B: write b value
    "3:  sh     t1, -2(%[ridc])    \n"
        "lhu     t1, 2(%[bidc])     \n"
        "addi       %[bidc], %[bidc], 2\n"
        "fsd        ft1, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], t2, 15f        \n"
        "bne        %[bidc], t3, 1b         \n"
        "j          4f                      \n"
        // B DONE, BUT NOT A: guard check whether a done
    "14: beq        %[aidc], t2, 9f         \n"
        // dump remainder of a
    "4:  sh     t0, 0(%[ridc])          \n"
        "lhu     t0, 2(%[aidc])     \n"
        "addi       %[ridc], %[ridc], 2\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[aidc], %[aidc], 2\n"
        "fsd        ft0, -8(%[rval])        \n"
        "bne        %[aidc], t2, 4b         \n"
        "j          9f                      \n"
        // A DONE, BUT NOT B: guard check whether b done
    "15: beq        %[bidc], t3, 9f         \n"
        // dump remainder of b
    "5:  sh     t1, 0(%[ridc])          \n"
        "lhu     t1, 2(%[bidc])     \n"
        "addi       %[ridc], %[ridc], 2\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[bidc], %[bidc], 2\n"
        "fsd        ft1, -8(%[rval])        \n"
        "bne        %[bidc], t3, 5b         \n"
        // GET OUT
    "9:"
        : [aval]"+&r"(a_vals), [aidc]"+&r"(a_idcs),
          [bval]"+&r"(b_vals), [bidc]"+&r"(b_idcs),
          [rval]"+&r"(res_vals), [ridc]"+&r"(res_idcs)
        : [alen]"r"(a_len),  [blen]"r"(b_len)
        : "memory", "t0", "t1", "t2", "t3", "ft3"
    );
    __RT_SSSR_BLOCK_END
    return res_idcs - bse_res;
}

static __attribute__((noinline)) uint32_t sla_sssr_sv16_sv16_add(
    double*     a_vals,
    uint16_t *    a_idcs,
    uint32_t    a_len,
    
    double*     b_vals,
    uint16_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint16_t *    res_idcs
) {
    const uint32_t idx_cfg = __RT_SSSR_IDX_CFG(1, 0, __RT_SSSR_IDX_MERGE);
    uint32_t res_len;
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        __RT_SSSR_SCFGWI(%[icfg], 31, __RT_SSSR_REG_IDX_CFG)
        __RT_SSSR_SCFGWI(%[aldc], 0, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 0, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[aidc], 0, __RT_SSSR_REG_RPTR_MST_TOSLV)
        __RT_SSSR_SCFGWI(%[bldc], 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[bidc], 1, __RT_SSSR_REG_RPTR_MST_TOSLV)
        __RT_SSSR_SCFGWI(%[cm1], 2, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[rval], 2, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[ridc], 2,__RT_SSSR_REG_WPTR_SLV)
        "frep.o    %[cm1], 0xa00 | 1, 1, 0  \n"
        "fadd.d    ft2, ft1, ft0            \n"
        // Wait for FPU, read result length
        __RT_FPU_FENCE
        __RT_SSSR_SCFGRI(%[rlen], 2, __RT_SSSR_REG_IDX_ISECT)
        : [rlen]"+r"(res_len)
        : [icfg]"r"(idx_cfg), [cm1]"r"(-1),
          [aval]"r"(a_vals), [aidc]"r"(a_idcs), [aldc]"r"(a_len-1),
          
          [bval]"r"(b_vals), [bidc]"r"(b_idcs), [bldc]"r"(b_len-1),
          [rval]"r"(res_vals), [ridc]"r"(res_idcs)
        : "memory"
    );
    __RT_SSSR_BLOCK_END
    return res_len;
}



static __attribute__((noinline)) uint32_t sla_c_sv16_sv16_add_scale(
    double*     a_vals,
    uint16_t *    a_idcs,
    uint32_t    a_len,
    double a_scale,
    double*     b_vals,
    uint16_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint16_t *    res_idcs
) {
    uint16_t* bse_res = res_idcs;
    uint16_t* a_pte = a_idcs + a_len;
    uint16_t* b_pte = b_idcs + b_len;
    uint16_t a_idx = *a_idcs;
    uint16_t b_idx = *b_idcs;
    // Both a and b not done
    while (a_idcs != a_pte && b_idcs != b_pte) {
        if (a_idx == b_idx) {
            *(res_idcs++) = a_idx;
            *(res_vals++) = a_scale * *(a_vals++) + *(b_vals++);
            a_idx = *(++a_idcs);
            b_idx = *(++b_idcs);
        }
        else if (a_idx < b_idx) {
            *(res_idcs++) = a_idx;
            *(res_vals++) = a_scale * *(a_vals++);
            a_idx = *(++a_idcs);
        }
        else {
            *(res_idcs++) = b_idx;
            *(res_vals++) = *(b_vals++);
            b_idx = *(++b_idcs);
        }
    }
    // b done, but not a: dump remainder of a
    while (a_idcs != a_pte) {
        *(res_idcs++) = *(a_idcs++);
        *(res_vals++) = a_scale * *(a_vals++);
    }
    // a done, but not b: dump remainder of b
    while (b_idcs != b_pte) {
        *(res_idcs++) = *(b_idcs++);
        *(res_vals++) = *(b_vals++);
    }
    // Both a and b done, return lengh
    return res_idcs - bse_res;
}

static __attribute__((noinline)) uint32_t sla_opt_sv16_sv16_add_scale(
    double*     a_vals,
    uint16_t *    a_idcs,
    uint32_t    a_len,
    double a_scale,
    double*     b_vals,
    uint16_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint16_t *    res_idcs
) {
    uint16_t* bse_res = res_idcs;
    asm volatile (
        // PREAMBLE: preload first indices
        "lhu     t0, 0(%[aidc])          \n"
        "lhu     t1, 0(%[bidc])          \n"
        // if one done: skip both-not-done loop
        "beq        %[aidc], %[aipt], 14f   \n"
        "beq        %[bidc], %[bipt], 15f   \n"
        // BOTH NOT DONE REENTRY
    "1:  addi       %[ridc], %[ridc], 2\n"
        "addi       %[rval], %[rval], 8     \n"
        // jump to right single-side path or stay if equal
        "bltu       t0, t1, 2f              \n"
        "bgtu       t0, t1, 3f              \n"
        // INDICES EQUAL: write back index
        "sh     t0, -2(%[ridc])    \n"
        // advance a
        "lhu     t0, 2(%[aidc])     \n"
        "fld        ft0, 0(%[aval])         \n"
        "addi       %[aidc], %[aidc], 2\n"
        "addi       %[aval], %[aval], 8     \n"
        // advance b
        "lhu     t1, 2(%[bidc])     \n"
        "fld        ft1, 0(%[bval])         \n"
        "addi       %[bidc], %[bidc], 2\n"
        "addi       %[bval], %[bval], 8     \n"
        // write back res
        "fmadd.d    ft2, %[ascl], ft1, ft0  \n"
        "fsd        ft2, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto correct one-sided loop
        "beq        %[aidc], %[aipt], 15f   \n"
        "bne        %[bidc], %[bipt], 1b    \n"
        "j          4f                      \n"
        // B AHEAD OF A: write a value
    "2:  sh     t0, -2(%[ridc])    \n"
        "lhu     t0, 2(%[aidc])     \n"
        "fld        ft0, 0(%[aval])         \n"
        "addi       %[aidc], %[aidc], 2\n"
        "addi       %[aval], %[aval], 8     \n"
        "fmul.d     ft3, %[ascl], ft0       \n"
        "fsd        ft3, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], %[aipt], 15f   \n"
        "bne        %[bidc], %[bipt], 1b    \n"
        "j          4f                      \n"
        // A AHEAD OF B: write b value
    "3:  sh     t1, -2(%[ridc])   \n"
        "lhu     t1, 2(%[bidc])     \n"
        "fld        ft1, 0(%[bval])         \n"
        "addi       %[bidc], %[bidc], 2\n"
        "addi       %[bval], %[bval], 8     \n"
        "fsd        ft1, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], %[aipt], 15f   \n"
        "bne        %[bidc], %[bipt], 1b    \n"
        "j          4f                      \n"
        // B DONE, BUT NOT A: guard check whether a done
    "14: beq        %[aidc], %[aipt], 9f    \n"
        // dump remainder of a
    "4:  sh     t0, 0(%[ridc])          \n"
        "lhu     t0, 2(%[aidc])     \n"
        "fld        ft0, 0(%[aval])         \n"
        "addi       %[ridc], %[ridc], 2\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[aidc], %[aidc], 2\n"
        "addi       %[aval], %[aval], 8     \n"
        "fmul.d     ft3, %[ascl], ft0       \n"
        "fsd        ft3, -8(%[rval])        \n"
        "bne        %[aidc], %[aipt], 4b    \n"
        "j          9f                      \n"
        // A DONE, BUT NOT B: guard check whether b done
    "15: beq        %[bidc], %[bipt], 9f    \n"
        // dump remainder of b
    "5:  sh     t1, 0(%[ridc])          \n"
        "lhu     t1, 2(%[bidc])     \n"
        "fld        ft1, 0(%[bval])         \n"
        "addi       %[ridc], %[ridc], 2\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[bidc], %[bidc], 2\n"
        "addi       %[bval], %[bval], 8     \n"
        "fsd        ft1, -8(%[rval])        \n"
        "bne        %[bidc], %[bipt], 5b    \n"
        // GET OUT
    "9:"
        : [aval]"+&r"(a_vals), [aidc]"+&r"(a_idcs),
          [bval]"+&r"(b_vals), [bidc]"+&r"(b_idcs),
          [rval]"+&r"(res_vals), [ridc]"+&r"(res_idcs)
        : [aipt]"r"(a_idcs + a_len), [ascl]"r"(a_scale), [bipt]"r"(b_idcs + b_len)
        : "memory", "t0", "t1", "ft0", "ft1", "ft2"
    );
    return res_idcs - bse_res;
}

static __attribute__((noinline)) uint32_t sla_ssr_sv16_sv16_add_scale(
    double*     a_vals,
    uint16_t *    a_idcs,
    uint32_t    a_len,
    double a_scale,
    double*     b_vals,
    uint16_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint16_t *    res_idcs
) {
    uint16_t* bse_res = res_idcs;
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        // PREAMBLE: set up SSRs
        "li         t0, 8                   \n"
        __RT_SSSR_SCFGWI(t0, 31, __RT_SSSR_REG_STRIDE_0)
        "addi       t0, %[alen], -1         \n"
        __RT_SSSR_SCFGWI(t0, 0, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 0, __RT_SSSR_REG_RPTR_0)
        "addi       t0, %[blen], -1         \n"
        __RT_SSSR_SCFGWI(t0, 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_RPTR_0)
        // compute aipt (t2), bipt (t3)
        "slli       t2, %[alen], 1     \n"
        "add        t2, %[aidc], t2         \n"
        "slli       t3, %[blen], 1     \n"
        "add        t3, %[bidc], t3         \n"
        // preload first indices
        "lhu     t0, 0(%[aidc])          \n"
        "lhu     t1, 0(%[bidc])          \n"
        // if one done: skip both-not-done loop
        "beq        %[aidc], t2, 14f        \n"
        "beq        %[bidc], t3, 15f        \n"
        // BOTH NOT DONE REENTRY
    "1:  addi       %[ridc], %[ridc], 2\n"
        "addi       %[rval], %[rval], 8     \n"
        // jump to right single-side path or stay if equal
        "bltu       t0, t1, 2f              \n"
        "bgtu       t0, t1, 3f              \n"
        // INDICES EQUAL: write back index
        "sh     t0, -2(%[ridc])    \n"
        // advance a
        "lhu     t0, 2(%[aidc])     \n"
        "addi       %[aidc], %[aidc], 2\n"
        // advance b
        "lhu     t1, 2(%[bidc])     \n"
        "addi       %[bidc], %[bidc], 2\n"
        // write back res
        "fmadd.d    ft3, %[ascl], ft1, ft0  \n"
        "fsd        ft3, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto correct one-sided loop
        "beq        %[aidc], t2, 15f        \n"
        "bne        %[bidc], t3, 1b         \n"
        "j          4f                      \n"
        // B AHEAD OF A: write a value
    "2:  sh     t0, -2(%[ridc])    \n"
        "lhu     t0, 2(%[aidc])     \n"
        "addi       %[aidc], %[aidc], 2\n"
        "fmul.d     ft3, %[ascl], ft0       \n"
        "fsd        ft3, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], t2, 15f        \n"
        "bne        %[bidc], t3, 1b         \n"
        "j          4f                      \n"
        // A AHEAD OF B: write b value
    "3:  sh     t1, -2(%[ridc])    \n"
        "lhu     t1, 2(%[bidc])     \n"
        "addi       %[bidc], %[bidc], 2\n"
        "fsd        ft1, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], t2, 15f        \n"
        "bne        %[bidc], t3, 1b         \n"
        "j          4f                      \n"
        // B DONE, BUT NOT A: guard check whether a done
    "14: beq        %[aidc], t2, 9f         \n"
        // dump remainder of a
    "4:  sh     t0, 0(%[ridc])          \n"
        "lhu     t0, 2(%[aidc])     \n"
        "addi       %[ridc], %[ridc], 2\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[aidc], %[aidc], 2\n"
        "fmul.d     ft3, %[ascl], ft0       \n"
        "fsd        ft3, -8(%[rval])        \n"
        "bne        %[aidc], t2, 4b         \n"
        "j          9f                      \n"
        // A DONE, BUT NOT B: guard check whether b done
    "15: beq        %[bidc], t3, 9f         \n"
        // dump remainder of b
    "5:  sh     t1, 0(%[ridc])          \n"
        "lhu     t1, 2(%[bidc])     \n"
        "addi       %[ridc], %[ridc], 2\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[bidc], %[bidc], 2\n"
        "fsd        ft1, -8(%[rval])        \n"
        "bne        %[bidc], t3, 5b         \n"
        // GET OUT
    "9:"
        : [aval]"+&r"(a_vals), [aidc]"+&r"(a_idcs),
          [bval]"+&r"(b_vals), [bidc]"+&r"(b_idcs),
          [rval]"+&r"(res_vals), [ridc]"+&r"(res_idcs)
        : [alen]"r"(a_len), [ascl]"r"(a_scale), [blen]"r"(b_len)
        : "memory", "t0", "t1", "t2", "t3", "ft3"
    );
    __RT_SSSR_BLOCK_END
    return res_idcs - bse_res;
}

static __attribute__((noinline)) uint32_t sla_sssr_sv16_sv16_add_scale(
    double*     a_vals,
    uint16_t *    a_idcs,
    uint32_t    a_len,
    double a_scale,
    double*     b_vals,
    uint16_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint16_t *    res_idcs
) {
    const uint32_t idx_cfg = __RT_SSSR_IDX_CFG(1, 0, __RT_SSSR_IDX_MERGE);
    uint32_t res_len;
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        __RT_SSSR_SCFGWI(%[icfg], 31, __RT_SSSR_REG_IDX_CFG)
        __RT_SSSR_SCFGWI(%[aldc], 0, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 0, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[aidc], 0, __RT_SSSR_REG_RPTR_MST_TOSLV)
        __RT_SSSR_SCFGWI(%[bldc], 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[bidc], 1, __RT_SSSR_REG_RPTR_MST_TOSLV)
        __RT_SSSR_SCFGWI(%[cm1], 2, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[rval], 2, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[ridc], 2,__RT_SSSR_REG_WPTR_SLV)
        "frep.o    %[cm1], 0xa00 | 1, 1, 0  \n"
        "fmadd.d   ft2, %[ascl], ft1, ft0   \n"
        // Wait for FPU, read result length
        __RT_FPU_FENCE
        __RT_SSSR_SCFGRI(%[rlen], 2, __RT_SSSR_REG_IDX_ISECT)
        : [rlen]"+r"(res_len)
        : [icfg]"r"(idx_cfg), [cm1]"r"(-1),
          [aval]"r"(a_vals), [aidc]"r"(a_idcs), [aldc]"r"(a_len-1),
          [ascl]"r"(a_scale),
          [bval]"r"(b_vals), [bidc]"r"(b_idcs), [bldc]"r"(b_len-1),
          [rval]"r"(res_vals), [ridc]"r"(res_idcs)
        : "memory"
    );
    __RT_SSSR_BLOCK_END
    return res_len;
}


// ================================
//    sm16_sv16_innerp_d
// ================================



static __attribute__((noinline)) void sla_c_sm16_sv16_innerp_d(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint16_t *    b_idcs,
    uint32_t    b_len,
    double *    res,
    uint32_t    res_stride,
    double *    res_init,
    uint32_t    res_init_stride
) {
    uint32_t rstart = a_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t rend = a_ptrs[r+1];
        *res = __sla_inl_c_sv16_sv16_dotp(
            a_vals + rstart, a_idcs + rstart, rend - rstart,
            b_vals, b_idcs, b_len,
            *res_init
        );
        res += res_stride;
        res_init += res_init_stride;
        rstart = rend;
    }
}


static __attribute__((noinline)) void sla_opt_sm16_sv16_innerp_d(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint16_t *    b_idcs,
    uint32_t    b_len,
    double *    res,
    uint32_t    res_stride,
    double *    res_init,
    uint32_t    res_init_stride
) {
    uint32_t rstart = a_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t rend = a_ptrs[r+1];
        *res = __sla_inl_opt_sv16_sv16_dotp(
            a_vals + rstart, a_idcs + rstart, rend - rstart,
            b_vals, b_idcs, b_len,
            *res_init
        );
        res += res_stride;
        res_init += res_init_stride;
        rstart = rend;
    }
}


static __attribute__((noinline)) void sla_ssr_sm16_sv16_innerp_d(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint16_t *    b_idcs,
    uint32_t    b_len,
    double *    res,
    uint32_t    res_stride,
    double *    res_init,
    uint32_t    res_init_stride
) {
    uint32_t rstart = a_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t rend = a_ptrs[r+1];
        *res = __sla_inl_ssr_sv16_sv16_dotp(
            a_vals + rstart, a_idcs + rstart, rend - rstart,
            b_vals, b_idcs, b_len,
            *res_init
        );
        res += res_stride;
        res_init += res_init_stride;
        rstart = rend;
    }
}


static __attribute__((noinline)) void sla_sssr_sm16_sv16_innerp_d(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint16_t *    b_idcs,
    uint32_t    b_len,
    double *    res,
    uint32_t    res_stride,
    double *    res_init,
    uint32_t    res_init_stride
) {
    uint32_t rstart = a_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t rend = a_ptrs[r+1];
        *res = __sla_inl_sssr_sv16_sv16_dotp(
            a_vals + rstart, a_idcs + rstart, rend - rstart,
            b_vals, b_idcs, b_len,
            *res_init
        );
        res += res_stride;
        res_init += res_init_stride;
        rstart = rend;
    }
}


// ===========================
//    sm16_sm16_add
// ===========================



static __attribute__((noinline)) void sla_c_sm16_sm16_add(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint16_t *    b_idcs,
    uint32_t *  b_ptrs,
    double *    c_vals,
    uint16_t *    c_idcs,
    uint32_t *  c_ptrs,
    uint32_t    c_rstart    // Usually zero
) {
    *(c_ptrs++) = c_rstart;
    uint32_t a_rstart = a_ptrs[0];
    uint32_t b_rstart = b_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t a_rend = a_ptrs[r+1];
        uint32_t b_rend = b_ptrs[r+1];
        uint32_t c_rlen = __sla_inl_c_sv16_sv16_add(
            a_vals + a_rstart, a_idcs + a_rstart, a_rend - a_rstart,
            b_vals + b_rstart, b_idcs + b_rstart, b_rend - b_rstart,
            c_vals, c_idcs
        );
        c_vals += c_rlen;
        c_idcs += c_rlen;
        c_rstart += c_rlen;
        *(c_ptrs++) = c_rstart;
        a_rstart = a_rend;
        b_rstart = b_rend;
    }
}


static __attribute__((noinline)) void sla_opt_sm16_sm16_add(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint16_t *    b_idcs,
    uint32_t *  b_ptrs,
    double *    c_vals,
    uint16_t *    c_idcs,
    uint32_t *  c_ptrs,
    uint32_t    c_rstart    // Usually zero
) {
    *(c_ptrs++) = c_rstart;
    uint32_t a_rstart = a_ptrs[0];
    uint32_t b_rstart = b_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t a_rend = a_ptrs[r+1];
        uint32_t b_rend = b_ptrs[r+1];
        uint32_t c_rlen = __sla_inl_opt_sv16_sv16_add(
            a_vals + a_rstart, a_idcs + a_rstart, a_rend - a_rstart,
            b_vals + b_rstart, b_idcs + b_rstart, b_rend - b_rstart,
            c_vals, c_idcs
        );
        c_vals += c_rlen;
        c_idcs += c_rlen;
        c_rstart += c_rlen;
        *(c_ptrs++) = c_rstart;
        a_rstart = a_rend;
        b_rstart = b_rend;
    }
}


static __attribute__((noinline)) void sla_ssr_sm16_sm16_add(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint16_t *    b_idcs,
    uint32_t *  b_ptrs,
    double *    c_vals,
    uint16_t *    c_idcs,
    uint32_t *  c_ptrs,
    uint32_t    c_rstart    // Usually zero
) {
    *(c_ptrs++) = c_rstart;
    uint32_t a_rstart = a_ptrs[0];
    uint32_t b_rstart = b_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t a_rend = a_ptrs[r+1];
        uint32_t b_rend = b_ptrs[r+1];
        uint32_t c_rlen = __sla_inl_ssr_sv16_sv16_add(
            a_vals + a_rstart, a_idcs + a_rstart, a_rend - a_rstart,
            b_vals + b_rstart, b_idcs + b_rstart, b_rend - b_rstart,
            c_vals, c_idcs
        );
        c_vals += c_rlen;
        c_idcs += c_rlen;
        c_rstart += c_rlen;
        *(c_ptrs++) = c_rstart;
        a_rstart = a_rend;
        b_rstart = b_rend;
    }
}


static __attribute__((noinline)) void sla_sssr_sm16_sm16_add(
    double *    a_vals,
    uint16_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint16_t *    b_idcs,
    uint32_t *  b_ptrs,
    double *    c_vals,
    uint16_t *    c_idcs,
    uint32_t *  c_ptrs,
    uint32_t    c_rstart    // Usually zero
) {
    *(c_ptrs++) = c_rstart;
    uint32_t a_rstart = a_ptrs[0];
    uint32_t b_rstart = b_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t a_rend = a_ptrs[r+1];
        uint32_t b_rend = b_ptrs[r+1];
        uint32_t c_rlen = __sla_inl_sssr_sv16_sv16_add(
            a_vals + a_rstart, a_idcs + a_rstart, a_rend - a_rstart,
            b_vals + b_rstart, b_idcs + b_rstart, b_rend - b_rstart,
            c_vals, c_idcs
        );
        c_vals += c_rlen;
        c_idcs += c_rlen;
        c_rstart += c_rlen;
        *(c_ptrs++) = c_rstart;
        a_rstart = a_rend;
        b_rstart = b_rend;
    }
}



// ======================
//    sv32_dv_dotp
// ======================

static __attribute__((noinline)) double sla_c_sv32_dv_dotp(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals,
    double      res_init
) {
    for (int i = 0; i < a_len; ++i) {
        res_init += a_vals[i] * b_vals[a_idcs[i]];
    }
    return res_init;
}

static __attribute__((noinline)) double sla_opt_sv32_dv_dotp(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals,
    double      res_init
) {
    asm volatile (
        "lw t0, 0(%[aidc])          \n"
    "1:  lw t1, 4(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 4\n"
        "addi   %[aval], %[aval], 8     \n"
        "fld    ft0, -8(%[aval])        \n"
        SLA_INDIR_FMA(%[acc], 0, t0, ft0, %[bval], ft1)
        "beq    %[avpt], %[aval], 2f    \n"
        "lw t0, 4(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 4\n"
        "addi   %[aval], %[aval], 8     \n"
        "fld    ft0, -8(%[aval])        \n"
        SLA_INDIR_FMA(%[acc], 0, t1, ft0, %[bval], ft1)
        "bne    %[avpt], %[aval], 1b    \n 2:"
        : [acc]"+&f"(res_init), [aidc]"+&r"(a_idcs), [aval]"+&r"(a_vals)
        : [avpt]"r"(a_vals + a_len), [bval]"r"(b_vals)
        : "memory", "t0", "t1", "ft0", "ft1"
    );
    return res_init;
}

static __attribute__((noinline)) double sla_ssr_sv32_dv_dotp(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals,
    double      res_init
) {
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        __RT_SSSR_SCFGWI(%[c8], 1, __RT_SSSR_REG_STRIDE_0)
        __RT_SSSR_SCFGWI(%[aldc], 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 1, __RT_SSSR_REG_RPTR_0)
        "lw t0, 0(%[aidc])          \n"
    "1:  lw t1, 4(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 4\n"
        SLA_INDIR_FMA(%[acc], 0, t0, ft1, %[bval], ft3)
        "beq    %[aipt], %[aidc], 2f    \n"
        "lw t0, 4(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 4\n"
        SLA_INDIR_FMA(%[acc], 0, t1, ft1, %[bval], ft3)
        "bne    %[aipt], %[aidc], 1b    \n 2:"
        : [acc]"+&f"(res_init), [aidc]"+&r"(a_idcs), [aval]"+&r"(a_vals)
        : [aldc]"r"(a_len - 1), [aipt]"r"(a_idcs + a_len), [bval]"r"(b_vals), [c8]"r"(8)
        : "memory", "t0", "t1", "ft3"
    );
    __RT_SSSR_BLOCK_END
    return res_init;
}

static __attribute__((noinline)) double sla_issr_sv32_dv_dotp(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals,
    double      res_init
) {
    if (a_len == 0) return res_init;
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        "fcvt.d.w   ft3, zero               \n"
        __RT_SSSR_SCFGWI(%[bstr], 0, __RT_SSSR_REG_STRIDE_0)
        __RT_SSSR_SCFGWI(%[icfg], 1, __RT_SSSR_REG_IDX_CFG)
        __RT_SSSR_SCFGWI(%[aldc], 31, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[aidc], 1, __RT_SSSR_REG_RPTR_INDIR)
        __RT_SSSR_SCFGWI(%[aval], 0, __RT_SSSR_REG_RPTR_0)
        // Use 4 reduction registers
        "frep.i     %[sldc], 1, 2, 0b0001   \n"
        "fmv.d      ft4, ft3                \n"
        "frep.o     %[aldc], 1, 3, 0b1001   \n"
        "fmadd.d    ft3, ft1, ft0, ft3      \n"
        SLA_REDUCE_FT3_4(%[acc])
        : [acc]"+&f"(res_init)
        : [aval]"r"(a_vals), [aidc]"r"(a_idcs), [aldc]"r"(a_len-1),
          [bval]"r"(b_vals), [icfg]"r"(2), [bstr]"r"(8), [sldc]"r"(2)
        : "memory", "ft3", "ft4", "ft5", "ft6", "ft7", "fs0"
    );
    __RT_SSSR_BLOCK_END
    return res_init;
}

// ======================
//    sv32_dv_accum
// ======================

// Results will be accumulated onto b_vals.
// If the trget result is *not* b_vals, b_vals must be copied beforehand!

static __attribute__((noinline)) void sla_c_sv32_dv_accum(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals
) {
    for (int i = 0; i < a_len; ++i) {
        double* b_val = b_vals + a_idcs[i];
        *b_val = a_vals[i] + *b_val;
    }
}

static __attribute__((noinline)) void sla_opt_sv32_dv_accum(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals
) {
    asm volatile (
        "lw t0, 0(%[aidc])          \n"
    "1:  lw t1, 4(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 4\n"
        "addi   %[aval], %[aval], 8     \n"
        "fld    ft0, -8(%[aval])        \n"
        SLA_INDIR_FADD(ft2, 0, t0, ft0, %[bval], ft1)
        "fsd     ft2, 0(t0)             \n"
        "beq    %[avpt], %[aval], 2f    \n"
        "lw t0, 4(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 4\n"
        "addi   %[aval], %[aval], 8     \n"
        "fld    ft0, -8(%[aval])        \n"
        SLA_INDIR_FADD(ft2, 0, t1, ft0, %[bval], ft1)
        "fsd     ft2, 0(t1)             \n"
        "bne    %[avpt], %[aval], 1b    \n 2:"
        : [aidc]"+&r"(a_idcs), [aval]"+&r"(a_vals)
        : [avpt]"r"(a_vals + a_len), [bval]"r"(b_vals)
        : "memory", "t0", "t1", "ft0", "ft1", "ft2"
    );
}

static __attribute__((noinline)) void sla_ssr_sv32_dv_accum(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals
) {
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        __RT_SSSR_SCFGWI(%[c8], 1, __RT_SSSR_REG_STRIDE_0)
        __RT_SSSR_SCFGWI(%[aldc], 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 1, __RT_SSSR_REG_RPTR_0)
        "lw t0, 0(%[aidc])          \n"
    "1:  lw t1, 4(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 4\n"
        SLA_INDIR_FADD(ft4, 0, t0, ft1, %[bval], ft3)
        "fsd     ft4, 0(t0)             \n"
        "beq    %[aipt], %[aidc], 2f    \n"
        "lw t0, 4(%[aidc])     \n"
        "addi   %[aidc], %[aidc], 4\n"
        SLA_INDIR_FADD(ft4, 0, t1, ft1, %[bval], ft3)
        "fsd     ft4, 0(t1)             \n"
        "bne    %[aipt], %[aidc], 1b    \n 2:"
        : [aidc]"+&r"(a_idcs), [aval]"+&r"(a_vals)
        : [aldc]"r"(a_len - 1), [aipt]"r"(a_idcs + a_len), [bval]"r"(b_vals), [c8]"r"(8)
        : "memory", "t0", "t1", "ft3", "ft4"
    );
    __RT_SSSR_BLOCK_END
}

static __attribute__((noinline)) void sla_issr_sv32_dv_accum(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals
) {
    if (a_len == 0) return;
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        __RT_SSSR_SCFGWI(%[bstr], 2, __RT_SSSR_REG_STRIDE_0)
        __RT_SSSR_SCFGWI(%[icfg], 31, __RT_SSSR_REG_IDX_CFG)
        __RT_SSSR_SCFGWI(%[aldc], 31, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[aidc], 1, __RT_SSSR_REG_RPTR_INDIR)
        __RT_SSSR_SCFGWI(%[bval], 0, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[aidc], 0, __RT_SSSR_REG_WPTR_INDIR)
        __RT_SSSR_SCFGWI(%[aval], 2, __RT_SSSR_REG_RPTR_0)
        "frep.o     %[aldc], 1, 1, 0    \n"
        "fadd.d     ft0, ft1, ft2       \n"
        ::[aval]"r"(a_vals), [aidc]"r"(a_idcs), [aldc]"r"(a_len-1),
          [bval]"r"(b_vals), [icfg]"r"(2), [bstr]"r"(8), [sldc]"r"(2)
        : "memory"
    );
    __RT_SSSR_BLOCK_END
}

// ==========================
//    sm32_dv_innerp_d
// ==========================

static __attribute__((noinline)) void sla_c_sm32_dv_innerp_d(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_shift,
    double *    res,
    uint32_t    res_stride
) {
    for (int r = 0; r < a_rows; ++r) {
        double acc = 0.0;
        for (int e = a_ptrs[r]; e < a_ptrs[r+1]; ++e) {
            acc += a_vals[e]*b_vals[a_idcs[e] << b_shift];
        }
        *res = acc;
        res += res_stride;
    }
}

static __attribute__((noinline)) void sla_c_sm32_float_dv_innerp_d(
    float *     a_vals,
    uint32_t *  a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    float *     b_vals,
    uint32_t    b_shift,
    float *     res,
    uint32_t    res_stride
) {
    for (int r = 0; r < a_rows; ++r) {
        float acc = 0.0;
        for (int e = a_ptrs[r]; e < a_ptrs[r+1]; ++e) {
            acc += a_vals[e]*b_vals[a_idcs[e] << b_shift];
        }
        *res = acc;
        res += res_stride;
    }
}

static __attribute__((noinline)) void sla_ssr_sm32_dv_innerp_d(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_shift,
    double *    res,
    uint32_t    res_stride
) {
    if (a_rows == 0) return;
    uint32_t a_ptrs0 = a_ptrs[0];
    uint32_t * a_ptrsl = a_ptrs + a_rows;
    uint32_t len = *a_ptrsl - a_ptrs0 - 1;
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        // If no elements in rows: skip SSR setup
        "beqz   %[len], 55f         \n"
        // Set up SSR 0
        "li     t0, 8               \n"
        __RT_SSSR_SCFGWI(t0, 1, __RT_SSSR_REG_STRIDE_0)
        __RT_SSSR_SCFGWI(%[len], 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 1, __RT_SSSR_REG_RPTR_0)
        // Make copies of result and base address, Preload first row pointer
    "55: lw     t3, 0(%[aptr])      \n"
        "addi   %[aptr], %[aptr], 4 \n"
        "lw     t2, 0(%[aptr])      \n"
        "slli   t1, t3, 2      \n"
        "add    t1, t1, %[aidc]     \n"
        "fmv.d  ft3, %[f0]          \n"
        // Enable SSRs
        "ble    t2, t3, 2f          \n"
        "j      3f                  \n"
        // Outer loop over rows (previous result store here)
    "0:  lw     t2, 4(%[aptr])      \n"
        "addi   %[aptr], %[aptr], 4 \n"
        "fsd    ft3, 0 (%[res])     \n"
        "add    %[res], %[res], %[rstr] \n"
        "fmv.d  ft3, %[f0]          \n"
        "ble    t2, t3, 2f          \n"
        // Inner loop setup: skipped on empty row
    "3:  lw t5, 0(t1)           \n"
        "mv     t3, t2              \n"
        "lw t0, 4(t1)      \n"
        "slli   t2, t2, 2      \n"
        "add    t2,  t2, %[aidc]    \n"
    "1:  addi   t1, t1, 4      \n"
        "lw t6, 4(t1)      \n"
        SLA_INDIR_REG_FMA(ft3, 0, t5, ft1, %[bval], ft4, %[bshf])
        "beq    t2, t1, 2f          \n"
        "addi   t1, t1, 4      \n"
        "lw t5, 4(t1)      \n"
        SLA_INDIR_REG_FMA(ft3, 0, t0, ft1, %[bval], ft4, %[bshf])
        "beq    t2, t1, 2f          \n"
        "addi   t1, t1, 4      \n"
        "lw t0, 4(t1)      \n"
        SLA_INDIR_REG_FMA(ft3, 0, t6, ft1, %[bval], ft4, %[bshf])
        "bne    t2, t1, 1b          \n"
        // Iterate row or store final value
    "2:  bne    %[aptr], %[aptl], 0b\n"
        "fsd    ft3, 0 (%[res])     \n"
        : [res]"+&r"(res), [aptr]"+&r"(a_ptrs)
        : [aptl]"r"(a_ptrsl), [aval]"r"(a_vals+a_ptrs0), [aidc]"r"(a_idcs), [bval]"r"(b_vals),
          [f0]"f"(0.0), [len]"r"(len), [rstr]"r"(res_stride << 3), [bshf]"r"(b_shift + 3)
        : "memory", "t0", "t1", "t2", "t3", "t5", "t6", "ft3", "ft4"
    );
    __RT_SSSR_BLOCK_END
}


static __attribute__((noinline)) void sla_opt_sm32_dv_innerp_d(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_shift,
    double *    res,
    uint32_t    res_stride
) {
    if (a_rows == 0) return;
    asm volatile (
        // Make copies of result and base address, Preload first row pointer
        "lw     t3, 0(%[aptr])      \n"
        "addi   %[aptr], %[aptr], 4 \n"
        "lw     t2, 0(%[aptr])      \n"
        "slli   t4, t3, 0x3         \n"
        "slli   t1, t3, 2      \n"
        "add    t4, t4, %[aval]     \n"
        "add    t1, t1, %[aidc]     \n"
        "fmv.d  ft3, %[f0]          \n"
        "ble    t2, t3, 2f          \n"
        "j      3f                  \n"
        // Outer loop over rows (previous result store here)
    "0:  lw     t2, 4(%[aptr])      \n"
        "addi   %[aptr], %[aptr], 4 \n"
        "fsd    ft3, 0 (%[res])     \n"
        "add    %[res], %[res], %[rstr] \n"
        "fmv.d  ft3, %[f0]          \n"
        "ble    t2, t3, 2f          \n"
        // Inner loop setup: skipped on empty row
    "3:  lw t5, 0(t1)           \n"
        "mv     t3, t2              \n"
        "slli   t2, t2, 0x3         \n"
        "add    t2,  t2, %[aval]    \n"
        // Inner loop over elements in row
    "1:  addi   t1, t1, 4      \n"
        "lw t0, 0(t1)           \n"
        "addi   t4, t4, 8           \n"
        "fld    ft0, -8(t4)         \n"
        SLA_INDIR_REG_FMA(ft3, 0, t5, ft0, %[bval], ft1, %[bshf])
        "beq    t2, t4, 2f          \n"
        "addi   t1, t1, 4      \n"
        "lw t5, 0(t1)           \n"
        "addi   t4, t4, 8           \n"
        "fld    ft0, -8(t4)         \n"
        SLA_INDIR_REG_FMA(ft3, 0, t0, ft0, %[bval], ft1, %[bshf])
        "bne    t2, t4, 1b          \n"
        // Iterate row or store final value
    "2:  bne    %[aptr], %[apte], 0b\n"
        "fsd    ft3, 0 (%[res])     \n"
        : [res]"+&r"(res), [aptr]"+&r"(a_ptrs)
        : [apte]"r"(a_ptrs+a_rows), [aval]"r"(a_vals), [aidc]"r"(a_idcs), [bval]"r"(b_vals),
          [f0]"f"(0.0), [rstr]"r"(res_stride << 3), [bshf]"r"(b_shift + 3)
        : "memory", "t0", "t1", "t2", "t3", "t4", "t5", "ft0", "ft1", "ft3"
    );
}


static __attribute__((noinline)) void snn_issr_csr_row_to_dw_vect_d(
    double *    a_vals,
    uint32_t *  a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_shift,
    uint32_t    v_stride,
    double *    v,
    int    *    s_out
) { 
    //uint32_t start_time, stop_time;
    const uint32_t* rlst = a_ptrs + a_rows; // rlst point to the last element of row_ptr array
    printf("rlst %d\n", *rlst);
    //start_time = __rt_get_timer();
    __rt_sssr_cfg_write(__RT_SSSR_IDX_CFG(2,b_shift,0), 1, __RT_SSSR_REG_IDX_CFG);
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        // Load base row pointer
        "lw         t4, 0(%[rptr])      \n"     // load in t4 a_ptrs[0]
        // Handle empty cases
        "lw         t6, 0(%[rlst])      \n"     // load in t6 rlst = a_ptrs + a_rows. So, in t6 there will be a_ptrs[a_rows], the last value of r 
        "beq        %[rptr], %[rlst], 10f \n"   // No rows: exit. if rlst == rptr means that the original matrix has no rows (a_rows == 0). In this case the two pointers (a_ptrs and a_rows) will be the same.
        "beq        t4, t6, 55f         \n"     // No nonzeroes: go through motions to write zeros without SSR setup
        // SSR setup
        "sub        t6, t6, t4          \n"     // in t6 we will have a_rows[rlst] - a_rows[0]
        "addi       t6, t6, -1          \n"     // prestore nnz-1
        __RT_SSSR_SCFGWI(t6, 31, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_IDX_BASE)
        "li         t6, 8               \n"     // prestore 8
        __RT_SSSR_SCFGWI(t6, 0, __RT_SSSR_REG_STRIDE_0)
        "slli       t6, t4, 1           \n"     // ???
        "add        t6, %[aidc], t6     \n"     // offset indices to first row
        __RT_SSSR_SCFGWI(t6, 1, __RT_SSSR_REG_RPTR_INDIR)
        "slli       t6, t4, 3           \n"     // ???
        "add        t6, %[aval], t6     \n"     // Offset values to first row
        __RT_SSSR_SCFGWI(t6, 0, __RT_SSSR_REG_RPTR_0)
        // Prepare first iteration: load row end pointer, initialize ft3
    "55: lw         t5, 4(%[rptr])      \n"     // load in t5 a_ptrs[r+1]
        "fmv.d      ft3, %[f0]          \n"     // move %[f0] in ft3
        "j          11f                 \n"     
        // Row loop reentry: iterate result
    "9: add        %[vptr], %[vptr], %[vstr]\n"  //???
        // Row loop start
    "11: addi       %[rptr], %[rptr], 4 \n"     // 
        "ble        t5, t4, 0f          \n"     // a_ptrs[r+1] == a_ptrs[r] --> empty (added by paul)
        "sub        t6, t5, t4          \n"     // t6 <-- a_ptrs[r+1] - a_ptrs[r]
        "mv         t4, t5              \n"     // t4 <-- a_ptr[r+1]
        "lw         t5, 4(%[rptr])      \n"     // t5 <-- a_ptrs[r+2] new
        "fadd.d     ft4, ft1, %[f0]     \n"
        "beq        t6, %[c1], 1f       \n"     // a_ptrs[r+1] == a_ptrs[r] + 1 --> 1 elem
        "beq        t6, %[c2], 2f       \n"     // a_ptrs[r+1] == a_ptrs[r] + 1 --> 2 elems
        "beq        t6, %[c3], 3f       \n"     // a_ptrs[r+1] == a_ptrs[r] + 1 --> 3 elems
        
        // Computes on ft3..ft6 (4 regs)   
        "addi       t6, t6, -4          \n" //we removed the bne
        "frep.o     t6, 1, 3, 0b101     \n"
        "fadd.d     ft3, ft1, ft3       \n"
        "fld        ft7, 0(%[vptr])     \n" // load v(t-1) in ft3
        SLA_REDUCE_FT3_4(ft4)
        
        //-- LIF Dynamics
     //   "fadd.d     ft4, ft7, ft4       \n" // sum weighted spikes in ft3 with v(t-1) in ft3 and store it in ft4
     //   "fle.d      t1, %[vth], ft4     \n" // compare vth with v 
     //   "sw         t1, 0(%[s_out])     \n" // store spike
     //   "fmul.d     ft4, ft4, %[alpha]  \n" // compute v(t)
     //   "fsd        ft4, 0 (%[vptr])    \n" // store v(t)
        // Check If finished
        
        "fmv.d      ft3, %[f0]          \n"     // Reset reg here to relax reduction dependency
        "bne        %[rptr], %[rlst], 9b\n" //9b
        "j          10f                 \n"
        // For <4 elements, reduction not worth the overhead
    "3:  fadd.d     ft4, ft1, ft4       \n"
    "2:  fadd.d     ft4, ft1, ft4       \n"
        //-- start LIF dynamics for <4 input spikes
    "1:  fld        ft7, 0(%[vptr])     \n" // load v(t-1) in ft3
      //  "fadd.d     ft4, ft7, ft4       \n" // sum weighted spikes in ft3 with v(t-1) in ft3 and store it in ft4
      //  "fle.d      t1, %[vth], ft4     \n" // compare vth with v 
      //  "sw         t1, 0(%[s_out])     \n" // store spike
      //  "fmul.d     ft4, ft4, %[alpha]  \n" // compute v(t+1)
      //  "fsd        ft4, 0 (%[vptr])    \n" // store (v+1)
        "bne        %[rptr], %[rlst], 9b\n" //9b
        "j          10f                 \n"
    "0:  mv         t4, t5              \n"
        "lw         t5, 4(%[rptr])      \n"
        "bne        %[rptr], %[rlst], 9b\n" //9b
        "j          10f                 \n"

    "10:"
        :   [rptr]"+&r"(a_ptrs), [rlst]"+&r"(rlst), [vptr]"+&r"(v), [s_out]"+&r"(s_out)
        :   [c1]"r"(1), [c2]"r"(2), [c3]"r"(3), [c4]"r"(4), [c5]"r"(5), [alpha]"f"(0.2), [vth]"f"(2.54),
            [aval]"r"(a_vals), [aidc]"r"(a_idcs), [bval]"r"(b_vals),
            [f0]"f"(0.0), [vstr]"r"(v_stride << 3)
        :   "memory", "t4", "t5", "t6",
            "ft3", "ft4", "ft5", "ft6", "ft7", "fs0"
    );
    __RT_SSSR_BLOCK_END
}

static __attribute__((always_inline)) void lif_inline_activation_(
    double *    v,
    int    *    of_map,
    uint32_t    of_map_maj_stride  // Co, as we are storing dense data in HWC format
){
    double res_val;
    asm volatile(
    //-- LIF Dynamics
        "fld        ft5, 0(%[v])                \n"
        "fadd.d     %[acc], ft5, %[acc]         \n"
        "fle.d      t3, %[vth], %[acc]          \n" // compare vth with v 
        "fmul.d     %[acc], %[acc], %[alpha]    \n" // compute v(t)
        "sw         t3, 0(%[ofmap])             \n"
        "add        %[ofmap], %[ofmap], %[sostr]\n"
    : [acc]"+&f"(res_val), [ofmap]"+&r"(of_map)
    : [v]"r"(v), [sostr]"r"(of_map_maj_stride << 2), [alpha]"f"(0.2), [vth]"f"(2.54)
    : "memory", "ft3", "ft4", "ft5", "ft6", "fs0"
    );
}

static __attribute__((noinline)) void __snn_inl_ssr_2d_dm32_dm(
    double *    a_vals,
    uint32_t    a_maj_stride,
    uint32_t    a_rows,
    double *    w_vals,
    uint32_t    w_maj_stride,
    uint32_t    bound,
    uint32_t    w_min_shift,    // e.g. CSR x DR -> DR: log2_cols_b
    double *    v,
    uint32_t    v_maj_len,    // W_COLS
    int    *    of_map,
    uint32_t    of_map_min_stride, // 1, as we are storing dense data in HWC format
    uint32_t    of_map_maj_stride  // Co, as we are storing dense data in HWC format
) {
    double res_val;
    int    spk_out;
    int iter = 0; 

    //-- Set bound and stride ssrs, one for a_vals, one for b_vals
    // ssridx, b0, s0, b1, s1
    // ssridx, b0, s0, b1, s1
    __rt_sssr_bound_stride_2d(0, bound+1, 8, bound * v_maj_len * 8, 8); //-- a_vals controlled by for
    __rt_sssr_bound_stride_2d(1, bound+1, 16, bound * v_maj_len * 8, bound+1); //-- w_vals controlled by bound
    for(int i = 0; i < a_rows; i++){
        __rt_sssr_cfg_write_ptr(a_vals, 0, __RT_SSSR_REG_RPTR_0);
        __rt_sssr_cfg_write_ptr(w_vals, 1, __RT_SSSR_REG_RPTR_0); // + j * w_maj_stride
        __RT_SSSR_BLOCK_BEGIN
        asm volatile (
            "fcvt.d.w   ft3, zero                   \n"   
            //"nop                                    \n"
            //"nop                                    \n"
            // Use 4 reduction registers
            "frep.i     %[sldc], 1, 2, 0b0001       \n"
            "fmv.d      ft4, ft3                    \n"
            "frep.o     %[bnd], 1, 3, 0b1001        \n"
            "fmadd.d    ft3, ft1, ft0, ft3          \n"
            "nop                                    \n"
            SLA_REDUCE_FT3_4(%[acc])
            //-- LIF Dynamics
            "fld        ft5, 0(%[v])                \n"
            "fadd.d     %[acc], ft5, %[acc]         \n"
            "fle.d      %[sout], %[vth], %[acc]     \n" // compare vth with v and put the result in s_out variable
            "fmul.d     %[acc], %[acc], %[alpha]    \n" // compute v(t)
            //"sw         %[sout], 0(%[sout])              \n"
            //"add        %[sout], %[sout], %[sostr]  \n"
            : [acc]"+&f"(res_val), [sout]"+&r"(spk_out)
            : [v]"r"(v), [aval]"r"(a_vals), [bnd]"r"(bound),
              [bval]"r"(w_vals), [sldc]"r"(2), [sostr]"r"(of_map_maj_stride << 2), [alpha]"f"(0.2), [vth]"f"(2.54)
            : "memory", "ft3", "ft4", "ft5", "ft6", "fs0"
        );
        __RT_SSSR_BLOCK_END
        *of_map = spk_out; 
        *v      = res_val;
       // w_vals -= v_maj_len;
    }
}
 
static __attribute__((noinline)) void __snn_inl_ssr_dm32_dm(
    double *    a_vals,
    uint32_t    a_maj_stride,
    uint32_t    a_rows,
    double *    w_vals,
    uint32_t    w_maj_stride,
    uint32_t    bound,
    uint32_t    w_min_shift,    // e.g. CSR x DR -> DR: log2_cols_b
    double *    v,
    uint32_t    v_maj_len,    // W_COLS
    int    *    of_map,
    uint32_t    of_map_min_stride, // 1, as we are storing dense data in HWC format
    uint32_t    of_map_maj_stride  // Co, as we are storing dense data in HWC format
) { 
    double res_val;
    int    spk_out;
    int iter = 0;
    __rt_sssr_cfg_write(8, 0, __RT_SSSR_REG_STRIDE_0);
    __rt_sssr_cfg_write(16, 1, __RT_SSSR_REG_STRIDE_0); 
    __rt_sssr_cfg_write(bound, 0, __RT_SSSR_REG_BOUND_0);
    __rt_sssr_cfg_write(bound, 1, __RT_SSSR_REG_BOUND_0);

    for(int i = 0; i < a_rows; i++){
        double * a_base = a_vals + i * a_maj_stride;
        //double * a_base = (double*) 0x1f94c318;
        for(int j = 0; j < v_maj_len; j++){
            __rt_sssr_cfg_write_ptr(w_vals, 1, __RT_SSSR_REG_RPTR_0); // + j * w_maj_stride
            __rt_sssr_cfg_write_ptr(a_base, 0, __RT_SSSR_REG_RPTR_0);
            __RT_SSSR_BLOCK_BEGIN
            asm volatile (
                "fcvt.d.w   ft3, zero                   \n"   
                //"nop                                    \n"
                //"nop                                    \n"
                // Use 4 reduction registers
                "frep.i     %[sldc], 1, 2, 0b0001       \n"
                "fmv.d      ft4, ft3                    \n"
                "frep.o     %[bnd], 1, 3, 0b1001        \n"
                "fmadd.d    ft3, ft1, ft0, ft3          \n"
                SLA_REDUCE_FT3_4(%[acc])
                //-- LIF Dynamics
                "fld        ft5, 0(%[v])                \n"
                "fadd.d     %[acc], ft5, %[acc]         \n"
                "fle.d      %[sout], %[vth], %[acc]     \n" // compare vth with v and put the result in s_out variable
                "fmul.d     %[acc], %[acc], %[alpha]    \n" // compute v(t)
                //"sw         %[sout], 0(%[sout])              \n"
                //"add        %[sout], %[sout], %[sostr]  \n"
                : [acc]"+&f"(res_val), [sout]"+&r"(spk_out)
                : [v]"r"(v), [aval]"r"(a_vals), [bnd]"r"(bound),
                  [bval]"r"(w_vals), [sldc]"r"(2), [sostr]"r"(of_map_maj_stride << 2), [alpha]"f"(0.2), [vth]"f"(2.54)
                : "memory", "ft3", "ft4", "ft5", "ft6", "fs0"
            );
            __RT_SSSR_BLOCK_END
           *of_map = spk_out; 
            of_map += 1;
           *v      = res_val;
            v      += 1;
            w_vals += 1; 
            //printf("iter: %d\n", ++iter);
            //a_base += a_maj_stride;
        }    
        //a_vals++;
        w_vals -= v_maj_len;
        //printf("iter: %d\n", ++iter);
    }
    //printf("iter: %d\n", ++iter);
}

typedef struct mini_csr{
    uint32_t counter;
    uint32_t col_idcs[Km * Km * Cm]; //-- The correct dimension should be K_(l+1) * K_(l+1) * C_(l+1), for the moment consider also the next layer filters of K_(l+1)=3 dim, I consider also C_(l+1)=A_C=32
    double   val[Km * Km * Cm]; //-- The correct dimension should be K_(l+1) * K_(l+1) * C_(l+1)
} mini_csr_t;

typedef struct mini_csr_p
{
    uint32_t * col_idcs_p [Km * Km];
    uint32_t * counter    [Km * Km];
    double * val_p   [Km * Km];
    int   col_idcs_base;
    int   x_lim;
    int   x_start;
    int   y_start;
    int   y_lim;
} mini_csr_p_t;

static __attribute__((always_inline)) void __snn_inl_issr_sm32_dm_bstatic_perf(
    double *    s_vals,
    uint32_t *  s_idcs,
    uint32_t *  s_ptrs,
    uint32_t    s_rows,
    double *    w_vals,
    uint32_t    w_maj_stride,   // e.g. CSR x DR -> DR: 1
    uint32_t    w_min_shift,    // e.g. CSR x DR -> DR: log2_cols_b
    double *    v,
    uint32_t    v_maj_stride, // Co for HWC
    uint32_t    v_min_stride, // 1
    uint32_t    v_maj_len,    // W_COLS
    int    *    of_map,
    uint32_t    of_map_min_stride, // 1, as we are storing dense data in HWC format
    uint32_t    of_map_maj_stride  // Co, as we are storing dense data in HWC format
) { 
   double res_val;
   int    lif_times_a = 0;
   int    lif_times_b = 0;
    __rt_sssr_cfg_write(__RT_SSSR_IDX_CFG(2,w_min_shift,0), 1, __RT_SSSR_REG_IDX_CFG);
    __rt_sssr_cfg_write(8, 0, __RT_SSSR_REG_STRIDE_0);
    for (int r = 0; r < s_rows; ++r) // change a row
    {   
        uint32_t s_elems;
        s_elems = s_ptrs[r+1] - s_ptrs[r];
        if(s_elems != 0){
            lif_times_a++;
            for(int k = 0; k < v_maj_len; k++) // change b col (res_maj_len = 4)
            {   
                __rt_sssr_cfg_write(s_elems-1, 31, __RT_SSSR_REG_BOUND_0);
                __rt_sssr_cfg_write_ptr(w_vals, 1, __RT_SSSR_REG_IDX_BASE);
                __rt_sssr_cfg_write_ptr(s_idcs, 1, __RT_SSSR_REG_RPTR_INDIR);
                __rt_sssr_cfg_write_ptr(s_vals, 0, __RT_SSSR_REG_RPTR_0);
                __RT_SSSR_BLOCK_BEGIN // __sla_inl_issr_sv8_dv_dotp
                asm volatile (
                    "fcvt.d.w   ft3, zero               \n"
                    // Use 4 reduction registers
                    "frep.i     %[sldc], 1, 2, 0b0001   \n"
                    "fmv.d      ft4, ft3                \n"
                    "frep.o     %[aldc], 1, 3, 0b1001   \n"
                    "fmadd.d    ft3, ft1, ft0, ft3      \n"
                    SLA_REDUCE_FT3_4(%[acc])
                    //-- LIF Dynamics
                    "fld        ft5, 0(%[v])            \n"
                    "fadd.d     %[acc], ft5, %[acc]     \n"
                    "fle.d      t3, %[vth], %[acc]      \n" // compare vth with v 
                    "fmul.d     %[acc], %[acc], %[alpha]\n" // compute v(t)
                    "sw         t3, 0(%[ofmap])         \n"
                    "add        %[ofmap], %[ofmap], %[sostr]\n"
                    : [acc]"+&f"(res_val), [ofmap]"+&r"(of_map)
                    : [v]"r"(v), [aval]"r"(s_vals), [aidc]"r"(s_idcs), [aldc]"r"(s_elems-1),
                      [bval]"r"(w_vals), [icfg]"r"(2), [bstr]"r"(8), [sldc]"r"(2), [sostr]"r"(of_map_maj_stride << 2), [alpha]"f"(0.2), [vth]"f"(2.54)
                    : "memory", "ft3", "ft4", "ft5", "ft6", "fs0"
                );
                __RT_SSSR_BLOCK_END

                *v      = res_val;
                v      += 1;
                w_vals += 1; 
                //of_map += of_map_maj_stride;
            }
        }else{
            int start_time = __rt_get_timer();
            lif_times_b++;
            for(int k = 0; k < v_maj_len; k++) // change b col (res_maj_len = 4)
            {   
                *v *= 0.2;
                v      += 1;
            }
            w_vals += v_maj_len;
            of_map += of_map_maj_stride * v_maj_len; 
            int stop_time = __rt_get_timer();
            printf("time b lif %d\n", stop_time - start_time);
        }
        //printf("issr w %p idcs %p vals %p\n", s_idcs, s_vals, w_vals);
        s_idcs += s_elems;
        s_vals += s_elems;
        w_vals -= v_maj_len;
        ///of_map += of_map_min_stride;
    }
    printf("lif_times_a: %d lif_times_b: %d\n", lif_times_a, lif_times_b);
}


static __attribute__((noinline)) void __snn_inl_issr_sm32_dm_bstatic(
    double *    s_vals,
    uint32_t *  s_idcs,
    uint32_t *  s_ptrs,
    uint32_t    s_rows,
    double *    w_vals,
    uint32_t    w_maj_stride,   // e.g. CSR x DR -> DR: 1
    uint32_t    w_min_shift,    // e.g. CSR x DR -> DR: log2_cols_b
    double *    v,
    uint32_t    v_maj_stride, // Co for HWC
    uint32_t    v_min_stride, // 1
    uint32_t    v_maj_len,    // W_COLS
    int    *    of_map,
    uint32_t    of_map_min_stride, // 1, as we are storing dense data in HWC format
    uint32_t    of_map_maj_stride  // Co, as we are storing dense data in HWC format
) { 
   double res_val;
    __rt_sssr_cfg_write(__RT_SSSR_IDX_CFG(2,w_min_shift,0), 1, __RT_SSSR_REG_IDX_CFG);
    __rt_sssr_cfg_write(8, 0, __RT_SSSR_REG_STRIDE_0);
    for (int r = 0; r < s_rows; ++r) // change a row
    {   
        uint32_t s_elems;
        s_elems = s_ptrs[r+1] - s_ptrs[r];
        if(s_elems != 0){
           
            for(int k = 0; k < v_maj_len; k++) // change b col (res_maj_len = 4)
            {   
                __rt_sssr_cfg_write(s_elems-1, 31, __RT_SSSR_REG_BOUND_0);
                __rt_sssr_cfg_write_ptr(w_vals, 1, __RT_SSSR_REG_IDX_BASE);
                __rt_sssr_cfg_write_ptr(s_idcs, 1, __RT_SSSR_REG_RPTR_INDIR);
                __rt_sssr_cfg_write_ptr(s_vals, 0, __RT_SSSR_REG_RPTR_0);
                __RT_SSSR_BLOCK_BEGIN // __sla_inl_issr_sv8_dv_dotp
                asm volatile (
                    "fcvt.d.w   ft3, zero               \n"
                    // Use 4 reduction registers
                    "frep.i     %[sldc], 1, 2, 0b0001   \n"
                    "fmv.d      ft4, ft3                \n"
                    "frep.o     %[aldc], 1, 3, 0b1001   \n"
                    "fmadd.d    ft3, ft1, ft0, ft3      \n"
                    SLA_REDUCE_FT3_4(%[acc])
                    //-- LIF Dynamics
                    "fld        ft5, 0(%[v])            \n"
                    "fadd.d     %[acc], ft5, %[acc]     \n"
                    "fle.d      t3, %[vth], %[acc]      \n" // compare vth with v 
                    "fmul.d     %[acc], %[acc], %[alpha]\n" // compute v(t)
                    "sw         t3, 0(%[ofmap])         \n"
                    "add        %[ofmap], %[ofmap], %[sostr]\n"
                    : [acc]"+&f"(res_val), [ofmap]"+&r"(of_map)
                    : [v]"r"(v), [aval]"r"(s_vals), [aidc]"r"(s_idcs), [aldc]"r"(s_elems-1),
                      [bval]"r"(w_vals), [icfg]"r"(2), [bstr]"r"(8), [sldc]"r"(2), [sostr]"r"(of_map_maj_stride << 2), [alpha]"f"(0.2), [vth]"f"(2.54)
                    : "memory", "ft3", "ft4", "ft5", "ft6", "fs0"
                );
                __RT_SSSR_BLOCK_END

                *v      = res_val;
                v      += 1;
                w_vals += 1; 
                //of_map += of_map_maj_stride;
            }
        }else{
            //int start_time = __rt_get_timer();
          
            for(int k = 0; k < v_maj_len; k++) // change b col (res_maj_len = 4)
            {   
                *v *= 0.2;
                v      += 1;
            }
            w_vals += v_maj_len;
            of_map += of_map_maj_stride * v_maj_len; 
            //int stop_time = __rt_get_timer();
            //printf("time b lif %d\n", stop_time - start_time);
        }
        //printf("issr w %p idcs %p vals %p\n", s_idcs, s_vals, w_vals);
        s_idcs += s_elems;
        s_vals += s_elems;
        w_vals -= v_maj_len;
        ///of_map += of_map_min_stride;
    }
}

static __attribute__((noinline)) void __snn_noinl_issr_sm16_dm16_inner_no_val(
    uint32_t *  s_idcs,
    uint32_t *  s_ptrs,
    uint32_t    s_rows,
    __fp16 *    w_vals,
    uint32_t    w_maj_stride,   // e.g. CSR x DR -> DR: 1
    uint32_t    w_min_shift,    // e.g. CSR x DR -> DR: log2_cols_b
    __fp16 *    v,
    __fp16 *    vth,
    uint32_t    v_maj_stride, // Co for HWC
    uint32_t    v_min_stride, // 1
    uint32_t    v_maj_len,    // W_COLS
    int    *    of_map,
    uint32_t    of_map_min_stride, // 1, as we are storing dense data in HWC format
    uint32_t    of_map_maj_stride  // Co, as we are storing dense data in HWC format
) { 
    unsigned long long alpha_int = 0x3a663a663a663a66;  // Represents 1.0 in double precision
    double alpha = *(double*)&alpha_int;

    //__fp16 __attribute__((vector_size(8))) v_res2; is equivalent to write v4f16, we define a __fp16 vector of 4 elements (64 bits total)
    v4f16 v_res; 
    double* v_d     = (double *)v;
    double* vth_v_d = (double *)vth;
    printf("v_pointer: %p %p\n", vth_v_d, vth);
    v2f32 c[4];
    __rt_sssr_cfg_write(__RT_SSSR_IDX_CFG(2,0,0), 1, __RT_SSSR_REG_IDX_CFG);
    for (int r = 0; r < s_rows; ++r) // change a row
    {    
        uint32_t s_elems;
        s_elems = s_ptrs[r+1] - s_ptrs[r];
        if(s_elems != 0){
                    
            for(int k = 0; k < v_maj_len; k++) // change b col (res_maj_len = 4)
            {   
                __rt_sssr_cfg_write(s_elems-1, 1, __RT_SSSR_REG_BOUND_0);
                __rt_sssr_cfg_write_ptr(w_vals, 1, __RT_SSSR_REG_IDX_BASE);
                __rt_sssr_cfg_write_ptr(s_idcs, 1, __RT_SSSR_REG_RPTR_INDIR);
                //__rt_sssr_cfg_write_ptr(s_vals, 0, __RT_SSSR_REG_RPTR_0);
                __RT_SSSR_BLOCK_BEGIN // __sla_inl_issr_sv8_dv_dotp
                asm volatile (
                    //-- Load membrane potential v
                    "fld            ft3, 0(%[v_d])           \n"
                    //"flh          %[c0], 0(%[v])           \n"
                    //"flh          %[c1], 2(%[v])           \n"
                    //"flh          %[c2], 4(%[v])           \n"
                    //"flh          %[c3], 6(%[v])           \n"
                    //"vfcvt.s.h    %[c0], %[c0]             \n"
                    //"vfcvt.s.h    %[c1], %[c1]             \n"
                    //"vfcvt.s.h    %[c2], %[c2]             \n"
                    //"vfcvt.s.h    %[c3], %[c3]             \n"
                    ////-- Pack the mem. pot. in ft3
                    //"vfcpka.h.s   ft3, %[c0], %[c1]        \n"
                    //"vfcpkb.h.s   ft3, %[c2], %[c3]        \n"
  
                    // Frep with vfadd (SIMD), we employ 4 reduction registers
                    "frep.o     %[aldc], 1, 3, 0b0101      \n"
                    "vfadd.h     ft3, ft1, ft3             \n"
 
                    // Register reduction ft3 to ft6
                    "vfadd.h    ft3, ft3, ft4              \n"
                    "vfadd.h    ft5, ft5, ft6              \n"
                    "vfadd.h    ft3, ft3, ft5              \n" // final result in ft3 = [a, b, c, d]
   
                    //---------- ALIF Dynamics -------------//
                    //-- Load the threshold
                    "fld          ft4,   0(%[vth_v_d])     \n" //-- Load the mem. pot. 
                    //"flh          %[c0], 0(%[vth_v])       \n"
                    //"flh          %[c1], 2(%[vth_v])       \n"
                    //"flh          %[c2], 4(%[vth_v])       \n"
                    //"flh          %[c3], 6(%[vth_v])       \n"
                    //"vfcvt.s.h    %[c0], %[c0]             \n"
                    //"vfcvt.s.h    %[c1], %[c1]             \n"
                    //"vfcvt.s.h    %[c2], %[c2]             \n"
                    //"vfcvt.s.h    %[c3], %[c3]             \n"
                    // Pack the threshold in ft4
                    //"vfcpka.h.s   ft4, %[c0], %[c1]        \n"
                    //"vfcpkb.h.s   ft4, %[c2], %[c3]        \n"
                    //-- Decay and compare
                    "vfmul.r.h    ft3, ft3, %[alpha]         \n"   
                    "vfle.h       t3, ft3, ft4               \n"  
                    //TODO: store t3. how can I do it??
                    // The result is i.e.: 0000 0000 0000 1111 if the second entry crosses the vth treshold 
                    // which ends in t3 <-- 15 how can I do a SIMD store??
                    // Bitmasking + branch + store
                    "andi         t4, t3, 1                  \n" //-- Mask it
                    "bgeu         zero, t4, 1f               \n" //-- Check, if spike --> go forward, if not jump to 1f
                    "sw           %[bm_1], 0(%[ofmap])       \n" //-- store 1
                    "j            2f                         \n" //-- jump to 2f
                "1:  sw           zero, 0(%[ofmap])          \n" //-- storeero
                        
                "2:  andi         t4, t3, 2                  \n"
                    "bgeu         zero, t4, 3f               \n"
                    "sw           %[bm_1], 4(%[ofmap])       \n"
                    "j            4f                         \n"    
                "3:  sw           zero, 4(%[ofmap])          \n"

                "4:  andi         t4, t3, 4                  \n"
                    "bgeu         zero, t4, 5f               \n"
                    "sw           %[bm_1],    8(%[ofmap])    \n"
                    "j            6f                         \n"    
                "5:  sw           zero, 8(%[ofmap])          \n"

                "6:  andi         t4, t3, 8                  \n"
                    "bgeu         zero, t4, 7f               \n"
                    "sw           %[bm_1], 12(%[ofmap])      \n"
                    "j            8f                         \n"    
                "7:  sw           zero, 12(%[ofmap])         \n"
                "8:  add          %[ofmap], %[ofmap], 12     \n"

                    //----------- LIF Dynamics -------------//
                    //"vfmul.r.h    ft3, ft3, %[alpha]       \n"   
                    //"vfle.r.h     t3, ft3, %[vth_c]        \n"
                    //TODO: store t3
                    "fsd             ft3, 0(%[v_d])          \n" //-- Store mem. pot.
                    //-- Store the new mem. pot. resul
                    // Can we optimie the store (and load) process?
                    ///"fsd          ft3, 0(%[v_res])            \n"
                    ///"flh          ft3, 0(%[v_res])            \n"
                    ///"flh          ft4, 2(%[v_res])            \n"
                    ///"flh          ft5, 4(%[v_res])            \n"
                    ///"flh          ft6, 6(%[v_res])            \n" 
                    ///"fsh          ft3, 0(%[v])                \n"
                    ///"fsh          ft4, 2(%[v])                \n"
                    ///"fsh          ft5, 4(%[v])                \n"
                    ///"fsh          ft6, 6(%[v])                \n"   
                    : [ofmap]"+&r"(of_map), [c0]"+f"(c[0]), [c1]"+f"(c[1]), [c2]"+f"(c[2]), [c3]"+f"(c[3])
                    : [aidc]"r"(s_idcs), [aldc]"r"(s_elems - 1), [v]"r"(v), [v_res]"r"(&v_res), [v_d]"r"(v_d), [vth_v_d]"r"(vth_v_d),
                      [sldc]"r"(2), [sostr]"r"(of_map_maj_stride << 2), [zero]"f"(0.0), [alpha]"f"(alpha), [vth_c]"f"(2.54), [vth_v]"r"(vth), [bm_1]"r"(1), [bm_2]"r"(2), [bm_3]"r"(4), [bm_4]"r"(8), [zero_i]"r"(0)
                    : "memory", "ft3", "ft4", "ft5", "ft6", "fs0"
                );
                __RT_SSSR_BLOCK_END
                
                //of_map += 1;
                //((v4f16*)v) = res_val;
                
                //of_map += of_map_maj_stride;
                //printf("%f\n", (float)v_res2[0]);
                
                //*v = v_res[0];
                //*(v+1) = v_res[1];
                //*(v+2) = v_res[2];
                //*(v+3) = v_res[3];
                printf("v_0: %f v_1: %f v_2: %f v_3: %f\n", (float)(*(__fp16*)v), (float)(*(__fp16*)(v+1)), (float)(*(__fp16*)(v+2)), (float)(*(__fp16*)(v+3)));
                v_d    += 1;
                w_vals += 4; 
            } 
        }else{
            //int start_time = __rt_get_timer();
            for(int k = 0; k < v_maj_len; k++) // change b col (res_maj_len = 4)
            {   
                *v *= 0.2;
                v      += 1;
            } 
            w_vals += v_maj_len;
            of_map += of_map_maj_stride * v_maj_len; 
            //int stop_time = __rt_get_timer();
            //printf("time b lif %d\n", stop_time - start_time);
        }
        //printf("issr w %p idcs %p vals %p\n", s_idcs, s_vals, w_vals);
        s_idcs += s_elems;
        //s_vals += s_elems;
        w_vals -= v_maj_len;
        ///of_map += of_map_min_stride;
    }
}

static __attribute__((noinline)) void __snn_inl_issr_sm32_dm_bstatic_no_val(
    uint32_t *  s_idcs,
    uint32_t *  s_ptrs,
    uint32_t    s_rows,
    __fp16 *    w_vals,
    uint32_t    w_maj_stride,   // e.g. CSR x DR -> DR: 1
    uint32_t    w_min_shift,    // e.g. CSR x DR -> DR: log2_cols_b
    __fp16 *    v,
    uint32_t    v_maj_stride, // Co for HWC
    uint32_t    v_min_stride, // 1
    uint32_t    v_maj_len,    // W_COLS
    int    *    of_map,
    uint32_t    of_map_min_stride, // 1, as we are storing dense data in HWC format
    uint32_t    of_map_maj_stride  // Co, as we are storing dense data in HWC format
) { 
   double res_val;
   int spk_out;
    __rt_sssr_cfg_write(__RT_SSSR_IDX_CFG(2,w_min_shift,0), 1, __RT_SSSR_REG_IDX_CFG);
    
    for (int r = 0; r < s_rows; ++r) // change a row
    {   
        uint32_t s_elems;
        s_elems = s_ptrs[r+1] - s_ptrs[r];
        if(s_elems != 0){
             
            for(int k = 0; k < v_maj_len; k++) // change b col (res_maj_len = 4)
            {   
                __rt_sssr_cfg_write(s_elems-1, 1, __RT_SSSR_REG_BOUND_0);
                __rt_sssr_cfg_write_ptr(w_vals, 1, __RT_SSSR_REG_IDX_BASE);
                __rt_sssr_cfg_write_ptr(s_idcs, 1, __RT_SSSR_REG_RPTR_INDIR);
                __RT_SSSR_BLOCK_BEGIN // __sla_inl_issr_sv8_dv_dotp
                asm volatile (
                    "fcvt.d.w   ft3, zero               \n"
                    // Use 4 reduction registers
                    "frep.i     %[sldc], 1, 2, 0b0001   \n"
                    "fmv.d      ft4, ft3                \n"
                    "frep.o     %[aldc], 1, 3, 0b0101   \n"
                    "fadd.d     ft3, ft1, ft3           \n"
                    SLA_REDUCE_FT3_4(%[acc]) 
                    //-- LIF Dynamics
                    "fld        ft5, 0(%[v])            \n"
                    "fadd.d     %[acc], ft5, %[acc]     \n"
                    //"fle.d      t3, %[vth], %[acc]      \n" // compare vth with v 
                    //"fmul.d     %[acc], %[acc], %[alpha]\n" // compute v(t)
                    "fle.d      %[sout], %[vth], %[acc] \n" // compare vth with v and put the result in s_out variable
                    "fmul.d     %[acc], %[acc], %[alpha]\n" // compute v(t)
                    : [acc]"+&f"(res_val), [ofmap]"+&r"(of_map), [sout]"+&r"(spk_out)
                    : [v]"r"(v), [aidc]"r"(s_idcs), [aldc]"r"(s_elems-1),
                      [icfg]"r"(2), [bstr]"r"(8), [sldc]"r"(2), [sostr]"r"(of_map_maj_stride << 2), [alpha]"f"(0.2), [vth]"f"(2.54)
                    : "memory", "ft3", "ft4", "ft5", "ft6", "fs0"
                );
                __RT_SSSR_BLOCK_END
                *of_map = spk_out; 
                of_map += 1;
                *v      = res_val;
                v      += 1;
                w_vals += 1; 
                //of_map += of_map_maj_stride;
            }
        }else{
            //int start_time = __rt_get_timer();
          
            for(int k = 0; k < v_maj_len; k++) // change b col (res_maj_len = 4)
            {   
                *v *= 0.2;
                v      += 1;
            } 
            w_vals += v_maj_len;
            of_map += of_map_maj_stride * v_maj_len; 
            //int stop_time = __rt_get_timer();
            //printf("time b lif %d\n", stop_time - start_time);
        }
        //printf("issr w %p idcs %p vals %p\n", s_idcs, s_vals, w_vals);
        s_idcs += s_elems;
        //s_vals += s_elems;
        w_vals -= v_maj_len;
        ///of_map += of_map_min_stride;
    }
}

static __attribute__((always_inline)) void __snn_inl_c_sm32_dm_bstatic_perf(
    double *    s_vals,
    uint32_t *  s_idcs,
    uint32_t *  s_ptrs,
    uint32_t    s_rows,
    double *    w_vals,
    uint32_t    w_maj_stride,   // e.g. CSR x DR -> DR: 1
    uint32_t    w_min_shift,    // e.g. CSR x DR -> DR: log2_cols_b
    double *    v,
    uint32_t    v_maj_stride, // Co for HWC
    uint32_t    v_min_stride, // 1
    uint32_t    v_maj_len,    // W_COLS
    int    *    of_map,
    uint32_t    of_map_min_stride, // 1, as we are storing dense data in HWC format
    uint32_t    of_map_maj_stride  // Co, as we are storing dense data in HWC format
) { 
    double alpha = 0.2;
    double vth   = 2.54;
    int    lif_times_a = 0;
    int    lif_times_b = 0;
    uint32_t start_time, stop_time, time_lif;
    for (int r = 0; r < s_rows; ++r) 
    { // change a row
        uint32_t s_elems;
        s_elems = s_ptrs[r+1] - s_ptrs[r];
        if(s_elems != 0){
            lif_times_a++;
            for(int k = 0; k < v_maj_len; k++)
            { // change b col
                double acc = 0.0;
                for (int e = s_ptrs[r]; e < s_ptrs[r+1]; ++e) 
                    acc += s_vals[e]*w_vals[s_idcs[e] << w_min_shift];        

                //start_time = __rt_get_timer();
                acc += *v;
                //-- LIF dynamics
                if(acc >= vth)
                    *of_map = 1;
                else
                    *of_map = 0;

                *v = acc * alpha;
                w_vals += 1; 
                v      += 1;
                of_map += of_map_maj_stride;
                //stop_timer = __rt_get_timer();
                //time_lif = stop_time - start_time
                //printf("time lif: %d\n", time_lif);
           }
        }else{
            lif_times_b++;
            for(int k = 0; k < v_maj_len; k++) // change b col (res_maj_len = 4)
            {   
                *v *= 0.2;
                v  += 1;
            }
            w_vals += v_maj_len;
            of_map += of_map_maj_stride * v_maj_len; 
            //w_vals += v_maj_len;
            //v      += v_maj_len;
            //of_map += of_map_maj_stride * v_maj_len;
        }
        printf("c w %p idcs %p vals %p\n", s_idcs, s_vals, w_vals);
        w_vals -= v_maj_len;
    }
    //printf("lif_times_a: %d lif_times_b: %d\n", lif_times_a, lif_times_b);
}

static __attribute__((noinline)) void __snn_inl_c_sm32_dm_bstatic(
    double *    s_vals,
    uint32_t *  s_idcs,
    uint32_t *  s_ptrs,
    uint32_t    s_rows,
    double *    w_vals,
    uint32_t    w_maj_stride,   // e.g. CSR x DR -> DR: 1
    uint32_t    w_min_shift,    // e.g. CSR x DR -> DR: log2_cols_b
    double *    v,
    uint32_t    v_maj_stride, // Co for HWC
    uint32_t    v_min_stride, // 1
    uint32_t    v_maj_len,    // W_COLS
    int    *    of_map,
    uint32_t    of_map_min_stride, // 1, as we are storing dense data in HWC format
    uint32_t    of_map_maj_stride  // Co, as we are storing dense data in HWC format
) { 
    double alpha = 0.2;
    double vth   = 2.54;
    
    for (int r = 0; r < s_rows; ++r) 
    { // change a row
        uint32_t s_elems;
        s_elems = s_ptrs[r+1] - s_ptrs[r];
        if(s_elems != 0){
         
            for(int k = 0; k < v_maj_len; k++)
            { // change b col
                double acc = 0.0;
                for (int e = s_ptrs[r]; e < s_ptrs[r+1]; ++e){ 
                    acc += s_vals[e]*w_vals[s_idcs[e] << w_min_shift];        
                    //if(r < s_rows/2)
                        //printf("s_vals[%d]: %lf w_vals[%d]: %lf\n", e, s_vals[e], s_idcs[e] << w_min_shift, w_vals[s_idcs[e] << w_min_shift]);
                }
                acc += *v;
                //-- LIF dynamics
                if(acc >= vth)
                    *of_map = 1;
                else
                    *of_map = 0;

                *v = acc * alpha;
                w_vals += 1; 
                v      += 1;
                of_map += of_map_maj_stride;              
           }
        }else{
            for(int k = 0; k < v_maj_len; k++) // change b col (res_maj_len = 4)
            {   
                *v *= 0.2;
                v  += 1;
            }
            w_vals += v_maj_len;
            of_map += of_map_maj_stride * v_maj_len; 
            //w_vals += v_maj_len;
            //v      += v_maj_len;
            //of_map += of_map_maj_stride * v_maj_len;
        }
        w_vals -= v_maj_len;
    }
}

static __attribute__((always_inline)) void __snn_dummy(
    double *    a_vals,
    uint32_t *  a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_shift,
    double *    v,
    uint32_t    v_stride,
    int *       s_out,
    uint32_t    s_stride
) {
    //printf("b_vals: %p\n", b_vals);
    //printf("b_shift: %d\n", b_shift);
    const uint32_t* rlst = a_ptrs + a_rows;
    __rt_sssr_cfg_write(__RT_SSSR_IDX_CFG(2,b_shift,0), 1, __RT_SSSR_REG_IDX_CFG);
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        // Load base row pointer
        "lw         t4, 0(%[rptr])      \n"
        // Handle empty cases
        "lw         t6, 0(%[rlst])      \n"
        "beq        %[rptr], %[rlst], 10f \n"   // No rows: exit
        "beq        t4, t6, 55f         \n"     // No nonzeroes: go through motions to write zeros without SSR setup
        // SSR setup
        "sub        t6, t6, t4          \n"
        "addi       t6, t6, -1          \n"     // prestore nnz-1
        __RT_SSSR_SCFGWI(t6, 31, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_IDX_BASE)
        "li         t6, 8               \n"     // prestore 8
        __RT_SSSR_SCFGWI(t6, 0, __RT_SSSR_REG_STRIDE_0)
        "slli       t6, t4, 1           \n"
        "add        t6, %[aidc], t6     \n"     // offset indices to first row
        __RT_SSSR_SCFGWI(t6, 1, __RT_SSSR_REG_RPTR_INDIR)
        "slli       t6, t4, 3           \n"
        "add        t6, %[aval], t6     \n"     // Offset values to first row
        __RT_SSSR_SCFGWI(t6, 0, __RT_SSSR_REG_RPTR_0)
        // Prepare first iteration: load row end pointer, initialize ft3
    "55: lw         t5, 4(%[rptr])      \n"
        "fmv.d      ft3, %[f0]          \n"
        "j          11f                 \n"
        // Row loop reentry: iterate result
    "9:  add        %[v], %[v], %[vstr]\n"
        // Row loop start
    "11: addi       %[rptr], %[rptr], 4 \n"
        "ble        t5, t4, 0f          \n"     // a_ptrs[r+1] == a_ptrs[r] --> empty
        "sub        t6, t5, t4          \n"
        "mv         t4, t5              \n"
        "lw         t5, 4(%[rptr])      \n"
        "fmadd.d    ft4, ft1, ft0, %[f0]\n"
      //"fadd.d    ft4, ft1, %[f0]      \n"
        "beq        t6, %[c1], 1f       \n"     // a_ptrs[r+1] == a_ptrs[r] + 1 --> 1 elem
        "beq        t6, %[c2], 2f       \n"     // a_ptrs[r+1] == a_ptrs[r] + 1 --> 2 elems
        "beq        t6, %[c3], 3f       \n"     // a_ptrs[r+1] == a_ptrs[r] + 1 --> 3 elems

        // Computes on ft3..ft6 (4 regs)
        "fmadd.d    ft5, ft1, ft0, %[f0]\n"
        "fmadd.d    ft6, ft1, ft0, %[f0]\n"
        //"fadd.d     ft5, ft1, %[f0]     \n"
        //"fadd.d     ft6, ft1, %[f0]     \n"
        "addi       t6, t6, -4          \n"
        "frep.o     t6, 1, 3, 0b1001    \n"
        "fmadd.d    ft3, ft1, ft0, ft3  \n"
        //"frep.o     t6, 1, 3, 0b101     \n"
        //"fadd.d     ft3, ft1, ft3       \n"
        //"fadd.d     ft8, ft0, %[f0]     \n"
        SLA_REDUCE_FT3_4(ft4)
        //-- LIF Dynamics
        "fld        ft5, 0(%[v])        \n"
        "fadd.d     ft4, ft5, ft4       \n"
        "fle.d      t3, %[vth], ft4     \n" // compare vth with v 
        "fmul.d     ft4, ft4, %[alpha]  \n" // compute v(t)
        "fsd        ft4, 0 (%[v])       \n" // store v(t)
        "sw         t3, 0(%[s_out])     \n"
        "add        %[s_out], %[s_out], %[sostr]\n"
        //--
        "fmv.d      ft3, %[f0]          \n"     // Reset reg here to relax reduction dependency
        "fsd        ft4, 0 (%[v])       \n"
        "bne        %[rptr], %[rlst], 9b\n"
        "j          10f                 \n"
        // For <4 elements, reduction not worth the overhead
    "3:  fmadd.d    ft4, ft1, ft0, ft4  \n"
    "2:  fmadd.d    ft4, ft1, ft0, ft4  \n"
  //"3:  fadd.d     ft4, ft1, ft4       \n"
  //"2:  fadd.d     ft4, ft1, ft4       \n"
  //  "1:  fsd        ft4, 0 (%[v])       \n"
    //-- LIF Dynamics   
    "1:  fld        ft5, 0(%[v])        \n"
        "fadd.d     ft4, ft5, ft4       \n"
        "fle.d      t3, %[vth], ft4     \n" // compare vth with v 
        "sw         t3, 0(%[s_out])     \n"
        "add        %[s_out], %[s_out], %[sostr]\n"
        "fmul.d     ft4, ft4, %[alpha]  \n" // compute v(t)
        "fsd        ft4, 0 (%[v])       \n" // store (v+1)
    //--   
        "bne        %[rptr], %[rlst], 9b\n"
        "j          10f                 \n"
    "0:  mv         t4, t5              \n"
        "lw         t5, 4(%[rptr])      \n"
        //-- LIF dynamics no spike input
        "fld        ft4, 0(%[v])        \n"
        "fmul.d     ft4, ft4, %[alpha]  \n" // compute v(t)
        "fsd        ft4, 0 (%[v])       \n" // store (v+1)
        "add        %[s_out], %[s_out], %[sostr]\n"
        "bne        %[rptr], %[rlst], 9b\n"
        "j          10f                 \n"

    "10:"
        :   [rptr]"+&r"(a_ptrs), [v]"+&r"(v), [rlst]"+&r"(rlst), [s_out]"+&r"(s_out)
        :   [c1]"r"(1), [c2]"r"(2), [c3]"r"(3), [c4]"r"(4), [c5]"r"(5), [alpha]"f"(0.2), [vth]"f"(2.54),
            [aval]"r"(a_vals), [aidc]"r"(a_idcs), [bval]"r"(b_vals),
            [f0]"f"(0.0), [vstr]"r"(v_stride << 3), [sostr]"r"(s_stride << 2) 
        :   "memory", "t4", "t5", "t6", "t3",
            "ft3", "ft4", "ft5", "ft6", "ft7", "fs0"
    );
    __RT_SSSR_BLOCK_END
}

static __attribute__((noinline)) void snn_sm32_dw_to_hwc(
    double *    s_vals,
    uint32_t *  s_idcs,
    uint32_t *  s_ptrs,
    uint32_t    s_rows,
    double *    w_vals,
    uint32_t    w_maj_stride, // 1 for HWC
    uint32_t    w_min_shift,  // e.g. CSR x DR -> DR: log2_cols_b
    double *    v,
    uint32_t    v_maj_stride, // Co for HWC
    uint32_t    v_min_stride, // 1
    uint32_t    v_maj_len,    // W_COLS
    int    *    of_map,
    uint32_t    of_map_min_stride, // 1, as we are storing dense data in HWC format
    uint32_t    of_map_maj_stride  // Co, as we are storing dense data in HWC format
) {
    for (int i = 0; i < v_maj_len; ++i) {
        // Internal shiftable CsrMV loop
        //printf("outer loop iteration: %d\n", i);
        //printf("b_vals_ptr: %p\nv: %p\na_rows: %p\nop_map_ptr: %p\n", b_vals, v, a_rows, of_map);
    /*    snn_issr_csr_row_to_dw_vect_d(
           a_vals, a_idcs, a_ptrs, a_rows,
           b_vals, b_min_shift,
           v_min_stride, v, of_map
        );
    */  
        __snn_dummy(
            s_vals, s_idcs, s_ptrs, s_rows,
            w_vals, w_min_shift,
            v, v_min_stride, of_map, of_map_min_stride
        );
        // Advance result and dense column
        w_vals += w_maj_stride;  
        v      += v_maj_stride; 
        of_map += of_map_maj_stride;
    }
}

static __attribute__((noinline)) void snn_issr_sm32_dv(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_shift,
    double *    res,
    uint32_t    res_stride
) { 
    //uint32_t start_time, stop_time;
    const uint32_t* rlst = a_ptrs + a_rows; // rlst point to the last element of row_ptr array
    //start_time = __rt_get_timer();
    __rt_sssr_cfg_write(__RT_SSSR_IDX_CFG(2,b_shift,0), 1, __RT_SSSR_REG_IDX_CFG);
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        // Load base row pointer
        "lw         t4, 0(%[rptr])      \n"     // load in t4 a_ptrs[0]
        // Handle empty cases
        "lw         t6, 0(%[rlst])      \n"     // load in t6 rlst = a_ptrs + a_rows. So, in t6 there will be a_ptrs[a_rows], the last value of r 
        "beq        %[rptr], %[rlst], 10f \n"   // No rows: exit. if rlst == rptr means that the original matrix has no rows (a_rows == 0). In this case the two pointers (a_ptrs and a_rows) will be the same.
        "beq        t4, t6, 55f         \n"     // No nonzeroes: go through motions to write zeros without SSR setup
        // SSR setup
        "sub        t6, t6, t4          \n"     // in t6 we will have a_rows[rlst] - a_rows[0]
        "addi       t6, t6, -1          \n"     // prestore nnz-1
        __RT_SSSR_SCFGWI(t6, 31, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_IDX_BASE)
        "li         t6, 8               \n"     // prestore 8
        __RT_SSSR_SCFGWI(t6, 0, __RT_SSSR_REG_STRIDE_0)
        "slli       t6, t4, 1           \n"     // ???
        "add        t6, %[aidc], t6     \n"     // offset indices to first row
        __RT_SSSR_SCFGWI(t6, 1, __RT_SSSR_REG_RPTR_INDIR)
        "slli       t6, t4, 3           \n"     // ???
        "add        t6, %[aval], t6     \n"     // Offset values to first row
        __RT_SSSR_SCFGWI(t6, 0, __RT_SSSR_REG_RPTR_0)
        // Prepare first iteration: load row end pointer, initialize ft3
    "55: lw         t5, 4(%[rptr])      \n"     // load in t5 a_ptrs[r+1]
        "fmv.d      ft3, %[f0]          \n"     // move %[f0] in ft3
        "j          11f                 \n"     
     
        // Row loop reentry: iterate result
    "9:  add        %[res], %[res], %[rstr]\n"  //???
        // Row loop start
    "11: addi       %[rptr], %[rptr], 4 \n"     // 
        "ble        t5, t4, 0f          \n"     // a_ptrs[r+1] == a_ptrs[r] --> empty (added by paul)
        "sub        t6, t5, t4          \n"     // t6 <-- a_ptrs[r+1] - a_ptrs[r]
        "mv         t4, t5              \n"     // t4 <-- a_ptr[r+1]
        "lw         t5, 4(%[rptr])      \n"     // t5 <-- a_ptrs[r+2] new
        "fadd.d     ft4, ft1, %[f0]\n"
        "beq        t6, %[c1], 1f       \n"     // a_ptrs[r+1] == a_ptrs[r] + 1 --> 1 elem
        "beq        t6, %[c2], 2f       \n"     // a_ptrs[r+1] == a_ptrs[r] + 1 --> 2 elems
        "beq        t6, %[c3], 3f       \n"     // a_ptrs[r+1] == a_ptrs[r] + 1 --> 3 elems
    
        // Computes on ft3..ft6 (4 regs)
        "fadd.d     ft5, ft1, %[f0]\n"
        "fadd.d     ft6, ft1, %[f0]\n"
        "addi       t6, t6, -4          \n"
        "frep.o     t6, 1, 3, 0b101    \n"
        "fadd.d     ft3, ft1, ft3  \n"
        
        SLA_REDUCE_FT3_4(ft4)

        "fmv.d      ft3, %[f0]          \n"     // Reset reg here to relax reduction dependency
        "fsd        ft4, 0 (%[res])     \n"
        "bne        %[rptr], %[rlst], 9b\n"
        "j          10f                 \n"
        // For <4 elements, reduction not worth the overhead
    "3:  fadd.d     ft4, ft1, ft4  \n"
    "2:  fadd.d     ft4, ft1, ft4  \n"
    "1:  fsd        ft4, 0 (%[res])     \n"
      
        "bne        %[rptr], %[rlst], 9b\n"
        "j          10f                 \n"
    "0:  mv         t4, t5              \n"
        "lw         t5, 4(%[rptr])      \n"
        "fsd        %[f0], 0 (%[res])   \n"
        "bne        %[rptr], %[rlst], 9b\n"
        "j          10f                 \n"

    "10:"
        :   [rptr]"+&r"(a_ptrs), [res]"+&r"(res), [rlst]"+&r"(rlst)
        :   [c1]"r"(1), [c2]"r"(2), [c3]"r"(3), [c4]"r"(4), [c5]"r"(5),
            [aval]"r"(a_vals), [aidc]"r"(a_idcs), [bval]"r"(b_vals),
            [f0]"f"(0.0), [rstr]"r"(res_stride << 3)
        :   "memory", "t4", "t5", "t6",
            "ft3", "ft4", "ft5", "ft6", "ft7", "fs0"
    );
    __RT_SSSR_BLOCK_END
}

static __attribute__((noinline)) void sla_issr_sm32_dv_innerp_d(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_shift,
    double *    res,
    uint32_t    res_stride
    // added time 
    //uint32_t *  time_prg

) { 
    //uint32_t start_time, stop_time;
    const uint32_t* rlst = a_ptrs + a_rows; // rlst point to the last element of row_ptr array
    //start_time = __rt_get_timer();
    __rt_sssr_cfg_write(__RT_SSSR_IDX_CFG(2,b_shift,0), 1, __RT_SSSR_REG_IDX_CFG);
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        // Load base row pointer
        "lw         t4, 0(%[rptr])      \n"     // load in t4 a_ptrs[0]
        // Handle empty cases
        "lw         t6, 0(%[rlst])      \n"     // load in t6 rlst = a_ptrs + a_rows. So, in t6 there will be a_ptrs[a_rows], the last value of r 
        "beq        %[rptr], %[rlst], 10f \n"   // No rows: exit. if rlst == rptr means that the original matrix has no rows (a_rows == 0). In this case the two pointers (a_ptrs and a_rows) will be the same.
        "beq        t4, t6, 55f         \n"     // No nonzeroes: go through motions to write zeros without SSR setup
        // SSR setup
        "sub        t6, t6, t4          \n"     // in t6 we will have a_rows[rlst] - a_rows[0]
        "addi       t6, t6, -1          \n"     // prestore nnz-1
        __RT_SSSR_SCFGWI(t6, 31, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_IDX_BASE)
        "li         t6, 8               \n"     // prestore 8
        __RT_SSSR_SCFGWI(t6, 0, __RT_SSSR_REG_STRIDE_0)
        "slli       t6, t4, 1           \n"     // ???
        "add        t6, %[aidc], t6     \n"     // offset indices to first row
        __RT_SSSR_SCFGWI(t6, 1, __RT_SSSR_REG_RPTR_INDIR)
        "slli       t6, t4, 3           \n"     // ???
        "add        t6, %[aval], t6     \n"     // Offset values to first row
        __RT_SSSR_SCFGWI(t6, 0, __RT_SSSR_REG_RPTR_0)
        // Prepare first iteration: load row end pointer, initialize ft3
    "55: lw         t5, 4(%[rptr])      \n"     // load in t5 a_ptrs[r+1]
        "fmv.d      ft3, %[f0]          \n"     // move %[f0] in ft3
        "j          11f                 \n"     
        //stop_time = __rt_get_timer();
        // Row loop reentry: iterate result
    "9:  add        %[res], %[res], %[rstr]\n"  //???
        // Row loop start
    "11: addi       %[rptr], %[rptr], 4 \n"     // 
        "ble        t5, t4, 0f          \n"     // a_ptrs[r+1] == a_ptrs[r] --> empty (added by paul)
        "sub        t6, t5, t4          \n"     // t6 <-- a_ptrs[r+1] - a_ptrs[r]
        "mv         t4, t5              \n"     // t4 <-- a_ptr[r+1]
        "lw         t5, 4(%[rptr])      \n"     // t5 <-- a_ptrs[r+2] new
        "fmadd.d    ft4, ft1, ft0, %[f0]\n"
        "beq        t6, %[c1], 1f       \n"     // a_ptrs[r+1] == a_ptrs[r] + 1 --> 1 elem
        "beq        t6, %[c2], 2f       \n"     // a_ptrs[r+1] == a_ptrs[r] + 1 --> 2 elems
        "beq        t6, %[c3], 3f       \n"     // a_ptrs[r+1] == a_ptrs[r] + 1 --> 3 elems

        // Computes on ft3..ft6 (4 regs)
        "fmadd.d    ft5, ft1, ft0, %[f0]\n"
        "fmadd.d    ft6, ft1, ft0, %[f0]\n"
        "addi       t6, t6, -4          \n"
        "frep.o     t6, 1, 3, 0b1001    \n"
        "fmadd.d    ft3, ft1, ft0, ft3  \n"
        SLA_REDUCE_FT3_4(ft4)

        "fmv.d      ft3, %[f0]          \n"     // Reset reg here to relax reduction dependency
        "fsd        ft4, 0 (%[res])     \n"
        "bne        %[rptr], %[rlst], 9b\n"
        "j          10f                 \n"
        // For <4 elements, reduction not worth the overhead
    "3:  fmadd.d    ft4, ft1, ft0, ft4  \n"
    "2:  fmadd.d    ft4, ft1, ft0, ft4  \n"
    "1:  fsd        ft4, 0 (%[res])     \n"
        "bne        %[rptr], %[rlst], 9b\n"
        "j          10f                 \n"
    "0:  mv         t4, t5              \n"
        "lw         t5, 4(%[rptr])      \n"
        "fsd        %[f0], 0 (%[res])   \n"
        "bne        %[rptr], %[rlst], 9b\n"
        "j          10f                 \n"

    "10:"
        :   [rptr]"+&r"(a_ptrs), [res]"+&r"(res), [rlst]"+&r"(rlst)
        :   [c1]"r"(1), [c2]"r"(2), [c3]"r"(3), [c4]"r"(4), [c5]"r"(5),
            [aval]"r"(a_vals), [aidc]"r"(a_idcs), [bval]"r"(b_vals),
            [f0]"f"(0.0), [rstr]"r"(res_stride << 3)
        :   "memory", "t4", "t5", "t6",
            "ft3", "ft4", "ft5", "ft6", "ft7", "fs0"
    );
    __RT_SSSR_BLOCK_END
    //time_prg = stop_time - start_time;
}

static __attribute__((noinline)) void sla_issr_sm32_float_dv_innerp_d(
    float *     a_vals,
    uint32_t *  a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    float *    b_vals,
    uint32_t    b_shift,
    float *     res,
    uint32_t    res_stride
) { 
    //uint32_t start_time, stop_time;
    const uint32_t* rlst = a_ptrs + a_rows; // rlst point to the last element of row_ptr array
    //start_time = __rt_get_timer();
    __rt_sssr_cfg_write(__RT_SSSR_IDX_CFG(2,b_shift,0), 1, __RT_SSSR_REG_IDX_CFG);
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        // Load base row pointer
        "lw         t4, 0(%[rptr])      \n"     // load in t4 a_ptrs[0]
        // Handle empty cases
        "lw         t6, 0(%[rlst])      \n"     // load in t6 rlst = a_ptrs + a_rows. So, in t6 there will be a_ptrs[a_rows], the last value of r 
        "beq        %[rptr], %[rlst], 10f \n"   // No rows: exit. if rlst == rptr means that the original matrix has no rows (a_rows == 0). In this case the two pointers (a_ptrs and a_rows) will be the same.
        "beq        t4, t6, 55f         \n"     // No nonzeroes: go through motions to write zeros without SSR setup
        // SSR setup
        "sub        t6, t6, t4          \n"     // in t6 we will have a_rows[rlst] - a_rows[0]
        "addi       t6, t6, -1          \n"     // prestore nnz-1
        __RT_SSSR_SCFGWI(t6, 31, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_IDX_BASE)
        "li         t6, 8               \n"     // prestore 8
        __RT_SSSR_SCFGWI(t6, 0, __RT_SSSR_REG_STRIDE_0)
        "slli       t6, t4, 1           \n"     // ???
        "add        t6, %[aidc], t6     \n"     // offset indices to first row
        __RT_SSSR_SCFGWI(t6, 1, __RT_SSSR_REG_RPTR_INDIR)
        "slli       t6, t4, 3           \n"     // ???
        "add        t6, %[aval], t6     \n"     // Offset values to first row
        __RT_SSSR_SCFGWI(t6, 0, __RT_SSSR_REG_RPTR_0)
        // Prepare first iteration: load row end pointer, initialize ft3
    "55: lw         t5, 4(%[rptr])      \n"     // load in t5 a_ptrs[r+1]
        "fmv.d      ft3, %[f0]          \n"     // move %[f0] in ft3
        "j          11f                 \n"     
        //stop_time = __rt_get_timer();
        // Row loop reentry: iterate result
    "9:  add        %[res], %[res], %[rstr]\n"  //???
        // Row loop start
    "11: addi       %[rptr], %[rptr], 4 \n"     // 
        "ble        t5, t4, 0f          \n"     // a_ptrs[r+1] == a_ptrs[r] --> empty (added by paul)
        "sub        t6, t5, t4          \n"     // t6 <-- a_ptrs[r+1] - a_ptrs[r]
        "mv         t4, t5              \n"     // t4 <-- a_ptr[r+1]
        "lw         t5, 4(%[rptr])      \n"     // t5 <-- a_ptrs[r+2] new
        "fmadd.d    ft4, ft1, ft0, %[f0]\n"
        "beq        t6, %[c1], 1f       \n"     // a_ptrs[r+1] == a_ptrs[r] + 1 --> 1 elem
        "beq        t6, %[c2], 2f       \n"     // a_ptrs[r+1] == a_ptrs[r] + 1 --> 2 elems
        "beq        t6, %[c3], 3f       \n"     // a_ptrs[r+1] == a_ptrs[r] + 1 --> 3 elems

        // Computes on ft3..ft6 (4 regs)
        "fmadd.d    ft5, ft1, ft0, %[f0]\n"
        "fmadd.d    ft6, ft1, ft0, %[f0]\n"
        "addi       t6, t6, -4          \n"
        "frep.o     t6, 1, 3, 0b1001    \n"
        "fmadd.d    ft3, ft1, ft0, ft3  \n"
        SLA_REDUCE_FT3_4(ft4)

        "fmv.d      ft3, %[f0]          \n"     // Reset reg here to relax reduction dependency
        "fsd        ft4, 0 (%[res])     \n"
        "bne        %[rptr], %[rlst], 9b\n"
        "j          10f                 \n"
        // For <4 elements, reduction not worth the overhead
    "3:  fmadd.d    ft4, ft1, ft0, ft4  \n"
    "2:  fmadd.d    ft4, ft1, ft0, ft4  \n"
    "1:  fsd        ft4, 0 (%[res])     \n"
        "bne        %[rptr], %[rlst], 9b\n"
        "j          10f                 \n"
    "0:  mv         t4, t5              \n"
        "lw         t5, 4(%[rptr])      \n"
        "fsd        %[f0], 0 (%[res])   \n"
        "bne        %[rptr], %[rlst], 9b\n"
        "j          10f                 \n"

    "10:"
        :   [rptr]"+&r"(a_ptrs), [res]"+&r"(res), [rlst]"+&r"(rlst)
        :   [c1]"r"(1), [c2]"r"(2), [c3]"r"(3), [c4]"r"(4), [c5]"r"(5),
            [aval]"r"(a_vals), [aidc]"r"(a_idcs), [bval]"r"(b_vals),
            [f0]"f"(0.0), [rstr]"r"(res_stride << 3)
        :   "memory", "t4", "t5", "t6",
            "ft3", "ft4", "ft5", "ft6", "ft7", "fs0"
    );
    __RT_SSSR_BLOCK_END
    //time_prg = stop_time - start_time;
}

// ==========================
//    sm32_dm_innerp_d
// ==========================


static __attribute__((noinline)) void sla_c_sm32_dmp2_innerp_d(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_maj_stride,   // e.g. CSR x DR -> DR: 1
    uint32_t    b_min_shift,    // e.g. CSR x DR -> DR: log2_cols_b
    double *    res,            // e.g. CSR x DR -> DR: a_rows X 2^b_min_shift
    uint32_t    res_maj_stride, // e.g. CSR x DR -> DR: 1
    uint32_t    res_min_stride, // e.g. CSR x DR -> DR: 1 << log2_cols_b
    uint32_t    res_maj_len     // e.g. CSR x DR -> DR: 1 << log2_cols_b
) {
    for (int i = 0; i < res_maj_len; ++i) {
        // Internal shiftable CsrMV loop
        __sla_inl_c_sm32_dv_innerp_d(
           a_vals, a_idcs, a_ptrs, a_rows,
           b_vals, b_min_shift,
           res, res_min_stride
        );
        // Advance result and dense column
        b_vals += b_maj_stride;
        res += res_maj_stride;
    }
}


static __attribute__((noinline)) void sla_opt_sm32_dmp2_innerp_d(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_maj_stride,   // e.g. CSR x DR -> DR: 1
    uint32_t    b_min_shift,    // e.g. CSR x DR -> DR: log2_cols_b
    double *    res,            // e.g. CSR x DR -> DR: a_rows X 2^b_min_shift
    uint32_t    res_maj_stride, // e.g. CSR x DR -> DR: 1
    uint32_t    res_min_stride, // e.g. CSR x DR -> DR: 1 << log2_cols_b
    uint32_t    res_maj_len     // e.g. CSR x DR -> DR: 1 << log2_cols_b
) {
    for (int i = 0; i < res_maj_len; ++i) {
        // Internal shiftable CsrMV loop
        __sla_inl_opt_sm32_dv_innerp_d(
           a_vals, a_idcs, a_ptrs, a_rows,
           b_vals, b_min_shift,
           res, res_min_stride
        );
        // Advance result and dense column
        b_vals += b_maj_stride;
        res += res_maj_stride;
    }
}


static __attribute__((noinline)) void sla_ssr_sm32_dmp2_innerp_d(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_maj_stride,   // e.g. CSR x DR -> DR: 1
    uint32_t    b_min_shift,    // e.g. CSR x DR -> DR: log2_cols_b
    double *    res,            // e.g. CSR x DR -> DR: a_rows X 2^b_min_shift
    uint32_t    res_maj_stride, // e.g. CSR x DR -> DR: 1
    uint32_t    res_min_stride, // e.g. CSR x DR -> DR: 1 << log2_cols_b
    uint32_t    res_maj_len     // e.g. CSR x DR -> DR: 1 << log2_cols_b
) {
    for (int i = 0; i < res_maj_len; ++i) {
        // Internal shiftable CsrMV loop
        __sla_inl_ssr_sm32_dv_innerp_d(
           a_vals, a_idcs, a_ptrs, a_rows,
           b_vals, b_min_shift,
           res, res_min_stride
        );
        // Advance result and dense column
        b_vals += b_maj_stride;
        res += res_maj_stride;
    }
}


static __attribute__((noinline)) void sla_issr_sm32_dmp2_innerp_d(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t    b_maj_stride,   // e.g. CSR x DR -> DR: 1
    uint32_t    b_min_shift,    // e.g. CSR x DR -> DR: log2_cols_b
    double *    res,            // e.g. CSR x DR -> DR: a_rows X 2^b_min_shift
    uint32_t    res_maj_stride, // e.g. CSR x DR -> DR: 1
    uint32_t    res_min_stride, // e.g. CSR x DR -> DR: 1 << log2_cols_b
    uint32_t    res_maj_len     // e.g. CSR x DR -> DR: 1 << log2_cols_b
) {
    //printf("b_vals_ptr %p\n", b_vals);
    for (int i = 0; i < res_maj_len; ++i) {
        // Internal shiftable CsrMV loop
        __sla_inl_issr_sm32_dv_innerp_d(
           a_vals, a_idcs, a_ptrs, a_rows,
           b_vals, b_min_shift,
           res, res_min_stride
        );
        //printf("a_vals: %p\n a_idcs: %p\n a_ptrs: %p\n a_rows: %p\nb_vals: %p\n", a_vals, a_idcs, a_ptrs, a_rows, b_vals);
        // Advance result and dense column
        b_vals += b_maj_stride;
        res += res_maj_stride;
    }
}


// ============================
//    sv32_sv32_dotp
// ============================

static __attribute__((noinline)) double sla_c_sv32_sv32_dotp(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t    a_len,
    double*     b_vals,
    uint32_t   *  b_idcs,
    uint32_t    b_len,
    double      res_init
) {
    uint32_t* bse_a = a_idcs;
    uint32_t* bse_b = b_idcs;
    uint32_t* a_pte = a_idcs + a_len;
    uint32_t* b_pte = b_idcs + b_len;
    double acc = res_init;
    uint32_t a_idx = *a_idcs;
    uint32_t b_idx = *b_idcs;
    while (1) {
        if (a_idx == b_idx) {
            double arga = a_vals[a_idcs - bse_a];
            double argb = b_vals[b_idcs - bse_b];
            acc += arga * argb;
            ++a_idcs;
            ++b_idcs;
            if (a_idcs == a_pte || b_idcs == b_pte) return acc;
            a_idx = *a_idcs;
            b_idx = *b_idcs;
        }
        while (a_idx > b_idx) {
            ++b_idcs;
            if (b_idcs >= b_pte) return acc;
            b_idx = *b_idcs;
        }
        while (a_idx < b_idx) {
            ++a_idcs;
            if (a_idcs >= a_pte) return acc;
            a_idx = *a_idcs;
        }
    }
}

static __attribute__((noinline)) double sla_opt_sv32_sv32_dotp(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t    a_len,
    double*     b_vals,
    uint32_t   *  b_idcs,
    uint32_t    b_len,
    double      res_init
) {
    if (a_len == 0 || b_len == 0) return res_init;
    asm volatile (
        // Preload first indices
        "lw     t0, 0(%[aidc])          \n" // t0: *a_idcs
        "lw     t1, 0(%[bidc])          \n" // t1: *b_idcs
        // Jump to skip block if not match
        "bgtu       t0, t1, 2f              \n"
        "bltu       t0, t1, 3f              \n"
        // MATCH: Load new idx, load value of a to ft0 using tmp t5
    "1:  lw     t0, 4(%[aidc])     \n"
        "sub        t5, %[aidc], %[aibs]    \n"
        "slli       t5, t5, 1        \n"
        "add        t5,  %[aval], t5        \n"
        "fld        ft0, 0(t5)              \n"
        // Load new idx, load value of b to ft1 using tmp t5
        "sub        t5, %[bidc], %[bibs]    \n"
        "slli       t5, t5, 1        \n"
        "lw     t1, 4(%[bidc])     \n" // Moved here to avoid load stalls
        "add        t5,  %[bval], t5        \n"
        "fld        ft1, 0(t5)              \n"
        // Increment indices and MAC
        "addi       %[aidc], %[aidc], 4\n"
        "addi       %[bidc], %[bidc], 4\n"
        "fmadd.d    %[acc], ft0, ft1, %[acc]\n"
        // Check if either index stream over (can then be rearranged below)
        "bgeu       %[aidc], %[aipt], 9f    \n"
        "bgeu       %[bidc], %[bipt], 9f    \n"
        // Branch to skip loop unless another match (assumed less likely)
        "bgtu       t0, t1, 2f              \n"
        "bltu       t0, t1, 3f              \n"
        "j          1b                      \n"
        // Advance b while a_idx > b_idx
    "2: lw      t1, 4(%[bidc])     \n" // Never speculative as checked in block 1
        "addi       %[bidc], %[bidc], 4\n"
        "beq        %[bidc], %[bipt], 9f    \n"
        "bgtu       t0, t1, 2b              \n"
        "beq        t0, t1, 1b              \n" // Jump to block 1 if match
        // Advance a while a_idx < b_idx
    "3: lw      t0, 4(%[aidc])     \n" // Never speculative as checked in block 1
        "addi       %[aidc], %[aidc], 4\n"
        "beq        %[aidc], %[aipt], 9f    \n"
        "bltu       t0, t1, 3b              \n"
        "beq        t0, t1, 1b              \n" // Jump to block 1 if match
        "j          2b                      \n" // Jump back to block 2
        // Get out
    "9:"
        : [acc]"+&f"(res_init),
          [aidc]"+&r"(a_idcs), [bidc]"+&r"(b_idcs),
          [aibs]"+&r"(a_idcs), [bibs]"+&r"(b_idcs)
        : [aval]"r"(a_vals), [aipt]"r"(a_idcs + a_len),
          [bval]"r"(b_vals), [bipt]"r"(b_idcs + b_len)
        : "memory", "t0", "t1", "t2", "t3", "t4", "t5",
          "ft0", "ft1"
    );
    return res_init;
}

static __attribute__((noinline)) double sla_ssr_sv32_sv32_dotp(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t    a_len,
    double*     b_vals,
    uint32_t   *  b_idcs,
    uint32_t    b_len,
    double      res_init
) {
    return __sla_inl_opt_sv32_sv32_dotp(
        a_vals, a_idcs, a_len,
        b_vals, b_idcs, b_len,
        res_init
    );
}

static __attribute__((noinline)) double sla_sssr_sv32_sv32_dotp(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t    a_len,
    double *    b_vals,
    uint32_t *    b_idcs,
    uint32_t    b_len,
    double      res_init
) {
    if (a_len == 0 || b_len == 0) return res_init;
    const uint32_t idx_cfg = __RT_SSSR_IDX_CFG(2, 0, __RT_SSSR_IDX_NOMERGE);
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        "fcvt.d.w   ft3, zero                       \n"
        __RT_SSSR_SCFGWI(%[icfg], 31, __RT_SSSR_REG_IDX_CFG)
        __RT_SSSR_SCFGWI(%[aldc], 0, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 0, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[aidc], 0, __RT_SSSR_REG_RPTR_MST_NOSLV)
        __RT_SSSR_SCFGWI(%[bldc], 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[bidc], 1, __RT_SSSR_REG_RPTR_MST_NOSLV)
        // Use 4 reduction registers
        "frep.i     %[sldc], 1, 2, 0b0001    \n"
        "fmv.d      ft4, ft3                        \n"
        "frep.o     %[cm1], 0xa00 | 1, 4, 0b1001    \n"
        "fmadd.d    ft3, ft1, ft0, ft3              \n"
        SLA_REDUCE_FT3_4(%[acc])
        : [acc]"+&f"(res_init)
        : [icfg]"r"(idx_cfg), [cm1]"r"(-1), [sldc]"r"(2),
          [aval]"r"(a_vals), [aidc]"r"(a_idcs), [aldc]"r"(a_len-1),
          [bval]"r"(b_vals), [bidc]"r"(b_idcs), [bldc]"r"(b_len-1)
        : "memory", "ft3", "ft4", "ft5", "ft6", "ft7", "fs0"
    );
    __RT_SSSR_BLOCK_END
    return res_init;
}

// ===========================
//    sv32_sv32_add
// ===========================



static __attribute__((noinline)) uint32_t sla_c_sv32_sv32_add(
    double*     a_vals,
    uint32_t *    a_idcs,
    uint32_t    a_len,
    
    double*     b_vals,
    uint32_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint32_t *    res_idcs
) {
    uint32_t* bse_res = res_idcs;
    uint32_t* a_pte = a_idcs + a_len;
    uint32_t* b_pte = b_idcs + b_len;
    uint32_t a_idx = *a_idcs;
    uint32_t b_idx = *b_idcs;
    // Both a and b not done
    while (a_idcs != a_pte && b_idcs != b_pte) {
        if (a_idx == b_idx) {
            *(res_idcs++) = a_idx;
            *(res_vals++) = *(a_vals++) + *(b_vals++);
            a_idx = *(++a_idcs);
            b_idx = *(++b_idcs);
        }
        else if (a_idx < b_idx) {
            *(res_idcs++) = a_idx;
            *(res_vals++) = *(a_vals++);
            a_idx = *(++a_idcs);
        }
        else {
            *(res_idcs++) = b_idx;
            *(res_vals++) = *(b_vals++);
            b_idx = *(++b_idcs);
        }
    }
    // b done, but not a: dump remainder of a
    while (a_idcs != a_pte) {
        *(res_idcs++) = *(a_idcs++);
        *(res_vals++) = *(a_vals++);
    }
    // a done, but not b: dump remainder of b
    while (b_idcs != b_pte) {
        *(res_idcs++) = *(b_idcs++);
        *(res_vals++) = *(b_vals++);
    }
    // Both a and b done, return lengh
    return res_idcs - bse_res;
}

static __attribute__((noinline)) uint32_t sla_opt_sv32_sv32_add(
    double*     a_vals,
    uint32_t *    a_idcs,
    uint32_t    a_len,
    
    double*     b_vals,
    uint32_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint32_t *    res_idcs
) {
    uint32_t* bse_res = res_idcs;
    asm volatile (
        // PREAMBLE: preload first indices
        "lw     t0, 0(%[aidc])          \n"
        "lw     t1, 0(%[bidc])          \n"
        // if one done: skip both-not-done loop
        "beq        %[aidc], %[aipt], 14f   \n"
        "beq        %[bidc], %[bipt], 15f   \n"
        // BOTH NOT DONE REENTRY
    "1:  addi       %[ridc], %[ridc], 4\n"
        "addi       %[rval], %[rval], 8     \n"
        // jump to right single-side path or stay if equal
        "bltu       t0, t1, 2f              \n"
        "bgtu       t0, t1, 3f              \n"
        // INDICES EQUAL: write back index
        "sw     t0, -4(%[ridc])    \n"
        // advance a
        "lw     t0, 4(%[aidc])     \n"
        "fld        ft0, 0(%[aval])         \n"
        "addi       %[aidc], %[aidc], 4\n"
        "addi       %[aval], %[aval], 8     \n"
        // advance b
        "lw     t1, 4(%[bidc])     \n"
        "fld        ft1, 0(%[bval])         \n"
        "addi       %[bidc], %[bidc], 4\n"
        "addi       %[bval], %[bval], 8     \n"
        // write back res
        "fadd.d     ft2, ft0, ft1           \n"
        "fsd        ft2, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto correct one-sided loop
        "beq        %[aidc], %[aipt], 15f   \n"
        "bne        %[bidc], %[bipt], 1b    \n"
        "j          4f                      \n"
        // B AHEAD OF A: write a value
    "2:  sw     t0, -4(%[ridc])    \n"
        "lw     t0, 4(%[aidc])     \n"
        "fld        ft0, 0(%[aval])         \n"
        "addi       %[aidc], %[aidc], 4\n"
        "addi       %[aval], %[aval], 8     \n"
        "fsd        ft0, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], %[aipt], 15f   \n"
        "bne        %[bidc], %[bipt], 1b    \n"
        "j          4f                      \n"
        // A AHEAD OF B: write b value
    "3:  sw     t1, -4(%[ridc])   \n"
        "lw     t1, 4(%[bidc])     \n"
        "fld        ft1, 0(%[bval])         \n"
        "addi       %[bidc], %[bidc], 4\n"
        "addi       %[bval], %[bval], 8     \n"
        "fsd        ft1, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], %[aipt], 15f   \n"
        "bne        %[bidc], %[bipt], 1b    \n"
        "j          4f                      \n"
        // B DONE, BUT NOT A: guard check whether a done
    "14: beq        %[aidc], %[aipt], 9f    \n"
        // dump remainder of a
    "4:  sw     t0, 0(%[ridc])          \n"
        "lw     t0, 4(%[aidc])     \n"
        "fld        ft0, 0(%[aval])         \n"
        "addi       %[ridc], %[ridc], 4\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[aidc], %[aidc], 4\n"
        "addi       %[aval], %[aval], 8     \n"
        "fsd        ft0, -8(%[rval])        \n"
        "bne        %[aidc], %[aipt], 4b    \n"
        "j          9f                      \n"
        // A DONE, BUT NOT B: guard check whether b done
    "15: beq        %[bidc], %[bipt], 9f    \n"
        // dump remainder of b
    "5:  sw     t1, 0(%[ridc])          \n"
        "lw     t1, 4(%[bidc])     \n"
        "fld        ft1, 0(%[bval])         \n"
        "addi       %[ridc], %[ridc], 4\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[bidc], %[bidc], 4\n"
        "addi       %[bval], %[bval], 8     \n"
        "fsd        ft1, -8(%[rval])        \n"
        "bne        %[bidc], %[bipt], 5b    \n"
        // GET OUT
    "9:"
        : [aval]"+&r"(a_vals), [aidc]"+&r"(a_idcs),
          [bval]"+&r"(b_vals), [bidc]"+&r"(b_idcs),
          [rval]"+&r"(res_vals), [ridc]"+&r"(res_idcs)
        : [aipt]"r"(a_idcs + a_len),  [bipt]"r"(b_idcs + b_len)
        : "memory", "t0", "t1", "ft0", "ft1", "ft2"
    );
    return res_idcs - bse_res;
}

static __attribute__((noinline)) uint32_t sla_ssr_sv32_sv32_add(
    double*     a_vals,
    uint32_t *    a_idcs,
    uint32_t    a_len,
    
    double*     b_vals,
    uint32_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint32_t *    res_idcs
) {
    uint32_t* bse_res = res_idcs;
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        // PREAMBLE: set up SSRs
        "li         t0, 8                   \n"
        __RT_SSSR_SCFGWI(t0, 31, __RT_SSSR_REG_STRIDE_0)
        "addi       t0, %[alen], -1         \n"
        __RT_SSSR_SCFGWI(t0, 0, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 0, __RT_SSSR_REG_RPTR_0)
        "addi       t0, %[blen], -1         \n"
        __RT_SSSR_SCFGWI(t0, 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_RPTR_0)
        // compute aipt (t2), bipt (t3)
        "slli       t2, %[alen], 2     \n"
        "add        t2, %[aidc], t2         \n"
        "slli       t3, %[blen], 2     \n"
        "add        t3, %[bidc], t3         \n"
        // preload first indices
        "lw     t0, 0(%[aidc])          \n"
        "lw     t1, 0(%[bidc])          \n"
        // if one done: skip both-not-done loop
        "beq        %[aidc], t2, 14f        \n"
        "beq        %[bidc], t3, 15f        \n"
        // BOTH NOT DONE REENTRY
    "1:  addi       %[ridc], %[ridc], 4\n"
        "addi       %[rval], %[rval], 8     \n"
        // jump to right single-side path or stay if equal
        "bltu       t0, t1, 2f              \n"
        "bgtu       t0, t1, 3f              \n"
        // INDICES EQUAL: write back index
        "sw     t0, -4(%[ridc])    \n"
        // advance a
        "lw     t0, 4(%[aidc])     \n"
        "addi       %[aidc], %[aidc], 4\n"
        // advance b
        "lw     t1, 4(%[bidc])     \n"
        "addi       %[bidc], %[bidc], 4\n"
        // write back res
        "fadd.d     ft3, ft0, ft1           \n"
        "fsd        ft3, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto correct one-sided loop
        "beq        %[aidc], t2, 15f        \n"
        "bne        %[bidc], t3, 1b         \n"
        "j          4f                      \n"
        // B AHEAD OF A: write a value
    "2:  sw     t0, -4(%[ridc])    \n"
        "lw     t0, 4(%[aidc])     \n"
        "addi       %[aidc], %[aidc], 4\n"
        "fsd        ft0, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], t2, 15f        \n"
        "bne        %[bidc], t3, 1b         \n"
        "j          4f                      \n"
        // A AHEAD OF B: write b value
    "3:  sw     t1, -4(%[ridc])    \n"
        "lw     t1, 4(%[bidc])     \n"
        "addi       %[bidc], %[bidc], 4\n"
        "fsd        ft1, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], t2, 15f        \n"
        "bne        %[bidc], t3, 1b         \n"
        "j          4f                      \n"
        // B DONE, BUT NOT A: guard check whether a done
    "14: beq        %[aidc], t2, 9f         \n"
        // dump remainder of a
    "4:  sw     t0, 0(%[ridc])          \n"
        "lw     t0, 4(%[aidc])     \n"
        "addi       %[ridc], %[ridc], 4\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[aidc], %[aidc], 4\n"
        "fsd        ft0, -8(%[rval])        \n"
        "bne        %[aidc], t2, 4b         \n"
        "j          9f                      \n"
        // A DONE, BUT NOT B: guard check whether b done
    "15: beq        %[bidc], t3, 9f         \n"
        // dump remainder of b
    "5:  sw     t1, 0(%[ridc])          \n"
        "lw     t1, 4(%[bidc])     \n"
        "addi       %[ridc], %[ridc], 4\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[bidc], %[bidc], 4\n"
        "fsd        ft1, -8(%[rval])        \n"
        "bne        %[bidc], t3, 5b         \n"
        // GET OUT
    "9:"
        : [aval]"+&r"(a_vals), [aidc]"+&r"(a_idcs),
          [bval]"+&r"(b_vals), [bidc]"+&r"(b_idcs),
          [rval]"+&r"(res_vals), [ridc]"+&r"(res_idcs)
        : [alen]"r"(a_len),  [blen]"r"(b_len)
        : "memory", "t0", "t1", "t2", "t3", "ft3"
    );
    __RT_SSSR_BLOCK_END
    return res_idcs - bse_res;
}

static __attribute__((noinline)) uint32_t sla_sssr_sv32_sv32_add(
    double*     a_vals,
    uint32_t *    a_idcs,
    uint32_t    a_len,
    
    double*     b_vals,
    uint32_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint32_t *    res_idcs
) {
    const uint32_t idx_cfg = __RT_SSSR_IDX_CFG(2, 0, __RT_SSSR_IDX_MERGE);
    uint32_t res_len;
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        __RT_SSSR_SCFGWI(%[icfg], 31, __RT_SSSR_REG_IDX_CFG)
        __RT_SSSR_SCFGWI(%[aldc], 0, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 0, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[aidc], 0, __RT_SSSR_REG_RPTR_MST_TOSLV)
        __RT_SSSR_SCFGWI(%[bldc], 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[bidc], 1, __RT_SSSR_REG_RPTR_MST_TOSLV)
        __RT_SSSR_SCFGWI(%[cm1], 2, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[rval], 2, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[ridc], 2,__RT_SSSR_REG_WPTR_SLV)
        "frep.o    %[cm1], 0xa00 | 1, 1, 0  \n"
        "fadd.d    ft2, ft1, ft0            \n"
        // Wait for FPU, read result length
        __RT_FPU_FENCE
        __RT_SSSR_SCFGRI(%[rlen], 2, __RT_SSSR_REG_IDX_ISECT)
        : [rlen]"+r"(res_len)
        : [icfg]"r"(idx_cfg), [cm1]"r"(-1),
          [aval]"r"(a_vals), [aidc]"r"(a_idcs), [aldc]"r"(a_len-1),
          
          [bval]"r"(b_vals), [bidc]"r"(b_idcs), [bldc]"r"(b_len-1),
          [rval]"r"(res_vals), [ridc]"r"(res_idcs)
        : "memory"
    );
    __RT_SSSR_BLOCK_END
    return res_len;
}



static __attribute__((noinline)) uint32_t sla_c_sv32_sv32_add_scale(
    double*     a_vals,
    uint32_t *    a_idcs,
    uint32_t    a_len,
    double a_scale,
    double*     b_vals,
    uint32_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint32_t *    res_idcs
) {
    uint32_t* bse_res = res_idcs;
    uint32_t* a_pte = a_idcs + a_len;
    uint32_t* b_pte = b_idcs + b_len;
    uint32_t a_idx = *a_idcs;
    uint32_t b_idx = *b_idcs;
    // Both a and b not done
    while (a_idcs != a_pte && b_idcs != b_pte) {
        if (a_idx == b_idx) {
            *(res_idcs++) = a_idx;
            *(res_vals++) = a_scale * *(a_vals++) + *(b_vals++);
            a_idx = *(++a_idcs);
            b_idx = *(++b_idcs);
        }
        else if (a_idx < b_idx) {
            *(res_idcs++) = a_idx;
            *(res_vals++) = a_scale * *(a_vals++);
            a_idx = *(++a_idcs);
        }
        else {
            *(res_idcs++) = b_idx;
            *(res_vals++) = *(b_vals++);
            b_idx = *(++b_idcs);
        }
    }
    // b done, but not a: dump remainder of a
    while (a_idcs != a_pte) {
        *(res_idcs++) = *(a_idcs++);
        *(res_vals++) = a_scale * *(a_vals++);
    }
    // a done, but not b: dump remainder of b
    while (b_idcs != b_pte) {
        *(res_idcs++) = *(b_idcs++);
        *(res_vals++) = *(b_vals++);
    }
    // Both a and b done, return lengh
    return res_idcs - bse_res;
}

static __attribute__((noinline)) uint32_t sla_opt_sv32_sv32_add_scale(
    double*     a_vals,
    uint32_t *    a_idcs,
    uint32_t    a_len,
    double a_scale,
    double*     b_vals,
    uint32_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint32_t *    res_idcs
) {
    uint32_t* bse_res = res_idcs;
    asm volatile (
        // PREAMBLE: preload first indices
        "lw     t0, 0(%[aidc])          \n"
        "lw     t1, 0(%[bidc])          \n"
        // if one done: skip both-not-done loop
        "beq        %[aidc], %[aipt], 14f   \n"
        "beq        %[bidc], %[bipt], 15f   \n"
        // BOTH NOT DONE REENTRY
    "1:  addi       %[ridc], %[ridc], 4\n"
        "addi       %[rval], %[rval], 8     \n"
        // jump to right single-side path or stay if equal
        "bltu       t0, t1, 2f              \n"
        "bgtu       t0, t1, 3f              \n"
        // INDICES EQUAL: write back index
        "sw     t0, -4(%[ridc])    \n"
        // advance a
        "lw     t0, 4(%[aidc])     \n"
        "fld        ft0, 0(%[aval])         \n"
        "addi       %[aidc], %[aidc], 4\n"
        "addi       %[aval], %[aval], 8     \n"
        // advance b
        "lw     t1, 4(%[bidc])     \n"
        "fld        ft1, 0(%[bval])         \n"
        "addi       %[bidc], %[bidc], 4\n"
        "addi       %[bval], %[bval], 8     \n"
        // write back res
        "fmadd.d    ft2, %[ascl], ft1, ft0  \n"
        "fsd        ft2, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto correct one-sided loop
        "beq        %[aidc], %[aipt], 15f   \n"
        "bne        %[bidc], %[bipt], 1b    \n"
        "j          4f                      \n"
        // B AHEAD OF A: write a value
    "2:  sw     t0, -4(%[ridc])    \n"
        "lw     t0, 4(%[aidc])     \n"
        "fld        ft0, 0(%[aval])         \n"
        "addi       %[aidc], %[aidc], 4\n"
        "addi       %[aval], %[aval], 8     \n"
        "fmul.d     ft3, %[ascl], ft0       \n"
        "fsd        ft3, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], %[aipt], 15f   \n"
        "bne        %[bidc], %[bipt], 1b    \n"
        "j          4f                      \n"
        // A AHEAD OF B: write b value
    "3:  sw     t1, -4(%[ridc])   \n"
        "lw     t1, 4(%[bidc])     \n"
        "fld        ft1, 0(%[bval])         \n"
        "addi       %[bidc], %[bidc], 4\n"
        "addi       %[bval], %[bval], 8     \n"
        "fsd        ft1, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], %[aipt], 15f   \n"
        "bne        %[bidc], %[bipt], 1b    \n"
        "j          4f                      \n"
        // B DONE, BUT NOT A: guard check whether a done
    "14: beq        %[aidc], %[aipt], 9f    \n"
        // dump remainder of a
    "4:  sw     t0, 0(%[ridc])          \n"
        "lw     t0, 4(%[aidc])     \n"
        "fld        ft0, 0(%[aval])         \n"
        "addi       %[ridc], %[ridc], 4\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[aidc], %[aidc], 4\n"
        "addi       %[aval], %[aval], 8     \n"
        "fmul.d     ft3, %[ascl], ft0       \n"
        "fsd        ft3, -8(%[rval])        \n"
        "bne        %[aidc], %[aipt], 4b    \n"
        "j          9f                      \n"
        // A DONE, BUT NOT B: guard check whether b done
    "15: beq        %[bidc], %[bipt], 9f    \n"
        // dump remainder of b
    "5:  sw     t1, 0(%[ridc])          \n"
        "lw     t1, 4(%[bidc])     \n"
        "fld        ft1, 0(%[bval])         \n"
        "addi       %[ridc], %[ridc], 4\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[bidc], %[bidc], 4\n"
        "addi       %[bval], %[bval], 8     \n"
        "fsd        ft1, -8(%[rval])        \n"
        "bne        %[bidc], %[bipt], 5b    \n"
        // GET OUT
    "9:"
        : [aval]"+&r"(a_vals), [aidc]"+&r"(a_idcs),
          [bval]"+&r"(b_vals), [bidc]"+&r"(b_idcs),
          [rval]"+&r"(res_vals), [ridc]"+&r"(res_idcs)
        : [aipt]"r"(a_idcs + a_len), [ascl]"r"(a_scale), [bipt]"r"(b_idcs + b_len)
        : "memory", "t0", "t1", "ft0", "ft1", "ft2"
    );
    return res_idcs - bse_res;
}

static __attribute__((noinline)) uint32_t sla_ssr_sv32_sv32_add_scale(
    double*     a_vals,
    uint32_t *    a_idcs,
    uint32_t    a_len,
    double a_scale,
    double*     b_vals,
    uint32_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint32_t *    res_idcs
) {
    uint32_t* bse_res = res_idcs;
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        // PREAMBLE: set up SSRs
        "li         t0, 8                   \n"
        __RT_SSSR_SCFGWI(t0, 31, __RT_SSSR_REG_STRIDE_0)
        "addi       t0, %[alen], -1         \n"
        __RT_SSSR_SCFGWI(t0, 0, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 0, __RT_SSSR_REG_RPTR_0)
        "addi       t0, %[blen], -1         \n"
        __RT_SSSR_SCFGWI(t0, 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_RPTR_0)
        // compute aipt (t2), bipt (t3)
        "slli       t2, %[alen], 2     \n"
        "add        t2, %[aidc], t2         \n"
        "slli       t3, %[blen], 2     \n"
        "add        t3, %[bidc], t3         \n"
        // preload first indices
        "lw     t0, 0(%[aidc])          \n"
        "lw     t1, 0(%[bidc])          \n"
        // if one done: skip both-not-done loop
        "beq        %[aidc], t2, 14f        \n"
        "beq        %[bidc], t3, 15f        \n"
        // BOTH NOT DONE REENTRY
    "1:  addi       %[ridc], %[ridc], 4\n"
        "addi       %[rval], %[rval], 8     \n"
        // jump to right single-side path or stay if equal
        "bltu       t0, t1, 2f              \n"
        "bgtu       t0, t1, 3f              \n"
        // INDICES EQUAL: write back index
        "sw     t0, -4(%[ridc])    \n"
        // advance a
        "lw     t0, 4(%[aidc])     \n"
        "addi       %[aidc], %[aidc], 4\n"
        // advance b
        "lw     t1, 4(%[bidc])     \n"
        "addi       %[bidc], %[bidc], 4\n"
        // write back res
        "fmadd.d    ft3, %[ascl], ft1, ft0  \n"
        "fsd        ft3, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto correct one-sided loop
        "beq        %[aidc], t2, 15f        \n"
        "bne        %[bidc], t3, 1b         \n"
        "j          4f                      \n"
        // B AHEAD OF A: write a value
    "2:  sw     t0, -4(%[ridc])    \n"
        "lw     t0, 4(%[aidc])     \n"
        "addi       %[aidc], %[aidc], 4\n"
        "fmul.d     ft3, %[ascl], ft0       \n"
        "fsd        ft3, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], t2, 15f        \n"
        "bne        %[bidc], t3, 1b         \n"
        "j          4f                      \n"
        // A AHEAD OF B: write b value
    "3:  sw     t1, -4(%[ridc])    \n"
        "lw     t1, 4(%[bidc])     \n"
        "addi       %[bidc], %[bidc], 4\n"
        "fsd        ft1, -8(%[rval])        \n"
        // both a and b not done: go back to 1, else goto 9
        "beq        %[aidc], t2, 15f        \n"
        "bne        %[bidc], t3, 1b         \n"
        "j          4f                      \n"
        // B DONE, BUT NOT A: guard check whether a done
    "14: beq        %[aidc], t2, 9f         \n"
        // dump remainder of a
    "4:  sw     t0, 0(%[ridc])          \n"
        "lw     t0, 4(%[aidc])     \n"
        "addi       %[ridc], %[ridc], 4\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[aidc], %[aidc], 4\n"
        "fmul.d     ft3, %[ascl], ft0       \n"
        "fsd        ft3, -8(%[rval])        \n"
        "bne        %[aidc], t2, 4b         \n"
        "j          9f                      \n"
        // A DONE, BUT NOT B: guard check whether b done
    "15: beq        %[bidc], t3, 9f         \n"
        // dump remainder of b
    "5:  sw     t1, 0(%[ridc])          \n"
        "lw     t1, 4(%[bidc])     \n"
        "addi       %[ridc], %[ridc], 4\n"
        "addi       %[rval], %[rval], 8     \n"
        "addi       %[bidc], %[bidc], 4\n"
        "fsd        ft1, -8(%[rval])        \n"
        "bne        %[bidc], t3, 5b         \n"
        // GET OUT
    "9:"
        : [aval]"+&r"(a_vals), [aidc]"+&r"(a_idcs),
          [bval]"+&r"(b_vals), [bidc]"+&r"(b_idcs),
          [rval]"+&r"(res_vals), [ridc]"+&r"(res_idcs)
        : [alen]"r"(a_len), [ascl]"r"(a_scale), [blen]"r"(b_len)
        : "memory", "t0", "t1", "t2", "t3", "ft3"
    );
    __RT_SSSR_BLOCK_END
    return res_idcs - bse_res;
}

static __attribute__((noinline)) uint32_t sla_sssr_sv32_sv32_add_scale(
    double*     a_vals,
    uint32_t *    a_idcs,
    uint32_t    a_len,
    double a_scale,
    double*     b_vals,
    uint32_t *    b_idcs,
    uint32_t    b_len,
    double*     res_vals,
    uint32_t *    res_idcs
) {
    const uint32_t idx_cfg = __RT_SSSR_IDX_CFG(2, 0, __RT_SSSR_IDX_MERGE);
    uint32_t res_len;
    __RT_SSSR_BLOCK_BEGIN
    asm volatile (
        __RT_SSSR_SCFGWI(%[icfg], 31, __RT_SSSR_REG_IDX_CFG)
        __RT_SSSR_SCFGWI(%[aldc], 0, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[aval], 0, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[aidc], 0, __RT_SSSR_REG_RPTR_MST_TOSLV)
        __RT_SSSR_SCFGWI(%[bldc], 1, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[bval], 1, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[bidc], 1, __RT_SSSR_REG_RPTR_MST_TOSLV)
        __RT_SSSR_SCFGWI(%[cm1], 2, __RT_SSSR_REG_BOUND_0)
        __RT_SSSR_SCFGWI(%[rval], 2, __RT_SSSR_REG_IDX_BASE)
        __RT_SSSR_SCFGWI(%[ridc], 2,__RT_SSSR_REG_WPTR_SLV)
        "frep.o    %[cm1], 0xa00 | 1, 1, 0  \n"
        "fmadd.d   ft2, %[ascl], ft1, ft0   \n"
        // Wait for FPU, read result length
        __RT_FPU_FENCE
        __RT_SSSR_SCFGRI(%[rlen], 2, __RT_SSSR_REG_IDX_ISECT)
        : [rlen]"+r"(res_len)
        : [icfg]"r"(idx_cfg), [cm1]"r"(-1),
          [aval]"r"(a_vals), [aidc]"r"(a_idcs), [aldc]"r"(a_len-1),
          [ascl]"r"(a_scale),
          [bval]"r"(b_vals), [bidc]"r"(b_idcs), [bldc]"r"(b_len-1),
          [rval]"r"(res_vals), [ridc]"r"(res_idcs)
        : "memory"
    );
    __RT_SSSR_BLOCK_END
    return res_len;
}


// ================================
//    sm32_sv32_innerp_d
// ================================



static __attribute__((noinline)) void sla_c_sm32_sv32_innerp_d(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t *    b_idcs,
    uint32_t    b_len,
    double *    res,
    uint32_t    res_stride,
    double *    res_init,
    uint32_t    res_init_stride
) {
    uint32_t rstart = a_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t rend = a_ptrs[r+1];
        *res = __sla_inl_c_sv32_sv32_dotp(
            a_vals + rstart, a_idcs + rstart, rend - rstart,
            b_vals, b_idcs, b_len,
            *res_init
        );
        res += res_stride;
        res_init += res_init_stride;
        rstart = rend;
    }
}


static __attribute__((noinline)) void sla_opt_sm32_sv32_innerp_d(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t *    b_idcs,
    uint32_t    b_len,
    double *    res,
    uint32_t    res_stride,
    double *    res_init,
    uint32_t    res_init_stride
) {
    uint32_t rstart = a_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t rend = a_ptrs[r+1];
        *res = __sla_inl_opt_sv32_sv32_dotp(
            a_vals + rstart, a_idcs + rstart, rend - rstart,
            b_vals, b_idcs, b_len,
            *res_init
        );
        res += res_stride;
        res_init += res_init_stride;
        rstart = rend;
    }
}


static __attribute__((noinline)) void sla_ssr_sm32_sv32_innerp_d(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t *    b_idcs,
    uint32_t    b_len,
    double *    res,
    uint32_t    res_stride,
    double *    res_init,
    uint32_t    res_init_stride
) {
    uint32_t rstart = a_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t rend = a_ptrs[r+1];
        *res = __sla_inl_ssr_sv32_sv32_dotp(
            a_vals + rstart, a_idcs + rstart, rend - rstart,
            b_vals, b_idcs, b_len,
            *res_init
        );
        res += res_stride;
        res_init += res_init_stride;
        rstart = rend;
    }
}


static __attribute__((noinline)) void sla_sssr_sm32_sv32_innerp_d(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t *    b_idcs,
    uint32_t    b_len,
    double *    res,
    uint32_t    res_stride,
    double *    res_init,
    uint32_t    res_init_stride
) {
    uint32_t rstart = a_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t rend = a_ptrs[r+1];
        *res = __sla_inl_sssr_sv32_sv32_dotp(
            a_vals + rstart, a_idcs + rstart, rend - rstart,
            b_vals, b_idcs, b_len,
            *res_init
        );
        res += res_stride;
        res_init += res_init_stride;
        rstart = rend;
    }
}


// ===========================
//    sm32_sm32_add
// ===========================



static __attribute__((noinline)) void sla_c_sm32_sm32_add(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t *    b_idcs,
    uint32_t *  b_ptrs,
    double *    c_vals,
    uint32_t *    c_idcs,
    uint32_t *  c_ptrs,
    uint32_t    c_rstart    // Usually zero
) {
    *(c_ptrs++) = c_rstart;
    uint32_t a_rstart = a_ptrs[0];
    uint32_t b_rstart = b_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t a_rend = a_ptrs[r+1];
        uint32_t b_rend = b_ptrs[r+1];
        uint32_t c_rlen = __sla_inl_c_sv32_sv32_add(
            a_vals + a_rstart, a_idcs + a_rstart, a_rend - a_rstart,
            b_vals + b_rstart, b_idcs + b_rstart, b_rend - b_rstart,
            c_vals, c_idcs
        );
        c_vals += c_rlen;
        c_idcs += c_rlen;
        c_rstart += c_rlen;
        *(c_ptrs++) = c_rstart;
        a_rstart = a_rend;
        b_rstart = b_rend;
    }
}


static __attribute__((noinline)) void sla_opt_sm32_sm32_add(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t *    b_idcs,
    uint32_t *  b_ptrs,
    double *    c_vals,
    uint32_t *    c_idcs,
    uint32_t *  c_ptrs,
    uint32_t    c_rstart    // Usually zero
) {
    *(c_ptrs++) = c_rstart;
    uint32_t a_rstart = a_ptrs[0];
    uint32_t b_rstart = b_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t a_rend = a_ptrs[r+1];
        uint32_t b_rend = b_ptrs[r+1];
        uint32_t c_rlen = __sla_inl_opt_sv32_sv32_add(
            a_vals + a_rstart, a_idcs + a_rstart, a_rend - a_rstart,
            b_vals + b_rstart, b_idcs + b_rstart, b_rend - b_rstart,
            c_vals, c_idcs
        );
        c_vals += c_rlen;
        c_idcs += c_rlen;
        c_rstart += c_rlen;
        *(c_ptrs++) = c_rstart;
        a_rstart = a_rend;
        b_rstart = b_rend;
    }
}


static __attribute__((noinline)) void sla_ssr_sm32_sm32_add(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t *    b_idcs,
    uint32_t *  b_ptrs,
    double *    c_vals,
    uint32_t *    c_idcs,
    uint32_t *  c_ptrs,
    uint32_t    c_rstart    // Usually zero
) {
    *(c_ptrs++) = c_rstart;
    uint32_t a_rstart = a_ptrs[0];
    uint32_t b_rstart = b_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t a_rend = a_ptrs[r+1];
        uint32_t b_rend = b_ptrs[r+1];
        uint32_t c_rlen = __sla_inl_ssr_sv32_sv32_add(
            a_vals + a_rstart, a_idcs + a_rstart, a_rend - a_rstart,
            b_vals + b_rstart, b_idcs + b_rstart, b_rend - b_rstart,
            c_vals, c_idcs
        );
        c_vals += c_rlen;
        c_idcs += c_rlen;
        c_rstart += c_rlen;
        *(c_ptrs++) = c_rstart;
        a_rstart = a_rend;
        b_rstart = b_rend;
    }
}


static __attribute__((noinline)) void sla_sssr_sm32_sm32_add(
    double *    a_vals,
    uint32_t *    a_idcs,
    uint32_t *  a_ptrs,
    uint32_t    a_rows,
    double *    b_vals,
    uint32_t *    b_idcs,
    uint32_t *  b_ptrs,
    double *    c_vals,
    uint32_t *    c_idcs,
    uint32_t *  c_ptrs,
    uint32_t    c_rstart    // Usually zero
) {
    *(c_ptrs++) = c_rstart;
    uint32_t a_rstart = a_ptrs[0];
    uint32_t b_rstart = b_ptrs[0];
    for (int r = 0; r < a_rows; ++r) {
        uint32_t a_rend = a_ptrs[r+1];
        uint32_t b_rend = b_ptrs[r+1];
        uint32_t c_rlen = __sla_inl_sssr_sv32_sv32_add(
            a_vals + a_rstart, a_idcs + a_rstart, a_rend - a_rstart,
            b_vals + b_rstart, b_idcs + b_rstart, b_rend - b_rstart,
            c_vals, c_idcs
        );
        c_vals += c_rlen;
        c_idcs += c_rlen;
        c_rstart += c_rlen;
        *(c_ptrs++) = c_rstart;
        a_rstart = a_rend;
        b_rstart = b_rend;
    }
}


