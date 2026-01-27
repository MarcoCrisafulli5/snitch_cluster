#pragma once

#include <stdint.h>
#include <stddef.h>
#include "dma.h"
#include "sssr.h"

#define PRINTF_NTOA_BUFFER_SIZE 12
#define PRINTF_DISABLE_SUPPORT_LONG_LONG 1

//#include "printf.h"

extern volatile unsigned int __periph_putc;
extern volatile unsigned int __reg_barrier;

extern void *__const_tcdm_start;
extern void *__const_dram_start;

// Use this to identify and differentiate TCDM data and pointers
#define TCDMSPC __attribute__((address_space(1)))
#define TCDMSEC __attribute__((section(".l1")))
#define TCDM TCDMSPC
#define TCDMDECL TCDMSPC TCDMSEC

// putchar for printf
inline void _putchar(const char c) {
    __periph_putc = c;
}

// Print a (null-terminated) string
static inline void __rt_print(const char* buf) {
    for (; *buf; ++buf) __periph_putc = *buf;
}

// Print a decimal number
static inline void __rt_print_dec_uint(uint32_t val) {
    const int DEC_BUF_LEN = 10;
    char out [DEC_BUF_LEN];
    int out_msd;
    int i;
    // Capture digits
    for (i=DEC_BUF_LEN-2; i >= 0; --i) {
        char digit = (val % 10);
        out[i] = digit + '0';
        val /= 10;
        out_msd = i;
        if (val == 0) break;
    }
    out[DEC_BUF_LEN-1] = '\0';
    // Print digits
    __rt_print(out + out_msd);
}

// Cluster-local barrier
static inline void __rt_barrier() {
    uint32_t tmp;
    asm volatile (
        "lw %[tmp], 0(%[addr]) \n"
        "mv zero, %[tmp] \n"
        : [tmp]"=r"(tmp) : [addr]"r"(&__reg_barrier) : "memory"
    );
}

// Full memory fence
static inline void __rt_fence() {
    asm volatile("fence" ::: "memory");
}

#define __RT_FPU_FENCE  "fmv.x.w zero, fa0\n"

// Fence waiting for FPU to catch up to core
static inline void __rt_fpu_fence() {
    asm volatile(__RT_FPU_FENCE ::: "memory");
}

// Cluster-local barrier
static inline void __rt_fpu_fence_full() {
    uint32_t tmp;
    asm volatile (
        "fmv.x.w %[tmp], fa0 \n"
        "mv zero, %[tmp] \n"
        : [tmp]"=r"(tmp) :: "memory"
    );
}

// Memcopy using FPU
static inline void __rt_memcpy_fpu(double* dst, double* src, size_t lend) {
    #pragma clang loop unroll_count(8)
    for (int i = 0; i < lend; i++)
        *(volatile double*)(dst + i) = *(volatile double*)(src + i);
}

// Monotonically increasing cycle count
static inline volatile uint32_t __rt_get_timer() {
    uint32_t r;
    asm volatile ("csrr %0, mcycle" : "=r"(r));
    return r;
}
