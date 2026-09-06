// Copyright 2026 ETH Zurich and University of Bologna.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Un-interleave SIMD result: SIMD_COLS lanes per word to contiguous columns.
// Uses scalar load/store because there is no lane-extract instruction
// (see shape-ops.md, "Class C"). Work split by row, no shared state.

#pragma once

#include <stdint.h>

// 4x __fp16 -> 4 column vectors, two rows per iteration.
static void __attribute__((noinline)) snn_unpack_fp16x4(
    const double * const src,
    double * const       dst,
    uint32_t const       rows,
    uint32_t const       r0,
    uint32_t const       r1
) {
    if (r1 <= r0) return;
    const uint8_t * s  = (const uint8_t *)src + 8u * r0;
    uint8_t *       d0 = (uint8_t *)dst + 2u * r0;
    uint8_t *       d1 = d0 + 2u * rows;
    uint8_t *       d2 = d1 + 2u * rows;
    uint8_t *       d3 = d2 + 2u * rows;
    uint32_t        n  = (r1 - r0) >> 1;        // row pairs

    if (n) asm volatile (
    "1:  flh  ft0,  0(%[s])     \n"     // row r   lane 0
        "flh  ft1,  2(%[s])     \n"     // row r   lane 1
        "flh  ft2,  4(%[s])     \n"     // row r   lane 2
        "flh  ft3,  6(%[s])     \n"     // row r   lane 3
        "flh  ft4,  8(%[s])     \n"     // row r+1 lane 0
        "flh  ft5, 10(%[s])     \n"     // row r+1 lane 1
        "flh  ft6, 12(%[s])     \n"     // row r+1 lane 2
        "flh  ft7, 14(%[s])     \n"     // row r+1 lane 3
        "addi %[s], %[s], 16    \n"
        "fsh  ft0,  0(%[d0])    \n"
        "fsh  ft4,  2(%[d0])    \n"
        "fsh  ft1,  0(%[d1])    \n"
        "fsh  ft5,  2(%[d1])    \n"
        "fsh  ft2,  0(%[d2])    \n"
        "fsh  ft6,  2(%[d2])    \n"
        "fsh  ft3,  0(%[d3])    \n"
        "fsh  ft7,  2(%[d3])    \n"
        "addi %[d0], %[d0], 4   \n"
        "addi %[d1], %[d1], 4   \n"
        "addi %[d2], %[d2], 4   \n"
        "addi %[d3], %[d3], 4   \n"
        "addi %[n], %[n], -1    \n"
        "bnez %[n], 1b          \n"
        : [s]"+&r"(s), [d0]"+&r"(d0), [d1]"+&r"(d1), [d2]"+&r"(d2),
          [d3]"+&r"(d3), [n]"+&r"(n)
        :: "memory", "ft0", "ft1", "ft2", "ft3", "ft4", "ft5", "ft6", "ft7"
    );

    if ((r1 - r0) & 1u) asm volatile (   // odd row count: one row left over
        "flh ft0, 0(%[s])   \n"
        "flh ft1, 2(%[s])   \n"
        "flh ft2, 4(%[s])   \n"
        "flh ft3, 6(%[s])   \n"
        "fsh ft0, 0(%[d0])  \n"
        "fsh ft1, 0(%[d1])  \n"
        "fsh ft2, 0(%[d2])  \n"
        "fsh ft3, 0(%[d3])  \n"
        :: [s]"r"(s), [d0]"r"(d0), [d1]"r"(d1), [d2]"r"(d2), [d3]"r"(d3)
        : "memory", "ft0", "ft1", "ft2", "ft3"
    );
}

// 2x float -> 2 column vectors.
static void __attribute__((noinline)) snn_unpack_fp32x2(
    const double * const src,
    double * const       dst,
    uint32_t const       rows,
    uint32_t const       r0,
    uint32_t const       r1
) {
    if (r1 <= r0) return;
    const uint8_t * s  = (const uint8_t *)src + 8u * r0;
    uint8_t *       d0 = (uint8_t *)dst + 4u * r0;
    uint8_t *       d1 = d0 + 4u * rows;
    uint32_t        n  = (r1 - r0) >> 1;

    if (n) asm volatile (
    "1:  flw  ft0,  0(%[s])     \n"     // row r   lane 0
        "flw  ft1,  4(%[s])     \n"     // row r   lane 1
        "flw  ft2,  8(%[s])     \n"     // row r+1 lane 0
        "flw  ft3, 12(%[s])     \n"     // row r+1 lane 1
        "addi %[s], %[s], 16    \n"
        "fsw  ft0,  0(%[d0])    \n"
        "fsw  ft2,  4(%[d0])    \n"
        "fsw  ft1,  0(%[d1])    \n"
        "fsw  ft3,  4(%[d1])    \n"
        "addi %[d0], %[d0], 8   \n"
        "addi %[d1], %[d1], 8   \n"
        "addi %[n], %[n], -1    \n"
        "bnez %[n], 1b          \n"
        : [s]"+&r"(s), [d0]"+&r"(d0), [d1]"+&r"(d1), [n]"+&r"(n)
        :: "memory", "ft0", "ft1", "ft2", "ft3"
    );

    if ((r1 - r0) & 1u) asm volatile (
        "flw ft0, 0(%[s])   \n"
        "flw ft1, 4(%[s])   \n"
        "fsw ft0, 0(%[d0])  \n"
        "fsw ft1, 0(%[d1])  \n"
        :: [s]"r"(s), [d0]"r"(d0), [d1]"r"(d1)
        : "memory", "ft0", "ft1"
    );
}

// 1 lane per word: identity (skipped at SNN_UNPACK_NONE). Kept for signature parity.
static void __attribute__((noinline)) snn_unpack_none(
    const double * const src,
    double * const       dst,
    uint32_t const       rows,
    uint32_t const       r0,
    uint32_t const       r1
) {
    (void)src; (void)dst; (void)rows; (void)r0; (void)r1;
}
