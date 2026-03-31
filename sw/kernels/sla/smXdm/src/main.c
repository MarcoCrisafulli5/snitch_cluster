// Copyright 2025 ETH Zurich and University of Bologna.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Author: Marco Crisafulli - Tesi SNN su Snitch Cluster

#include "snrt.h"
#include "sla.h"          // Header con sla_opt_sm16_dmp2_innerp_d
#include "data.h"         // Generato da datagen.py: contiene a_vals, a_idcs, a_ptrs, b_vals, res, golden_res, ROWS, COLS, OUT_COLS

// Prototipo della funzione da testare (se non è già in sla.h)
static __attribute__((noinline)) void sla_opt_sm16_dmp2_innerp_d(
    double *a_vals, uint16_t *a_idcs, uint32_t *a_ptrs, uint32_t a_rows,
    double *b_vals, uint32_t b_maj_stride, uint32_t b_min_shift,
    double *res, uint32_t res_maj_stride, uint32_t res_min_stride, uint32_t res_maj_len
);

static __attribute__((noinline)) void sla_ssr_sm16_dmp2_innerp_d(
    double *a_vals, uint16_t *a_idcs, uint32_t *a_ptrs, uint32_t a_rows,
    double *b_vals, uint32_t b_maj_stride, uint32_t b_min_shift,
    double *res, uint32_t res_maj_stride, uint32_t res_min_stride, uint32_t res_maj_len
);


static __attribute__((noinline)) void sla_issr_sm16_dmp2_innerp_d(
    double *a_vals, uint16_t *a_idcs, uint32_t *a_ptrs, uint32_t a_rows,
    double *b_vals, uint32_t b_maj_stride, uint32_t b_min_shift,
    double *res, uint32_t res_maj_stride, uint32_t res_min_stride, uint32_t res_maj_len
);


int32_t ilog2(uint32_t x) {return 31-__builtin_clz(x);}


int main() {
    // Esegui solo sul core 0 del cluster
    if (snrt_cluster_core_idx() == 0) { //aggiugnere che altri core con idx!=0 vanno in wfi come in smXdm
        uint32_t start_cycle, end_cycle;

        // Parametri del problema (dal data.h generato)
        uint32_t rows = ROWS;           // Numero di righe (attivazioni SNN)
        uint32_t cols = COLS;           // Numero di colonne (dimensione input pesi)
        uint32_t out_cols = OUT_COLS;   // Dimensione output (es. head dim QKV)

        // Layout di b_vals: row-major semplice, una colonna densa dopo l'altra
        uint32_t b_maj_stride = 1;                  // Avanza di 1 double per colonna minore
        uint32_t b_min_shift = ilog2(out_cols);     // log2(OUT_COLS), assume potenza di 2

        // Layout di res: row-major, out_cols elementi per riga
        uint32_t res_maj_stride = 1;
        uint32_t res_min_stride = 1;                // Non usato se res_maj_len = out_cols
        uint32_t res_maj_len = out_cols;            // Lunghezza del loop esterno

        // Misurazione cicli
        start_cycle = snrt_mcycle();
        
        // // Chiamata al kernel ottimizzato
        // sla_opt_sm16_dmp2_innerp_d(
        //     a_vals, a_idcs, a_ptrs, rows,
        //     b_vals, b_maj_stride, b_min_shift,
        //     res, res_maj_stride, res_min_stride, res_maj_len
        // );
        
       
        // // Chiamata al kernel issr
        sla_issr_sm16_dmp2_innerp_d(
            a_vals, a_idcs, a_ptrs, rows,
            b_vals, b_maj_stride, b_min_shift,
            res, res_maj_stride, res_min_stride, res_maj_len
        );

        // sla_ssr_sm16_dmp2_innerp_d(
        //     a_vals, a_idcs, a_ptrs, rows,
        //     b_vals, b_maj_stride, b_min_shift,
        //     res, res_maj_stride, res_min_stride, res_maj_len
        // );
        
        end_cycle = snrt_mcycle();
        uint32_t cycles = end_cycle - start_cycle;

        printf("Kernel executed in %u cycles\n", cycles);

#ifdef BIST
        // Verifica correttezza (solo core 0)
        uint32_t nerr = 0;
        const double tol = 1e-8;
        for (uint32_t i = 0; i < rows * out_cols; i++) {
            double diff = res[i] > golden_res[i] ? res[i] - golden_res[i] : golden_res[i] - res[i];
            if (diff > tol) {
                nerr++;
                // Opzionale: stampa primi errori
                if (nerr < 10) {
                    printf("Error at index %u: res=%f, golden=%f, diff=%e\n",
                           i, res[i], golden_res[i], diff);
                }
            }
        }

        printf("BIST: %u errors out of %u elements (tol=%.1e)\n", nerr, rows * out_cols, tol);

        // Ritorna numero errori come exit code (compatibile con simulatori Snitch)
        return nerr;
#else
        printf("BIST disabled - verification skipped\n");
        return 0;
#endif
    }

    // Tutti i core devono arrivare qui (barriera implicita in snrt_cluster_core_idx())
    return 0;
}