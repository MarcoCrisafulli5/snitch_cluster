#!/usr/bin/env python3
# Copyright 2026 ETH Zurich and University of Bologna.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0
#
# Re-checks every stage of the block from L3, bit for bit, and prints the
# per-stage cycle table.
#
#   cd $(mktemp -d)
#   uv run --project /repo /repo/sw/kernels/sla/attention_block/scripts/verify.py \
#       snitch_cluster.vlt /repo/sw/kernels/sla/attention_block/build/attention_block.elf \
#       [--csv stages.csv]
#
# --csv writes one row per stage, for extrapolate.py and plot.py.

import csv
import importlib.util
import pathlib
import sys

import json5
import numpy as np
from snitch.util.sim.Elf import Elf
from snitch.util.sim.verif_utils import Verifier

HERE = pathlib.Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location('ab_datagen', HERE / 'datagen.py')
dg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dg)

NST, NCK = len(dg.STAGES), len(dg.CHECKS)


class AttentionBlockVerifier(Verifier):

    # Every symbol read below must be listed, or it silently checks nothing.
    OUTPUT_UIDS = ['chk', 'chk_ktv',
                   'cyc_max', 'cyc_min', 'cyc_w0', 'cyc_wide', 'cyc_busy',
                   'cyc_sum_max', 'cyc_sum_wide',
                   'err_act', 'err_ktv', 'err_x_csr', 'err_k_csr', 'err_q_csr',
                   'err_a_csr', 'err_p_csr', 'err_cap']

    def parser(self):
        p = super().parser()
        p.add_argument('--csv', type=pathlib.Path,
                       help='write the per-stage table to this CSV')
        return p

    def elf(self):
        return Elf(self.args.symbols_bin or self.args.snitch_bin)

    def u32(self, uid):
        return np.frombuffer(self.raw_outputs[uid], np.uint32)

    def u16_out(self, uid):
        return np.frombuffer(self.raw_outputs[uid], np.uint16)

    def u16_in(self, uid):
        return np.frombuffer(self.elf().get_raw_symbol_contents(uid), np.uint16)

    # The block's output: chk[CK_OUT], compared as fp16 lanes. Everything else
    # is compared bit for bit in check_results().
    def get_actual_results(self):
        lanes = self.u16_out('chk').reshape(NCK, -1)[dg.CHECKS.index('out')]
        return lanes.view(np.float16).astype(np.float64)

    def get_expected_results(self):
        return self.u16_in('golden_out').view(np.float16).astype(np.float64)

    def check_results(self, *args):
        retcode = super().check_results(*args, atol=0)
        chk = self.u16_out('chk').reshape(NCK, -1)

        print()
        print(f"{'checked tensor':16s} {'lanes':>7s} {'mismatch':>9s} {'in-binary':>10s}")
        err_act = self.u32('err_act')
        for i, name in enumerate(dg.CHECKS):
            want = self.u16_in('golden_' + name)
            bad = int(np.count_nonzero(chk[i] != want))
            flag = '' if bad == 0 and err_act[i] == 0 else '   FAIL'
            print(f"{name:16s} {want.size:7d} {bad:9d} {int(err_act[i]):10d}{flag}")
            if bad or err_act[i]:
                retcode = 1
        got = self.u16_out('chk_ktv')
        want = self.u16_in('golden_ktv_last')
        bad = int(np.count_nonzero(got != want))
        ek = int(self.u32('err_ktv')[0])
        print(f"{'ktv (2 tiles)':16s} {want.size:7d} {bad:9d} {ek:10d}"
              f"{'   FAIL' if bad or ek else ''}")
        if bad or ek:
            retcode = 1

        # The CSRs and lists live in TCDM, so only the in-binary check sees them.
        small = [(n, int(self.u32(n)[0])) for n in
                 ('err_x_csr', 'err_k_csr', 'err_q_csr', 'err_a_csr',
                  'err_p_csr', 'err_cap')]
        print('in-binary, sparse structures: '
              + ', '.join(f"{n[4:]}={c}" for n, c in small))
        if any(c for _, c in small):
            retcode = 1

        self.report()
        return retcode

    def report(self):
        with open(HERE.parent / 'data' / 'params.json') as f:
            p = json5.load(f)
        mx, mn, w0 = self.u32('cyc_max'), self.u32('cyc_min'), self.u32('cyc_w0')
        wide, busy = self.u32('cyc_wide'), self.u32('cyc_busy')
        sum_max, sum_wide = int(self.u32('cyc_sum_max')[0]), int(self.u32('cyc_sum_wide')[0])
        # The attention loop is one window: qktv's wide is inside ktv's.
        i_k, i_q = dg.STAGE_NAMES.index('ktv'), dg.STAGE_NAMES.index('qktv')
        cin = self.build_cin()
        # m: active conv-input channels per non-empty site.
        xp = np.frombuffer(self.elf().get_raw_symbol_contents('golden_x_ptr'),
                           np.uint32).reshape(-1, 3)
        m = int(np.diff(xp, axis=1).max())

        print()
        print(f"MS_SSA_Conv, fp16x4, T={p['timesteps']} N={p['height'] * p['width']} "
              f"C={p['channels']} heads={p['heads']}, cin (q/k/v conv) = {cin}, "
              f"m = {m} active per site")
        print(f"{'stage':11s} {'who':4s} {'cin':3s} {'max':>8s} {'min':>8s} "
              f"{'core0':>8s} {'wide':>8s} {'busy':>4s} {'% wide':>7s}  what")
        rows = []
        for i, (name, who, scales, what) in enumerate(dg.STAGES):
            wd = int(wide[i])
            share = 100.0 * wd / sum_wide if sum_wide else 0.0
            wd_s = f"{wd:8d}" if i != i_q else f"{'(ktv)':>8s}"
            print(f"{name:11s} {who:4s} {'x' if scales else '':3s} {int(mx[i]):8d} "
                  f"{int(mn[i]):8d} {int(w0[i]):8d} {wd_s} {int(busy[i]):4d} "
                  f"{share:6.1f}%  {what}")
            rows.append(dict(stage=name, who=who, scales_with_cin=int(bool(scales)),
                             fit_vars='+'.join(scales), m=m,
                             cyc_max=int(mx[i]), cyc_min=int(mn[i]), cyc_w0=int(w0[i]),
                             cyc_wide=wd, busy=int(busy[i]), cin=cin))
        print(f"{'total':11s} {'':4s} {'':3s} {sum_max:8d} {'':8s} {'':8s} {sum_wide:8d}"
              f"           sum of stage maxima | sum of wide windows")
        dma = sum(int(wide[i]) for i, s in enumerate(dg.STAGES) if s[1] == 'dma')
        cin_part = sum(int(wide[i]) for i, s in enumerate(dg.STAGES) if s[2])
        print(f"  DMA stages {dma} ({100.0 * dma / sum_wide:.1f}%), "
              f"cin-scaled stages {cin_part} ({100.0 * cin_part / sum_wide:.1f}%) "
              f"-- extrapolate.py takes those to cin = {p['channels']}")
        print(f"  ktv + qktv kernel maxima {int(mx[i_k])} + {int(mx[i_q])} "
              f"inside one {int(wide[i_k])}-cycle loop window")
        # Machine-readable lines for sweep scraping.
        for r in rows:
            print('STAGE ' + ' '.join(f"{k}={v}" for k, v in r.items()))
        print(f"TOTAL cin={cin} sum_max={sum_max} sum_wide={sum_wide}")

        if self.args.csv:
            with open(self.args.csv, 'w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            print(f"wrote {self.args.csv}")

    def build_cin(self):
        """cin the ELF was built at: W_k's word count over C/4 words per row."""
        with open(HERE.parent / 'data' / 'params.json') as f:
            p = json5.load(f)
        words = len(self.elf().get_raw_symbol_contents('l3_w_k')) // 8
        return words // (p['channels'] // dg.LANES)


if __name__ == "__main__":
    sys.exit(AttentionBlockVerifier().main())
