#!/usr/bin/env python3
"""manual_examples_v1.py -- ユーザーズマニュアル（pybamm_multichem_manual_v1.tex）に載せる例を回す。

マニュアルに載せる数は、すべてこのスクリプトの出力から写す。
デュアルイオン電池（InnocentiPTMA）は、帳簿の CSV と Innocenti らの公開データが要るので、
ここでは回さない（run_examples_v1.py の --registry と --innocenti-dir を使う）。

出力（上書きしない）  <out-dir>/manual_examples_v1-<n>.log

使い方
  python3 examples/manual_examples_v1.py --out-dir examples
"""

import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))

import pybamm  # noqa: E402

import pybamm_multichem as pm  # noqa: E402
from pybamm_multichem.cells import bitenc2021_al_pq as B  # noqa: E402
from pybamm_multichem.cells import shiratori2025_slime as S  # noqa: E402
from pybamm_multichem.compare.fade import SSB_K  # noqa: E402

LOG = []


def say(s=""):
    print(s, flush=True)
    LOG.append(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    base = pm.backends.base.next_free(a.out_dir, "manual_examples_v1", (".log",))
    pybamm.set_logging_level("ERROR")
    say("manual_examples_v1.py  %s  PyBaMM %s  pybamm_multichem %s"
        % (time.strftime("%Y-%m-%d %H:%M:%S"), pybamm.__version__, pm.__version__))

    say("\n[例 1] 土台ごとに書いている閉じ方")
    for b, v in pm.backends.supports_table().items():
        say("  %-11s " % b + "  ".join("%s:%s" % (k, ",".join(sorted(c))) for k, c in v.items()))

    say("\n[例 2] 薄膜型の全固体電池（論文の七つ組）と、口 X を L2 に替えた劣化")
    ps = pm.cells.TianQiThinFilmLCO()
    cell = pm.Cell(ps.PUBLISHED_SPEC, ps)
    say("  " + repr(cell))
    for g in (1.0, 0.8):
        r = cell.discharge(c_rate=1.0, gamma=g)
        say("  1C、接触率 %.2f  容量 %.4f %s  止まった理由 %s"
            % (g, r.final_capacity, r.capacity_unit, r.termination))
    cell = pm.Cell(dict(ps.PUBLISHED_SPEC, side="L2"), ps)
    for r in pm.degradation.run_fade(cell, cycles=[0, 100, 200], c_rate=1.0, cutoff_V=4.2):
        say("  L2  N %d  gamma %.6f  減り %.5f %%/サイクル  容量 %.4f %s"
            % (r["N"], r["gamma"], r["fade_pct"], r["capacity"], r["unit"]))

    say("\n[例 3] アルミニウムイオン電池（E2 / S3）と、組めない七つ組")
    ps = pm.cells.AppiahAlGraphite(cell="c")
    cell = pm.Cell(ps.PUBLISHED_SPEC, ps)
    r = cell.discharge(c_rate=1.0)
    say("  電池 c、1C  容量 %.2f %s" % (r.final_capacity, r.capacity_unit))
    try:
        pm.Cell(dict(ps.PUBLISHED_SPEC, elyte="E1"), ps)
    except pm.Abort as e:
        say("  止まった: %s" % e)
    try:
        pm.Cell(dict(ps.PUBLISHED_SPEC, side="M1"), ps)
    except pm.Abort as e:
        say("  止まった: %s" % e)

    say("\n[例 4] 有機正極 PQ（口 X は D1）")
    ps = pm.cells.BitencAlPQ()
    cell = pm.Cell(ps.PUBLISHED_SPEC, ps)
    r = cell.discharge(c_rate=0.5, vmin=B.VMIN)
    say("  0.5C  容量 %.1f %s（電圧は %s）" % (r.final_capacity, r.capacity_unit, r.voltage_name))
    for row in pm.degradation.run_fade(cell, a=B.A_DISS, k=B.K_DISS, cycles=[0, 9, 49], c_rate=0.5,
                                       current_definition="paper", vmin=B.VMIN, voltage=ps.VOLTAGE):
        say("  D1  N %d  残る割合 %.4f  容量 %.1f %s" % (row["N"], row["active_fraction"],
                                                     row["capacity"], row["unit"]))
    say("  実測に合わせて決めた値（FITTED）")
    for name, val, unit, data in ps.FITTED:
        say("    %s = %.4g %s（%s）" % (name, val, unit, data))

    say("\n[例 5] スライム電池（土台 pybamm_dfn、simulate で PyBaMM の手順を回す）")
    ps = pm.cells.ShiratoriSlime()
    cell = pm.Cell(ps.PUBLISHED_SPEC, ps)
    for cr in (0.5, 5.0):
        sol = cell.simulate(("Discharge at %gC until %g V" % (cr, S.VMIN),))
        q = sol.cycles[0].steps[0]["Discharge capacity [A.h]"].entries
        cap = (q[-1] - q[0]) / (S.LTO_LOADING * S.AREA_M2) * 1000.0
        say("  %gC  容量 %.1f mAh/g（Li4Ti5O12 の重さあたり）" % (cr, cap))

    say("\n[例 6] 被覆を入れた全固体電池（口 X は H3、手順は wu:<上限の電圧>:<C レート>）")
    ps = pm.cells.ConfortoCompositeSSB("sc")
    cell = pm.Cell(dict(ps.PUBLISHED_SPEC, side="H3"), ps)
    rows, stopped = pm.degradation.run_fade(cell, protocol="wu:4.3:0.354", cycles=3, k=SSB_K,
                                            gc_factor=5.2)
    for r in rows:
        say("  H3  サイクル %d  活物質の割合 %.5f  放電 %.1f mAh/g" % (r[0], r[1], r[4]))
    say("  止まった理由 %s" % stopped)

    say("\n[例 7] 新しい電極反応を足す（口 S）")
    pm.reactions.register_reaction("Na_metal_example", "Na -> Na+ + e-",
                                   {"cation": 1.0, "anion": 0.0})
    say("  Na_metal_example の口 S は %s" % pm.reactions.salt_slot_of("Na_metal_example"))
    try:
        pm.reactions.register_reaction("bad_example", "X -> X2+ + e-",
                                       {"cation": 2.0, "anion": 0.0})
    except pm.Abort as e:
        say("  止まった: %s" % e)

    LOG.append("保存 %s.log" % base)
    open(base + ".log", "w").write("\n".join(LOG) + "\n")
    print("保存 %s.log" % base)


if __name__ == "__main__":
    main()
