#!/usr/bin/env python3
"""run_examples_v1.py -- パッケージの使い方の例。電池ごとに、七つ組を渡して放電と劣化を計算する。

出力（上書きしない）  <out-dir>/run_examples_v1-<n>.log

使い方
  python3 examples/run_examples_v1.py --registry param_registry_v35-1.csv \\
      --innocenti-dir "innocenti/Experimental and simulation results" --out-dir runs_ex
  デュアルイオン電池の例を回さないときは、--skip-ptma を名指しで渡す
  （--registry と --innocenti-dir が無く、--skip-ptma も無ければ止まる）
"""

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))

import pybamm  # noqa: E402

import pybamm_multichem as pm  # noqa: E402

LOG = []


def say(s=""):
    print(s, flush=True)
    LOG.append(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--registry", default=None)
    ap.add_argument("--innocenti-dir", default=None)
    ap.add_argument("--skip-ptma", action="store_true")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    if not a.skip_ptma and not (a.registry and a.innocenti_dir):
        ap.error("--registry と --innocenti-dir を渡すか、--skip-ptma を渡す")
    os.makedirs(a.out_dir, exist_ok=True)
    base = pm.backends.base.next_free(a.out_dir, "run_examples_v1", (".log",))
    pybamm.set_logging_level("ERROR")
    say("run_examples_v1.py  PyBaMM %s  pybamm_multichem %s" % (pybamm.__version__, pm.__version__))

    # 1. 薄膜型の全固体電池（論文の七つ組）
    ps = pm.cells.TianQiThinFilmLCO()
    cell = pm.Cell(ps.PUBLISHED_SPEC, ps)
    say(repr(cell))
    for g in (1.0, 0.8):
        r = cell.discharge(c_rate=1.0, gamma=g)
        say("  1C、接触率 %.2f  容量 %.4f %s" % (g, r.final_capacity, r.capacity_unit))

    # 2. 同じ電池の口 X を L2 に替え、Jang ら 2003 の 4.2 V の減りで 200 サイクル
    cell = pm.Cell(dict(ps.PUBLISHED_SPEC, side="L2"), ps)
    rows = pm.degradation.run_fade(cell, cycles=[0, 100, 200], c_rate=1.0, cutoff_V=4.2)
    for r in rows:
        say("  L2  N %d  gamma %.6f  容量 %.4f %s" % (r["N"], r["gamma"], r["capacity"], r["unit"]))

    # 3. アルミニウムイオン電池（E2 / S3）
    ps = pm.cells.AppiahAlGraphite(cell="c")
    cell = pm.Cell(ps.PUBLISHED_SPEC, ps)
    say(repr(cell))
    r = cell.discharge(c_rate=1.0)
    say("  電池 c、1C  容量 %.2f %s" % (r.final_capacity, r.capacity_unit))

    # 4. 組めない七つ組は止まる（アルミニウムの組に E1 を頼む）
    try:
        pm.Cell(dict(ps.PUBLISHED_SPEC, elyte="E1"), ps)
    except pm.Abort as e:
        say("  止まった（期待どおり）: %s" % e)

    # 5. デュアルイオン電池（E1 / S2）と、口 X を M1 に替えた劣化
    if not a.skip_ptma:
        ps = pm.cells.InnocentiPTMA(a.registry, a.innocenti_dir)
        cell = pm.Cell(ps.PUBLISHED_SPEC, ps)
        say(repr(cell))
        r = cell.discharge(c_rate=0.2)
        say("  0.2C  容量 %.2f %s" % (r.final_capacity, r.capacity_unit))
        coin = ps.for_coin(8.56, 1.131)
        cell = pm.Cell(dict(ps.PUBLISHED_SPEC, side="M1"), coin)
        rows = pm.degradation.run_fade(cell, k=1.8479e-4, cycles=[0, 500], c_rate=0.9,
                                       v_res=coin.coin_reservoir_volume(70.0))
        for r in rows:
            say("  M1  N %d  容量 %.2f %s" % (r["N"], r["capacity"], r["unit"]))
    else:
        say("デュアルイオン電池の例は --skip-ptma で飛ばした")

    # 6. 混ぜた正極の全固体（pybamm_dfn）に H2 を入れて 2 サイクル
    ps = pm.cells.ConfortoCompositeSSB("pc")
    cell = pm.Cell(dict(ps.PUBLISHED_SPEC, side="H2"), ps)
    say(repr(cell))
    rows, stopped = pm.degradation.run_fade(cell, protocol="lowV", cycles=2, k=1e-3, k_gb=1.0)
    for r in rows:
        say("  H2  サイクル %d  活物質 %.4f  放電 %.2f mAh/g" % (r[0], r[1], r[4]))

    # 7. ナトリウムイオン電池（X1）を 2 サイクル
    ps = pm.cells.ChayambukaNilugalNa()
    cell = pm.Cell(ps.PUBLISHED_SPEC, ps)
    say(repr(cell))
    steps, di = ps.cycle("C/20")
    rows = pm.degradation.run_fade(cell, steps=steps, discharge_index=di, cycles=2)
    for r in rows:
        say("  X1  サイクル %d  放電 %.6f A.h  在庫の損失 %.4f %%"
            % (r["cycle"], r["discharge_Ah"], r["lli_percent"]))

    open(base + ".log", "w").write("\n".join(LOG) + "\n")
    print("保存 %s.log" % base)


if __name__ == "__main__":
    main()
