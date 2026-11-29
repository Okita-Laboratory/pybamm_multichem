#!/usr/bin/env python3
"""alion_aq_sim_v1.py -- アルミニウムイオン電池のアントラキノン正極~[Zhou 2021] を回す。

v13 で電池の組（cells/zhou2021_al_aq.py）を作ったときは、結果を VERSIONS.md に書いただけで
ログを残していなかった。論文の付録 B の表と図に使う数を、ログから取れるようにするための道具である。
電池の組と値は v13 から変えていない。

実測（[Z] 本文）  20 mA/g で 229、100 mA/g で 211、200 mA/g で 190、500 mA/g で 166 mAh/g

出力（上書きしない）
  <out-dir>/alion_aq_sim_v1-<n>.csv   ma_per_g, c_rate, capacity_mAh_g, v_avg, measured_mAh_g, seconds
  <out-dir>/alion_aq_sim_v1-<n>.log

使い方
  python3 scripts/alion_aq_sim_v1.py --out-dir runs_zhou
  python3 scripts/alion_aq_sim_v1.py --rho-mix 2.2 --out-dir runs_zhou
"""

import argparse
import csv
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))

import numpy as np  # noqa: E402
import pybamm  # noqa: E402

import pybamm_multichem as pm  # noqa: E402
from pybamm_multichem.cell import Cell  # noqa: E402
from pybamm_multichem.cells import ZhouAlAQ  # noqa: E402
from pybamm_multichem.cells import zhou2021_al_aq as Z  # noqa: E402

COLS = ["rho_mix_g_cm3", "ma_per_g", "c_rate", "capacity_mAh_g", "v_avg", "measured_mAh_g", "seconds"]
MEASURED = {20.0: 229.0, 100.0: 211.0, 200.0: 190.0, 500.0: 166.0}   # mAh/g。[Z] 本文


def next_base(out_dir, stem):
    n = 1
    while True:
        base = os.path.join(out_dir, "%s_v1-%d" % (stem, n))
        if not os.path.exists(base + ".csv"):
            try:
                os.close(os.open(base + ".log", os.O_CREAT | os.O_EXCL | os.O_WRONLY))
                return base
            except FileExistsError:
                pass
        n += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rates", nargs="*", type=float, default=sorted(MEASURED), help="mA/g")
    ap.add_argument("--rho-mix", type=float, default=None,
                    help="合剤の固相の密度 [g/cm3]（[Z] に無い。既定は組の 1.5）")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    pybamm.set_logging_level("ERROR")
    base = next_base(a.out_dir, "alion_aq_sim")
    print("出力 %s.csv、.log" % base, flush=True)
    ps = ZhouAlAQ() if a.rho_mix is None else ZhouAlAQ(rho_mix=a.rho_mix * 1e6)
    log = ["alion_aq_sim_v1.py  %s  PyBaMM %s  pybamm_multichem %s"
           % (time.strftime("%Y-%m-%d %H:%M:%S"), pybamm.__version__,
              pm.__version__), "引数 " + " ".join(sys.argv[1:]),
           "電池 %s  七つ組 %s" % (ps.NAME, " / ".join(ps.PUBLISHED_SPEC[k] for k in
                                                        ("elyte", "salt", "anode", "phases",
                                                         "geom", "thermo", "side"))),
           "合剤の固相の密度 %.2f g/cm3、正極の厚さ %.0f um（密度は [Z] に無い）"
           % (ps.p["L_pos"] and ps.mass_area / ps.p["L_pos"] / (1 - ps.p["eps_pos"]) / 1e6
              / Z.AQ_FRACTION, ps.p["L_pos"] * 1e6), "",
           "  %8s %8s %14s %10s %14s" % ("mA/g", "C", "容量 [mAh/g]", "平均 [V]", "実測 [mAh/g]")]
    rows = []
    for ma in a.rates:
        cell = Cell(ps.PUBLISHED_SPEC, ps)
        t0 = time.time()
        cr = ps.rate_of_ma_per_g(ma)
        r = cell.discharge(cr, vmin=Z.VMIN)
        Q, V = np.atleast_1d(r.capacity), np.atleast_1d(r.voltage)
        cap = float(Q[-1])
        vavg = float(np.sum(0.5 * (V[1:] + V[:-1]) * np.diff(Q)) / max(cap, 1e-9))
        meas = MEASURED.get(ma)
        rows.append(dict(rho_mix_g_cm3=(a.rho_mix or Z.RHO_MIX / 1e6), ma_per_g=ma, c_rate=cr, capacity_mAh_g=cap, v_avg=vavg,
                         measured_mAh_g=meas, seconds=round(time.time() - t0, 1)))
        line = "  %8.0f %8.3f %14.1f %10.3f %14s" % (ma, cr, cap, vavg,
                                                    "-" if meas is None else "%.0f" % meas)
        print(line, flush=True)
        log.append(line)
    with open(base + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    log += ["保存 %s.csv" % base, "保存 %s.log" % base]
    open(base + ".log", "w").write("\n".join(log) + "\n")
    print("保存 %s.log" % base)


if __name__ == "__main__":
    main()
