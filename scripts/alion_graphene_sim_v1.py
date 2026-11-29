#!/usr/bin/env python3
"""alion_graphene_sim_v1.py -- アルミニウムイオン電池のグラフェン正極~[Chen 2017] を回す。

論文の付録の表 tab:appadd の 6 本のうちの 3 本目である。
電池の組は cells/chen2017_al_graphene.py（開回路電位は補足の図 S11B の中点から作った表）。

出すもの
  (1) [C] が測った電流密度（0.1、0.2、0.5、1、2、5、6 A/g）での放電容量と、実測との比べ
  (2) --scan-rp を付けると、粒の大きさ（唯一の当てはめの量）を変えたときの 2 点の容量

実測  0.1 から 2 A/g で 115 +- 3 mAh/g（補足 図 S11A）、6 A/g で 120 mAh/g（本文 図 3B）
      1C は 120 mA/g と置くので、0.1 A/g は 0.83C、6 A/g は 50C にあたる。

出力（上書きしない）
  <out-dir>/alion_graphene_sim_v1-<n>.csv   a_per_g, c_rate, capacity_mAh_g, v_avg, seconds
  <out-dir>/alion_graphene_sim_v1-<n>.log

使い方
  python3 scripts/alion_graphene_sim_v1.py --out-dir runs_chen
  python3 scripts/alion_graphene_sim_v1.py --scan-rp 2.7 5 10 20 --out-dir runs_chen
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
from pybamm_multichem.cells import ChenAlGraphene  # noqa: E402

COLS = ["a_per_g", "c_rate", "r_p_nm", "capacity_mAh_g", "v_avg", "seconds"]
RATES = [0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 6.0]
MEASURED_SLOW = (115.0, 3.0)     # mAh/g。0.1 から 2 A/g
MEASURED_6 = 120.0               # mAh/g。6 A/g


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


def run_one(ps, a_per_g):
    cell = Cell(ps.PUBLISHED_SPEC, ps)
    t0 = time.time()
    res = cell.discharge(ps.rate_of_a_per_g(a_per_g))
    Q = np.atleast_1d(res.capacity)
    V = np.atleast_1d(res.voltage)
    return dict(a_per_g=a_per_g, c_rate=ps.rate_of_a_per_g(a_per_g), r_p_nm=ps.r_p * 1e9,
                capacity_mAh_g=float(Q[-1]), v_avg=float(np.sum(0.5 * (V[1:] + V[:-1])
                                                               * np.diff(Q)) / Q[-1]),
                seconds=round(time.time() - t0, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rates", nargs="*", type=float, default=RATES, help="A/g")
    ap.add_argument("--scan-rp", nargs="*", type=float, default=None,
                    help="粒の大きさ [nm] を変えて 0.1 と 6 A/g だけ回す")
    ap.add_argument("--r-p-nm", type=float, default=None, help="粒の大きさ [nm]（既定は組の値）")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    pybamm.set_logging_level("ERROR")
    base = next_base(a.out_dir, "alion_graphene_sim")
    print("出力 %s.csv、.log" % base, flush=True)
    kw = {} if a.r_p_nm is None else dict(r_p=a.r_p_nm * 1e-9)
    ps0 = ChenAlGraphene(**kw)
    log = ["alion_graphene_sim_v1.py  %s  PyBaMM %s  pybamm_multichem %s"
           % (time.strftime("%Y-%m-%d %H:%M:%S"), pybamm.__version__,
              pm.__version__), "引数 " + " ".join(sys.argv[1:]),
           "電池 %s" % ps0.NAME,
           "正極  厚さ %.2f um、空隙率 %.3f、c_max %.0f mol/m3、担持量 %.2f mg/cm2、"
           "拡散係数 %.3g m2/s、粒の大きさ %.1f nm"
           % (ps0.p["L_pos"] * 1e6, ps0.p["eps_pos"], ps0.p["c_max"], ps0.mass_area * 0.1,
              ps0.d_s, ps0.r_p * 1e9),
           "開回路電位  " + ps0.ocv_source,
           "            開きが大きくて使わなかった点 %d" % ps0.ocv_nhys, ""]
    rows = []
    if a.scan_rp:
        log.append("  粒の大きさを変えたときの容量 [mAh/g]")
        log.append("  %8s %12s %12s" % ("R_p [nm]", "0.1 A/g", "6 A/g"))
        for rp in a.scan_rp:
            ps = ChenAlGraphene(r_p=rp * 1e-9)
            got = []
            for ag in (0.1, 6.0):
                r = run_one(ps, ag)
                rows.append(r)
                got.append(r["capacity_mAh_g"])
            line = "  %8.1f %12.1f %12.1f" % (rp, got[0], got[1])
            print(line, flush=True)
            log.append(line)
        log.append("  %8s %12.1f %12.1f" % ("実測", MEASURED_SLOW[0], MEASURED_6))
    else:
        log.append("  %8s %8s %14s %10s %12s" % ("A/g", "C レート", "容量 [mAh/g]", "平均 [V]",
                                                 "実測との差"))
        for ag in a.rates:
            r = run_one(ps0, ag)
            rows.append(r)
            meas = MEASURED_6 if ag >= 5.5 else MEASURED_SLOW[0]
            line = ("  %8.1f %8.2f %14.1f %10.3f %12.1f"
                    % (ag, r["c_rate"], r["capacity_mAh_g"], r["v_avg"],
                       r["capacity_mAh_g"] - meas))
            print(line, flush=True)
            log.append(line)
        caps = [r["capacity_mAh_g"] for r in rows if r["a_per_g"] <= 2.0]
        if caps:
            log += ["", "0.1 から 2 A/g  シミュレータ %.1f から %.1f mAh/g、"
                    "実測 %.0f +- %.0f mAh/g" % (min(caps), max(caps), *MEASURED_SLOW)]
        six = [r["capacity_mAh_g"] for r in rows if r["a_per_g"] >= 5.5]
        if six:
            log.append("6 A/g（50C）  シミュレータ %.1f mAh/g、実測 %.0f mAh/g" % (six[0], MEASURED_6))
            log.append("この組の容量の上限は c_max の決め方から 115 mAh/g なので、"
                       "実測の 120 mAh/g には届かない。実測どうしも（0.1 から 2 A/g の 115 と"
                       "6 A/g の 120）そろっていない。")
    with open(base + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    log += ["保存 %s.csv" % base, "保存 %s.log" % base]
    open(base + ".log", "w").write("\n".join(log) + "\n")
    print("保存 %s.log" % base)


if __name__ == "__main__":
    main()
