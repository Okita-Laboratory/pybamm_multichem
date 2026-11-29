#!/usr/bin/env python3
"""slime_rate_sim_v1.py -- スライム電池~[Shiratori 2025] の C レート特性を回す。

論文の付録の表 tab:appadd の 6 本のうちの 5 本目である。
電池の組は cells/shiratori2025_slime.py（正極の開回路電位は図 6a-1 の 0.5C から作った表）。

出すもの
  (1) [S] 図 6a-1 の 4 つの速さ（0.5、1、3、5C）での放電容量と、読み取りとの比べ
  (2) --scan-rp を付けると、負極の粒の大きさ（唯一の当てはめの量）を変えたときの 4 点
  (3) --scan-contact を付けると、接触抵抗を変えたときの 4 点（効かないことの確かめ）

実測（[S] 図 6a-1 の読み取り。LTO の重さあたり）
  0.5C 179.0、1C 175.9、3C 167.6、5C 151.1 mAh/g

出力（上書きしない）
  <out-dir>/slime_rate_sim_v1-<n>.csv   c_rate, r_p_nm, contact_ohm, capacity_mAh_g, v_avg, seconds
  <out-dir>/slime_rate_sim_v1-<n>.log

使い方
  python3 scripts/slime_rate_sim_v1.py --out-dir runs_shira
  python3 scripts/slime_rate_sim_v1.py --scan-rp 6 7 8 9 --out-dir runs_shira
  python3 scripts/slime_rate_sim_v1.py --scan-contact 0 80 150 --out-dir runs_shira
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
from pybamm_multichem.cells import ShiratoriSlime  # noqa: E402
from pybamm_multichem.cells import shiratori2025_slime as S  # noqa: E402

COLS = ["c_rate", "r_p_nm", "contact_ohm", "capacity_mAh_g", "v_avg", "seconds"]
RATES = [0.5, 1.0, 3.0, 5.0]
MEASURED = {0.5: 179.0, 1.0: 175.9, 3.0: 167.6, 5.0: 151.1}   # mAh/g。[S] 図 6a-1 の読み取り
MASS_G = S.LTO_LOADING * S.AREA_M2                            # g（1 cm2 の電池の LTO）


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


def run_one(ps, c_rate):
    """放電だけを回す（[S] の図 6a-1 は満充電からの放電）。"""
    cell = Cell(ps.PUBLISHED_SPEC, ps)
    t0 = time.time()
    sol = cell.simulate(("Discharge at %gC until %g V" % (c_rate, S.VMIN),))
    step = sol.cycles[0].steps[0]
    q = step["Discharge capacity [A.h]"].entries
    v = step["Terminal voltage [V]"].entries
    cap = (q[-1] - q[0]) / MASS_G * 1000.0
    qq = (q - q[0]) / MASS_G * 1000.0
    return dict(c_rate=c_rate, r_p_nm=ps.r_p_neg * 1e9, contact_ohm=ps.contact_ohm,
                capacity_mAh_g=float(cap),
                v_avg=float(np.sum(0.5 * (v[1:] + v[:-1]) * np.diff(qq)) / max(cap, 1e-9)),
                seconds=round(time.time() - t0, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rates", nargs="*", type=float, default=RATES)
    ap.add_argument("--scan-rp", nargs="*", type=float, default=None,
                    help="負極の粒の大きさ [um] を変えて回す")
    ap.add_argument("--scan-contact", nargs="*", type=float, default=None,
                    help="接触抵抗 [Ohm] を変えて回す")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    pybamm.set_logging_level("ERROR")
    base = next_base(a.out_dir, "slime_rate_sim")
    print("出力 %s.csv、.log" % base, flush=True)
    ps0 = ShiratoriSlime()
    log = ["slime_rate_sim_v1.py  %s  PyBaMM %s  pybamm_multichem %s"
           % (time.strftime("%Y-%m-%d %H:%M:%S"), pybamm.__version__,
              pm.__version__), "引数 " + " ".join(sys.argv[1:]),
           "電池 %s" % ps0.NAME,
           "正極  厚さ %.1f um、負極  厚さ %.1f um、電解質の層  厚さ %.1f um"
           % (ps0.l_pos * 1e6, ps0.l_neg * 1e6, S.L_SLISE * 1e6),
           "負極の c_max %.0f mol/m3（0.5C の実測 %.1f mAh/g から）、粒の大きさ %.1f um"
           % (S.C_MAX_LTO, S.Q_CELL, ps0.r_p_neg * 1e6),
           "電解質  塩 %.0f mol/m3（仮置き）、Li の拡散係数 %.3g m2/s、"
           "伝導率 %.2f S/m、輸率 %.3f（[S] 表 1 の D から）"
           % (ps0.c_e, ps0.d_e, S.SIGMA_E, ps0.t_plus),
           "1C の電流 %.3f mA（[S] の 175 mAh/g を 1C と置く）" % (ps0.capacity_Ah * 1000),
           "接触抵抗 %.1f Ohm" % ps0.contact_ohm, ""]
    rows = []

    def caps_for(ps):
        got = []
        for cr in a.rates:
            try:
                r = run_one(ps, cr)
                rows.append(r)
                got.append(r["capacity_mAh_g"])
            except Exception:
                got.append(None)
        return got

    if a.scan_rp or a.scan_contact:
        if a.scan_rp:
            log.append("  負極の粒の大きさを変えたときの容量 [mAh/g]")
            body = [("%.1f um" % rp, caps_for(ShiratoriSlime(r_p_neg=rp * 1e-6)))
                    for rp in a.scan_rp]
        else:
            log.append("  接触抵抗を変えたときの容量 [mAh/g]")
            body = [("%.0f Ohm" % rc, caps_for(ShiratoriSlime(contact_ohm=rc)))
                    for rc in a.scan_contact]
        log.append("  %10s" % "" + "".join("%9s" % ("%gC" % r) for r in a.rates))
        for key, caps in body:
            s = "  %10s" % key + "".join("%9s" % (("%.1f" % c) if c is not None else "失敗")
                                         for c in caps)
            print(s, flush=True)
            log.append(s)
        log.append("  %10s" % "実測" + "".join("%9.1f" % MEASURED.get(r, float("nan"))
                                               for r in a.rates))
    else:
        log.append("  %6s %14s %12s %10s %12s" % ("C", "容量 [mAh/g]", "実測 [mAh/g]",
                                                  "平均 [V]", "ずれ [%]"))
        for cr in a.rates:
            r = run_one(ps0, cr)
            rows.append(r)
            meas = MEASURED.get(round(cr, 1))
            d = "" if meas is None else "%12.1f" % ((r["capacity_mAh_g"] - meas) / meas * 100)
            s = ("  %6g %14.1f %12s %10.3f%s"
                 % (cr, r["capacity_mAh_g"], "-" if meas is None else "%.1f" % meas,
                    r["v_avg"], d))
            print(s, flush=True)
            log.append(s)
        pairs = [(r["capacity_mAh_g"], MEASURED[round(r["c_rate"], 1)]) for r in rows
                 if round(r["c_rate"], 1) in MEASURED]
        if pairs:
            rms = float(np.sqrt(np.mean([((x - y) / y * 100) ** 2 for x, y in pairs])))
            log += ["", "ずれの二乗平均の平方根 %.2f %%" % rms,
                    "容量が速さとともに減るのは、負極（LTO）の粒の中の拡散が追いつかなくなる"
                    "ためである。粒の大きさはこの組で唯一の当てはめの量で、[S] は書いていない。"
                    "一次粒子ではなく、固まりの中の拡散の長さと読むこと。",
                    "[S] は「部材の界面の抵抗」を挙げるが、接触抵抗だけでは、この電池の"
                    "平らな電位と 1.5 V の下限のため、効かないか一気に死ぬかのどちらかになる"
                    "（--scan-contact で確かめられる）。"]
    with open(base + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    log += ["保存 %s.csv" % base, "保存 %s.log" % base]
    open(base + ".log", "w").write("\n".join(log) + "\n")
    print("保存 %s.log" % base)


if __name__ == "__main__":
    main()
