#!/usr/bin/env python3
"""alion_fade_sim_v1.py -- アルミニウムイオン電池（Al 黒鉛）の劣化を、口 X の R1 で回す。

付録の表（論文 tab:appadd）の 6 本のうち、Al 黒鉛~[W] は放電がそのまま回る電池であり、
足りないのは劣化の口 X の式だけであった。そこへ R1（電解液の陰イオンの食い潰し）を入れる。

R1 の中身  1 サイクルに流れた電荷のうち、クーロン効率の足りない分 (1 - CE) が戻らない反応に
使われ、電子 1 個につき陰イオンが 1 個、電解液から失われるとする。残った割合 f の電解液で
放電を解き直し、そのときの容量 Q(f) を出す。1 サイクルで失う量は Q(f) に比例するので、
f が下がるほど失う速さも落ちる。これを足し上げて、f に至るまでのサイクル数を出す。

元の見積もり（alion_fade_v2.py）との違いは、容量を一定とみなさず、電解液が減ったときの放電を
毎回解き直すことである。そのため、使い切るまでのサイクル数だけでなく、途中の容量の下がり方
（1 サイクルあたりの減り）も出る。これは、実測の平らな記録と直に比べられる量である。

出力（上書きしない）
  <out-dir>/alion_fade_sim_v1-<n>.csv   f ごとの 1 行（capacity、cycle、loss_mol_per_cycle）
  <out-dir>/alion_fade_sim_v1-<n>.log

使い方
  python3 scripts/alion_fade_sim_v1.py --out-dir runs_al
  python3 scripts/alion_fade_sim_v1.py --ce 0.995 --mass-mg-cm2 4.0 --out-dir runs_al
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
from pybamm_multichem.cells import AppiahAlGraphite  # noqa: E402

COLS = ["f", "capacity", "unit", "v_avg", "cycle", "loss_mol_per_cycle"]
# 読み取り（extract_wang2017_v1.py）の値。本文の記述ではなくこちらを使う。
W_CE = 0.9973
W_CAPACITY = 60.3        # mAh/g
W_CYCLES = 5953          # 図 2(c) が記録しているサイクル数
W_LOADING = 4.0e-3       # g/cm2
W_SLOPE_LIMIT = 1e-4     # %/サイクル。読み取りの散らばりから言える減りの上限
FRACTIONS = [1.0, 0.995, 0.99, 0.98, 0.95, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05]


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
    ap.add_argument("--cell", default="c")
    ap.add_argument("--c-rate", type=float, default=6.0, help="[W] の 660 mA/g は 6C にあたる")
    ap.add_argument("--ce", type=float, default=W_CE)
    ap.add_argument("--mass-mg-cm2", type=float, default=None,
                    help="1 サイクルの電荷を出すときの正極の重さ [mg/cm2]。"
                         "省略するとこの電池の重さ。[W] の電極で数えるときは 4.0")
    ap.add_argument("--fractions", nargs="*", type=float, default=FRACTIONS,
                    help="電解液に残っている割合の並び（1 から下げる）")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    pybamm.set_logging_level("ERROR")
    base = next_base(a.out_dir, "alion_fade_sim")
    print("出力 %s.csv、.log" % base, flush=True)
    ps = AppiahAlGraphite(cell=a.cell)
    cell = Cell(dict(ps.PUBLISHED_SPEC, side="R1"), ps)
    mass_model = ps.mass_area * ps.p["A"]                       # g（面積 A あたり）
    mass = (a.mass_mg_cm2 * 1e-3 * ps.p["A"] * 1e4) if a.mass_mg_cm2 else mass_model
    log = ["alion_fade_sim_v1.py  %s  PyBaMM %s  pybamm_multichem %s"
           % (time.strftime("%Y-%m-%d %H:%M:%S"), pybamm.__version__,
              pm.__version__), "引数 " + " ".join(sys.argv[1:]),
           "電池 %s、%gC、クーロン効率 %.4f" % (a.cell, a.c_rate, a.ce),
           "電解液 %.2f uL/cm2、陰イオン %.3e mol/cm2、正極の黒鉛 %.3f mg/cm2"
           % (ps.electrolyte_volume() * 1e9 * 1e-4, ps.anion_mol() * 1e-4, mass_model * 1e3 * 1e-4),
           "1 サイクルの電荷を出す重さ %.3f mg/cm2" % (mass * 1e3 * 1e-4), "",
           "  %8s %12s %12s %14s" % ("残り", "容量 [mAh/g]", "サイクル", "失う量 [mol]")]
    t0 = time.time()
    rows = pm.degradation.run_fade(cell, ce=a.ce, c_rate=a.c_rate, fractions=a.fractions,
                                   mass_g=mass)
    for r in rows:
        line = "  %8.3f %12.2f %12.0f %14.3e" % (r["f"], r["capacity"], r["cycle"],
                                                 r["loss_mol_per_cycle"])
        print(line, flush=True)
        log.append(line)
    q0, q1 = rows[0]["capacity"], rows[1]["capacity"]
    n1 = rows[1]["cycle"]
    fade_pct = 100.0 * (1.0 - (q1 / q0) ** (1.0 / n1)) if n1 > 0 else float("nan")
    # 実測の記録（W_CYCLES サイクル）のところまで来たときの容量
    cyc = np.array([r["cycle"] for r in rows])
    cap = np.array([r["capacity"] for r in rows])
    q_at_obs = float(np.interp(W_CYCLES, cyc, cap)) if cyc[-1] >= W_CYCLES else float("nan")
    log += ["", "（%.0f 秒）" % (time.time() - t0),
            "最初の %.0f サイクルでの 1 サイクルあたりの減り %.2e %%/サイクル" % (n1, fade_pct),
            "実測の %d サイクル目に当たるところの容量 %.1f mAh/g（最初の %.1f %%）"
            % (W_CYCLES, q_at_obs, 100.0 * q_at_obs / q0),
            "実測（[W] の図 2(c) の読み取り）は %d サイクルで容量が %.1f mAh/g のまま平らで、"
            "減りは読み取りの散らばりより小さい（%.0e %%/サイクル より小さい）"
            % (W_CYCLES, W_CAPACITY, W_SLOPE_LIMIT)]
    with open(base + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    log += ["保存 %s.csv" % base, "保存 %s.log" % base]
    open(base + ".log", "w").write("\n".join(log) + "\n")
    print("\n".join(log[-5:]))


if __name__ == "__main__":
    main()
