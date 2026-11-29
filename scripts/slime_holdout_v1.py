#!/usr/bin/env python3
"""slime_holdout_v1.py -- スライム電池~[Shiratori 2025] の負極の拡散の長さを一部の C レートだけで決め、
残りの C レートの容量を予測する。

slime_rate_sim_v1.py は、拡散の長さ 8 um を 4 つの C レート（0.5、1、3、5C）すべてに合わせて決めた。
0.5C の点は、正極の開回路電位の表と負極の c_max を作るのにも使っている。
そのため、v1 の 4 点の比べの中には、合わせに使っていない点が残らない。
ここでは --fit-rates に挙げた C レートだけで拡散の長さを決め、ほかの C レートを予測として比べる。

決め方  拡散の長さを --grid の範囲で刻んで回し、--fit-rates の点の相対のずれの二乗平均が最も小さい値を取る。

出力（上書きしない）
  <out-dir>/slime_holdout_v1-<n>.csv   r_p_um, c_rate, capacity_mAh_g, measured_mAh_g, role
  <out-dir>/slime_holdout_v1-<n>.log

使い方
  python3 scripts/slime_holdout_v1.py --fit-rates 5 --out-dir scripts/logs/shiratori
"""

import argparse
import csv
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))

import numpy as np  # noqa: E402
import pybamm  # noqa: E402

import pybamm_multichem as pm  # noqa: E402
from pybamm_multichem.cells import ShiratoriSlime  # noqa: E402
from slime_rate_sim_v1 import MEASURED, RATES, run_one  # noqa: E402

COLS = ["r_p_um", "c_rate", "capacity_mAh_g", "measured_mAh_g", "role"]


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


def rel_rms(caps, rates):
    return float(np.sqrt(np.mean([((caps[r] - MEASURED[r]) / MEASURED[r] * 100) ** 2
                                  for r in rates])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit-rates", nargs="+", type=float, required=True)
    ap.add_argument("--grid", nargs=3, type=float, default=[4.0, 14.0, 0.25],
                    metavar=("START_UM", "STOP_UM", "STEP_UM"))
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    for r in a.fit_rates:
        if r not in MEASURED:
            raise SystemExit("中止: %g C の実測が無い（実測は %s）" % (r, sorted(MEASURED)))
    os.makedirs(a.out_dir, exist_ok=True)
    pybamm.set_logging_level("ERROR")
    base = next_base(a.out_dir, "slime_holdout")
    print("出力 %s.csv、.log" % base, flush=True)
    held = [r for r in RATES if r not in a.fit_rates]
    log = ["slime_holdout_v1.py  %s  PyBaMM %s  pybamm_multichem %s"
           % (time.strftime("%Y-%m-%d %H:%M:%S"), pybamm.__version__,
              pm.__version__), "引数 " + " ".join(sys.argv[1:]),
           "合わせに使う C レート %s、予測する C レート %s"
           % ("、".join("%g" % r for r in a.fit_rates), "、".join("%g" % r for r in held)),
           "0.5C の点は、正極の開回路電位の表と負極の c_max を作るのに使っている（予測ではない）", ""]

    grid = np.arange(a.grid[0], a.grid[1] + 1e-9, a.grid[2])
    best = None
    log.append("  %8s %10s" % ("r_p [um]", "合わせのずれ [%]"))
    for rp in grid:
        ps = ShiratoriSlime(r_p_neg=rp * 1e-6)
        try:
            caps = {r: run_one(ps, r)["capacity_mAh_g"] for r in a.fit_rates}
        except Exception as e:
            log.append("  %8.2f  失敗 %s" % (rp, str(e)[:60]))
            continue
        e = rel_rms(caps, a.fit_rates)
        log.append("  %8.2f %10.2f" % (rp, e))
        if best is None or e < best[0]:
            best = (e, float(rp))
    if best is None:
        raise SystemExit("中止: どの拡散の長さでも回らなかった")
    e_fit, rp = best
    if rp in (grid[0], grid[-1]):
        raise SystemExit("中止: 最も合う値 %.2f um が刻みの端にある。--grid を広げる" % rp)

    ps = ShiratoriSlime(r_p_neg=rp * 1e-6)
    rows = []
    caps = {}
    for r in RATES:
        caps[r] = run_one(ps, r)["capacity_mAh_g"]
        role = "fit" if r in a.fit_rates else ("ocv" if r == 0.5 else "predict")
        rows.append(dict(r_p_um=rp, c_rate=r, capacity_mAh_g=caps[r], measured_mAh_g=MEASURED[r],
                         role=role))
    pred = [r for r in held if r != 0.5]
    log += ["", "決めた拡散の長さ %.2f um（合わせのずれ %.2f %%）" % (rp, e_fit), "",
            "  %6s %14s %12s %10s %10s" % ("C", "容量 [mAh/g]", "実測 [mAh/g]", "ずれ [%]", "役")]
    for r in rows:
        log.append("  %6g %14.1f %12.1f %10.1f %10s"
                   % (r["c_rate"], r["capacity_mAh_g"], r["measured_mAh_g"],
                      (r["capacity_mAh_g"] - r["measured_mAh_g"]) / r["measured_mAh_g"] * 100,
                      {"fit": "合わせ", "ocv": "表を作った", "predict": "予測"}[r["role"]]))
    if pred:
        log += ["", "予測した点（%s C）のずれの二乗平均の平方根 %.2f %%"
                % ("、".join("%g" % r for r in pred), rel_rms(caps, pred))]
    with open(base + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    log += ["保存 %s.csv" % base, "保存 %s.log" % base]
    open(base + ".log", "w").write("\n".join(log) + "\n")
    print("\n".join(log[-12:]))


if __name__ == "__main__":
    main()
