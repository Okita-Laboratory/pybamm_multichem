#!/usr/bin/env python3
"""cell_compare_v3.py -- 電池の種類をまたいだ放電の比較を、パッケージ pybamm_multichem で回す。

v2（cell_compare_v2.py）からの変更（2026-11-26）
  (a) 計算をすべて pybamm_multichem の Cell（七つ組とパラメータの組）で行う。アルミニウムと PTMA は、
      元は別のスクリプトを呼んでいたが、土台 core で回す。
  (b) 1 回の実行で、指定した電池、形、C レートをすべて回し、論文の表の行もログに書く。
  (c) 出力の名前を _v3-<n> にした。

出力（上書きしない）
  <out-dir>/cell_<system>_<mode>_<rate>C_v3-<n>.csv   列 capacity_mAh_g, capacity_mAh_cm2, voltage_V
  <out-dir>/cell_compare_v3-<n>.log                   全体のログと表の行

使い方
  python3 scripts/cell_compare_v3.py --registry param_registry_v35-1.csv \\
      --innocenti-dir "innocenti/Experimental and simulation results" --out-dir runs_cc
  電池を絞る  --systems nmc811_okane lco_tianqi   C レート  --rates 0.1 1 5
"""

import argparse
import csv
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))

import pybamm  # noqa: E402

import pybamm_multichem as pm  # noqa: E402
from pybamm_multichem.compare import discharge as dc  # noqa: E402


def tag(x):
    return ("%g" % x).replace(".", "p")


def next_base(out_dir, stem, exts):
    n = 1
    while any(os.path.exists(os.path.join(out_dir, "%s_v3-%d%s" % (stem, n, e))) for e in exts):
        n += 1
    return os.path.join(out_dir, "%s_v3-%d" % (stem, n))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", nargs="*", default=dc.SYSTEMS, choices=dc.SYSTEMS)
    ap.add_argument("--modes", nargs="*", default=["half", "full"], choices=["half", "full"])
    ap.add_argument("--rates", nargs="*", type=float, default=[0.1, 5.0])
    ap.add_argument("--registry", default=None)
    ap.add_argument("--innocenti-dir", default=None)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    if "dual_ptma_innocenti" in a.systems and (a.registry is None or a.innocenti_dir is None):
        ap.error("dual_ptma_innocenti には --registry と --innocenti-dir が要る")
    os.makedirs(a.out_dir, exist_ok=True)
    pybamm.set_logging_level("ERROR")
    log = ["cell_compare_v3.py  %s  PyBaMM %s  pybamm_multichem %s"
           % (time.strftime("%Y-%m-%d %H:%M:%S"), pybamm.__version__,
              pm.__version__), "引数 " + " ".join(sys.argv[1:])]
    results = {}
    for s in a.systems:
        for mode in a.modes:
            for rate in a.rates:
                t0 = time.time()
                r = dc.run(s, mode, rate, a.registry, a.innocenti_dir)
                results[(s, mode, rate)] = r
                base = next_base(a.out_dir, "cell_%s_%s_%sC" % (s, mode, tag(rate)), (".csv",))
                with open(base + ".csv", "w", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(["capacity_mAh_g", "capacity_mAh_cm2", "voltage_V"])
                    for g, c, v in zip(r["cap_g"], r["cap_cm2"], r["V"]):
                        w.writerow(["%.6g" % g, "%.6g" % c, "%.6g" % v])
                line = ("%s %s %gC  容量 %.2f mAh/g = %.4f mAh/cm2、平均電圧 %.3f V、%.1f Wh/kg、"
                        "電流 %.2f mA/g = %.4f mA/cm2（%.0f 秒）  %s.csv"
                        % (s, mode, rate, r["cap_g"][-1], r["cap_cm2"][-1], r["v_avg"], r["e_Wh_kg"],
                           r["I_mA_g"], r["I_mA_cm2"], time.time() - t0, base))
                print(line, flush=True)
                log.append(line)
                log += ["    " + x for x in r["log"]]
                log.append("    計算 " + r["how"])
    if set(a.rates) >= {0.1, 5.0} and set(a.modes) == {"half", "full"}:
        log.append("")
        log.append("表の行（(a) 半電池の 0.1C、5C の残り、(b) 論文どおりの電池の 0.1C、5C の残り）")
        sub = {k: v for k, v in results.items()}
        for row in dc.table(sub) if set(a.systems) == set(dc.SYSTEMS) else []:
            log.append("  %-48s %7.1f mAh/g %6.3f V %5.0f Wh/kg %4.0f %%  %8.4f mAh/cm2 %4.0f %%"
                       % (row["label"], row["cap_mAh_g"], row["v_avg"], row["e_Wh_kg"],
                          row["ret5_half"], row["cap_mAh_cm2"], row["ret5_full"]))
    base = next_base(a.out_dir, "cell_compare", (".log",))
    open(base + ".log", "w").write("\n".join(log) + "\n")
    print("保存 %s.log" % base)


if __name__ == "__main__":
    main()
