#!/usr/bin/env python3
"""fade_table_v1.py -- fade_compare_sim_v1.py の出力をまとめて、劣化の比較の表を作る。

(1) 論文の条件の表  組ごとに、シミュレータの 1 サイクルあたりの減りの最小、中央、最大と N80、
    実測から出した値の最小、中央、最大を並べる（fade_compare_v12 の表と同じ形）
(2) 共通の条件の表  liion、naion、ssb について、論文の条件と共通の条件
    （25 度、充電 1C、放電 1C、定電圧なし）の減りと、その比を並べる（fade_condition_v2 と同じ）
    論文の条件の行は、liion が溶媒の拡散係数 1 倍、naion が打ち切り C/20、ssb が 4.25 V 0.1C

出力（上書きしない）  <out-dir>/fade_table_v1-<n>.csv と .log

使い方
  python3 scripts/fade_table_v1.py --inputs runs_fade/fade_sim_*_v1-*.csv --out-dir runs_fade
  （_detail.csv は読まない）
"""

import argparse
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))

from pybamm_multichem.compare import fade as fd  # noqa: E402
from pybamm_multichem.errors import Abort  # noqa: E402

LABEL = {"liion": "Li-ion NMC/graphite (Mohtat2020)", "naion": "Na-ion NVPF/hard carbon",
         "ptma": "Dual-ion PTMA", "lco": "Thin-film LiCoO2", "ssb": "Solid-state NCM811 composite"}
REPORTED = {"liion": ("liion", "solvent D x1", "liion_common", "solvent D x1"),
            "naion": ("naion", "CV cutoff C/20", "naion_common", "CV cutoff none"),
            "ssb_pc": ("ssb", "PC lowV (H2)", "ssb_common", "PC match1C (H2)"),
            "ssb_sc": ("ssb", "SC lowV (H1)", "ssb_common", "SC match1C (H1)")}


def next_base(out_dir, stem):
    n = 1
    while any(os.path.exists(os.path.join(out_dir, "%s-%d%s" % (stem, n, e))) for e in (".csv", ".log")):
        n += 1
    return os.path.join(out_dir, "%s-%d" % (stem, n))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    rows, seen = [], {}
    for p in a.inputs:
        if p.endswith("_detail.csv"):
            continue
        for r in csv.DictReader(open(p)):
            key = (r["group"], r["condition"])
            if key in seen:
                raise Abort("同じ条件が二つのファイルにある: %s（%s と %s）" % (key, seen[key], p))
            seen[key] = p
            r["f_sim_pct"] = float(r["f_sim_pct"])
            rows.append(r)
    log = ["fade_table_v1.py", "入力 " + " ".join(sorted(set(seen.values()))), "",
           "(1) 論文の条件  1 サイクルあたりの減り [%/サイクル]"]
    summ = fd.summarize(rows)
    log.append("  %-34s %3s %10s %10s %10s %8s | %10s %10s %10s"
               % ("battery", "n", "sim min", "sim med", "sim max", "N80", "meas min", "meas med", "meas max"))
    for s in summ:
        if s["group"] not in fd.GROUPS:
            continue
        fm = lambda x: "%10.5f" % x if x != "" else "%10s" % "なし"
        log.append("  %-34s %3d %10.5f %10.5f %10.5f %8.0f | %s %s %s"
                   % (LABEL[s["group"]], s["n"], s["f_min"], s["f_med"], s["f_max"], s["n80"],
                      fm(s["meas_min"]), fm(s["meas_med"]), fm(s["meas_max"])))
    log += ["", "(2) 共通の条件（25 度、充電 1C、放電 1C、定電圧なし）"]
    by = {(r["group"], r["condition"]): r for r in rows}
    for name, (g0, c0, g1, c1) in REPORTED.items():
        r0, r1 = by.get((g0, c0)), by.get((g1, c1))
        if r0 is None or r1 is None:
            log.append("  %-8s  （論文の条件か共通の条件の行が無い）" % name)
            continue
        # 1 サイクル目に使う容量。liion と naion は放電容量（q_a）、ssb は 1 サイクル目の放電容量
        # （q_a は活物質の割合なので使わない）
        col = "cap_first" if g0 == "ssb" else "q_a"
        log.append("  %-8s  論文の条件 %.5f  共通の条件 %.5f  比 %.2f  1 サイクル目の容量の比 %.2f"
                   % (name, r0["f_sim_pct"], r1["f_sim_pct"], r1["f_sim_pct"] / r0["f_sim_pct"],
                      float(r1[col]) / float(r0[col])))
    base = next_base(a.out_dir, "fade_table_v1")
    with open(base + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0].keys()))
        w.writeheader()
        w.writerows(summ)
    open(base + ".log", "w").write("\n".join(log) + "\n")
    print("\n".join(log))
    print("保存 %s.csv、%s.log" % (base, base))


if __name__ == "__main__":
    main()
