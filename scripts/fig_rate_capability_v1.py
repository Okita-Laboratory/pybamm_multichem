#!/usr/bin/env python3
"""fig_rate_capability_v1.py -- C レート特性の図（付録 A 用）を EPS で書く。

rate_table_v1.py が作った csv を読み、半電池（正極の物質の比較）で
  (a) 活物質の重さあたりの容量 [mAh/g] と C レート
  (b) いちばん小さい C レートを 100 % としたときの残り [%] と C レート
を並べる。横軸は対数。既にある付録 A の図（matplotlib で EPS）と同じ作り方にしている。

出力（上書きしない）  <out-dir>/fig_rate_capability_v1-<n>.eps と .log

使い方
  python3 scripts/fig_rate_capability_v1.py --table runs_rate/rate_table_v1-1.csv --out-dir runs_rate
"""

import argparse
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))

from pybamm_multichem.compare.discharge import LABELS, SYSTEMS  # noqa: E402
from pybamm_multichem.errors import Abort  # noqa: E402

# 線の形と印。色が出ない刷り方でも区別できるようにする。
STYLE = {"nmc811_okane": ("o", "-"), "nvpf_chayambuka": ("s", "--"),
         "ncm811_conforto_pc": ("^", "-"), "ncm811_conforto_sc": ("v", "--"),
         "al_graphite_appiah": ("D", "-."), "dual_ptma_innocenti": ("P", ":"),
         "lco_tianqi": ("X", "-")}


def next_base(out_dir, stem):
    n = 1
    while any(os.path.exists(os.path.join(out_dir, "%s-%d%s" % (stem, n, e))) for e in (".eps", ".log")):
        n += 1
    return os.path.join(out_dir, "%s-%d" % (stem, n))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--mode", default="half", choices=["half", "full"])
    ap.add_argument("--also-png", action="store_true",
                    help="同じ図を PNG でも書く（画面で確かめるため。論文に入れるのは EPS）")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    rows = [r for r in csv.DictReader(open(a.table)) if r["mode"] == a.mode]
    if not rows:
        raise Abort("%s に形 %s の行が無い" % (a.table, a.mode))
    by = {}
    for r in rows:
        by.setdefault(r["system"], {})[float(r["rate"])] = float(r["cap_mAh_g"])
    plt.rcParams.update({"font.size": 9, "axes.linewidth": 0.8, "lines.linewidth": 1.2,
                         "lines.markersize": 4.5})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.6))
    log = ["fig_rate_capability_v1.py", "入力 %s（形 %s）" % (a.table, a.mode), ""]
    for s in SYSTEMS:
        d = by.get(s)
        if not d:
            log.append("  %-22s 行が無い（図から外す）" % s)
            continue
        x = sorted(d)
        y = [d[v] for v in x]
        base = y[0]
        mk, ls = STYLE[s]
        ax1.plot(x, y, marker=mk, linestyle=ls, label=LABELS[s])
        ax2.plot(x, [100.0 * v / base for v in y], marker=mk, linestyle=ls, label=LABELS[s])
        log.append("  %-22s " % s + "  ".join("%gC %.2f (%.0f %%)" % (v, d[v], 100.0 * d[v] / base)
                                              for v in x))
    for ax, yl in ((ax1, "Discharge capacity [mAh/g]"),
                   (ax2, "Capacity retention at the lowest rate [%]")):
        ax.set_xscale("log")
        ax.set_xlabel("C-rate")
        ax.set_ylabel(yl)
        ax.set_xticks([0.1, 0.2, 0.5, 1.0, 2.0, 5.0])
        ax.set_xticklabels(["0.1", "0.2", "0.5", "1", "2", "5"])
        ax.grid(True, which="major", linewidth=0.3, alpha=0.5)
    # (a)(b) は枠の外（左上）に置く。線や凡例と重ならない。
    ax1.set_title("(a)", loc="left", fontsize=9)
    ax2.set_title("(b)", loc="left", fontsize=9)
    ax2.set_ylim(0, 105)
    # 凡例は 2 つの枠の下にまとめる。枠の中に置くと線に重なる。
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.16, 1, 1))
    base_out = next_base(a.out_dir, "fig_rate_capability_v1")
    fig.savefig(base_out + ".eps", format="eps")
    log += ["", "保存 %s.eps" % base_out]
    if a.also_png:
        fig.savefig(base_out + ".png", format="png", dpi=150)
        log.append("保存 %s.png" % base_out)
    open(base_out + ".log", "w").write("\n".join(log) + "\n")
    print("\n".join(log))


if __name__ == "__main__":
    main()
