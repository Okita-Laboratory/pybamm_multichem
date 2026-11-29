#!/usr/bin/env python3
"""fade_compare_sim_v2.py -- 電池の種類をまたいだ劣化の比較を、シミュレータの出力として出す。

v1 からの変更（v33）
  ptma の組の --registry、--innocenti-dir、--cells-csv、--ptma-fade-csv を省けるようにした。
  省くと、パッケージの data/ に入れた帳簿、Innocenti ら 2023 の公開データ、
  innocenti2024_cells_v1-1.csv、ptma_fade_v1-1.csv を使う。出力の名前を _v2-<n> にした。計算は v1 と同じ。

fade_compare_v12.py の 5 種類の電池（リチウムイオン、ナトリウムイオン、PTMA、薄膜 LiCoO2、
混ぜた正極の全固体）の 1 サイクルあたりの減りを、パッケージ pybamm_multichem の Cell と
口 X の式で計算する（中身は compare/fade.py）。実測から出した値も同じ行に並べる。

1 回の実行で 1 つの組（--group）を回す。--only で組の中の条件の番号（0 から）を選べるので、
長い計算（リチウムイオン 500 サイクル、ナトリウムイオン 1500 サイクル）を計算機に分けられる。
全部の出力がそろったら fade_table_v1.py で表にまとめる（--inputs に _v2-*.csv を渡す）。
共通の条件（25 度、充電 1C、放電 1C、定電圧なし）の組は liion_common、naion_common、ssb_common。

出力（上書きしない）
  <out-dir>/fade_sim_<group>_v2-<n>.csv       条件ごとの 1 行（f_sim_pct、measured_pct など）
  <out-dir>/fade_sim_<group>_v2-<n>_detail.csv サイクルごとの値
  <out-dir>/fade_sim_<group>_v2-<n>.log

使い方
  python3 scripts/fade_compare_sim_v2.py --group lco --out-dir runs_fade
  python3 scripts/fade_compare_sim_v2.py --group liion --only 0 --out-dir runs_fade
  python3 scripts/fade_compare_sim_v2.py --group ptma --out-dir runs_fade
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
from pybamm_multichem.compare import fade as fd  # noqa: E402

COLS = ["group", "condition", "f_sim_pct", "measured_pct", "n_a", "n_b", "q_a", "q_b", "unit",
        "cap_first", "seconds"]


def next_base(out_dir, stem):
    """上書きしない名前を、.log を排他的に作って押さえる（同時に走る実行どうしでも重ならない）。"""
    n = 1
    while True:
        base = os.path.join(out_dir, "%s_v2-%d" % (stem, n))
        if not any(os.path.exists(base + e) for e in (".csv", "_detail.csv")):
            try:
                os.close(os.open(base + ".log", os.O_CREAT | os.O_EXCL | os.O_WRONLY))
                return base
            except FileExistsError:
                pass
        n += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True, choices=fd.GROUPS + fd.COMMON_GROUPS)
    ap.add_argument("--only", nargs="*", type=int, default=None)
    ap.add_argument("--registry", default=None)
    ap.add_argument("--innocenti-dir", default=None)
    ap.add_argument("--cells-csv", default=None)
    ap.add_argument("--ptma-fade-csv", default=None)
    ap.add_argument("--chunk", type=int, default=100,
                    help="PyBaMM の手順を何サイクルずつ解くか（既定 100、0 なら全部を一度に）。"
                         "小分けにすると覚えておく量が塊で止まる（1500 サイクルで 36 GB → 4 GB）。"
                         "値は一度に解いたときと機械の桁まで同じ")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    if a.group == "ptma":
        from pybamm_multichem.cells.base import data_path
        a.cells_csv = a.cells_csv or data_path("innocenti2024_cells_v1-1.csv")
        a.ptma_fade_csv = a.ptma_fade_csv or data_path("ptma_fade_v1-1.csv")
    os.makedirs(a.out_dir, exist_ok=True)
    pybamm.set_logging_level("ERROR")
    base = next_base(a.out_dir, "fade_sim_%s" % a.group)
    print("出力 %s.csv、.log、_detail.csv" % base, flush=True)
    log = ["fade_compare_sim_v2.py  %s  PyBaMM %s  pybamm_multichem %s"
           % (time.strftime("%Y-%m-%d %H:%M:%S"), pybamm.__version__,
              pm.__version__), "引数 " + " ".join(sys.argv[1:])]
    plist = fd.ptma_cells(a.cells_csv, a.ptma_fade_csv) if a.group == "ptma" else None
    conds = fd.conditions(a.group, plist)
    idx = range(len(conds)) if a.only is None else a.only
    for i in idx:
        if not 0 <= i < len(conds):
            ap.error("--only の番号 %d は範囲の外（0 から %d）" % (i, len(conds) - 1))
    rows, detail = [], []
    for i in idx:
        c = conds[i]
        t0 = time.time()
        ch = a.chunk or None
        if a.group in fd.COMMON_GROUPS:
            r, d = fd.run_common(a.group, c, chunk=ch)
        elif a.group == "liion":
            r, d = fd.run_liion(c, chunk=ch)
        elif a.group == "naion":
            r, d = fd.run_naion(c, chunk=ch)
        elif a.group == "ptma":
            r, d = fd.run_ptma(c, a.registry, a.innocenti_dir)
        elif a.group == "lco":
            r, d = fd.run_lco(c)
        else:
            r, d = fd.run_ssb(*c)
        r["seconds"] = round(time.time() - t0, 1)
        rows.append(r)
        for x in d:
            if isinstance(x, dict):
                detail.append(dict(condition=r["condition"], **x))
            else:
                detail.append(dict(condition=r["condition"],
                                   **dict(zip(pm.degradation.COMPOSITE_COLUMNS, x))))
        line = ("[%d] %s  シミュレータ %.5f %%/サイクル  実測 %s  （N %s から %s、%s から %s %s、%.0f 秒）"
                % (i, r["condition"], r["f_sim_pct"],
                   "%.5f" % r["measured_pct"] if r["measured_pct"] != "" else "なし",
                   r["n_a"], r["n_b"], "%.6g" % r["q_a"], "%.6g" % r["q_b"], r["unit"], r["seconds"]))
        print(line, flush=True)
        log.append(line)
        log.append("    " + r["note"])
    with open(base + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    keys = sorted({k for d in detail for k in d}, key=lambda k: (k != "condition", k))
    with open(base + "_detail.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(detail)
    log += ["保存 %s.csv" % base, "保存 %s_detail.csv" % base, "保存 %s.log" % base]
    open(base + ".log", "w").write("\n".join(log) + "\n")
    print("保存 %s.log" % base)


if __name__ == "__main__":
    main()
