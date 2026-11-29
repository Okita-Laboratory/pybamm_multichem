#!/usr/bin/env python3
"""li_ladder_sim_v1.py -- リチウムイオン電池に劣化の機構を一つずつ足した表を、パッケージで出す。

段は sei（SEI のみ）、plating（+ Li の析出）、lam（+ 活物質の損失）、cold（同じ式で 0 度）。
中身は compare/ladder.py。1 回の実行で、--steps に挙げた段を回す。1 段だけ渡せば計算機に分けられる。

出力（上書きしない）
  <out-dir>/li_ladder_sim_v1-<n>.csv        段ごとの 1 行
  <out-dir>/li_ladder_sim_v1-<n>_detail.csv サイクルごとの値
  <out-dir>/li_ladder_sim_v1-<n>.log

使い方
  python3 scripts/li_ladder_sim_v1.py --out-dir runs_li
  python3 scripts/li_ladder_sim_v1.py --steps cold --out-dir runs_li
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
from pybamm_multichem.compare import ladder as ld  # noqa: E402

COLS = ["step", "label", "cycles", "fade_pct", "n80", "q_first", "q_last", "sei_Ah",
        "plating_Ah", "lam_neg_pct", "lam_pos_pct", "lli_pct", "seconds"]


def next_base(out_dir, stem):
    """上書きしない名前を、.log を排他的に作って押さえる。"""
    n = 1
    while True:
        base = os.path.join(out_dir, "%s_v1-%d" % (stem, n))
        if not any(os.path.exists(base + e) for e in (".csv", "_detail.csv")):
            try:
                os.close(os.open(base + ".log", os.O_CREAT | os.O_EXCL | os.O_WRONLY))
                return base
            except FileExistsError:
                pass
        n += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", nargs="*", default=ld.STEPS, choices=ld.STEPS)
    ap.add_argument("--cycles", type=int, default=500)
    ap.add_argument("--chunk", type=int, default=100,
                    help="何サイクルずつ解くか（既定 100、0 なら全部を一度に）")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    pybamm.set_logging_level("ERROR")
    base = next_base(a.out_dir, "li_ladder_sim")
    print("出力 %s.csv、.log、_detail.csv" % base, flush=True)
    log = ["li_ladder_sim_v1.py  %s  PyBaMM %s  pybamm_multichem %s"
           % (time.strftime("%Y-%m-%d %H:%M:%S"), pybamm.__version__,
              pm.__version__), "引数 " + " ".join(sys.argv[1:]),
           "共通の条件  OKane2022、SPMe、0.5C 充電、定電圧 C/20 まで、1C 放電、%d サイクル" % a.cycles]
    rows, detail = [], []
    for s in a.steps:
        t0 = time.time()
        r, d = ld.run_step(s, cycles=a.cycles, chunk=a.chunk or None)
        r["seconds"] = round(time.time() - t0, 1)
        rows.append(r)
        for x in d:
            detail.append(dict(step=s, **x))
        line = ("%-28s 減り %.5f %%/サイクル  N80 %.0f  SEI %.4f A.h  析出 %s A.h  負極 LAM %s %%（%.0f 秒）"
                % (r["label"], r["fade_pct"], r["n80"], r["sei_Ah"],
                   "%.4f" % r["plating_Ah"] if r["plating_Ah"] != "" else "なし",
                   "%.2f" % r["lam_neg_pct"] if r["lam_neg_pct"] != "" else "なし", r["seconds"]))
        print(line, flush=True)
        log.append(line)
        log.append("    " + r["note"])
    with open(base + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    keys = sorted({k for d in detail for k in d}, key=lambda k: (k != "step", k))
    with open(base + "_detail.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(detail)
    log += ["保存 %s.csv" % base, "保存 %s_detail.csv" % base, "保存 %s.log" % base]
    open(base + ".log", "w").write("\n".join(log) + "\n")
    print("保存 %s.log" % base)


if __name__ == "__main__":
    main()
