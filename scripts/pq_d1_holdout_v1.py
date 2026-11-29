#!/usr/bin/env python3
"""pq_d1_holdout_v1.py -- PQ の単量体~[Bitenc 2021] の溶け出しの式 D1 を、初めの数サイクルだけで決め、
その先のサイクルの容量を予測する。

alion_pq_sim_v1.py は、D1 の a と k を 50 サイクルすべてに合わせて決めた。そのため、
50 サイクルの比べの中には、合わせに使っていない点が残らない。
ここでは --fit-until 以下のサイクルだけで a と k を決め、それより後のサイクルを予測として比べる。

当てはめは alion_pq_sim_v1.py と同じく、容量が席の数に比例すると置かずに、シミュレータが出した
「残る割合 -> 容量」の対応を通して行う（a と k の刻みも同じ）。

出力（上書きしない）
  <out-dir>/pq_d1_holdout_v1-<n>.csv   fit_until, a, k, N, capacity_mAh_g, measured_mAh_g, role
  <out-dir>/pq_d1_holdout_v1-<n>.log

使い方
  python3 scripts/pq_d1_holdout_v1.py --fit-until 10 20 --out-dir scripts/logs/bitenc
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

import pybamm_multichem as pm  # noqa: E402
from pybamm_multichem.cell import Cell  # noqa: E402
from pybamm_multichem.cells import BitencAlPQ  # noqa: E402
from pybamm_multichem.cells import bitenc2021_al_pq as B  # noqa: E402
from pybamm_multichem.degradation import laws, runners  # noqa: E402
from alion_pq_sim_v1 import MAP_FRACTIONS, measured_fade  # noqa: E402

COLS = ["fit_until", "a", "k", "N", "capacity_mAh_g", "measured_mAh_g", "role"]
A_GRID = np.linspace(0.3, 1.0, 141)       # alion_pq_sim_v1.py と同じ
K_GRID = np.linspace(0.02, 0.8, 157)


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


def rms(x, y):
    return float(np.sqrt(np.mean((np.asarray(x) - np.asarray(y)) ** 2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit-until", nargs="+", type=int, required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    base = next_base(a.out_dir, "pq_d1_holdout")
    print("出力 %s.csv、.log" % base, flush=True)
    Nm, Qm = measured_fade()
    for nf in a.fit_until:
        if not 3 <= nf < Nm.max():
            raise SystemExit("中止: --fit-until は 3 以上 %d 未満（%d）" % (Nm.max(), nf))

    ps = BitencAlPQ()
    cell = Cell(ps.PUBLISHED_SPEC, ps)
    fr = np.array(MAP_FRACTIONS)
    got = runners.fade_sites(cell, lambda i: fr[int(i)], range(len(fr)), 0.5,
                             current_definition="paper", vmin=B.VMIN, voltage=ps.VOLTAGE)
    qmap = np.array([g["capacity"] for g in got])
    order = np.argsort(fr)

    def predict(aa, kk, N):
        return np.interp(laws.d1_factor(aa, kk, N - Nm.min()), fr[order], qmap[order])

    log = ["pq_d1_holdout_v1.py  %s  pybamm_multichem %s"
           % (time.strftime("%Y-%m-%d %H:%M:%S"), pm.__version__),
           "引数 " + " ".join(sys.argv[1:]),
           "読み取り [B] 図 1 の単量体 %d 点（1 から %d サイクル）" % (Nm.size, Nm.max()),
           "残る割合とシミュレータの容量の対応（%d 点）" % fr.size,
           "  " + "  ".join("%.2f:%.0f" % (f, q) for f, q in zip(fr, qmap)), ""]
    rows = []
    summary = []
    for nf in [None] + list(a.fit_until):
        fit = Nm <= (Nm.max() if nf is None else nf)
        best = None
        for aa in A_GRID:
            for kk in K_GRID:
                e = rms(predict(aa, kk, Nm[fit]), Qm[fit])
                if best is None or e < best[0]:
                    best = (e, float(aa), float(kk))
        e_fit, aa, kk = best
        pred = predict(aa, kk, Nm)
        e_out = rms(pred[~fit], Qm[~fit]) if (~fit).any() else float("nan")
        q50 = float(pred[Nm == Nm.max()][0])
        label = "50 サイクルすべて" if nf is None else "1 から %d サイクル" % nf
        summary.append("  %-20s a = %.3f  k = %.4f  合わせのずれ %.2f mAh/g  "
                       "予測のずれ %s  50 サイクル目 %.1f（読み取り %.1f）mAh/g"
                       % (label, aa, kk, e_fit,
                          "なし" if nf is None else "%.2f mAh/g" % e_out,
                          q50, float(Qm[Nm == Nm.max()][0])))
        for n, q, m, f in zip(Nm, pred, Qm, fit):
            rows.append(dict(fit_until=Nm.max() if nf is None else nf, a=aa, k=kk, N=int(n),
                             capacity_mAh_g=float(q), measured_mAh_g=float(m),
                             role="fit" if f else "predict"))
    log += ["合わせに使ったサイクルと、決めた a と k、予測した点のずれ（二乗平均の平方根）"] + summary
    with open(base + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    log += ["保存 %s.csv" % base, "保存 %s.log" % base]
    open(base + ".log", "w").write("\n".join(log) + "\n")
    print("\n".join(log))


if __name__ == "__main__":
    main()
