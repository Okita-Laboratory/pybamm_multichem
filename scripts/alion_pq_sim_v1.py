#!/usr/bin/env python3
"""alion_pq_sim_v1.py -- アルミニウムイオン電池の有機正極 PQ~[Bitenc 2021] を回す。

論文の付録の表 tab:appadd の 6 本のうちの 6 本目である（[Kim 2019] の代わり）。
電池の組は cells/bitenc2021_al_pq.py、口 X は D1（溶け出し）。

出すもの
  (1) 0.5C の放電（容量と平均の電圧）と、読み取りとの比べ
  (2) 溶け出しの式 D1 を当てはめ、50 周の容量の並びをシミュレータで出して読み取りと比べる
  (3) 1 周に電解液の Al2Cl7- がどれだけ食われるか（この電池は揺り椅子ではない）
  (4) --scan-i0 を付けると、交換電流密度（唯一の当てはめの量）を変えたときの 0.5C

出力（上書きしない）
  <out-dir>/alion_pq_sim_v1-<n>.csv   N, active_fraction, capacity_mAh_g, v_avg, measured_mAh_g
  <out-dir>/alion_pq_sim_v1-<n>.log

使い方
  python3 scripts/alion_pq_sim_v1.py --out-dir runs_bitenc
  python3 scripts/alion_pq_sim_v1.py --scan-i0 1.96 0.6 0.35 0.25 --out-dir runs_bitenc
"""

import argparse
import csv
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))

import numpy as np  # noqa: E402

import pybamm_multichem as pm  # noqa: E402
from pybamm_multichem.cell import Cell  # noqa: E402
from pybamm_multichem.cells import BitencAlPQ  # noqa: E402
from pybamm_multichem.cells import bitenc2021_al_pq as B  # noqa: E402
from pybamm_multichem.cells.base import data_path  # noqa: E402
from pybamm_multichem.constants import F  # noqa: E402
from pybamm_multichem.degradation import laws, runners  # noqa: E402
from pybamm_multichem.reactions import REACTIONS  # noqa: E402

COLS = ["N", "active_fraction", "capacity_mAh_g", "v_avg", "measured_mAh_g"]
MEAS_VAVG = 1.296            # V。[B] 図 1 の 1 周目の放電の平均（読み取り）
ELYTE_UL = 60.0              # uL。[B] が分離膜にしみこませる量
AREA_CM2 = 1.0               # cm2。1 cm2 の電池として数える
MAP_FRACTIONS = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.32, 0.26, 0.21, 0.17, 0.14, 0.12]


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


def measured_fade(path=None):
    path = path or data_path("bitenc2021_fig1_fade_v1-1.csv")
    rows = [r for r in csv.DictReader(open(path)) if r.get("capacity_mAh_g")]
    N = np.array([int(r["cycle"]) for r in rows])
    Q = np.array([float(r["capacity_mAh_g"]) for r in rows])
    o = np.argsort(N)
    return N[o], Q[o]


def one_discharge(ps, c_rate=0.5):
    cell = Cell(ps.PUBLISHED_SPEC, ps)
    r = cell.discharge(c_rate, vmin=B.VMIN)
    Q, V = np.atleast_1d(r.capacity), np.atleast_1d(r.voltage)
    vavg = float(np.sum(0.5 * (V[1:] + V[:-1]) * np.diff(Q)) / Q[-1])
    return float(Q[-1]), vavg, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--i0p", type=float, default=None, help="交換電流密度 [A/m2]")
    ap.add_argument("--scan-i0", nargs="*", type=float, default=None)
    ap.add_argument("--cycles", nargs="*", type=int,
                    default=[1, 2, 3, 5, 10, 20, 30, 40, 50])
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    base = next_base(a.out_dir, "alion_pq_sim")
    print("出力 %s.csv、.log" % base, flush=True)
    kw = {} if a.i0p is None else dict(i0p=a.i0p)
    ps0 = BitencAlPQ(**kw)
    log = ["alion_pq_sim_v1.py  %s  pybamm_multichem %s"
           % (time.strftime("%Y-%m-%d %H:%M:%S"), pm.__version__),
           "引数 " + " ".join(sys.argv[1:]),
           "電池 %s  七つ組 %s" % (ps0.NAME, " / ".join(ps0.PUBLISHED_SPEC[k] for k in
                                                        ("elyte", "salt", "anode", "phases",
                                                         "geom", "thermo", "side"))),
           "正極の反応  %s" % REACTIONS[ps0.rx_pos][0],
           "正極  厚さ %.1f um、空隙率 %.2f、担持量 %.2f mg/cm2（活物質）、"
           "c_max %.0f mol/m3、利用率 %.3f（理論 %.1f mAh/g のうち）"
           % (ps0.p["L_pos"] * 1e6, ps0.p["eps_pos"], ps0.mass_area * 0.1,
              ps0.p["c_max"], ps0.utilization, B.Q_THEORY),
           "交換電流密度 %.3f A/m2、粒の大きさ %.2f um、固相の拡散係数 %.3g m2/s"
           % (ps0.i0p, ps0.r_p * 1e6, ps0.d_s),
           "開回路電位  " + ps0.ocv_source, ""]
    rows = []

    if a.scan_i0:
        log.append("  交換電流密度を変えたときの 0.5C の放電")
        log.append("  %12s %14s %12s" % ("i0p [A/m2]", "容量 [mAh/g]", "平均 [V]"))
        for i0 in a.scan_i0:
            try:
                cap, vavg, _ = one_discharge(BitencAlPQ(i0p=i0))
                line = "  %12.3f %14.1f %12.3f" % (i0, cap, vavg)
            except Exception as e:
                line = "  %12.3f  失敗 %s" % (i0, str(e)[:50])
            print(line, flush=True)
            log.append(line)
        log.append("  %12s %14.1f %12.3f" % ("実測", B.Q1_MEAS, MEAS_VAVG))
    else:
        # (1) 0.5C の放電
        cap, vavg, res = one_discharge(ps0)
        log += ["  1 周目の 0.5C の放電",
                "  シミュレータ %.1f mAh/g、平均 %.3f V" % (cap, vavg),
                "  読み取り     %.1f mAh/g、平均 %.3f V" % (B.Q1_MEAS, MEAS_VAVG),
                "  ずれ         %.1f %%、%.3f V"
                % ((cap - B.Q1_MEAS) / B.Q1_MEAS * 100, vavg - MEAS_VAVG), ""]
        print("\n".join(log[-5:]), flush=True)

        # (3) 電解液がどれだけ食われるか
        sig = REACTIONS[ps0.rx_pos][1]
        sig_n = REACTIONS[ps0.rx_neg][1]
        net2 = sig_n["Al2Cl7-"] - sig["Al2Cl7-"]        # 放電で電解液に出る正味 [mol/e-]
        mol_e = cap * 1e-3 * 3600 * (ps0.mass_area * AREA_CM2 * 1e-4) / F
        per_cycle = abs(net2) * mol_e
        have = B.TAB1["c2ref"] * ELYTE_UL * 1e-9        # mol（60 uL の中の Al2Cl7-）
        log += ["  電解液の食われ方（この電池は揺り椅子ではない）",
                "  正極 %s" % REACTIONS[ps0.rx_pos][0],
                "  負極 %s" % REACTIONS[ps0.rx_neg][0],
                "  放電 1 周で Al2Cl7- が電子 1 個あたり %.4f モル減り、AlCl4- が同じだけ増える"
                % abs(net2),
                "  1 cm2 の電池では 1 周あたり %.3g モル。分離膜の %.0f uL の中にある Al2Cl7- は "
                "%.3g モルなので、%.0f 周ぶんにあたる" % (per_cycle, ELYTE_UL, have,
                                                        have / per_cycle), ""]
        print("\n".join(log[-6:]), flush=True)

        # (2) 溶け出しの式 D1
        # 当てはめは、容量が席の数に比例すると置かずに、シミュレータの出した
        # 「残る割合 -> 容量」の対応を通して行う。まずその対応を作る。
        Nm, Qm = measured_fade()
        ps1 = BitencAlPQ(**kw)
        cell = Cell(ps1.PUBLISHED_SPEC, ps1)
        fr = np.array(MAP_FRACTIONS)
        got_map = runners.fade_sites(cell, lambda i: fr[int(i)], range(len(fr)),
                                     0.5, current_definition="paper", vmin=B.VMIN,
                                     voltage=ps1.VOLTAGE)
        qmap = np.array([g["capacity"] for g in got_map])
        order = np.argsort(fr)
        log += ["  残る割合とシミュレータの容量の対応（%d 点）" % len(fr),
                "  " + "  ".join("%.2f:%.0f" % (f, q) for f, q in zip(fr, qmap))]
        best = None
        for aa_ in np.linspace(0.3, 1.0, 141):
            for kk_ in np.linspace(0.02, 0.8, 157):
                fac = laws.d1_factor(aa_, kk_, Nm - Nm.min())
                pred = np.interp(fac, fr[order], qmap[order])
                e = float(np.sqrt(np.mean((pred - Qm) ** 2)))
                if best is None or e < best[0]:
                    best = (e, float(aa_), float(kk_))
        rms, aa, kk = best
        log += ["  溶け出しの式 D1 の当てはめ（[B] 図 1 の %d 周）" % Nm.max(),
                "  a = %.3f（溶けきる割合）、k = %.4f（1 周あたり）、"
                "シミュレータと読み取りのずれ %.2f mAh/g" % (aa, kk, rms), ""]
        got = runners.fade_d1(cell, a=aa, k=kk, cycles=[n - 1 for n in a.cycles],
                              c_rate=0.5, current_definition="paper", vmin=B.VMIN,
                              voltage=ps1.VOLTAGE)
        log.append("  %6s %14s %14s %14s %10s" % ("周", "残る割合", "容量 [mAh/g]",
                                                  "読み取り", "ずれ [%]"))
        for n, r in zip(a.cycles, got):
            meas = float(np.interp(n, Nm, Qm))
            rows.append(dict(N=n, active_fraction=r["active_fraction"],
                             capacity_mAh_g=r["capacity"], v_avg=r["v_avg"],
                             measured_mAh_g=round(meas, 2)))
            line = ("  %6d %14.4f %14.1f %14.1f %10.1f"
                    % (n, r["active_fraction"], r["capacity"], meas,
                       (r["capacity"] - meas) / meas * 100))
            print(line, flush=True)
            log.append(line)
        err = [abs(x["capacity_mAh_g"] - x["measured_mAh_g"]) for x in rows]
        log += ["", "容量のずれ  平均 %.1f mAh/g、最大 %.1f mAh/g"
                % (float(np.mean(err)), float(np.max(err))),
                "D1 は a と k の二つを当てはめた式である。当てはめは、容量が席の数に比例すると"
                "置かずに、シミュレータの出した「残る割合 -> 容量」の対応を通して行った。"
                "この比べは「式の形が合うか」を見るものであって、予言ではない。重合体 pPQ のように溶けない正極は a = 0 にあたり、"
                "D1 は劣化無しに戻る（[B] の pPQ は 1 周あたり 0.025 mAh/g しか減らない）。"]

    with open(base + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    log += ["保存 %s.csv" % base, "保存 %s.log" % base]
    open(base + ".log", "w").write("\n".join(log) + "\n")
    print("保存 %s.log" % base)


if __name__ == "__main__":
    main()
