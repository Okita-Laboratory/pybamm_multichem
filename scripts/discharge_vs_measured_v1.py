#!/usr/bin/env python3
"""discharge_vs_measured_v1.py -- 放電の容量を、各論文の実測と同じ条件で比べる（論文の表 6）。

表 5（電池の種類をまたいだ放電の比較）はシミュレータの値だけなので、各論文が測った条件で
シミュレータを回し、実測の容量と並べる。実測は、パッケージの data/ に入れた値から読む。

  アルミニウムイオン  [Appiah 2023] 図 3c（電池 c）の 0.5、1、3、5C。実測の容量は各曲線の終わり。
                      0.5C の曲線は開回路電位に使ったので、比べる対象から外したことを書く。
  デュアルイオン      [Innocenti 2023] の公開データの 0.2C と 5C の実測。1C は論文の定義（111 mA/g）。
                      模型ファイルの値（mphfile）、3.0 V まで。
  全固体（混ぜた正極） [Conforto 2021] 図 5d の 1 サイクル目。0.1C、4.25 V（lowV）。

出力（上書きしない）  <out-dir>/discharge_vs_measured_v1-<n>.log と .csv
使い方  python3 scripts/discharge_vs_measured_v1.py --out-dir scripts/logs/discharge_vs_measured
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
from pybamm_multichem.compare import discharge as dc  # noqa: E402
from pybamm_multichem.compare import fade as fd  # noqa: E402
from pybamm_multichem.cells import InnocentiPTMA  # noqa: E402

DATA = os.path.join(os.path.dirname(HERE), "src", "pybamm_multichem", "data")


def next_base(out_dir):
    n = 1
    while any(os.path.exists(os.path.join(out_dir, "discharge_vs_measured_v1-%d%s" % (n, e)))
              for e in (".log", ".csv")):
        n += 1
    return os.path.join(out_dir, "discharge_vs_measured_v1-%d" % n)


def appiah_measured():
    path = os.path.join(DATA, "digitize_appiah_fig3_v1-1.csv")
    out = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            if r["panel"] == "c" and r["kind"] == "line":
                rate = float(r["series"].replace("C", "").replace("p", "."))
                out[rate] = max(out.get(rate, 0.0), float(r["x"]))
    return out, os.path.basename(path)


def innocenti_measured(rate_tag):
    path = os.path.join(DATA, "innocenti2023", "AI_42_1_2_EL %s (exp).txt" % rate_tag)
    rows = [ln.split() for ln in open(path) if ln.strip() and not ln.startswith("%")]
    return float(rows[-1][0]), os.path.basename(path)


def conforto_measured(cam):
    path = os.path.join(DATA, "conforto2021_fig5d_capacity_v1.csv")
    with open(path) as f:
        rows = [r for r in csv.DictReader(f) if r["cathode"] == cam.upper()]
    first = min(rows, key=lambda r: float(r["cycle"]))
    return float(first["discharge_capacity_mAh_g"]), os.path.basename(path)


CHEN_HALF_MEASURED = 4.5      # mAh/cm2、[Chen 2020] の本文。正極の半電池、C/20、2.5 から 4.2 V vs Li


def chen_halfcell():
    """[Chen 2020] の正極の半電池と同じ手順。C/20 で 4.2 V まで充電し、C/20 で 2.5 V まで放電する。
    パラメータは OKane2022（Chen2020 の値をもとにした組）。面積あたりの放電容量 [mAh/cm2] を返す。"""
    from pybamm_multichem.cells import PyBaMMLithiumIon
    ps = PyBaMMLithiumIon("OKane2022", "DFN")
    spec = dict(ps.PUBLISHED_SPEC, side="X0", anode="N2")
    cell = Cell(spec, ps)
    p = ps.parameter_values_for(spec)
    p.update({"Lower voltage cut-off [V]": 2.4, "Upper voltage cut-off [V]": 4.3,
              "Open-circuit voltage at 0% SOC [V]": 2.4,
              "Open-circuit voltage at 100% SOC [V]": 4.3}, check_already_exists=False)
    # パラメータの組の初期状態は 4.27 V vs Li で 4.2 V より上にある。そこで 4.2 V まで下げて休ませ、
    # 実測と同じく定電流で 4.2 V まで充電してから放電する
    exp = pybamm.Experiment([("Discharge at C/20 until 4.2 V", "Rest for 4 hours",
                              "Charge at C/20 until 4.2 V", "Discharge at C/20 until 2.5 V")])
    sol = pybamm.Simulation(cell.make_pybamm_model(), parameter_values=p, experiment=exp).solve()
    st = sol.cycles[0].steps[-1]
    Q = st["Discharge capacity [A.h]"].entries
    area = p["Electrode height [m]"] * p["Electrode width [m]"] * 1e4
    return CHEN_HALF_MEASURED, (Q[-1] - Q[0]) * 1e3 / area


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    pybamm.set_logging_level("ERROR")
    base = next_base(a.out_dir)
    log = ["discharge_vs_measured_v1.py  %s  PyBaMM %s  pybamm_multichem %s"
           % (time.strftime("%Y-%m-%d %H:%M:%S"), pybamm.__version__, pm.__version__)]
    rows = []

    meas, src = appiah_measured()
    for rate in (0.5, 1.0, 3.0, 5.0):
        r = dc.run("al_graphite_appiah", "full", rate)
        note = "開回路電位に使った曲線" if rate == 0.5 else ""
        rows.append(("Aluminium-ion graphite, cell c", "%gC" % rate, meas[rate], r["cap_g"][-1],
                     "mAh/g", note, src))

    ps = InnocentiPTMA(setting="mphfile")
    cell = Cell(ps.PUBLISHED_SPEC, ps)
    for rate, tag in ((0.2, "0.2C"), (5.0, "5C")):
        res = cell.discharge(rate, current_definition="measured", voltage="V_cell", vmin=3.0)
        m, src = innocenti_measured(tag)
        rows.append(("Dual-ion PTMA", tag, m, float(np.asarray(res.capacity)[-1]), "mAh/g", "",
                     src))

    for cam in ("pc", "sc"):
        r, _ = fd.run_ssb(cam, "lowV", cycles=2)
        m, src = conforto_measured(cam)
        rows.append(("All-solid-state NCM811 %s" % cam.upper(), "0.1C, 4.25 V, cycle 1", m,
                     float(r["cap_first"]), "mAh/g", "", src))

    m, s = chen_halfcell()
    rows.append(("Lithium-ion NMC811 half cell", "C/20, 4.2 to 2.5 V vs Li", m, s, "mAh/cm2", "",
                 "Chen 2020 本文（4.5 mAh/cm2）"))

    with open(base + ".csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["battery", "condition", "measured", "simulator", "unit", "sim_over_meas",
                    "note", "measured_source"])
        for b, c, m, s, u, n, src in rows:
            w.writerow([b, c, "%.4g" % m, "%.4g" % s, u, "%.3f" % (s / m), n, src])
            log.append("%-34s %-22s 実測 %8.2f  シミュレータ %8.2f %s  比 %.3f  %s  （%s）"
                       % (b, c, m, s, u, s / m, n, src))
    for b in sorted(set(r[0] for r in rows)):
        sub = [r for r in rows if r[0] == b]
        if len(sub) > 1:
            lo, hi = sub[0], sub[-1]
            log.append("%s  容量維持率 %s/%s  実測 %.1f %%  シミュレータ %.1f %%"
                       % (b, hi[1], lo[1], 100 * hi[2] / lo[2], 100 * hi[3] / lo[3]))
    ratios = np.array([r[3] / r[2] for r in rows if not r[5]])
    log.append("比べた %d 点（開回路電位に使った点を除く）の |比 - 1| の中央値 %.3f、最大 %.3f"
               % (len(ratios), np.median(np.abs(ratios - 1)), np.max(np.abs(ratios - 1))))
    log.append("保存 %s.csv" % os.path.basename(base))
    open(base + ".log", "w").write("\n".join(log) + "\n")
    print("\n".join(log))


if __name__ == "__main__":
    main()
