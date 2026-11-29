#!/usr/bin/env python3
"""discharge_vs_measured_v2.py -- 放電の容量を、各論文の実測と同じ条件で比べる（論文の表 6）。

v1 からの変更
  比べる実測を、二つの組に分けた。
    reproduction  値を取った電池と同じ電池の実測（値を合わせるのに使われうる）
    validation    値を取った電池とは別の電池の実測（値を決めるのに使っていない）
  電池を足した。
    アルミニウムイオン  [Appiah 2023] 図 3 の電池 a から d の 4 個 x 4 つの C レート
    ナトリウムイオン    [Chayambuka 2022a] 本文のフルセルの容量（0.5 と 24 A/m2、2.0 から 4.2 V）
    薄膜全固体          [Danilov 2011] 図 3 の 6 つの C レートの 3.0 V までの容量（読み取り）
    リチウムイオン      [Chen 2020] 本文の正極の半電池の容量（C/20、2.5 から 4.2 V vs Li）
    デュアルイオン      [Innocenti 2024] の電池のうち、[Innocenti 2023] と同じ配合（PTMA_MW15、
                        LiPF6 EC:DMC、Li 金属）のもの。長期の区間の 1 サイクル目の容量

実測の値はすべてパッケージの data/ から読む。
出力（上書きしない）  <out-dir>/discharge_vs_measured_v2-<n>.log と .csv
使い方  python3 scripts/discharge_vs_measured_v2.py --out-dir scripts/logs/discharge_vs_measured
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
from pybamm_multichem.compare import fade as fd  # noqa: E402
from pybamm_multichem.cells import (AppiahAlGraphite, ChayambukaNilugalNa, InnocentiPTMA,  # noqa: E402
                                    PyBaMMLithiumIon, TianQiThinFilmLCO)

DATA = os.path.join(os.path.dirname(HERE), "src", "pybamm_multichem", "data")


def rd(name):
    with open(os.path.join(DATA, name)) as f:
        return list(csv.DictReader(f))


def last(x):
    return float(np.asarray(x)[-1])


def next_base(out_dir):
    n = 1
    while any(os.path.exists(os.path.join(out_dir, "discharge_vs_measured_v2-%d%s" % (n, e)))
              for e in (".log", ".csv")):
        n += 1
    return os.path.join(out_dir, "discharge_vs_measured_v2-%d" % n)


def appiah(rows):
    meas = {}
    for r in rd("digitize_appiah_fig3_v1-1.csv"):
        if r["kind"] == "line":
            key = (r["panel"], float(r["series"].replace("C", "").replace("p", ".")))
            meas[key] = max(meas.get(key, 0.0), float(r["x"]))
    for cell_id in "abcd":
        ps = AppiahAlGraphite(cell=cell_id, ocv="appiah_c05")
        cell = Cell(ps.PUBLISHED_SPEC, ps)
        for rate in (0.5, 1.0, 3.0, 5.0):
            s = last(cell.discharge(rate).capacity)
            note = "開回路電位に使った曲線（比べない）" if (cell_id, rate) == ("c", 0.5) else ""
            rows.append(("reproduction", "Aluminium-ion graphite", "cell %s, %gC" % (cell_id, rate),
                         meas[(cell_id, rate)], s, "mAh/g", note, "Appiah 2023 Fig. 3"))


def innocenti2023(rows):
    ps = InnocentiPTMA(setting="mphfile")
    cell = Cell(ps.PUBLISHED_SPEC, ps)
    for rate, tag in ((0.2, "0.2C"), (5.0, "5C")):
        s = last(cell.discharge(rate, current_definition="measured", voltage="V_cell",
                                vmin=3.0).capacity)
        path = os.path.join(DATA, "innocenti2023", "AI_42_1_2_EL %s (exp).txt" % tag)
        data = [ln.split() for ln in open(path) if ln.strip() and not ln.startswith("%")]
        rows.append(("reproduction", "Dual-ion PTMA", tag, float(data[-1][0]), s, "mAh/g", "",
                     "Innocenti 2023 dataset"))


def conforto(rows):
    data = rd("conforto2021_fig5d_capacity_v1.csv")
    for cam in ("pc", "sc"):
        r, _ = fd.run_ssb(cam, "lowV", cycles=2)
        sub = [d for d in data if d["cathode"] == cam.upper()]
        m = float(min(sub, key=lambda d: float(d["cycle"]))["discharge_capacity_mAh_g"])
        rows.append(("reproduction", "All-solid-state NCM811 %s" % cam.upper(),
                     "0.1C, 4.25 V, cycle 1", m, float(r["cap_first"]), "mAh/g", "",
                     "Conforto 2021 Fig. 5d"))


def danilov(rows):
    ps = TianQiThinFilmLCO()
    ps.vmin = 3.0                       # [Danilov 2011] の打ち切り
    cell = Cell(ps.PUBLISHED_SPEC, ps)
    for r in rd("danilov2011_fig3_end_v1-1.csv"):
        cr = float(r["c_rate"])
        j = float(r["current_uA_cm2"]) * 1e-2            # uA/cm2 -> A/m2
        s = last(cell.discharge(cr, current_density=j, gamma=1.0).capacity)
        rows.append(("reproduction", "Thin-film all-solid-state LiCoO2", "%gC" % cr,
                     float(r["capacity_at_3V_uAh_cm2"]), s, "uAh/cm2", "",
                     "Danilov 2011 Fig. 3"))


def chayambuka(rows):
    ps = ChayambukaNilugalNa()
    spec = dict(ps.PUBLISHED_SPEC, side="X0", anode="N1")
    cell = Cell(spec, ps)
    p = ps.parameter_values_for(spec, with_sei=False, voltage_window=False)
    p.update({"Lower voltage cut-off [V]": 1.9, "Upper voltage cut-off [V]": 4.3},
             check_already_exists=False)
    area = p["Electrode height [m]"] * p["Electrode width [m]"]
    for r in rd("chayambuka2022a_fullcell_text_v1-1.csv"):
        I = float(r["current_A_m2"]) * area
        # 充電の手順は本文に無いので、C/20 で 4.2 V まで充電して C/100 まで保持すると置いた
        exp = pybamm.Experiment([("Charge at C/20 until 4.2 V", "Hold at 4.2 V until C/100",
                                  "Discharge at %g A until 2.0 V" % I)])
        sol = pybamm.Simulation(cell.make_pybamm_model(), parameter_values=p,
                                experiment=exp).solve()
        st = sol.cycles[0].steps[-1]
        Q = st["Discharge capacity [A.h]"].entries
        rows.append(("reproduction", "Sodium-ion NVPF/HC full cell",
                     "%s A/m2 (%sC)" % (r["current_A_m2"], r["c_rate_in_paper"]),
                     float(r["capacity_mAh"]), (Q[-1] - Q[0]) * 1e3, "mAh",
                     "充電は C/20 と置いた", "Chayambuka 2022a text"))


def chen(rows):
    ps = PyBaMMLithiumIon("OKane2022", "DFN")
    spec = dict(ps.PUBLISHED_SPEC, side="X0", anode="N2")
    cell = Cell(spec, ps)
    p = ps.parameter_values_for(spec)
    p.update({"Lower voltage cut-off [V]": 2.4, "Upper voltage cut-off [V]": 4.3,
              "Open-circuit voltage at 0% SOC [V]": 2.4,
              "Open-circuit voltage at 100% SOC [V]": 4.3}, check_already_exists=False)
    # 組の初期状態は 4.27 V vs Li。4.2 V まで下げて休ませ、定電流で 4.2 V まで充電してから放電する
    exp = pybamm.Experiment([("Discharge at C/20 until 4.2 V", "Rest for 4 hours",
                              "Charge at C/20 until 4.2 V", "Discharge at C/20 until 2.5 V")])
    sol = pybamm.Simulation(cell.make_pybamm_model(), parameter_values=p, experiment=exp).solve()
    Q = sol.cycles[0].steps[-1]["Discharge capacity [A.h]"].entries
    area = p["Electrode height [m]"] * p["Electrode width [m]"] * 1e4
    m = float(rd("chen2020_halfcell_text_v1-1.csv")[0]["capacity_mAh_cm2"])
    rows.append(("validation", "Lithium-ion NMC811 half cell", "C/20, 2.5 to 4.2 V vs Li", m,
                 (Q[-1] - Q[0]) * 1e3 / area, "mAh/cm2",
                 "値の組は全電池の放電時間に合わせたもの", "Chen 2020 text"))


def innocenti2024(rows):
    for c in rd("innocenti2024_cells_v1-1.csv"):
        same = (c["cam"] == "PTMA_MW15" and c["electrolyte"].startswith("1M LiPF6")
                and c["counter"].startswith("Li metal"))
        if not same:
            continue
        loading = float(c["loading_mg_cm2_mat"])
        area = float(c["am_g"]) * 1e3 / loading
        rate = float(c["long_rates"].split()[-1])
        ps = InnocentiPTMA(setting="mphfile").for_coin(loading, area)
        cell = Cell(ps.PUBLISHED_SPEC, ps)
        s = last(cell.discharge(rate, current_definition="measured", voltage="V_cell", vmin=3.0,
                                v_res=ps.coin_reservoir_volume(70.0)).capacity)
        m = float(c["long_qd_first"])
        note = "サイクル %s" % c["long_start_cycle"]
        if m < 50:
            note += "、実測が壊れた電池（比べない）"
        rows.append(("validation", "Dual-ion PTMA (other cells)",
                     "%s, %.2f mg/cm2, %gC" % (c["id"], loading, rate), m, s, "mAh/g", note,
                     "Innocenti 2024 dataset"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    pybamm.set_logging_level("ERROR")
    base = next_base(a.out_dir)
    log = ["discharge_vs_measured_v2.py  %s  PyBaMM %s  pybamm_multichem %s"
           % (time.strftime("%Y-%m-%d %H:%M:%S"), pybamm.__version__, pm.__version__),
           "引数 " + " ".join(sys.argv[1:])]
    rows = []
    steps = {"appiah": appiah, "innocenti2023": innocenti2023, "conforto": conforto,
             "danilov": danilov, "chayambuka": chayambuka, "chen": chen,
             "innocenti2024": innocenti2024}
    for k, f in steps.items():
        if a.only is None or k in a.only:
            t0 = time.time()
            f(rows)
            log.append("%s  %.0f 秒" % (k, time.time() - t0))
    with open(base + ".csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "battery", "condition", "measured", "simulator", "unit",
                    "sim_over_meas", "note", "measured_source"])
        for g, b, c, m, s, u, n, src in rows:
            w.writerow([g, b, c, "%.4g" % m, "%.4g" % s, u, "%.3f" % (s / m), n, src])
            log.append("%-12s %-34s %-32s 実測 %8.3f  シミュレータ %8.3f %-7s 比 %.3f  %s"
                       % (g, b, c, m, s, u, s / m, n))
    for g in ("reproduction", "validation"):
        for b in sorted(set(r[1] for r in rows if r[0] == g)):
            rr = [r[4] / r[3] for r in rows if r[0] == g and r[1] == b and "比べない" not in r[6]]
            if rr:
                log.append("%s  %s  %d 点  比の中央値 %.3f  範囲 %.3f から %.3f"
                           % (g, b, len(rr), np.median(rr), min(rr), max(rr)))
    log.append("保存 %s.csv" % os.path.basename(base))
    open(base + ".log", "w").write("\n".join(log) + "\n")
    print("\n".join(log))


if __name__ == "__main__":
    main()
