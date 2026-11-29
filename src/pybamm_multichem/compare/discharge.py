"""電池の種類をまたいだ放電の比較（v3）。cell_compare_v2.py の手順を、パッケージの Cell で回す。

(a) 正極の物質の比較  mode = "half"
    正極を、その電池で動くイオンの金属を相手にした半電池で放電する。容量は正極の活物質の重さあたり。
(b) 論文どおりの電池の比較  mode = "full"
    論文の電池のまま放電する。容量は電極の面積あたり。
金属が相手の電池（全固体の二つ、アルミニウム、PTMA、薄膜）は、論文の電池がそのまま半電池なので、
half と full は同じ計算になる。

電池（SYSTEMS）と、cell_compare_v2 と同じ決め方
  nmc811_okane        PyBaMMLithiumIon（OKane2022、DFN、口 X は X0）。full は N1、half は N2。
                      正極の活物質の重さ = eps_AM x 厚さ x 面積 x 4770 kg/m3（Taghikhani ら 2025）。
                      2.5 V まで。1C = 公称容量 5 A.h
  nvpf_chayambuka     ChayambukaNilugalNa（口 X は X0、パラメータ集の電圧の範囲のまま）。
                      1C = 2.108 mA。重さ = 12 mg/cm2 x 面積。2.0 V まで。
                      half の対極は Li 金属の値（Xu2019）である
  ncm811_conforto_pc  ConfortoCompositeSSB（pc、sc）。0.1C で 4.25 V まで充電し、C/100 まで保持して
  ncm811_conforto_sc  から放電。2.6 V まで。1C = 200 mA/g
  al_graphite_appiah  AppiahAlGraphite（電池 c、開回路電位 appiah_c05）。0.5 V まで。1C = 120 mA/g。
                      1 cm2 あたりに直す
  dual_ptma_innocenti InnocentiPTMA（mphfile、電池の電圧 V_cell）。3.0 V まで。
                      電流は模型の容量の 1C、表に書く 1C は 111 mAh/g x 9.605 mg
  lco_tianqi          TianQiThinFilmLCO（接触率 1）。3.7 V まで。
                      重さ = 23300 mol/m3 x 320 nm x 97.87 g/mol（1 cm2 で 0.0730 mg）

cell_compare_v2 との違い
  アルミニウムと PTMA は、元は別のスクリプト（alion_appiah_v1、dualion_innocenti_v3）を呼んでいた。
  ここでは土台 core（保存則の核）で回す。土台 core と元のスクリプトの差は、
  tests/check_reproduction_v1.py で確かめた範囲（電圧で 1e-5 V 程度）である。
"""

import numpy as np

from ..cell import Cell
from ..errors import Abort

SYSTEMS = ["nmc811_okane", "nvpf_chayambuka", "ncm811_conforto_pc", "ncm811_conforto_sc",
           "al_graphite_appiah", "dual_ptma_innocenti", "lco_tianqi"]
METAL_ANODE = {"ncm811_conforto_pc", "ncm811_conforto_sc", "al_graphite_appiah",
               "dual_ptma_innocenti", "lco_tianqi"}
LABELS = {"nmc811_okane": "Lithium-ion NMC811 [OKane2022]",
          "nvpf_chayambuka": "Sodium-ion NVPF [Chayambuka2022]",
          "ncm811_conforto_pc": "Solid-state NCM811 polycrystal [Conforto2021]",
          "ncm811_conforto_sc": "Solid-state NCM811 single crystal [Conforto2021]",
          "al_graphite_appiah": "Aluminium-ion graphite [Appiah2023]",
          "dual_ptma_innocenti": "Dual-ion PTMA [Innocenti2023]",
          "lco_tianqi": "Thin-film solid-state LiCoO2 [TianQi2017]"}
RHO_NMC811 = 4770.0          # kg/m3、Taghikhani ら 2025 Table 1
NVPF_RHO = 3200.0            # kg/m3、Chayambuka 第 I 部 Table 1
LCO_M = 97.87e-3             # kg/mol
VMIN = {"nmc811_okane": 2.5, "nvpf_chayambuka": 2.0, "ncm811_conforto_pc": 2.6,
        "ncm811_conforto_sc": 2.6, "al_graphite_appiah": 0.5, "dual_ptma_innocenti": 3.0,
        "lco_tianqi": 3.7}


def trap(y, x):
    y, x = np.asarray(y, float), np.asarray(x, float)
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))


def _pybamm_std(system, mode, rate, log):
    import pybamm
    from ..cells import ChayambukaNilugalNa, PyBaMMLithiumIon
    vmin = VMIN[system]
    anode = "N2" if mode == "half" else "N1"
    if system == "nmc811_okane":
        ps = PyBaMMLithiumIon("OKane2022", "DFN")
        spec = dict(ps.PUBLISHED_SPEC, side="X0", anode=anode)
        cell = Cell(spec, ps)
        p = ps.parameter_values_for(spec)
    else:
        ps = ChayambukaNilugalNa()
        spec = dict(ps.PUBLISHED_SPEC, side="X0", anode=anode)
        cell = Cell(spec, ps)
        p = ps.parameter_values_for(spec, with_sei=False, voltage_window=False)
        p.update(ps.nominal_1c_values())
    if ps.half_cell_note:
        log.append(ps.half_cell_note)
        if system == "nvpf_chayambuka":
            log.append("注意: 対極の交換電流密度は Li 金属の関数で、Na 金属の値ではない")
    I1C = p["Nominal cell capacity [A.h]"]
    area = p["Electrode height [m]"] * p["Electrode width [m]"]
    eps = p["Positive electrode active material volume fraction"]
    L = p["Positive electrode thickness [m]"]
    if system == "nmc811_okane":
        mass = eps * L * area * RHO_NMC811
        log.append("正極の活物質の重さ = eps_AM %.4f x 厚さ %.2f um x 面積 %.4f m2 x %.0f kg/m3 = %.4f g"
                   % (eps, L * 1e6, area, RHO_NMC811, mass * 1e3))
    else:
        mass = 12e-6 * (area * 1e4)
        log.append("正極の活物質の重さ = 12 mg/cm2 x %.3f cm2 = %.3f mg（パラメータ集の値からは %.3f mg）"
                   % (area * 1e4, mass * 1e6, eps * L * area * NVPF_RHO * 1e6))
    if mode == "half":
        p.update({"Lower voltage cut-off [V]": vmin - 0.1, "Upper voltage cut-off [V]": 5.0,
                  "Open-circuit voltage at 0% SOC [V]": vmin - 0.1,
                  "Open-circuit voltage at 100% SOC [V]": 5.0}, check_already_exists=False)
    else:
        p.update({"Lower voltage cut-off [V]": vmin - 0.1}, check_already_exists=False)
    model = cell.make_pybamm_model()
    exp = pybamm.Experiment(["Discharge at %gC until %g V" % (rate, vmin)])
    sol = pybamm.Simulation(model, parameter_values=p, experiment=exp).solve()
    Q = sol["Discharge capacity [A.h]"].entries
    V = sol["Voltage [V]"].entries
    return dict(Q_Ah=Q - Q[0], V=V, mass_g=mass * 1e3, area_cm2=area * 1e4,
                I1C_mA=I1C * 1e3, vmin=vmin, how=repr(cell))


def _conforto(system, rate, log):
    import pybamm
    from ..cells import ConfortoCompositeSSB
    from ..cells.conforto2021_composite_ssb import EPS_KEY
    ps = ConfortoCompositeSSB(system.split("_")[-1])
    spec = dict(ps.PUBLISHED_SPEC)
    cell = Cell(spec, ps)
    steps = ("Charge at 0.1C until 4.25 V", "Hold at 4.25 V until C/100",
             "Discharge at %gC until 2.6 V" % rate)
    sim = pybamm.Simulation(cell.make_pybamm_model(), parameter_values=ps.parameter_values_for(spec),
                            experiment=pybamm.Experiment([steps]), var_pts=ps.VAR_PTS)
    sol = sim.solve(inputs={EPS_KEY: ps.g["eps_am"]})
    st = sol.cycles[0].steps[2]
    Q = st["Discharge capacity [A.h]"].entries
    log.append("手順 %s" % " / ".join(steps))
    return dict(Q_Ah=Q - Q[0], V=st["Voltage [V]"].entries, mass_g=ps.g["m_am"] * 1e3,
                area_cm2=ps.C["area"] * 1e4, I1C_mA=ps.g["Q"] * 1e3, vmin=2.6, how=repr(cell))


def _core_or_thinfilm(system, rate, log, registry, innocenti_dir):
    from ..cells import AppiahAlGraphite, InnocentiPTMA, TianQiThinFilmLCO
    if system == "al_graphite_appiah":
        ps = AppiahAlGraphite(cell="c", ocv="appiah_c05")
        cell = Cell(ps.PUBLISHED_SPEC, ps)
        res = cell.discharge(rate)
        mass_g = ps.mass_area * 1e-4
        return dict(Q_Ah=res.capacity * mass_g * 1e-3, V=res.voltage, mass_g=mass_g,
                    area_cm2=1.0, I1C_mA=120.0 * mass_g, vmin=VMIN[system], how=repr(cell))
    if system == "dual_ptma_innocenti":
        # 省略したときは、パッケージに入れた帳簿とデータを使う（v33）
        ps = InnocentiPTMA(registry, innocenti_dir, setting="mphfile")
        cell = Cell(ps.PUBLISHED_SPEC, ps)
        res = cell.discharge(rate, current_definition="model", voltage="V_cell", vmin=3.0)
        return dict(Q_Ah=res.capacity * ps.mass_g * 1e-3, V=res.voltage, mass_g=ps.mass_g,
                    area_cm2=ps.p["A"] * 1e4, I1C_mA=111.0 * ps.mass_g, vmin=3.0, how=repr(cell))
    if system == "lco_tianqi":
        ps = TianQiThinFilmLCO()
        cell = Cell(ps.PUBLISHED_SPEC, ps)
        res = cell.discharge(rate, gamma=1.0)
        cap_cm2 = res.capacity * 1e-3                       # mAh/cm2
        mass_g = ps.P["Cmax"] * ps.P["L_c"] * 1e-4 * LCO_M * 1e3
        I1C = ps.current_density(1.0) * 1e-4 * 1e3          # mA（1 cm2）
        return dict(Q_Ah=cap_cm2 * 1e-3, V=res.voltage, mass_g=mass_g, area_cm2=1.0,
                    I1C_mA=I1C, vmin=VMIN[system], how=repr(cell))
    raise Abort("知らない電池 %s" % system)


def run(system, mode, rate, registry=None, innocenti_dir=None):
    """1 つの電池、1 つの形、1 つの C レートの放電。cell_compare_v2 と同じ量を返す。"""
    if system not in SYSTEMS:
        raise Abort("電池 %r は無い（%s）" % (system, "、".join(SYSTEMS)))
    if mode not in ("half", "full"):
        raise Abort("mode は half か full（%r）" % mode)
    log = []
    if system in METAL_ANODE and mode == "full":
        log.append("論文の電池が金属を相手にした電池なので、full も half と同じ計算")
    if system in ("nmc811_okane", "nvpf_chayambuka"):
        r = _pybamm_std(system, mode, rate, log)
    elif system.startswith("ncm811_conforto"):
        r = _conforto(system, rate, log)
    else:
        r = _core_or_thinfilm(system, rate, log, registry, innocenti_dir)
    Q_mAh = np.asarray(r["Q_Ah"]) * 1e3
    V = np.asarray(r["V"])
    cap_g = Q_mAh / r["mass_g"]
    cap_cm2 = Q_mAh / r["area_cm2"]
    e_g = trap(V, cap_g)
    e_cm2 = trap(V, cap_cm2)
    vavg = e_g / cap_g[-1] if cap_g[-1] > 0 else float("nan")
    r.update(cap_g=cap_g, cap_cm2=cap_cm2, e_Wh_kg=e_g, e_mWh_cm2=e_cm2, v_avg=vavg,
             I_mA_g=rate * r["I1C_mA"] / r["mass_g"], I_mA_cm2=rate * r["I1C_mA"] / r["area_cm2"],
             log=log, system=system, mode=mode, rate=rate)
    return r


def table(results):
    """{(system, mode, rate): run の結果} から、論文の表の行（0.1C の容量、平均電圧、
    エネルギー、5C の残り）を作る。0.1C と 5C の両方が無い電池は止める。"""
    rows = []
    for s in SYSTEMS:
        row = {"system": s, "label": LABELS[s]}
        for mode in ("half", "full"):
            lo, hi = results.get((s, mode, 0.1)), results.get((s, mode, 5.0))
            if lo is None or hi is None:
                raise Abort("%s の %s の 0.1C と 5C の両方が要る" % (s, mode))
            if mode == "half":
                row.update(cap_mAh_g=lo["cap_g"][-1], v_avg=lo["v_avg"], e_Wh_kg=lo["e_Wh_kg"],
                           ret5_half=100 * hi["cap_g"][-1] / lo["cap_g"][-1])
            else:
                row.update(cap_mAh_cm2=lo["cap_cm2"][-1],
                           ret5_full=100 * hi["cap_cm2"][-1] / lo["cap_cm2"][-1])
        rows.append(row)
    return rows
