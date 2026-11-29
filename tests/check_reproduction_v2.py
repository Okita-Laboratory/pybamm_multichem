#!/usr/bin/env python3
"""check_reproduction_v2.py -- 組み直したパッケージが、元のスクリプトと同じ数を出すかを確かめる。

v1 からの変更（v33）
  (a) 保存した薄膜の出力の場所を渡す引数の名前を --saved-ssb にした（計算機の名前を外した）。
  (b) --registry と --innocenti-dir を省いたときは、パッケージに入れた帳簿とデータを使う。

二通りで比べる。
  (live)   元のスクリプトの関数を同じ計算機で同じ入力で回し、パッケージの答えと比べる
  (saved)  元のスクリプトが研究室の計算機で出した出力のファイルと比べる

検査（--only で選ぶ。既定はすべて）
  core_v4    土台 core を、元の cellcore_v4.build で組んだ模型と比べる（live。0 になるはず）
  tianqi     薄膜（thinfilm）の放電を、研究室の計算機の runs/ssb の出力と比べる（saved）
  tianqifade 薄膜の接触率の劣化（L2、f = 0.00509 %）を ssb_tianqi_fade の出力と比べる（saved）
  lco        L1、L2 の係数と予測を lco_fade_v2-1.csv と比べる（saved）
  ptma       デュアルイオン電池（core、E1/S2）を dualion_innocenti_v7 と比べる（live）
  al         アルミニウムイオン電池（core、E2/S3）を alion_appiah_v1 と比べる（live）
  m1         M1 の劣化（core + たまり）を dualion_fade_v11.run_one と比べる（live）
  composite  混ぜた正極の H2（pybamm_dfn）を ssb_composite_v3.run_cycles と比べる（live、2 サイクル）
  na         ナトリウム（pybamm_dfn、X1）を na_nilugal の出力の最初の 2 サイクルと比べる（saved）
  lib        リチウムイオン（pybamm_dfn、X1、Mohtat2020 SPMe）を sei_do v6 の出力と比べる（saved）

出力（上書きしない）  <out-dir>/check_reproduction_v2-<n>.log

使い方
  python3 tests/check_reproduction_v2.py --old-code <元のスクリプトの場所> \\
      --saved-dir <出力の場所> --saved-ssb <runs/ssb の場所> \\
      --out-dir runs_check
"""

import argparse
import csv
import os
import sys
import time
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))

import pybamm  # noqa: E402

import pybamm_multichem as pm  # noqa: E402

LOG = []


def say(s=""):
    print(s, flush=True)
    LOG.append(s)


def read_rows(path):
    if not os.path.exists(path):
        raise pm.Abort("比べる出力が無い: %s" % path)
    return list(csv.DictReader(open(path)))


# ---------------------------------------------------------------------------
def curve_gap(cap_a, v_a, cap_b, v_b, frac=0.98):
    """容量を横軸にして二本の放電曲線を比べる。共通の容量の frac 倍までの、電圧の差の最大。

    解き手が返す時刻の点は版や設定で変わるので、点の番号どうしでは比べない。
    """
    qmax = frac * min(cap_a[-1], cap_b[-1])
    q = np.linspace(0, qmax, 2000)
    ia = np.argsort(cap_a)
    ib = np.argsort(cap_b)
    return float(np.max(np.abs(np.interp(q, cap_a[ia], v_a[ia]) - np.interp(q, cap_b[ib], v_b[ib]))))


def run_old_tianqi(a, rate, g, tmp):
    import subprocess
    cmd = [sys.executable, os.path.join(a.old_code, "ssb_tianqi_v1.py"), "--rate", "%g" % rate,
           "--gamma", "%g" % g, "--ocv-csv", pm.cells.base.data_path("digitize_tian_fig3c_v2-1.csv"),
           "--fig4-csv", pm.cells.base.data_path("digitize_tian_fig4_v2-1.csv"), "--out-dir", tmp]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise pm.Abort("元の ssb_tianqi_v1.py が止まった: %s" % r.stderr[-300:])
    line = [x for x in r.stdout.splitlines() if x.startswith("保存") and x.endswith(".csv")][0]
    rows = read_rows(line.split()[1])
    return (np.array([float(x["capacity_uAh_cm2"]) for x in rows]),
            np.array([float(x["voltage_V"]) for x in rows]))


def check_tianqi(a):
    import tempfile
    ps = pm.cells.TianQiThinFilmLCO()
    cell = pm.Cell(ps.PUBLISHED_SPEC, ps)
    worst = 0.0
    tmp = tempfile.mkdtemp(prefix="tq_")
    for rate, g in ((0.1, 1.0), (1.0, 0.8), (10.0, 0.75), (20.0, 1.0)):
        tag = lambda x: ("%g" % x).replace(".", "p")
        path = os.path.join(a.saved_ssb, "ssb_tianqi_%sC_g%s_mobile_cs11800_v1-1.csv"
                            % (tag(rate), tag(g)))
        rows = read_rows(path)
        cap_s = np.array([float(r["capacity_uAh_cm2"]) for r in rows])
        v_s = np.array([float(r["voltage_V"]) for r in rows])
        cap_o, v_o = run_old_tianqi(a, rate, g, tmp)
        res = cell.discharge(rate, gamma=g)
        d_live = curve_gap(res.capacity, res.voltage, cap_o, v_o)
        d_saved = curve_gap(res.capacity, res.voltage, cap_s, v_s)
        say("  %gC gamma %g  (live) 電圧の差の最大 %.2e V、終わりの容量 %.6g / %.6g"
            "  (saved) 電圧の差 %.2e V、終わりの容量 %.6g"
            % (rate, g, d_live, res.final_capacity, cap_o[-1], d_saved, cap_s[-1]))
        worst = max(worst, d_live, abs(res.final_capacity - cap_o[-1]))
    return worst


def check_tianqifade(a):
    ps = pm.cells.TianQiThinFilmLCO()
    cell = pm.Cell(dict(ps.PUBLISHED_SPEC, side="L2"), ps)
    rows_s = read_rows(os.path.join(a.saved_dir, "ssb_tianqi_fade_1C_f0p00509_v1-1.csv"))
    Ns = [int(r["N"]) for r in rows_s]
    import tempfile
    rows = pm.degradation.run_fade(cell, cycles=Ns, c_rate=1.0, fade_pct=0.00509)
    saved = max(abs(r["capacity"] - float(s["capacity_uAh_cm2"])) for r, s in zip(rows, rows_s))
    tmp = tempfile.mkdtemp(prefix="tqf_")
    worst = 0.0
    for N in (0, 100, 200):
        r = rows[Ns.index(N)]
        cap_o, _v = run_old_tianqi(a, 1.0, float("%.8f" % r["gamma"]), tmp)
        d = abs(r["capacity"] - cap_o[-1])
        worst = max(worst, d)
        say("  N %d  gamma %.8f  (live) 容量 %.6f / %.6f uAh/cm2" % (N, r["gamma"], r["capacity"], cap_o[-1]))
    say("  (saved) N %d 点、容量の差の最大 %.2e uAh/cm2（元の出力は小数 3 桁）、"
        "N=200 の容量 %.4f / %s" % (len(rows), saved, rows[-1]["capacity"],
                                   rows_s[-1]["capacity_uAh_cm2"]))
    return worst


def check_lco(a):
    fit = pm.degradation.laws.fit_lco()
    rows_s = read_rows(os.path.join(a.saved_dir, "lco_fade_v2-1.csv"))
    worst = 0.0
    for j, s in enumerate(rows_s):
        for key, col in (("L1", "fade_L1"), ("L2", "fade_L2"), ("dx", "dx")):
            d = abs(fit[key][j] - float(s[col])) / max(abs(float(s[col])), 1e-30)
            worst = max(worst, d)
    say("  7 点、L1、L2、dx の相対の差の最大 %.2e（k %.5f、k_pt %.4g）" % (worst, fit["k"], fit["k_pt"]))
    return worst


def check_ptma(a):
    sys.path.insert(0, a.old_code)
    import dualion_innocenti_v7 as ref
    worst = 0.0
    for setting in ("mphfile", "paper"):
        for rate in (0.2, 5.0):
            ref.P = {k: None for k in ref.FROM_REGISTRY}
            ref.P["mass_g"] = 3.774e-3 * 2.545
            ref.apply_registry(a.registry)
            soc, u = ref.load_ocv(a.innocenti_dir)
            soc0 = 0.999 if setting == "mphfile" else 1.0
            mo, ge, Qcap, ce0 = ref.build_model(soc, u, ref.P["T"], soc0, True, setting)
            I = rate * (Qcap / 3600) / ref.P["A"]
            t = np.linspace(0, 3600 / rate * 1.05, 3000)
            so = pm.backends.core.solve(mo, ge, I, t, t_interp=True)
            V0 = so["V_ref"].entries
            ps = pm.cells.InnocentiPTMA(a.registry, a.innocenti_dir, setting=setting)
            cell = pm.Cell(ps.PUBLISHED_SPEC, ps)
            res = cell.discharge(rate, t_interp=True)
            n = min(len(V0), len(res.voltage))
            d = np.abs(res.voltage[:n] - V0[:n]).max()
            q0 = so["Q [mAh]"].entries[n - 1] / ref.P["mass_g"]
            say("  %s %gC  点 %d / %d、電圧の差の最大 %.2e V、容量 %.6f / %.6f mAh/g"
                % (setting, rate, len(res.voltage), len(V0), d, res.capacity[n - 1], q0))
            worst = max(worst, d)
    # 細かさを上げると差が縮むことを見る（差が解き手の誤差であることの確かめ）
    tol = (1e-10, 1e-12)
    ref.P = {k: None for k in ref.FROM_REGISTRY}
    ref.P["mass_g"] = 3.774e-3 * 2.545
    ref.apply_registry(a.registry)
    soc, u = ref.load_ocv(a.innocenti_dir)
    mo, ge, Qcap, ce0 = ref.build_model(soc, u, ref.P["T"], 0.999, True, "mphfile")
    I = 0.2 * (Qcap / 3600) / ref.P["A"]
    t = np.linspace(0, 3600 / 0.2 * 1.05, 3000)
    so = pm.backends.core.solve(mo, ge, I, t, rtol=tol[0], atol=tol[1], t_interp=True)
    ps = pm.cells.InnocentiPTMA(a.registry, a.innocenti_dir, setting="mphfile")
    res = pm.Cell(ps.PUBLISHED_SPEC, ps).discharge(0.2, rtol=tol[0], atol=tol[1], t_interp=True)
    n = min(len(so["V_ref"].entries), len(res.voltage))
    say("  mphfile 0.2C、細かさ rtol %g atol %g  電圧の差の最大 %.2e V"
        % (tol[0], tol[1], np.abs(res.voltage[:n] - so["V_ref"].entries[:n]).max()))
    return worst


def check_al(a):
    sys.path.insert(0, a.old_code)
    import alion_appiah_v1 as al
    worst = 0.0
    for cell_id, rate in (("d", 5.0), ("c", 1.0)):
        args = types.SimpleNamespace(cell=cell_id, rate=rate, ocv="huang", bv="std", ds="eq20",
                                     brugg=1.0, i0n=10.0, eps_sep=0.9, theta0_margin=0.002)
        th, u, _src, _n = al.ocv_table("huang", pm.cells.base.data_path("digitize_huang_figS5a_v1-1.csv"),
                                       pm.cells.base.data_path("digitize_appiah_fig3_v1-1.csv"))
        mo, ge, info = al.build(args, th, u)
        I = rate * al.C1_MA_G * 1e-3 * info["mass_area"]
        t = np.linspace(0, 3600.0 / rate * 1.2, 4000)
        so = pm.backends.core.solve(mo, ge, I, t, t_interp=True)
        V0 = so["V"].entries
        cap0 = so["Q"].entries / 3.6 / info["mass_area"]
        ps = pm.cells.AppiahAlGraphite(cell=cell_id, ocv="huang")
        res = pm.Cell(ps.PUBLISHED_SPEC, ps).discharge(rate, t_interp=True)
        n = min(len(V0), len(res.voltage))
        dv = np.abs(res.voltage[:n] - V0[:n])
        slope = np.abs(np.gradient(V0[:n], cap0[:n] + 1e-12 * np.arange(n)))
        gentle = slope <= 10 * np.median(slope)
        say("  電池 %s %gC  点 %d / %d、電圧の差の最大 %.2e V（緩い区間 %.2e V）、容量 %.4f / %.4f mAh/g"
            % (cell_id, rate, len(res.voltage), len(V0), dv.max(), dv[gentle].max(),
               res.final_capacity, cap0[n - 1]))
        worst = max(worst, dv[gentle].max())
    tol = (1e-8, 1e-10)
    args = types.SimpleNamespace(cell="d", rate=5.0, ocv="huang", bv="std", ds="eq20",
                                 brugg=1.0, i0n=10.0, eps_sep=0.9, theta0_margin=0.002)
    mo, ge, info = al.build(args, th, u)
    I = 5.0 * al.C1_MA_G * 1e-3 * info["mass_area"]
    t = np.linspace(0, 3600.0 / 5.0 * 1.2, 4000)
    so = pm.backends.core.solve(mo, ge, I, t, rtol=tol[0], atol=tol[1], t_interp=True)
    ps = pm.cells.AppiahAlGraphite(cell="d", ocv="huang")
    res = pm.Cell(ps.PUBLISHED_SPEC, ps).discharge(5.0, rtol=tol[0], atol=tol[1], t_interp=True)
    V0 = so["V"].entries
    n = min(len(V0), len(res.voltage))
    cap0 = so["Q"].entries / 3.6 / info["mass_area"]
    dv = np.abs(res.voltage[:n] - V0[:n])
    slope = np.abs(np.gradient(V0[:n], cap0[:n] + 1e-12 * np.arange(n)))
    gentle = slope <= 10 * np.median(slope)
    say("  電池 d 5C、細かさ rtol %g atol %g  電圧の差の最大 %.2e V（緩い区間 %.2e V）"
        % (tol[0], tol[1], dv.max(), dv[gentle].max()))
    return worst


def check_m1(a):
    sys.path.insert(0, a.old_code)
    import copy
    import dualion_innocenti_v6 as d6
    import dualion_fade_v11 as df
    d6.P = {k: None for k in d6.FROM_REGISTRY}
    d6.P["mass_g"] = 3.774e-3 * 2.545
    d6.apply_registry(a.registry)
    soc, u = d6.load_ocv(a.innocenti_dir)
    loading, area, rate, k = 8.56, 1.131, 0.9, 1.8479e-4
    p0 = copy.deepcopy(d6.P)
    p0["A"] = area * 1e-4
    p0["L_pos"] = df.L0_POS * loading / df.L0_MG
    p0["mass_g"] = loading * 1e-3 * area
    v_pore = p0["A"] * (p0["eps_sep"] * p0["L_sep"] + p0["eps_pos"] * p0["L_pos"])
    v_res = 70e-9 - v_pore
    i_dens = rate * df.Q1C_MAH_G * p0["mass_g"] * 1e-3 / p0["A"]
    Ns = [0, 100, 500]
    old = []
    for N in Ns:
        p = copy.deepcopy(p0)
        p["c_max"] = p0["c_max"] * (1 - k) ** N
        q, vavg, *_ = df.run_one(soc, u, p, i_dens, 3600 / rate * 1.05, 3.0, v_res)
        old.append((q / p0["mass_g"], vavg))
    ps = pm.cells.InnocentiPTMA(a.registry, a.innocenti_dir).for_coin(loading, area)
    cell = pm.Cell(dict(ps.PUBLISHED_SPEC, side="M1"), ps)
    v_res2 = ps.coin_reservoir_volume(70.0)
    rows = pm.degradation.run_fade(cell, k=k, cycles=Ns, c_rate=rate, v_res=v_res2)
    worst = 0.0
    for N, r, o in zip(Ns, rows, old):
        d = abs(r["capacity"] - o[0])
        say("  N %d  容量 %.6f / %.6f mAh/g（差 %.2e）、平均電圧 %.6f / %.6f V"
            % (N, r["capacity"], o[0], d, r["v_avg"], o[1]))
        worst = max(worst, d)
    return worst


def check_composite(a):
    sys.path.insert(0, a.old_code)
    import ssb_composite_v3 as sc
    worst = 0.0
    lat = sc.read_lattice(pm.cells.base.data_path("lim2017_fig3a_lattice_v1-1.csv"))
    for cam, law_old, law_new, k, kgb in (("pc", "interface_gb", "H2", 1e-3, 1.0),
                                          ("sc", "interface", "H1", 1e-3, None)):
        g = sc.geometry(cam)
        pv = sc.parameters(g)
        model = pybamm.lithium_ion.DFN(options={"working electrode": "positive"})
        steps = sc.PROTOCOLS["lowV"](1.0)
        sim = pybamm.Simulation(model, parameter_values=pv, experiment=pybamm.Experiment([steps]),
                                var_pts={"x_n": 10, "x_s": 10, "x_p": 20, "r_p": 30})
        mu = sc.C["E_se"] / (2.0 * (1.0 + sc.C["nu_se"]))
        rows0, st0 = sc.run_cycles(sim, g, cam, steps, law_old, k, kgb, sc.C["n_paris"], 2,
                                   None, mu, lat, None)
        ps = pm.cells.ConfortoCompositeSSB(cam)
        cell = pm.Cell(dict(ps.PUBLISHED_SPEC, side=law_new), ps)
        rows1, st1 = pm.degradation.run_fade(cell, protocol="lowV", cycles=2, k=k, k_gb=kgb)
        a0, a1 = np.array(rows0, float), np.array(rows1, float)
        rel = np.abs(a1 - a0) / np.maximum(np.abs(a0), 1e-30)
        rel[np.isnan(a0) & np.isnan(a1)] = 0
        say("  %s %s  2 サイクル、列ごとの相対の差の最大 %.2e、放電 %.4f / %.4f mAh/g、損失 %.4g / %.4g"
            % (cam, law_new, np.nanmax(rel), a1[0, 4], a0[0, 4], a1[0, -1], a0[0, -1]))
        worst = max(worst, float(np.nanmax(rel)))
    return worst


def check_na(a):
    ps = pm.cells.ChayambukaNilugalNa()
    cell = pm.Cell(ps.PUBLISHED_SPEC, ps)
    steps, di = ps.cycle("C/20")
    rows = pm.degradation.run_fade(cell, steps=steps, discharge_index=di, cycles=2)
    saved = read_rows(os.path.join(a.saved_dir, "na_nilugal_sd_cvC20_negpybamm_ichayambuka_v2-1.csv"))
    worst = 0.0
    for c in range(2):
        for key in ("discharge_Ah", "capacity_Ah", "lli_percent", "sei_loss_Ah", "sei_thickness_nm"):
            s = float(saved[c][key])
            d = abs(rows[c][key] - s) / abs(s)
            worst = max(worst, d)
        say("  サイクル %d  放電 %.10f / %s A.h、在庫の損失 %.8f / %s %%"
            % (c + 1, rows[c]["discharge_Ah"], saved[c]["discharge_Ah"],
               rows[c]["lli_percent"], saved[c]["lli_percent"]))
    say("  (saved) 相対の差の最大 %.2e" % worst)
    # (live) 元の na_sei_nilugal_v2 の関数で同じ 2 サイクルを回す
    sys.path.insert(0, a.old_code)
    import na_sei_nilugal_v2 as na
    p, _ = na.build_parameters("pybamm")
    st = na.build_cycle("C/20", 0.0, "chayambuka")
    model = pybamm.lithium_ion.DFN({"SEI": "solvent-diffusion limited",
                                    "SEI film resistance": "distributed"})
    sol = pybamm.Simulation(model, parameter_values=p,
                            experiment=pybamm.Experiment([st] * 2)).solve(save_at_cycles=[1, 2])
    live = 0.0
    for c in range(2):
        q = sol.cycles[c].steps[0]["Discharge capacity [A.h]"].entries
        d = abs(rows[c]["discharge_Ah"] - float(q[-1] - q[0])) / float(q[-1] - q[0])
        lli = float(sol.summary_variables["Loss of lithium inventory [%]"][c])
        live = max(live, d, abs(rows[c]["lli_percent"] - lli) / lli)
    say("  (live) 元の関数との相対の差の最大 %.2e" % live)
    return live


def check_lib(a):
    # 温度を渡すので、口 K は K1（与えた温度で等温）にする。25 度なので K0 と同じ計算になる。
    ps = pm.cells.PyBaMMLithiumIon("Mohtat2020", "SPMe", temperature_k=298.15)
    cell = pm.Cell(dict(ps.PUBLISHED_SPEC, side="X1", temp="K1"), ps)
    steps, di = ps.cycle(0.5, 1.0, True)
    rows = pm.degradation.run_fade(cell, steps=steps, discharge_index=di, cycles=2)
    saved = [r for r in read_rows(os.path.join(
        a.saved_dir, "sei_do_mohtat2020_solvent_solvent_diffusivity_spme_c0p5d1_cv_T25_v6-1.csv"))
        if float(r["factor"]) == 1.0]
    worst = 0.0
    for c in range(2):
        for key in ("discharge_Ah", "capacity_Ah", "lli_percent", "sei_loss_Ah", "sei_thickness_nm"):
            s = float(saved[c][key])
            d = abs(rows[c][key] - s) / abs(s)
            worst = max(worst, d)
        say("  サイクル %d  放電 %.10f / %s A.h、在庫の損失 %.8f / %s %%"
            % (c + 1, rows[c]["discharge_Ah"], saved[c]["discharge_Ah"],
               rows[c]["lli_percent"], saved[c]["lli_percent"]))
    say("  (saved) 相対の差の最大 %.2e" % worst)
    sys.path.insert(0, a.old_code)
    import sei_intervention_v6 as si
    st, di, _vmin, _vmax = si.build_cycle(si.prepare_parameters("Mohtat2020", 298.15, None), 0.5, 1.0, True)
    base = float(si.prepare_parameters("Mohtat2020", 298.15, None)["SEI solvent diffusivity [m2.s-1]"])
    r0 = si.run_one("spme", "solvent", "SEI solvent diffusivity [m2.s-1]", 1.0, base, 2, False, 100,
                    "Mohtat2020", st, di, 298.15, None)
    live = 0.0
    for c in range(2):
        for key in ("discharge_Ah", "capacity_Ah", "lli_percent", "sei_loss_Ah", "sei_thickness_nm"):
            live = max(live, abs(rows[c][key] - r0[c][key]) / abs(r0[c][key]))
    say("  (live) 元の関数との相対の差の最大 %.2e" % live)
    return live


def check_core_v4(a):
    """パッケージの土台 core が、元の cellcore_v4.build と同じ模型を組むか（同じ解き方で 0 になるはず）。"""
    sys.path.insert(0, a.old_code)
    import cellcore_v2 as v2
    import cellcore_v3 as v3
    import cellcore_v4 as v4
    worst = 0.0
    cases = [("al", pm.cells.AppiahAlGraphite(cell="d"), 5.0),
             ("ptma", pm.cells.InnocentiPTMA(a.registry, a.innocenti_dir), 0.2)]
    for name, ps, rate in cases:
        spec = dict(ps.PUBLISHED_SPEC)
        if name == "al":
            from pybamm_multichem.cells.appiah2023_al_graphite import TAB1
            el = v2.E2Dilute(tracked=[("Al2Cl7-", -1, TAB1["D2"]), ("AlCl4-", -1, TAB1["D4"])],
                             elim=("EMI+", 1, TAB1["DE"]), bg=ps.p["bg"],
                             c0={"Al2Cl7-": TAB1["c2ref"], "AlCl4-": TAB1["c4ref"]},
                             c_ref={"Al2Cl7-": TAB1["c2ref"], "AlCl4-": TAB1["c4ref"],
                                    "EMI+": TAB1["cEref"]})
            th = v2.T1SolidSolution(ps.th_tab, ps.u_tab)
        else:
            e = ps.elyte("E1")
            el = v2.E1Binary(e.kappa, e.D, e.tdf, e.tplus, e.bg, e.c_ref)
            th = v2.T1SolidSolution(ps.soc_ocv, ps.u_ocv)
        cs0, u0, ce0 = ps.initial()
        # 元の cellcore_v4 は七つ組しか知らないので、v2 で足した口 K を外して渡す
        old = {k: v for k, v in spec.items() if k != "temp"}
        mo, ge = v4.build(old, ps.p, el, v3.F1Single(ps.solid_brugg), th, ps.rx_pos, ps.rx_neg,
                          ps.i0_fn, ps.i0_neg, cs0, u0, ps.D_s, ps.particle_flux, ps.events_fn,
                          nernst_neg=ps.nernst_neg, rext_in_ref=ps.rext_in_ref,
                          q_in_mAh=ps.q_in_mAh, ce0_binary=ce0)
        I = ps.current_density(rate)
        t = np.linspace(0, 3600.0 / rate * ps.T_END_FACTOR, ps.N_T)
        so = pm.backends.core.solve(mo, ge, I, t, t_interp=True)
        res = pm.Cell(spec, ps).discharge(rate, t_interp=True)
        V0 = so[ps.VOLTAGE].entries
        n = min(len(V0), len(res.voltage))
        d = float(np.abs(res.voltage[:n] - V0[:n]).max())
        say("  %s %gC  点 %d / %d、cellcore_v4 との電圧の差の最大 %.2e V"
            % (name, rate, len(res.voltage), len(V0), d))
        worst = max(worst, d)
    return worst


CHECKS = [("core_v4", check_core_v4), ("tianqi", check_tianqi), ("tianqifade", check_tianqifade), ("lco", check_lco),
          ("ptma", check_ptma), ("al", check_al), ("m1", check_m1),
          ("composite", check_composite), ("na", check_na), ("lib", check_lib)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old-code", required=True)
    ap.add_argument("--saved-dir", required=True)
    ap.add_argument("--saved-ssb", required=True)
    ap.add_argument("--registry", default=None,
                    help="省くとパッケージの data/param_registry_v36-1.csv")
    ap.add_argument("--innocenti-dir", default=None,
                    help="省くとパッケージの data/innocenti2023")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    from pybamm_multichem.cells.base import data_path
    from pybamm_multichem.cells.innocenti2023_ptma import INNOCENTI_DIR, REGISTRY_CSV
    if a.registry is None:
        a.registry = data_path(REGISTRY_CSV)
    if a.innocenti_dir is None:
        a.innocenti_dir = data_path(INNOCENTI_DIR)
    os.makedirs(a.out_dir, exist_ok=True)
    base = pm.backends.base.next_free(a.out_dir, "check_reproduction_v2", (".log",))
    pybamm.set_logging_level("ERROR")
    say("check_reproduction_v2.py  %s  PyBaMM %s  pybamm_multichem %s"
        % (time.strftime("%Y-%m-%d %H:%M:%S"), pybamm.__version__, pm.__version__))
    summary = []
    for name, fn in CHECKS:
        if a.only and name not in a.only:
            continue
        say("[%s]" % name)
        t0 = time.time()
        try:
            w = fn(a)
            summary.append((name, "%.2e" % w))
        except pm.Abort as e:
            say("  中止: %s" % e)
            summary.append((name, "中止"))
        say("  （%.0f 秒）" % (time.time() - t0))
    say("")
    say("まとめ（検査ごとの差の最大）")
    for name, w in summary:
        say("  %-10s %s" % (name, w))
    open(base + ".log", "w").write("\n".join(LOG) + "\n")
    print("保存 %s.log" % base)


if __name__ == "__main__":
    main()
