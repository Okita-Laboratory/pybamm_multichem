"""デュアルイオン電池 Li | LiPF6 系の電解液 | PTMA（Innocenti ら 2023）。土台 core。

出典
  [I] A. Innocenti ら, J. Power Sources 580, 233429 (2023)。式は Table 1、値は Table 2、
      電解液の関数は補足資料 S69-S72。
  [Z] Zenodo 10.5281/zenodo.8348590。開回路電位 OCV curve.mat と、実測と COMSOL の結果。
  帳簿 param_registry_v35 の出力（system = PTMA の行）。値はここから読む。

論文の七つ組  E1 / S2 / N2 / F1 / G1 / T1 / X0
この組が値を持つ閉じ方  E1、S2、N2、F1 と F2、G1、T1、X0 と M1
  F2 の値（f2、sigma2、g）は帳簿に無いので、呼ぶ側が名指しで渡す。

設定（setting）
  mphfile  [Z] の COMSOL のファイルの設定。i0 = F k_pos sqrt(c_s (c_max - c_s)) sqrt(c_e/c_ref)、
           k_pos 1e-7 m/s、固相の伝導率に補正なし、Li 負極の i0 50 A/m2、初期の SOC 0.999
  paper    [I] の本文と Table 2。i0 は帳簿の i0_pos で一定、固相の伝導率に Bruggeman、
           Li 負極の i0 は帳簿の i0_Li、初期の SOC 1.0
dualion_innocenti_v7 と cellcore_check2_v5（build_ptma_core）の式と同じである。
"""

import csv

import numpy as np
import pybamm
import scipy.io

from ..closures import E1Binary, F1Single, F2TwoPhase, T1SolidSolution
from ..constants import F
from ..errors import Abort
from .base import CoreParameterSet, data_path, require_file

REGISTRY_CSV = "param_registry_v36-1.csv"      # パッケージに入れた帳簿（data/ の下）。v34 で v36 にした
INNOCENTI_DIR = "innocenti2023"                # Innocenti ら 2023 の公開データ（data/ の下）

FROM_REGISTRY = ["A", "L_sep", "L_pos", "eps_sep", "eps_pos", "eps_s", "c_max",
                 "c_ref", "bg", "alpha", "a_s", "D_s", "i0_pos", "i0_Li", "R_p",
                 "sigma", "R_ext", "T", "f_conn", "C_dl"]
MPH = {"k_pos": 1e-7, "i0_Li": 50.0}    # [Z] dmodel.xml の最終値
MASS_G_AI42 = 3.774e-3 * 2.545          # [Z] mass_loading 3.774 mg/cm2 x 2.545 cm2
L0_MG = 3.774                           # [Z] mass_loading mg/cm2
L0_POS = 62.6e-6                        # 帳簿 v36 の厚さ。[15] の模型ファイルの値（v33 までは 65.6e-6）。
                                        # 実測 8 件で 62.6 の方が近い（discharge_vs_measured_v2）
Q1C_MAH_G = 111.0                       # [25] の 1C の定義（理論容量）


def read_registry(path):
    """帳簿の CSV から system = PTMA の 20 個を読む。足りなければ止める。"""
    require_file(path, "帳簿の CSV")
    got = {}
    with open(path) as fh:
        for r in csv.DictReader(fh):
            if r.get("system") != "PTMA" or not r.get("key"):
                continue
            if r["key"] in FROM_REGISTRY:
                try:
                    got[r["key"]] = float(r["value"])
                except ValueError:
                    raise Abort("帳簿の %s の値が読めない（%r）" % (r["key"], r["value"]))
    miss = [k for k in FROM_REGISTRY if k not in got]
    if miss:
        raise Abort("帳簿に %d 個足りない: %s" % (len(miss), "、".join(miss)))
    return got


def load_ocv(data_dir):
    import os
    path = require_file(os.path.join(data_dir, "OCV curve.mat"), "開回路電位のファイル")
    d = scipy.io.loadmat(path)["Data5"]
    soc, u = d[:, 0], d[:, 1]
    order = np.argsort(soc)
    soc, u = soc[order], u[order]
    keep = np.concatenate([[True], np.diff(soc) > 0])
    return soc[keep], u[keep]


class InnocentiPTMA(CoreParameterSet):
    NAME = "Innocenti2023_PTMA"
    PUBLISHED_SPEC = {"elyte": "E1", "salt": "S2", "anode": "N2", "phases": "F1",
                      "geom": "G1", "thermo": "T1", "side": "X0", "temp": "K0"}
    PROVIDES = {"elyte": {"E1"}, "salt": {"S2"}, "anode": {"N2"},
                "phases": {"F1", "F2"}, "geom": {"G1"}, "thermo": {"T1"},
                "side": {"X0", "M1"}, "temp": {"K0"}}
    REFERENCES = ("[I] Innocenti ら, J. Power Sources 580, 233429 (2023)",
                  "[Z] Zenodo 10.5281/zenodo.8348590")
    rx_pos, rx_neg = "PTMA_anion", "Li_metal"
    nernst_neg = False
    rext_in_ref = True
    q_in_mAh = True
    VOLTAGE = "V_ref"
    T_END_FACTOR = 1.05
    N_T = 3000

    def __init__(self, registry_csv=None, data_dir=None, setting="mphfile"):
        # 省略したときは、パッケージに入れた帳簿（data/param_registry_v36-1.csv）と
        # Innocenti ら 2023 の公開データ（data/innocenti2023/）を使う（v33）。
        # どちらも無ければ止まる。
        if registry_csv is None:
            registry_csv = data_path(REGISTRY_CSV)
        if data_dir is None:
            data_dir = data_path(INNOCENTI_DIR)
        if setting not in ("mphfile", "paper"):
            raise Abort("setting は mphfile か paper（%r）" % setting)
        P = read_registry(registry_csv)
        if not (0.0 < P["f_conn"] <= 1.0):
            raise Abort("f_conn が %r である。0 より大きく 1 以下" % P["f_conn"])
        self.setting = setting
        self.p = dict(P)
        # 繋がっている割合を c_max に掛ける（dualion_innocenti_v6 から）
        self.p["c_max"] = P["c_max"] * P["f_conn"]
        self.mass_g = MASS_G_AI42
        self.soc_ocv, self.u_ocv = load_ocv(data_dir)
        self.soc0 = 0.999 if setting == "mphfile" else 1.0
        self.solid_brugg = setting == "paper"
        self.i0_neg = MPH["i0_Li"] if setting == "mphfile" else P["i0_Li"]

    # ---- 電池の寸法を変える ------------------------------------------------
    def for_coin(self, loading_mg_cm2, area_cm2):
        """[25] のコイン電池の目付と面積に合わせた写し（dualion_fade_v11 の p0 と同じ）。"""
        import copy
        new = copy.copy(self)
        new.p = dict(self.p)
        new.p["A"] = area_cm2 * 1e-4
        new.p["L_pos"] = L0_POS * loading_mg_cm2 / L0_MG
        new.mass_g = loading_mg_cm2 * 1e-3 * area_cm2
        return new

    def coin_reservoir_volume(self, electrolyte_ul=70.0):
        """電解液 electrolyte_ul [uL] から、計算する柱の空隙を引いたたまりの体積 [m3]。"""
        p = self.p
        v_pore = p["A"] * (p["eps_sep"] * p["L_sep"] + p["eps_pos"] * p["L_pos"])
        v_res = electrolyte_ul * 1e-9 - v_pore
        if v_res <= 0:
            raise Abort("電解液 %.1f uL が計算する柱の空隙 %.1f uL より少ない"
                        % (electrolyte_ul, v_pore * 1e9))
        return v_res

    # ---- 口の閉じ方 --------------------------------------------------------
    def elyte(self, eid):
        if eid != "E1":
            raise Abort("この組が値を持つ電解質の閉じ方は E1 だけ（%s）" % eid)
        T = self.p["T"]

        def kap(cc):
            cm = cc / 1000
            return (0.1 * 0.798 * (1 + (T - 228)) * cm
                    * (1 - 1.22 * cm ** 0.5
                       + 0.509 * (1 - 0.004 * np.exp(1000 / T)) * cm)
                    / (1 + cm ** 4 * (0.00379 * np.exp(1000 / T))))

        def dif(cc):
            cm = cc / 1000
            return (1e-10 * 1470 * pybamm.exp(1.33 * cm) * np.exp(-1690 / T)
                    * pybamm.exp(-563 / T * cm))

        def tdf(cc):
            cm = cc / 1000
            return (-5.58 + 7.17 * cm + 0.038 * T + 1.91 * cm ** 2
                    - 0.0665 * cm * T - 5.08e-5 * T ** 2 + 0.11 * cm ** 3
                    - 0.0061 * cm ** 2 * T + 1.51e-4 * cm * T ** 2)

        def tp(cc):
            cm = cc / 1000
            return (-7.91 + 0.245 * cm + 0.0528 * T + 0.698 * cm ** 2
                    - 0.0108 * cm * T - 8.21e-5 * T ** 2 + 7.43e-4 * cm ** 3
                    - 0.00222 * cm ** 2 * T + 3.07e-5 * cm * T ** 2)

        return E1Binary(kap, dif, tdf, tp, self.p["bg"], self.p["c_ref"])

    def solid(self, fid, f2=None, sigma2=None, g=None):
        if fid == "F1":
            if (f2, sigma2, g) != (None, None, None):
                raise Abort("F1 には f2、sigma2、g を渡さない")
            return F1Single(self.solid_brugg)
        if fid == "F2":
            if None in (f2, sigma2, g):
                raise Abort("F2 には f2、sigma2、g の三つが要る。帳簿に無いので名指しで渡す")
            return F2TwoPhase(self.solid_brugg, f2, sigma2, g)
        raise Abort("固相の閉じ方 %s は無い" % fid)

    def thermo(self, tid):
        if tid != "T1":
            raise Abort("この組が値を持つ熱力学の閉じ方は T1 だけ（%s）" % tid)
        return T1SolidSolution(self.soc_ocv, self.u_ocv)

    # ---- 核に渡す関数 ------------------------------------------------------
    def i0_fn(self, cs_surf, c_max, conc_pos):
        if self.setting == "mphfile":
            return (F * MPH["k_pos"] * pybamm.sqrt(cs_surf * (c_max - cs_surf))
                    * pybamm.sqrt(conc_pos["c"] / self.p["c_ref"]))
        return pybamm.Scalar(self.p["i0_pos"])

    def D_s(self, c_s, cs_surf, c_max):
        return self.p["D_s"], self.p["D_s"]

    def particle_flux(self, j):
        # 粒子から出る陰イオンの量が流れた電荷に一致する形（dualion_innocenti v2 (a)）
        p = self.p
        return p["a_s"] * j * p["R_p"] / (3 * p["eps_s"] * F)

    def events_fn(self, V):
        return [pybamm.Event("sto", V["sto_surf_min"] - 1e-4),
                pybamm.Event("ce", V["c_min"] - 1.0)]

    def capacity_total(self):
        p = self.p
        return p["A"] * p["eps_s"] * p["L_pos"] * p["c_max"] * F     # C

    def initial(self, v_res=0.0):
        """(cs0, u0, ce0)。[I] S68。たまり v_res [m3] があれば分母に足す。"""
        p = self.p
        Qcap = self.capacity_total()
        v_pore = p["A"] * (p["eps_sep"] * p["L_sep"] + p["eps_pos"] * p["L_pos"])
        ce0 = p["c_ref"] * (1 - self.soc0 * Qcap / F / (p["c_ref"] * (v_pore + v_res)))
        if ce0 <= 0:
            raise Abort("満充電で塩が足りない（c_e0 = %.1f mol/m3）" % ce0)
        cs0 = p["c_max"] * self.soc0
        u0 = float(np.interp(self.soc0, self.soc_ocv, self.u_ocv))
        return cs0, u0, ce0

    def current_density(self, c_rate, definition="model"):
        """model     模型の容量（c_max eps_s L_pos）を 1 時間で流す電流
        measured  [25] の 1C の定義（111 mA/g）。質量は mass_g"""
        if definition == "model":
            return c_rate * (self.capacity_total() / 3600) / self.p["A"]
        if definition == "measured":
            return c_rate * Q1C_MAH_G * self.mass_g * 1e-3 / self.p["A"]
        raise Abort("1C の定義は model か measured（%r）" % definition)

    def capacity(self, sol):
        return sol["Q [mAh]"].entries / self.mass_g, "mAh/g"
