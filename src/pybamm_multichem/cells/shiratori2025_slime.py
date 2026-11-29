"""スライム電池 LiCoO2 | 3D-SLISE（ホウ酸と水の準固体電解質）| Li4Ti5O12（Shiratori ら 2025）。
土台 pybamm_dfn。

出典
  [S] Shiratori ら 2025（Advanced Materials 37, 2505649）。本文、表 1、図 6。
  [M] PyBaMM 同梱の Marquis2019（黒鉛 / LiCoO2）。[S] に無い値を借りるところ。

これまでの 5 本と違い、正極も負極も挿入電極である（負極が金属ではない）。
口 N が N1 の電池を組めるのは土台 pybamm_dfn だけなので、PyBaMM の電池として書く。

開回路電位の作り方（v14 で決めた (a) の筋）
  [S] が出しているのは電池の電圧（正極と負極の差）なので、片方を決めないともう片方が出ない。
  LTO は二相の材料で平らなことが知られており、[S] も 1.55 V と書いている。そこで
    負極 U_LTO(x) = 1.55 + a ln((1-x)/x)      （a = 0.05 V。真ん中は平ら、端だけ立つ）
    正極 U_LCO(y) = 読み取った中点(q) + U_LTO(x(q))
  とする。読み取りは [S] の図 6a-1 の 0.5C の曲線（充電と放電の中点）である。

値の出どころ（三つに分けて書く）

  1. [S] に書いてある値
     正極 LiCoO2 16.8 mg/cm2、負極 Li4Ti5O12 7.7 mg/cm2、容量の比 P/N = 1.7（負極が律速）
     電解質の層 3D-SLISE 厚さ 9 um（水 7 wt%）
     伝導率 2.5 mS/cm（室温）、拡散係数 Li+ 1.85e-11、FSI- 1.21e-11 m2/s
     電位 LCO 3.90 V、LTO 1.55 V（vs Li）、電池 2.35 V
     LTO の理論容量 175 mAh/g、温度 27 度、加圧 30 MPa
     C レートごとの打ち切り  0.5C: 2.5 V、1C: 2.6 V、3C 以上: 2.7 V（充電）、放電は 1.5 V

  2. [S] の値から出した値
     輸率 t+ = 1.85 / (1.85 + 1.21) = 0.604
     1C の電流 = 7.7 mg/cm2 x 175 mAh/g = 1.348 mAh/cm2 → 1 cm2 の電池で 1.348 mA
     正極の厚さ 55 um、負極の厚さ 37 um（担持量 / 活物質の密度 / 活物質の体積の割合 0.6）
     c_max  LCO 51555 mol/m3（[M] の値）、LTO 22500 mol/m3（175 mAh/g と密度 3.5 g/cm3 から）

  3. [S] に無いので借りた値、仮置きした値
     反応速度、固相の拡散係数、電子伝導率  [M] の値（[S] に無い）
     粒の大きさ  LCO 2 um、LTO 1 um（仮置き。[S] は活物質の粒径を書いていない）
     電極の中の電解質の体積の割合 0.3（仮置き）
     電解質の塩の濃度 5000 mol/m3（仮置き。[S] は 3D-SLISE の Li 濃度を書いていない）
     活物質の体積の割合 0.6（仮置き）

論文の七つ組  E1 / S1 / N1 / F1 / G1 / T1 / X0
"""

import csv

import numpy as np
import pybamm

from ..errors import Abort
from .base import PyBaMMParameterSet, data_path, require_file

T_CELL = 300.15                  # 27 度
U_LTO_FLAT = 1.55                # V。[S]
LTO_END = 0.05                   # V。端の立ち上がりの大きさ（仮置き）
LCO_LOADING = 16.8e-3 * 1e4      # g/m2（16.8 mg/cm2）
LTO_LOADING = 7.7e-3 * 1e4       # g/m2
RHO_LCO, RHO_LTO = 5.05e6, 3.5e6  # g/m3
ACTIVE_FRAC = 0.6                # 活物質の体積の割合（仮置き）
ELYTE_FRAC = 0.3                 # 電極の中の電解質の体積の割合（仮置き）
L_SLISE = 9e-6                   # m。[S]
SIGMA_E = 0.25                   # S/m（2.5 mS/cm）。[S]
D_LI = 1.85e-11                  # m2/s。[S] 表 1
D_FSI = 1.21e-11                 # m2/s。[S] 表 1
C_E = 5000.0                     # mol/m3（仮置き）
LTO_CAPACITY = 175.0             # mAh/g。[S]（1C の電流はこれで決める）
Q_CELL = 179.0                   # mAh/g。[S] 図 6a-1 の 0.5C が実際に出した容量（読み取りの端）
C_MAX_LTO = Q_CELL * 3.6 / 96485.33212 * RHO_LTO          # mol/m3
R_P_LCO = 2e-6                   # m（仮置き）
R_P_LTO = 8e-6                   # m。この組で唯一の当てはめの量。C レートの並びに合わせた。
                                 # LTO の一次粒子ではなく、固まりの中の拡散の長さと読むこと。
R_CONTACT = 0.0                  # Ohm（1 cm2 の電池として）。[S] に値は無い。下の覚え書きを見よ
AREA_M2 = 1e-4                   # 1 cm2 の電池として組む
P_OVER_N = 1.7                   # [S]
VCUT = {0.5: 2.5, 1.0: 2.6, 3.0: 2.7, 5.0: 2.7, 10.0: 2.7}   # 充電の上限 [V]。[S]
VMIN = 1.5                       # 放電の下限 [V]。[S] の図 6a-1


MIN_SLOPE = 0.05                 # V。正極の表に必ず持たせる傾き（充填率 1 あたり）


def _monotone(v):
    """v を増える一方にならす（隣どうしを平均する古い方法 PAVA）。"""
    vals = [float(t) for t in v]
    w = [1.0] * len(vals)
    i = 0
    while i < len(vals) - 1:
        if vals[i] <= vals[i + 1]:
            i += 1
            continue
        tot = w[i] + w[i + 1]
        vals[i] = (vals[i] * w[i] + vals[i + 1] * w[i + 1]) / tot
        w[i] = tot
        del vals[i + 1], w[i + 1]
        if i > 0:
            i -= 1
    out = []
    for val, wt in zip(vals, w):
        out += [val] * int(round(wt))
    return np.array(out[:len(v)])


def u_lto(x, end=LTO_END):
    """負極（LTO）の開回路電位。真ん中は 1.55 V で平ら、端だけ立つ。"""
    x = np.clip(np.asarray(x, dtype=float), 1e-6, 1 - 1e-6)
    return U_LTO_FLAT + end * np.log((1 - x) / x)


def cell_ocv(csv_path=None):
    """[S] 図 6a-1 の 0.5C の中点を (容量 [mAh/g], 電池の電圧 [V]) で返す。"""
    path = csv_path or data_path("shiratori2025_fig6a_orange_v1-1.csv")
    require_file(path, "[S] 図 6a-1 の読み取り（0.5C）")
    rows = list(csv.DictReader(open(path)))
    if not rows or "mid_V" not in rows[0]:
        raise Abort("読み取りのファイルの列が違う %s" % path)
    q = np.array([float(r["capacity_mAh_g"]) for r in rows])
    v = np.array([float(r["mid_V"]) for r in rows])
    ok = (q >= 0) & (v > VMIN + 0.02)
    q, v = q[ok], v[ok]
    order = np.argsort(q)
    return q[order], v[order]


def lco_ocp_table(n=201, end=LTO_END):
    """正極（LCO）の開回路電位の表を作る。

    電池の電圧（読み取った中点）に、そのときの負極の開回路電位を足す。
    容量 q（LTO の重さあたり）から、両方の電極の充填率を出す。

      負極  x = 1 - q / Q_CELL        （放電で LTO から Li が抜ける）
      正極  y = y0 + (q / Q_CELL) / P_OVER_N x (LCO の使う幅)

    LCO の使う幅は、[M] の c_max に対して 137 / 274 = 0.5 の半分を P/N で割った分である。
    どこから使うかは [S] に無いので、満充電で y0 = 0.5（よくある LiCoO2 の使い方）と置く。
    """
    q, v = cell_ocv()
    frac = np.clip(q / Q_CELL, 0.0, 1.0)
    x_neg = 1.0 - frac
    span = 0.5 / P_OVER_N                      # 正極が使う充填率の幅
    y_pos = 0.5 + frac * span
    u = v + u_lto(x_neg, end)
    order = np.argsort(y_pos)
    y, u = y_pos[order], u[order]
    keep = np.concatenate(([True], np.diff(y) > 1e-9))
    y, u = y[keep], u[keep]
    # 正極の開回路電位は、充填率が増えると下がる一方でなければならない。読み取りの散らばりで
    # 平らになったり上がったりすると、解けなくなる（平らだと解が決まらない）。
    # 下がる一方にならしたうえで、最低限の傾き MIN_SLOPE を必ず持たせる。
    u = -_monotone(-u)
    u = u - MIN_SLOPE * (y - y[0])
    # 使う幅の外は端の値で伸ばす（PyBaMM が範囲の外を引くことがあるため）
    y = np.concatenate(([0.0], y, [1.0]))
    u = np.concatenate(([u[0]], u, [u[-1]]))
    return y, u


class ShiratoriSlime(PyBaMMParameterSet):
    """[S] の LiCoO2 / 3D-SLISE / Li4Ti5O12 電池。"""

    NAME = "Shiratori2025_Slime"
    PUBLISHED_SPEC = {"elyte": "E1", "salt": "S1", "anode": "N1", "phases": "F1",
                      "geom": "G1", "thermo": "T1", "side": "X0", "temp": "K0"}
    PROVIDES = {"elyte": {"E1"}, "salt": {"S1"}, "anode": {"N1"}, "phases": {"F1"},
                "geom": {"G1"}, "thermo": {"T1"}, "side": {"X0"}, "temp": {"K0", "K1"}}
    REFERENCES = ("[S] Shiratori ら 2025", "[M] PyBaMM の Marquis2019（借りた値）")
    FITTED = (("Li4Ti5O12 の粒の中の拡散の長さ R_P_LTO", R_P_LTO, "m",
               "[S] 図 6a の 0.5、1、3、5C の容量"),)
    MODEL_CLASS = "DFN"
    # [S] 自身は速さの効かない原因に「部材の界面の抵抗」を挙げるので、接触抵抗を使えるように
    # してある（既定は 0 Ω）。ただし、この電池では接触抵抗では C レートの並びは出ない。
    # 平らな電位の電池を 1.5 V で切るので、オームの降下は効かないか、いきなり全部を殺すかの
    # どちらかになる（80 Ω で 5C だけ 172、150 Ω で 5C が 2 mAh/g）。実測のように少しずつ
    # 減るのは、粒の中の拡散が追いつかなくなる形である。R_P_LTO を見よ。
    MODEL_OPTIONS = {"contact resistance": "true"}

    def __init__(self, active_frac=ACTIVE_FRAC, elyte_frac=ELYTE_FRAC, c_e=C_E,
                 r_p_pos=R_P_LCO, r_p_neg=R_P_LTO, lto_end=LTO_END, d_e=D_LI,
                 contact_ohm=R_CONTACT):
        if not 0 < active_frac < 1 or not 0 < elyte_frac < 1:
            raise Abort("体積の割合は 0 と 1 のあいだ")
        if active_frac + elyte_frac > 1.0:
            raise Abort("活物質と電解質の体積の割合の和が 1 を超える")
        self.active_frac, self.elyte_frac, self.c_e = active_frac, elyte_frac, float(c_e)
        self.r_p_pos, self.r_p_neg, self.lto_end, self.d_e = r_p_pos, r_p_neg, lto_end, float(d_e)
        self.contact_ohm = float(contact_ohm)
        self.l_pos = LCO_LOADING / (RHO_LCO * active_frac)
        self.l_neg = LTO_LOADING / (RHO_LTO * active_frac)
        self.capacity_Ah = LTO_LOADING * AREA_M2 * LTO_CAPACITY * 1e-3     # A.h
        self.t_plus = D_LI / (D_LI + D_FSI)

    def one_c_amp(self):
        """1C の電流 [A]（負極の理論容量から）。"""
        return self.capacity_Ah

    def parameter_values(self, c_rate=1.0):
        """c_rate は充電の上限を選ぶために使う（[S] は C レートごとに上限が違う）。"""
        p = pybamm.ParameterValues("Marquis2019")
        y_tab, u_pos = lco_ocp_table(end=self.lto_end)
        x_tab = np.linspace(1e-4, 1 - 1e-4, 201)
        u_neg = u_lto(x_tab, self.lto_end)

        def ocp_pos(sto):
            return pybamm.Interpolant(y_tab, u_pos, sto, name="LCO OCP", interpolator="linear")

        def ocp_neg(sto):
            return pybamm.Interpolant(x_tab, u_neg, sto, name="LTO OCP", interpolator="linear")

        vmax = VCUT.get(round(float(c_rate), 1), 2.7)
        p.update({
            # 形
            "Electrode height [m]": 0.01, "Electrode width [m]": 0.01,
            "Positive electrode thickness [m]": self.l_pos,
            "Negative electrode thickness [m]": self.l_neg,
            "Separator thickness [m]": L_SLISE,
            "Positive particle radius [m]": self.r_p_pos,
            "Negative particle radius [m]": self.r_p_neg,
            "Positive electrode active material volume fraction": self.active_frac,
            "Negative electrode active material volume fraction": self.active_frac,
            "Positive electrode porosity": self.elyte_frac,
            "Negative electrode porosity": self.elyte_frac,
            "Separator porosity": 1.0,
            # 活物質
            "Maximum concentration in negative electrode [mol.m-3]": C_MAX_LTO,
            "Negative electrode OCP [V]": ocp_neg,
            "Positive electrode OCP [V]": ocp_pos,
            "Initial concentration in negative electrode [mol.m-3]": C_MAX_LTO * (1 - 1e-3),
            # 電解質（3D-SLISE）
            "Initial concentration in electrolyte [mol.m-3]": self.c_e,
            "Cation transference number": self.t_plus,
            "Electrolyte conductivity [S.m-1]": SIGMA_E,
            "Electrolyte diffusivity [m2.s-1]": self.d_e,
            # 運転の条件
            "Ambient temperature [K]": T_CELL, "Initial temperature [K]": T_CELL,
            "Reference temperature [K]": T_CELL,
            "Upper voltage cut-off [V]": vmax, "Lower voltage cut-off [V]": VMIN,
            "Nominal cell capacity [A.h]": self.capacity_Ah,
            "Current function [A]": self.capacity_Ah,
            "Contact resistance [Ohm]": self.contact_ohm,
        }, check_already_exists=False)
        # 満充電では負極が満杯、正極は使う幅の下の端（y = 0.5）にいる
        p.update({"Initial concentration in positive electrode [mol.m-3]":
                  p["Maximum concentration in positive electrode [mol.m-3]"] * 0.5})
        return p

    def cycle(self, c_rate=1.0, cv=True):
        """1 サイクルの手順（[S] の図 6 の条件。CC-CV 充電、CC 放電）。"""
        vmax = VCUT.get(round(float(c_rate), 1), 2.7)
        cv_frac = {0.5: 0.45, 1.0: 0.8, 3.0: 2.4, 5.0: 4.0, 10.0: 8.0}.get(
            round(float(c_rate), 1), c_rate * 0.8)
        steps = ["Charge at %gC until %g V" % (c_rate, vmax)]
        if cv:
            steps.append("Hold at %g V until %.6g A" % (vmax, cv_frac * self.capacity_Ah))
        steps.append("Discharge at %gC until %g V" % (c_rate, VMIN))
        return tuple(steps), len(steps) - 1
