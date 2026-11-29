"""アルミニウムイオン電池 Al | EMIMCl-AlCl3 | グラフェン膜（Chen ら 2017）。土台 core。

出典
  [C] Chen ら 2017（Science Advances 3, eaao7233）。本文と補足。
  [A] Appiah ら 2023。電解質の値（Table 1）と、[C] に無い正極の値を借りるところ。

[C] の電池は [A] と同じ電解液（AlCl3-[EMIm]Cl、モル比 1.3）で、負極も同じ Al 金属である。
違うのは正極で、黒鉛ではなく三次元のグラフェン膜（GF-HC）である。そのため、電解質の口 E2 と
負極の口 N2 は [A] の値をそのまま使い、正極の値だけを入れ替える。

値の出どころ（三つに分けて書く。借り物と当てはめを混ぜない）

  1. [C] に書いてある値
     正極の担持量        1 mg/cm2
     分離膜              ガラス繊維 435 um（Whatman 934-AH）
     電解液              50 uL、AlCl3 / [EMIm]Cl = 1.3、伝導率 15 mS/cm（298 K）
     負極                Al 箔 20 um
     充電の上限          2.5 V
     容量                0.1 から 2 A/g で 115 +- 3 mAh/g、6 A/g で 120 mAh/g
     正極の拡散係数      2.025e-14 cm2/s（CV）、3e-14 cm2/s（EIS）
     膜の密度            1.2 から 1.5（単位は下に書く）
     開回路電位          補足の図 S11B の充電と放電の中点（extract_chen2017_v2.py で読み取り）

  2. [C] の値から出した値
     正極の厚さ    担持量 / 膜の密度 = 1 mg/cm2 / 1.35 g/cm3 = 7.4 um
     正極の空隙率  1 - 膜の密度 / 黒鉛の密度 = 1 - 1.35 / 2.26 = 0.40
     c_max         測った容量 115 mAh/g と黒鉛の密度から 9696 mol/m3
                   （115 mAh/g = 414 C/g、414 / F = 4.29e-3 mol/g、それに黒鉛の密度を掛ける。
                   c_max は固相の体積あたりなので、膜の密度ではなく黒鉛の密度を使う）
     膜の密度について、[C] は「1.2 to 1.5 mg cm-3」と書いている。この値では担持量 1 mg/cm2 の
     電極が 7 m を超えるので、g/cm3 の書き誤りと読んだ。厚さ 6.7 から 8.3 um になり、
     [C] の SEM の写真と合う。これはこちらの読みである。

  3. [C] に無いので [A] から借りた値、またはこちらで決めた値
     交換電流密度 i0p 1.96 A/m2（[A] Table 2。[C] に無い）
     負極の i0n 10 A/m2、分離膜の空隙率 0.9、ブラッグマン 1（[A] と同じ置き方）
     粒の大きさ R_p    [C] に無い。測った C レート特性に合わせて 10 nm にした。
                       0.1 A/g と 6 A/g の容量は、R_p = 2.7 / 5 / 10 / 20 nm で
                       (108.6, 108.8) / (111.9, 112.5) / (113.8, 109.3) / (114.3, 92.9) mAh/g となり、
                       実測の (115 +- 3, 120) に近いのは 5 から 10 nm である。
                       [C] の HRTEM はグラフェンの壁を 8 層ほど（0.34 nm x 8 = 2.7 nm）と書いており、
                       10 nm はその数倍にあたる。この値だけは当てはめで決めた量である。

論文の七つ組  E2 / S3 / N2 / F1 / G1 / T1 / X0
この組が値を持つ閉じ方  上の七つ組だけ。口 X の式は [C] に無い（R1 は [A] の電池で作った式）。
"""

import csv

import numpy as np
import pybamm

from ..closures import E2Dilute, F1Single, T1SolidSolution
from ..constants import F
from ..errors import Abort
from .base import CoreParameterSet, data_path, require_file
from .appiah2023_al_graphite import TAB1, TAB2, RHO_G

T = 298.15
C1_MA_G = 120.0                      # 1C の定義 [mA/g]。[A] と同じ
VMIN = 0.5                           # 止める電圧 [V]
L_SEP = 435e-6                       # [C] 分離膜の厚さ
LOADING = 10.0                       # g/m2。[C] 担持量 1 mg/cm2 = 10 g/m2
RHO_FILM = 1.35e6                    # g/m3。[C] の 1.2 から 1.5 の真ん中（上の 2 を見よ）
D_S_CV = 2.025e-18                   # m2/s。[C] 補足 図 S12（CV から）
D_S_EIS = 3.0e-18                    # m2/s。[C] 補足 図 S12（EIS から）
Q_MEAS = 115.0                       # mAh/g。[C] 補足 図 S11A（0.1 から 2 A/g）
R_P_DEFAULT = 10e-9                  # m。[C] に無い。C レート特性に合わせて決めた（下を見よ）
HYS_OK = 0.6                         # V。中点を開回路電位とみなす範囲（開きがこれ以下）


def _monotone(x, y):
    """y を x の増加に対して増える形にならす（隣どうしを平均する古い方法 PAVA）。

    読み取りの散らばりで上下するが、開回路電位は theta に対して増える一方のはずなので、
    向きに合わない点を隣と平均してならす。山や谷を作らないので、形は変えない。
    """
    v = [float(t) for t in y]
    w = [1.0] * len(v)
    i = 0
    while i < len(v) - 1:
        if v[i] <= v[i + 1]:
            i += 1
            continue
        tot = w[i] + w[i + 1]
        v[i] = (v[i] * w[i] + v[i + 1] * w[i + 1]) / tot
        w[i] = tot
        del v[i + 1], w[i + 1]
        if i > 0:
            i -= 1
    out, k = [], 0
    for val, wt in zip(v, w):
        out += [val] * int(round(wt))
        k += int(round(wt))
    return np.array(out[:len(y)])


def ocv_table(csv_path=None, hys_ok=HYS_OK):
    """図 S11B の読み取りから (theta, U, 出どころ, 使わなかった点の数) を作る。

    theta は正極に入っている AlCl4- の割合である。放電で容量が増えるほど theta は減るので、
    theta = 1 - 容量 / 容量の最大 とする。U は充電と放電の中点である。

    中点を開回路電位とみなせるのは、充電と放電の開きが小さいところだけなので、
    開きが hys_ok より大きい点は使わない（端が落ちる）。残りは theta に対して増える一方に
    ならし、表の外側（落とした端）は、残った端の値をそのまま伸ばす。
    伸ばした部分では、電圧は分極だけで決まることになる。
    """
    path = csv_path or data_path("chen2017_figS11b_v2-1.csv")
    require_file(path, "[C] 図 S11B の読み取り")
    rows = list(csv.DictReader(open(path)))
    need = {"capacity_mAh_g", "charge_V", "discharge_V", "mid_V", "hysteresis_V"}
    if not rows or not need <= set(rows[0]):
        raise Abort("読み取りのファイルの列が違う %s" % path)
    q = np.array([float(r["capacity_mAh_g"]) for r in rows])
    u = np.array([float(r["mid_V"]) for r in rows])
    hys = np.abs(np.array([float(r["hysteresis_V"]) for r in rows]))
    if len(q) < 50:
        raise Abort("読み取りの点が少ない（%d）" % len(q))
    th_all = 1.0 - q / q.max()
    keep = hys <= hys_ok
    if keep.sum() < 20:
        raise Abort("開きが %.2f V 以下の点が %d しかない" % (hys_ok, int(keep.sum())))
    th, uu = th_all[keep], u[keep]
    order = np.argsort(th)
    th, uu = th[order], uu[order]
    ok = np.concatenate(([True], np.diff(th) > 1e-9))
    th, uu = th[ok], uu[ok]
    uu = _monotone(th, uu)
    # 落とした端は、残った端の値をそのまま伸ばす
    if th[0] > 0.0:
        th = np.concatenate(([0.0], th))
        uu = np.concatenate(([uu[0]], uu))
    if th[-1] < 1.0:
        th = np.concatenate((th, [1.0]))
        uu = np.concatenate((uu, [uu[-1]]))
    src = ("[C] 補足 図 S11B の中点。開きが %.2f V 以下の %d 点（容量 %.1f から %.1f mAh/g）を使い、"
           "theta に対して増える一方にならし、外側は端の値で伸ばした"
           % (hys_ok, int(keep.sum()), q[keep].min(), q[keep].max()))
    return th, uu, src, int((~keep).sum())


class ChenAlGraphene(CoreParameterSet):
    """[C] の Al | AlCl3-[EMIm]Cl | グラフェン膜。"""

    NAME = "Chen2017_AlGraphene"
    PUBLISHED_SPEC = {"elyte": "E2", "salt": "S3", "anode": "N2", "phases": "F1",
                      "geom": "G1", "thermo": "T1", "side": "X0", "temp": "K0"}
    PROVIDES = {"elyte": {"E2"}, "salt": {"S3"}, "anode": {"N2"}, "phases": {"F1"},
                "geom": {"G1"}, "thermo": {"T1"}, "side": {"X0"}, "temp": {"K0"}}
    BACKEND = "core"
    REFERENCES = ("[C] Chen ら 2017", "[A] Appiah ら 2023（電解質と借りた値）")
    FITTED = (("粒の大きさ R_p", R_P_DEFAULT, "m", "[C] の 0.1 から 2 A/g の容量"),)
    rx_pos, rx_neg = "graphite_anion", "Al_metal"
    nernst_neg = True
    rext_in_ref = False
    q_in_mAh = False
    solid_brugg = False
    VOLTAGE = "V"
    T_END_FACTOR = 1.2
    N_T = 4000

    def __init__(self, rho_film=RHO_FILM, r_p=R_P_DEFAULT, ds="const", i0p=TAB2["i0p"],
                 i0n=10.0, eps_sep=0.9, brugg=1.0, theta0_margin=0.002, d_s=D_S_CV):
        if ds != "const":
            raise Abort("[C] は拡散係数を 1 つしか出していないので ds は const だけ（%r）" % ds)
        if not 0 < rho_film:
            raise Abort("膜の密度は正（%r）" % rho_film)
        self.ds, self.d_s, self.rho_film, self.r_p = ds, float(d_s), float(rho_film), float(r_p)
        self.i0p = float(i0p)
        L_pos = LOADING / self.rho_film                      # 担持量 / 密度
        poro = 1.0 - self.rho_film / RHO_G                   # 黒鉛の密度に対する空隙
        if not 0 < poro < 1:
            raise Abort("空隙率が %r になった。膜の密度を見直す" % poro)
        eps_s = 1.0 - poro
        a_v = 3 * eps_s / self.r_p
        # c_max は固相の体積あたりの濃度なので、膜の密度ではなく黒鉛の密度で出す。
        # こうすると 容量 = c_max eps_s L_pos F / 担持量 が測った 115 mAh/g に戻る。
        c_max = Q_MEAS * 3.6 / F * RHO_G                     # mol/m3
        self.p = {"A": 1.0, "L_sep": L_SEP, "L_pos": L_pos,
                  "eps_sep": eps_sep, "eps_pos": poro, "eps_s": eps_s,
                  "c_max": c_max, "bg": brugg, "alpha": 0.5,
                  "a_s": a_v, "R_p": self.r_p, "sigma": TAB2["sigma"],
                  "R_ext": 0.0, "T": T}
        self.i0_neg = i0n
        self.th_tab, self.u_tab, self.ocv_source, self.ocv_nhys = ocv_table()
        self.theta0 = self.th_tab.max() - theta0_margin
        self.mass_area = self.rho_film * L_pos               # g/m2（= 担持量 10 g/m2）

    def elyte(self, eid):
        if eid != "E2":
            raise Abort("この組が値を持つ電解質の閉じ方は E2 だけ（%s）" % eid)
        return E2Dilute(
            tracked=[("Al2Cl7-", -1, TAB1["D2"]), ("AlCl4-", -1, TAB1["D4"])],
            elim=("EMI+", +1, TAB1["DE"]), bg=self.p["bg"],
            c0={"Al2Cl7-": TAB1["c2ref"], "AlCl4-": TAB1["c4ref"]},
            c_ref={"Al2Cl7-": TAB1["c2ref"], "AlCl4-": TAB1["c4ref"], "EMI+": TAB1["cEref"]})

    def solid(self, fid, **kw):
        if fid != "F1" or kw:
            raise Abort("この組が値を持つ固相の閉じ方は F1 だけ（%s）" % fid)
        return F1Single(self.solid_brugg)

    def thermo(self, tid):
        if tid != "T1":
            raise Abort("この組が値を持つ熱力学の閉じ方は T1 だけ（%s）" % tid)
        return T1SolidSolution(self.th_tab, self.u_tab)

    def i0_fn(self, cs_surf, c_max, conc_pos):
        th = cs_surf / c_max
        th_c = pybamm.maximum(pybamm.minimum(th, 1 - 1e-9), 1e-9)
        c4n = conc_pos["AlCl4-"] / TAB1["c4ref"]
        return (self.i0p * pybamm.sqrt(pybamm.maximum(c4n, 1e-12))
                * pybamm.sqrt(th_c * (1 - th_c) / 0.25))

    def D_s(self, c_s, cs_surf, c_max):
        return self.d_s, self.d_s

    def particle_flux(self, j):
        p = self.p
        return p["a_s"] * j * p["R_p"] / (3 * p["eps_s"] * F)

    def events_fn(self, V):
        return [pybamm.Event("V", V["V"] - VMIN),
                pybamm.Event("theta", V["sto_surf_min"] - self.th_tab.min() - 1e-4),
                pybamm.Event("c4", V["c_AlCl4-_min"] - 1.0),
                pybamm.Event("c2", V["c_Al2Cl7-_min"] - 1.0)]

    def initial(self, v_res=0.0):
        if v_res:
            raise Abort("この組はたまりを持たない")
        u0 = float(np.interp(self.theta0, self.th_tab, self.u_tab))
        return self.theta0 * self.p["c_max"], u0, None

    def current_density(self, c_rate, definition="paper"):
        if definition != "paper":
            raise Abort("1C の定義は paper（120 mA/g）だけ（%r）" % definition)
        return c_rate * C1_MA_G * 1e-3 * self.mass_area

    def capacity(self, sol):
        return sol["Q"].entries / 3.6 / self.mass_area, "mAh/g"

    def rate_of_a_per_g(self, a_per_g):
        """[C] の電流密度 [A/g] を C レートに直す（1C = 120 mA/g）。"""
        return a_per_g * 1000.0 / C1_MA_G
