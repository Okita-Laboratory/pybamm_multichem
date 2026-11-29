"""アルミニウムイオン電池 Al | EMIMCl-AlCl3 | アントラキノン（Zhou ら 2021）。土台 core。

出典
  [Z] Zhou ら 2021（Cell Reports Physical Science 2, 100354）。
  [A] Appiah ら 2023。電解質の値（Table 1）と、[Z] に無い値を借りるところ。

[Z] の電池は、これまでのアルミニウムイオン電池（[A] の黒鉛、[Chen 2017] のグラフェン）と
正極の働き方が違う。黒鉛とグラフェンは陰イオン AlCl4- が入る（口 S は S3）が、
[Z] の有機正極 AQ には Al3+ が入る。電解液の中で Al3+ は Al2Cl7- の形でいるので、
正極で起きることは、電解液から見ると負極の Al の溶解と同じである。

  正極（充電の向き）  Al[AQ] + 7 AlCl4- -> AQ + 4 Al2Cl7- + 3 e-
  負極（充電の向き）  4 Al2Cl7- + 3 e- -> Al + 7 AlCl4-

二つの電極の化学量数が打ち消し合うので、電解液の組成は正味で変わらない。黒鉛の電池では
AlCl4- が正極に取り込まれたままになるので、電解液が減っていく。同じアルミニウムイオン電池でも、
電解液が減るか減らないかが違う。

口 S はどちらも S3 である。パッケージは口 S を反応の化学量数から決めており、
名前のついた化学種（AlCl4- や Al2Cl7-）で書いた反応はすべて S3（化学量数ごとの湧き出し）になる。
S1（揺り椅子）と S2（陰イオンの挿入）は、電解質を陽イオンと陰イオンの二つだけで表す口 E1 の
ための呼び名である。したがって「揺り椅子かどうか」は口 S ではなく、二つの電極の化学量数が
打ち消し合うかどうかで見ることになる。

値の出どころ（三つに分けて書く）

  1. [Z] に書いてある値
     正極の担持量      12 から 16 mg/cm2（合剤。AQ は重さで 8 割）
     電解液            AlCl3 / [EMIm]Cl = 1.5
     電圧の窓          0.1 から 2.1 V
     理論容量          257 mAh/g（AQ 1 分子に電子 2 個）
     測った容量        20 mA/g で 229、30 で 226、50 で 219、100 で 211、200 で 190、500 で 166 mAh/g
     放電と充電の平ら  1.1 V と 1.2 V（開き 0.1 V）
     粒の形            細い棒（直径はサブミクロン、長さ 10 から 50 um）
     開回路電位        図 2A の放電曲線に分極の半分を足したもの（extract_zhou2021_v1.py で読み取り）

  2. [Z] の値から出した値
     c_max        11527 mol/m3（空いている席の濃度の最大）（電子 1 個を 1 モルと数える。合剤の固相の密度 1.5 g/cm3、
                  その 8 割が AQ、AQ 1 分子に電子 2 個から。容量に直すと 257.4 mAh/g で
                  [Z] の理論容量に戻る）
     正極の厚さ   156 um（合剤 14 mg/cm2、合剤の密度 1.5 g/cm3、空隙率 0.4 から）
     AQ の担持量  11.2 mg/cm2（合剤 14 mg/cm2 の 8 割）

  3. [Z] に無いので借りた値、当てはめた値
     電解質の値 TAB1    [A] の Table 1（[A] は AlCl3 比 1.3、[Z] は 1.5。濃度は [Z] に無い）
     交換電流密度 i0p   1.96 A/m2（[A]）
     負極の i0n、分離膜の空隙率、ブラッグマン  [A] と同じ置き方
     合剤の密度と空隙率  有機の合剤としてよくある値を置いた（[Z] に無い）
     粒の大きさ R_p     0.25 um（[Z] の「直径はサブミクロン」の棒の半径として）
     固相の拡散係数 D_s [Z] に無い。1e-15 m2/s を置いた。実測に合わせて決めてはいない
                        （速い電流では電解液が先に運べなくなるので、D_s で合わせられない）
  この組には、実測に合わせて決めた値は無い（FITTED は空）

論文の七つ組  E2 / S3 / N2 / F1 / G1 / T1 / X0
"""

import csv

import numpy as np
import pybamm

from ..closures import E2Dilute, F1Single, T1SolidSolution
from ..constants import F
from ..errors import Abort
from .base import CoreParameterSet, data_path, require_file
from .appiah2023_al_graphite import TAB1, TAB2

T = 298.15
M_AQ = 208.21                        # g/mol。9,10-アントラキノン C14H8O2
RHO_AQ = 1.44e6                      # g/m3。アントラキノンの密度
N_E = 2.0                            # AQ 1 分子あたりの電子の数（理論容量 257 mAh/g に当たる）
C1_MA_G = 257.0                      # 1C の定義 [mA/g]（理論容量）
VMIN, VMAX = 0.1, 2.1                # [Z] の電圧の窓
L_SEP = 435e-6                       # m。[Z] に無いので [Chen 2017] と同じガラス繊維を置く
LOADING_MIX = 14.0                   # g/m2 ではなく mg/cm2。[Z] の 12 から 16 の真ん中
AQ_FRACTION = 0.8                    # 合剤の中の AQ の割合（8:1:1）
RHO_MIX = 1.5e6                      # g/m3。合剤の固相の密度（[Z] に無い）
PORO = 0.4                           # 正極の空隙率（[Z] に無い）
R_P_DEFAULT = 0.25e-6                # m。サブミクロンの棒の半径として
D_S_DEFAULT = 1.0e-15                # m2/s。[Z] に無いので置いた値（実測に合わせてはいない）
HYS_OK = 0.3                         # V。平らなところとみなす開きの大きさ
OVERSHOOT = 0.25                     # V。放電の出だしの立ち上がりとみなす高さ


def _monotone(y):
    """y を増える一方にならす（隣どうしを平均する古い方法 PAVA）。"""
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
    out = []
    for val, wt in zip(v, w):
        out += [val] * int(round(wt))
    return np.array(out[:len(y)])


def ocv_table(csv_path=None, hys_ok=HYS_OK):
    """図 2A の読み取りから (theta, U, 出どころ, 平らなところの開き) を作る。

    theta は「まだ Al が入っていない AQ の席の割合」である。核は、正極の反応を酸化の向きに書いた
    ときの反応物（放電で減るもの）を c_s として扱うので、Al が入る電池でも、減る向きの量を
    theta に取る。放電で容量が増えるほど theta は減るので、theta = 1 - 容量 / 容量の最大 とする。

    開回路電位は、放電曲線に分極の半分を足して作る。

      U(theta) = V_放電(theta) + 開き/2

    中点（充電と放電の真ん中）を使わないのは、中点では端の急な落ちが消えてしまうからである。
    [Z] の充電と放電は平らなところで 0.1 V しか離れておらず、端では両方が逆向きに開くので、
    中点はどこでもほぼ平らになる。平らなままの表で解くと、電極の分離膜側だけが使い切られ、
    奥が使われないまま止まる。放電曲線を使えば、端の急な落ちが残るので、電極の中で使われる
    場所が動く。足す分極は、平らなところ（開きが hys_ok 以下）の開きの半分とする。
    """
    path = csv_path or data_path("zhou2021_fig2a_v1-1.csv")
    require_file(path, "[Z] 図 2A の読み取り")
    rows = list(csv.DictReader(open(path)))
    need = {"capacity_mAh_g", "discharge_V", "hysteresis_V"}
    if not rows or not need <= set(rows[0]):
        raise Abort("読み取りのファイルの列が違う %s" % path)
    q = np.array([float(r["capacity_mAh_g"]) for r in rows])
    vd = np.array([float(r["discharge_V"]) for r in rows])
    hys = np.abs(np.array([float(r["hysteresis_V"]) for r in rows]))
    flat = hys <= hys_ok
    if flat.sum() < 20:
        raise Abort("開きが %.2f V 以下の点が %d しかない" % (hys_ok, int(flat.sum())))
    pol = float(np.median(hys[flat])) / 2.0
    v_flat = float(np.median(vd[flat]))
    # 放電の出だしの高い部分（平らなところより OVERSHOOT V 以上高い）は、開回路電位ではなく
    # 測り始めの立ち上がりなので外す。終わりの急な落ちは、放電の終わりそのものなので残す。
    ok = (q >= 0) & (vd <= v_flat + OVERSHOOT)
    th = 1.0 - q[ok] / q.max()
    uu = vd[ok] + pol
    order = np.argsort(th)
    th, uu = th[order], uu[order]
    uniq = np.concatenate(([True], np.diff(th) > 1e-9))
    th, uu = th[uniq], uu[uniq]
    uu = _monotone(uu)                      # theta（空いている席）が増えると U は上がる
    if th[0] > 0.0:
        th = np.concatenate(([0.0], th))
        uu = np.concatenate(([uu[0]], uu))
    if th[-1] < 1.0:
        th = np.concatenate((th, [1.0]))
        uu = np.concatenate((uu, [uu[-1]]))
    src = ("[Z] 図 2A の放電曲線に分極の半分 %.3f V を足した %d 点（容量 %.1f から %.1f mAh/g）。"
           "出だしの立ち上がり（平らな %.3f V より %.2f V 以上高いところ）は外し、"
           "theta が増えると上がる形にならした"
           % (pol, len(th), q[ok].min(), q[ok].max(), v_flat, OVERSHOOT))
    return th, uu, src, pol


class ZhouAlAQ(CoreParameterSet):
    """[Z] の Al | AlCl3-[EMIm]Cl | アントラキノン。"""

    NAME = "Zhou2021_AlAQ"
    PUBLISHED_SPEC = {"elyte": "E2", "salt": "S3", "anode": "N2", "phases": "F1",
                      "geom": "G1", "thermo": "T1", "side": "X0", "temp": "K0"}
    PROVIDES = {"elyte": {"E2"}, "salt": {"S3"}, "anode": {"N2"}, "phases": {"F1"},
                "geom": {"G1"}, "thermo": {"T1"}, "side": {"X0"}, "temp": {"K0"}}
    BACKEND = "core"
    REFERENCES = ("[Z] Zhou ら 2021", "[A] Appiah ら 2023（電解質と借りた値）")
    rx_pos, rx_neg = "AQ_Al_insert", "Al_metal"
    nernst_neg = True
    rext_in_ref = False
    q_in_mAh = False
    solid_brugg = False
    VOLTAGE = "V"
    T_END_FACTOR = 1.2
    N_T = 4000

    def __init__(self, loading_mix=LOADING_MIX, poro=PORO, rho_mix=RHO_MIX,
                 r_p=R_P_DEFAULT, d_s=D_S_DEFAULT, i0p=TAB2["i0p"], i0n=10.0,
                 eps_sep=0.9, brugg=1.0, theta0_margin=0.002, l_sep=L_SEP):
        if not 0 < poro < 1:
            raise Abort("空隙率は 0 と 1 のあいだ（%r）" % poro)
        self.r_p, self.d_s, self.i0p = float(r_p), float(d_s), float(i0p)
        self.loading_mix = float(loading_mix)                 # mg/cm2
        mix_area = self.loading_mix * 1e-3 * 1e4              # g/m2
        eps_s = 1.0 - poro
        L_pos = mix_area / (rho_mix * eps_s)
        # c_max は合剤の固相の体積あたりなので、AQ の密度ではなく合剤の固相の密度を使う。
        # こうすると 容量 = N_E F / M_AQ = 257.4 mAh/g（[Z] の理論容量）に戻る。
        c_max = N_E * rho_mix * AQ_FRACTION / M_AQ            # mol/m3（電子 1 個を 1 モル）
        self.l_sep = float(l_sep)
        self.p = {"A": 1.0, "L_sep": self.l_sep, "L_pos": L_pos,
                  "eps_sep": eps_sep, "eps_pos": poro, "eps_s": eps_s,
                  "c_max": c_max, "bg": brugg, "alpha": 0.5,
                  "a_s": 3 * eps_s / self.r_p, "R_p": self.r_p, "sigma": TAB2["sigma"],
                  "R_ext": 0.0, "T": T}
        self.i0_neg = i0n
        self.th_tab, self.u_tab, self.ocv_source, self.ocv_pol = ocv_table()
        # 放電で theta（空いている席）は減るので、始めは theta が大きい方
        self.theta0 = self.th_tab.max() - theta0_margin
        self.mass_area = mix_area * AQ_FRACTION               # g/m2（AQ の重さ）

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
        c2n = conc_pos["Al2Cl7-"] / TAB1["c2ref"]
        return (self.i0p * pybamm.sqrt(pybamm.maximum(c2n, 1e-12))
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
            raise Abort("1C の定義は paper（257 mA/g、理論容量）だけ（%r）" % definition)
        return c_rate * C1_MA_G * 1e-3 * self.mass_area

    def capacity(self, sol):
        return sol["Q"].entries / 3.6 / self.mass_area, "mAh/g"

    def rate_of_ma_per_g(self, ma_per_g):
        """[Z] の電流密度 [mA/g] を C レートに直す（1C = 257 mA/g）。"""
        return ma_per_g / C1_MA_G
