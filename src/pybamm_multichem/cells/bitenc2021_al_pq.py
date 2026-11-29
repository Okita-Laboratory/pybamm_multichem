"""アルミニウムイオン電池 Al | EMIMCl-AlCl3 | フェナントレンキノン（Bitenc ら 2021）。土台 core。

出典
  [B] Bitenc ら 2021（Energy Material Advances 2021, 9793209、CC BY 4.0）
  [A] Appiah ら 2023。電解質の値（Table 1）と、[B] に無い値を借りるところ。

この電池が他のアルミニウムイオン電池と違うところは、正極に入る化学種である。

  黒鉛、グラフェン   陰イオン AlCl4- が入る（[A]、[Chen 2017]）
  アントラキノン     Al3+ が入ると置いた（[Zhou 2021]）
  この電池           塩素を一つだけ連れた二価の陽イオン AlCl2+ が入る

[B] は XPS、SEM-EDS、固体 27Al NMR の三つで AlCl2+ だと決めており、AlCl2+（塩素二つ、
一価）と Al3+ は入っていないと書いている。化学量数は次のとおりである。

  正極（充電の向き）  PQ(AlCl) + 5 AlCl4- -> PQ + 3 Al2Cl7- + 2 e-
  負極（充電の向き）  4 Al2Cl7- + 3 e- -> Al + 7 AlCl4-

二つの電極の化学量数は打ち消し合わない。放電のたびに電解液の Al2Cl7- が電子 1 個あたり
1/6 モルずつ減り、AlCl4- が同じだけ増える。つまり揺り椅子ではなく、電解液が反応に食われる。
[B] がエネルギー密度を 207 Wh/kg と見積もるときに電解液を数えているのは、このためである。

値の出どころ（三つに分けて書く）

  1. [B] に書いてある値
     電極           活物質 : カーボン（Printex XE2）: PTFE = 6 : 3 : 1（重さ）
     担持量         活物質で約 1 mg/cm2
     電解液         AlCl3 と EMIMCl の溶融塩。分離膜はガラス繊維 GF/A に 60 uL
     電圧の窓       0.8 から 1.8 V
     1C の定義      活物質 1 g あたり 260 mA
     理論容量       257 mAh/g（PQ 1 分子に電子 2 個）
     測った容量     1 周目 176 mAh/g（理論の 68 %）、2 周目 169、20 周目 36 mAh/g
     平らな電圧     平均の放電電圧 1.35 V、分極は 200 mV より大きい
     劣化           PQ 単量体は溶け出しで減る。重合体 pPQ は 1 周あたり 0.025 mAh/g しか減らない

  2. [B] の図 1 の読み取りから出した値（extract_bitenc2021_v1.py）
     開回路電位     1 周目の放電曲線に分極の半分を足したもの
     c_max          1 周目が出した 176.2 mAh/g にあたる席の数（理論の 257 mAh/g ではない）
     溶け出しの式   a = 0.835、k = 0.205（50 周の容量の並びに当てはめた）

  3. [B] に無いので借りた値、置いた値
     電解質の値 TAB1    [A] の Table 1（[B] は AlCl3 と EMIMCl の比を書いていない）
     交換電流密度 i0p   1.96 A/m2（[A]）
     直列の抵抗 R_ext   0.0877 Ohm m2。図 1 の開きに合わせた（この組で唯一の当てはめの量）
     合剤の密度、空隙率  有機の合剤としてよくある値（[B] に無い）
     分離膜の厚さ       260 um（GF/A の厚さ。[B] に無い）
     粒の大きさ、固相の拡散係数  [B] に無い。単量体は 0.5C でしか測られていないので、
                        速さで決まる量は当てはめられない。拡散で頭打ちにならない値を置いた。

論文の七つ組  E2 / S3 / N2 / F1 / G1 / T1 / D1（溶け出し）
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
M_PQ = 208.21                        # g/mol。フェナントレン-9,10-ジオン C14H8O2
N_E = 2.0                            # PQ 1 分子あたりの電子の数（理論容量 257 mAh/g）
C1_MA_G = 260.0                      # 1C の定義 [mA/g]。[B]
VMIN, VMAX = 0.8, 1.8                # [B] の電圧の窓
Q1_MEAS = 176.2                      # mAh/g。[B] 図 1 の 1 周目（読み取り）
Q_THEORY = 257.4                     # mAh/g。N_E F / M_PQ
LOADING_ACTIVE = 1.0                 # mg/cm2。[B]
ACTIVE_FRACTION = 0.6                # 合剤の中の活物質の割合（6:3:1）
RHO_MIX = 1.5e6                      # g/m3。合剤の固相の密度（[B] に無い）
PORO = 0.4                           # 正極の空隙率（[B] に無い）
L_SEP = 260e-6                       # m。GF/A の厚さ（[B] に無い）
R_EXT_DEFAULT = 0.0877               # Ohm m2（877 Ohm cm2）。この組で唯一の当てはめの量。
                                     # [B] の図 1 の充電と放電の開き 0.229 V は、0.5C の
                                     # 電流密度 0.13 mA/cm2 で出ている。界面の反応や電解液の
                                     # 伝導では、この電流でこれほどの差は作れない（比表面積が
                                     # 大きいので反応の過電圧は数 mV、分離膜のオーム降下は 1 mV）。
                                     # 開きの半分 0.114 V をこの電流で割った値を直列の抵抗として
                                     # 入れる。[B] は値を書いていない。
R_P_DEFAULT = 0.5e-6                 # m（[B] に無い）
D_S_DEFAULT = 1.0e-14                # m2/s（[B] に無い。0.5C で頭打ちにならない値）
A_DISS, K_DISS = 0.835, 0.2050       # D1 の当てはめ（[B] 図 1 の 50 周に合わせた。
                                     # 当てはめはシミュレータの出した容量を通して行っている）
HYS_OK = 0.6                         # V。平らなところとみなす開きの大きさ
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


def read_fig1(csv_path=None):
    """図 1 の読み取りから、1 周目の放電曲線と 2 周目の開き（分極）を返す。

    1 周目には充電の枝が描かれていない（この電池は満充電の状態で組み立てるので、
    図は放電から始まる）ので、分極は 2 周目の充電と放電の開きから取る。
    """
    path = csv_path or data_path("bitenc2021_fig1_cycles_v1-1.csv")
    require_file(path, "[B] 図 1 の読み取り")
    rows = list(csv.DictReader(open(path)))
    need = {"cycle", "branch", "capacity_mAh_g", "voltage_V"}
    if not rows or not need <= set(rows[0]):
        raise Abort("読み取りのファイルの列が違う %s" % path)

    def grab(cycle, branch):
        q = np.array([float(r["capacity_mAh_g"]) for r in rows
                      if int(r["cycle"]) == cycle and r["branch"] == branch])
        v = np.array([float(r["voltage_V"]) for r in rows
                      if int(r["cycle"]) == cycle and r["branch"] == branch])
        o = np.argsort(q)
        return q[o], v[o]

    q1, v1 = grab(1, "discharge")
    if q1.size < 5:
        raise Abort("1 周目の放電の点が %d しかない" % q1.size)
    qc, vc = grab(2, "charge")
    qd, vd = grab(2, "discharge")
    if qc.size < 5 or qd.size < 5:
        raise Abort("2 周目の充電か放電の点が足りない")
    top = min(qc.max(), qd.max())
    grid = np.linspace(0.05 * top, 0.95 * top, 40)
    hys = np.interp(grid, qc, vc) - np.interp(grid, qd, vd)
    flat = hys <= HYS_OK
    if flat.sum() < 10:
        raise Abort("開きが %.2f V 以下の点が %d しかない" % (HYS_OK, int(flat.sum())))
    return q1, v1, float(np.median(hys[flat]))


def ocv_table(csv_path=None):
    """(theta, U, 出どころ, 分極) を作る。

    theta は「まだ AlCl2+ が入っていない PQ の席の割合」である。核は正極の反応を酸化の向きに
    書いたときの反応物を c_s として扱うので、放電で減る向きの量を theta に取る。

      theta = 1 - 容量 / Q1_MEAS
      U(theta) = V_放電(theta) + 分極 / 2

    中点ではなく放電曲線を使うのは [Zhou 2021] の組と同じ理由である。平らな電位の表で解くと
    電極の分離膜側だけが使われて奥が残るので、端の急な落ちを残す必要がある。
    """
    q, v, pol = read_fig1(csv_path)
    v_flat = float(np.median(v[(q > 0.1 * q.max()) & (q < 0.9 * q.max())]))
    ok = (q >= 0) & (v <= v_flat + OVERSHOOT)
    th = 1.0 - q[ok] / Q1_MEAS
    uu = v[ok] + pol / 2.0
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
    src = ("[B] 図 1 の 1 周目の放電曲線に分極の半分 %.3f V を足した %d 点"
           "（容量 %.1f から %.1f mAh/g）。出だしの立ち上がり（平らな %.3f V より %.2f V 以上"
           "高いところ）は外し、theta が増えると上がる形にならした"
           % (pol / 2.0, len(th), q[ok].min(), q[ok].max(), v_flat, OVERSHOOT))
    return th, uu, src, pol


class BitencAlPQ(CoreParameterSet):
    """[B] の Al | AlCl3-EMIMCl | フェナントレンキノン。"""

    NAME = "Bitenc2021_AlPQ"
    PUBLISHED_SPEC = {"elyte": "E2", "salt": "S3", "anode": "N2", "phases": "F1",
                      "geom": "G1", "thermo": "T1", "side": "D1", "temp": "K0"}
    PROVIDES = {"elyte": {"E2"}, "salt": {"S3"}, "anode": {"N2"}, "phases": {"F1"},
                "geom": {"G1"}, "thermo": {"T1"}, "side": {"X0", "D1"}, "temp": {"K0"}}
    BACKEND = "core"
    REFERENCES = ("[B] Bitenc ら 2021", "[A] Appiah ら 2023（電解質と借りた値）")
    FITTED = (("直列の抵抗 R_ext", R_EXT_DEFAULT, "Ohm m2", "[B] 図 1 の充電と放電の開き 0.229 V"),
              ("溶け出しの式 D1 の a", A_DISS, "", "[B] 図 1 の単量体の 50 サイクルの容量"),
              ("溶け出しの式 D1 の k", K_DISS, "1/サイクル", "[B] 図 1 の単量体の 50 サイクルの容量"))
    rx_pos, rx_neg = "PQ_AlCl_insert", "Al_metal"
    nernst_neg = True
    rext_in_ref = False
    q_in_mAh = False
    solid_brugg = False
    VOLTAGE = "V_cell"
    T_END_FACTOR = 1.2
    N_T = 4000

    def __init__(self, loading_active=LOADING_ACTIVE, poro=PORO, rho_mix=RHO_MIX,
                 r_p=R_P_DEFAULT, d_s=D_S_DEFAULT, i0p=TAB2["i0p"], i0n=10.0,
                 eps_sep=0.9, brugg=1.0, theta0_margin=0.002, l_sep=L_SEP,
                 q1_meas=Q1_MEAS, r_ext=R_EXT_DEFAULT):
        if not 0 < poro < 1:
            raise Abort("空隙率は 0 と 1 のあいだ（%r）" % poro)
        self.r_p, self.d_s, self.i0p = float(r_p), float(d_s), float(i0p)
        self.loading_active = float(loading_active)           # mg/cm2
        self.q1_meas = float(q1_meas)
        act_area = self.loading_active * 1e-3 * 1e4           # g/m2（活物質の重さ）
        mix_area = act_area / ACTIVE_FRACTION                 # g/m2（合剤の重さ）
        eps_s = 1.0 - poro
        L_pos = mix_area / (rho_mix * eps_s)
        # c_max は合剤の固相の体積あたり。理論の 257 mAh/g ではなく、1 周目が実際に出した
        # 176 mAh/g に当たる席の数を置く。[B] の利用率 68 % を初めから認める置き方である。
        c_max = self.q1_meas * 3.6 / F * rho_mix * ACTIVE_FRACTION   # mol/m3
        self.l_sep = float(l_sep)
        self.p = {"A": 1.0, "L_sep": self.l_sep, "L_pos": L_pos,
                  "eps_sep": eps_sep, "eps_pos": poro, "eps_s": eps_s,
                  "c_max": c_max, "bg": brugg, "alpha": 0.5,
                  "a_s": 3 * eps_s / self.r_p, "R_p": self.r_p, "sigma": TAB2["sigma"],
                  "R_ext": float(r_ext), "T": T}
        self.i0_neg = i0n
        self.th_tab, self.u_tab, self.ocv_source, self.ocv_pol = ocv_table()
        self.theta0 = self.th_tab.max() - theta0_margin
        self.mass_area = act_area                             # g/m2（活物質の重さ）
        self.utilization = self.q1_meas / Q_THEORY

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
        return [pybamm.Event("V", V["V_cell"] - VMIN),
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
            raise Abort("1C の定義は paper（260 mA/g）だけ（%r）" % definition)
        return c_rate * C1_MA_G * 1e-3 * self.mass_area

    def capacity(self, sol):
        return sol["Q"].entries / 3.6 / self.mass_area, "mAh/g"

    def rate_of_ma_per_g(self, ma_per_g):
        """電流密度 [mA/g] を C レートに直す（1C = 260 mA/g）。"""
        return ma_per_g / C1_MA_G
