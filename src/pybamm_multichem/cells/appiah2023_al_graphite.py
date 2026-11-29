"""アルミニウムイオン電池 Al | EMIMCl-AlCl3 | 黒鉛（Appiah ら 2023）。土台 core。

出典
  [A] Appiah ら 2023。式 (1)-(28)、Table 1（電解質）、Table 2（電極）。
  [H] Huang ら 2025。開回路電位の測定（図 S5(a) OCV-P）。
  値と、[A] に無くこちらで決めた点は alion_appiah_v1 と同じである。
      eps_sep 0.9、黒鉛の体積の割合 (0.9/2.26)/(0.9/2.26 + 0.1/1.78)、a_v = 3 eps_s / R_p、
      有効拡散 eps^1、負極 i0n 10 A/m2、初期 theta は表の最大から 0.002 引いた値、
      止め方 V <= 0.5 V、theta が表の最小、AlCl4- か Al2Cl7- の最小が 1 mol/m3

論文の七つ組  E2 / S3 / N2 / F1 / G1 / T1 / X0
この組が値を持つ閉じ方  上の七つ組だけ。口 X の式は [A] に無い。
"""

import csv

import numpy as np
import pybamm

from ..closures import E2Dilute, F1Single, T1SolidSolution
from ..constants import F
from ..errors import Abort
from .base import CoreParameterSet, data_path, require_file

TAB1 = {"D2": 3.65e-11, "D4": 5.42e-11, "DE": 4.31e-11,
        "c2ref": 1960.0, "c4ref": 1960.0, "cEref": 3920.0}
TAB2 = {"L_sep": 620e-6, "R_p": 5e-6, "i0p": 1.96, "sigma": 100.0, "csmax": 9135.0,
        "D0": 1.8e-13}
CELLS = {"a": (22e-6, 0.346), "b": (30e-6, 0.767), "c": (51e-6, 0.774), "d": (86e-6, 0.712)}
RHO_G = 2.26e6                                            # g/m3
GRAPHITE_VOL_SHARE = (0.9 / 2.26) / (0.9 / 2.26 + 0.1 / 1.78)
T = 298.15
C1_MA_G = 120.0
VMIN = 0.5
Q_THEO = TAB2["csmax"] * F / RHO_G / 3.6                  # mAh/g


def read_digitized(path):
    require_file(path, "読み取りのファイル")
    rows = list(csv.DictReader(open(path)))
    need = {"panel", "series", "kind", "x", "y"}
    if not rows or not need <= set(rows[0].keys()):
        raise Abort("読み取りのファイルの列が違う %s" % path)
    return rows


def ocv_table(kind, huang_csv=None, appiah_csv=None):
    """alion_appiah_v1.ocv_table と同じ。(theta, U, 出どころ, 直した点の数) を返す。"""
    huang_csv = huang_csv or data_path("digitize_huang_figS5a_v1-1.csv")
    appiah_csv = appiah_csv or data_path("digitize_appiah_fig3_v1-1.csv")
    if kind == "huang":
        rows = read_digitized(huang_csv)
        pts = np.array([(float(r["x"]), float(r["y"])) for r in rows
                        if r["series"] == "OCV_P" and r["kind"] == "markers"])
        if len(pts) < 10:
            raise Abort("[H] の OCV-P の点が少ない（%d）" % len(pts))
        th, u = pts[:, 0], pts[:, 1]
        th = np.clip(th, 0.0, None)
        src = "[H] 図 S5(a) OCV-P の点 %d 個" % len(pts)
    elif kind == "appiah_c05":
        rows = read_digitized(appiah_csv)
        pts = np.array([(float(r["x"]), float(r["y"])) for r in rows
                        if r["panel"] == "c" and r["series"] == "0p5C"])
        if len(pts) < 10:
            raise Abort("[A] 図 3c の 0.5C の点が少ない（%d）" % len(pts))
        th, u = 1.0 - pts[:, 0] / Q_THEO, pts[:, 1]
        src = "[A] 図 3c 0.5C の読み取り %d 点" % len(pts)
    else:
        raise Abort("開回路電位の種類 %r は無い（huang、appiah_c05）" % kind)
    o = np.argsort(th)
    th, u = th[o], u[o]
    keep = np.concatenate([[True], np.diff(th) > 1e-6])
    th, u = th[keep], u[keep]
    um = np.maximum.accumulate(u)
    nfix = int((np.abs(um - u) > 1e-9).sum())
    return th, um, src, nfix


class AppiahAlGraphite(CoreParameterSet):
    NAME = "Appiah2023_AlGraphite"
    PUBLISHED_SPEC = {"elyte": "E2", "salt": "S3", "anode": "N2", "phases": "F1",
                      "geom": "G1", "thermo": "T1", "side": "X0", "temp": "K0"}
    PROVIDES = {"elyte": {"E2"}, "salt": {"S3"}, "anode": {"N2"}, "phases": {"F1"},
                "geom": {"G1"}, "thermo": {"T1"}, "side": {"X0", "R1"}, "temp": {"K0"}}
    REFERENCES = ("[A] Appiah ら 2023", "[H] Huang ら 2025（開回路電位）")
    rx_pos, rx_neg = "graphite_anion", "Al_metal"
    nernst_neg = True
    rext_in_ref = False
    q_in_mAh = False
    solid_brugg = False
    VOLTAGE = "V"
    T_END_FACTOR = 1.2
    N_T = 4000

    def __init__(self, cell="c", ocv="huang", eps_sep=0.9, brugg=1.0, i0n=10.0,
                 theta0_margin=0.002, ds="eq20", anion_scale=1.0):
        if cell not in CELLS:
            raise Abort("電池 %r は無い（%s）" % (cell, "、".join(sorted(CELLS))))
        if ds not in ("eq20", "const"):
            raise Abort("固相の拡散 ds は eq20 か const（%r）" % ds)
        if not 0 < anion_scale <= 1:
            raise Abort("電解液の陰イオンの割合は 0 より大きく 1 以下（%r）" % anion_scale)
        self.cell, self.ds = cell, ds
        self.anion_scale = float(anion_scale)       # 口 X の R1 が下げる
        L_pos, poro = CELLS[cell]
        eps_s = (1 - poro) * GRAPHITE_VOL_SHARE
        a_v = 3 * eps_s / TAB2["R_p"]
        self.p = {"A": 1.0, "L_sep": TAB2["L_sep"], "L_pos": L_pos,
                  "eps_sep": eps_sep, "eps_pos": poro, "eps_s": eps_s,
                  "c_max": TAB2["csmax"], "bg": brugg, "alpha": 0.5,
                  "a_s": a_v, "R_p": TAB2["R_p"], "sigma": TAB2["sigma"],
                  "R_ext": 0.0, "T": T}
        self.i0_neg = i0n
        self.th_tab, self.u_tab, self.ocv_source, self.ocv_nfix = ocv_table(ocv)
        self.theta0 = self.th_tab.max() - theta0_margin
        self.mass_area = eps_s * RHO_G * L_pos                 # g/m2

    def elyte(self, eid):
        if eid != "E2":
            raise Abort("この組が値を持つ電解質の閉じ方は E2 だけ（%s）" % eid)
        b = self.p["bg"]
        # 口 X が R1 のときは、残っている割合 anion_scale だけ電解液の濃度を下げる。
        # 陽イオン EMI+ も同じ割合で下げるので、電気的な中性は保たれる。
        f = self.anion_scale
        return E2Dilute(
            tracked=[("Al2Cl7-", -1, TAB1["D2"]), ("AlCl4-", -1, TAB1["D4"])],
            elim=("EMI+", +1, TAB1["DE"]), bg=b,
            c0={"Al2Cl7-": TAB1["c2ref"] * f, "AlCl4-": TAB1["c4ref"] * f},
            c_ref={"Al2Cl7-": TAB1["c2ref"] * f, "AlCl4-": TAB1["c4ref"] * f,
                   "EMI+": TAB1["cEref"] * f})

    def scaled_anions(self, factor):
        """電解液の陰イオンの量を factor 倍にした写しを返す（劣化の式 R1 が使う）。"""
        import copy
        if not 0 < factor <= 1:
            raise Abort("電解液の陰イオンに掛ける割合は 0 より大きく 1 以下（%r）" % factor)
        new = copy.copy(self)
        new.anion_scale = float(factor)
        return new

    def anion_mol(self):
        """電池の中の Al2Cl7- の量 [mol]（分離膜と正極の空隙。面積は p["A"]）。

        黒鉛に入るのは AlCl4- だが、負極で Al が溶けるときに AlCl4- が Al2Cl7- へ変わるので、
        電池が動き続けるには Al2Cl7- が要る。c2ref と c4ref は同じ値なので、どちらで数えても
        同じ量になる（alion_fade_v2 と同じ数え方）。
        """
        v = (self.p["L_sep"] * self.p["eps_sep"] + self.p["L_pos"] * self.p["eps_pos"]) * self.p["A"]
        return TAB1["c2ref"] * v * self.anion_scale

    def electrolyte_volume(self):
        """電解液の体積 [m3]（分離膜と正極の空隙）。"""
        return (self.p["L_sep"] * self.p["eps_sep"]
                + self.p["L_pos"] * self.p["eps_pos"]) * self.p["A"]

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
        return (TAB2["i0p"] * pybamm.sqrt(pybamm.maximum(c4n, 1e-12))
                * pybamm.sqrt(th_c * (1 - th_c) / 0.25))

    def D_s(self, c_s, cs_surf, c_max):
        if self.ds == "const":
            return TAB2["D0"], TAB2["D0"]
        s = c_s / c_max
        th = cs_surf / c_max
        return (TAB2["D0"] / (s ** 2 - 0.4104 * s + 0.0958),
                TAB2["D0"] / (th ** 2 - 0.4104 * th + 0.0958))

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
        return self.theta0 * TAB2["csmax"], u0, None

    def current_density(self, c_rate, definition="paper"):
        if definition != "paper":
            raise Abort("1C の定義は paper（120 mA/g）だけ（%r）" % definition)
        return c_rate * C1_MA_G * 1e-3 * self.mass_area

    def capacity(self, sol):
        return sol["Q"].entries / 3.6 / self.mass_area, "mAh/g"
