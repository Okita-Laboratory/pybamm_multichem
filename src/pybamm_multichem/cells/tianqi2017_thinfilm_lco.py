"""薄膜型の全固体電池 Li | Li3PO4 | LiCoO2 薄膜（Tian と Qi 2017）。土台 thinfilm。

出典
  [T] H.-K. Tian, Y. Qi, J. Electrochem. Soc. 164(11), E3512 (2017)。式 (1)-(18)、
      Table II の値、図 3(c) の開回路電位（digitize_tian_fig3c_v2-1.csv）。
  値と、[T] に無くこちらで決めた点は ssb_tianqi_v1 と同じである。
      温度 298.15 K、1C = (Cmax - Cmin) L_c F / 3600 = 0.0999 A/m2、
      i0 の基準 mobile、初期 Cs 11800 mol/m3、下限 3.7 V

論文の七つ組  E3 / S1 / N2 / F1 / G2 / T1 / X0
この組が値を持つ閉じ方  上に加えて、口 X の L1 と L2（Jang ら 2003 の係数）
"""

import csv

import numpy as np

from ..closures import E3SingleIon, T1SolidSolution
from ..constants import F
from ..errors import Abort
from .base import ThinFilmParameterSet, data_path, require_file

P = {"C_all": 6.01e4, "Cmax": 23300.0, "Cmin": 11650.0, "Dp": 9e-16, "Ds": 1.76e-15,
     "delta": 0.18, "kd": 2.13e-5, "kr": 9e-9, "k_pos": 5.1e-4, "k_neg": 0.01,
     "a_pos": 0.6, "a_neg": 0.5, "L_e": 1500e-9, "L_c": 320e-9}
T = 298.15
Q_AREA = (P["Cmax"] - P["Cmin"]) * P["L_c"] * F          # C/m2
I_1C = Q_AREA / 3600.0                                    # A/m2


def ocv_table(path=None):
    """ssb_tianqi_v1.ocv_table と同じ。(濃度 [mol/m3], U, 直した点の数)。"""
    path = path or data_path("digitize_tian_fig3c_v2-1.csv")
    require_file(path, "開回路電位の読み取り")
    rows = list(csv.DictReader(open(path)))
    if not rows or not {"panel", "series", "x", "y"} <= set(rows[0].keys()):
        raise Abort("読み取りのファイルの列が違う %s" % path)
    pts = np.array([(float(r["x"]) * 1e4, float(r["y"])) for r in rows if r["series"] == "OCV"])
    if len(pts) < 20:
        raise Abort("開回路電位の点が少ない（%d）" % len(pts))
    o = np.argsort(pts[:, 0])
    c, u = pts[o, 0], pts[o, 1]
    keep = np.concatenate([[True], np.diff(c) > 1e-6])
    c, u = c[keep], u[keep]
    um = np.minimum.accumulate(u)
    return c, um, int((np.abs(um - u) > 1e-9).sum())


class TianQiThinFilmLCO(ThinFilmParameterSet):
    NAME = "TianQi2017_ThinFilmLCO"
    PUBLISHED_SPEC = {"elyte": "E3", "salt": "S1", "anode": "N2", "phases": "F1",
                      "geom": "G2", "thermo": "T1", "side": "X0", "temp": "K0"}
    PROVIDES = {"elyte": {"E3"}, "salt": {"S1"}, "anode": {"N2"}, "phases": {"F1"},
                "geom": {"G2"}, "thermo": {"T1"}, "side": {"X0", "L1", "L2"}, "temp": {"K0"}}
    REFERENCES = ("[T] Tian, Qi, J. Electrochem. Soc. 164, E3512 (2017)",
                  "[J] Jang ら, J. Power Sources 119-121, 295 (2003)（L1、L2 の係数）")
    VOLTAGE = "V"

    def __init__(self, cs0=11800.0, vmin=3.7, i0_ref="mobile", ocv_csv=None):
        self.P = dict(P)
        self.T = T
        self.cs0, self.vmin, self.i0_ref = cs0, vmin, i0_ref
        c, u, self.ocv_nfix = ocv_table(ocv_csv)
        self.c_tab, self.u_tab = c, u

    def elyte(self, eid):
        if eid != "E3":
            raise Abort("この組が値を持つ電解質の閉じ方は E3 だけ（%s）" % eid)
        return E3SingleIon(self.P["Dp"], self.P["delta"] * self.P["C_all"],
                           self.P["kr"], self.P["L_e"])

    def thermo(self, tid):
        if tid != "T1":
            raise Abort("この組が値を持つ熱力学の閉じ方は T1 だけ（%s）" % tid)
        return T1SolidSolution(self.c_tab, self.u_tab, variable="conc")

    def current_density(self, c_rate):
        return c_rate * I_1C

    def capacity(self, sol):
        # C/m2 を 3.6 で割って mAh/m2、0.1 倍で uAh/cm2
        return sol["Q"].entries / 3.6 * 1e-1, "uAh/cm2"

    def theoretical_capacity(self):
        return Q_AREA / 36.0                                  # uAh/cm2
