"""口 T（粒子の熱力学）。T1 だけを書いている（cellcore_v2 から）。"""

import numpy as np
import pybamm

from ..errors import Abort


class T1SolidSolution:
    """固溶体。開回路電位を化学量論比 sto の表から線形に内挿する。表の外では止まる。

    variable  "sto" なら c_s / c_max を引数にとる（多孔質の電極）。
              "conc" なら濃度 [mol/m3] をそのまま引数にとる（Tian と Qi の表）。
    """

    id = "T1"

    def __init__(self, x_grid, u_grid, variable="sto"):
        x = np.asarray(x_grid, dtype=float).ravel()
        u = np.asarray(u_grid, dtype=float).ravel()
        if len(x) != len(u) or len(x) < 2:
            raise Abort("開回路電位の表の長さが合わない（%d と %d）" % (len(x), len(u)))
        if np.any(np.diff(x) <= 0):
            raise Abort("開回路電位の表の横軸が単調に増えていない")
        if variable not in ("sto", "conc"):
            raise Abort("variable は sto か conc（%r）" % variable)
        self.soc, self.u, self.variable = x, u, variable

    def ocp(self, c_s, c_max):
        """多孔質の電極用。粒子の表面の濃度から開回路電位の記号を返す。"""
        if self.variable != "sto":
            raise Abort("この表は濃度を引数にとる。ocp_conc を使う")
        return pybamm.Interpolant(self.soc, self.u, pybamm.surf(c_s) / c_max,
                                  name="U", interpolator="linear",
                                  extrapolate=False)

    def ocp_conc(self, c_surf, name="E_eq"):
        if self.variable != "conc":
            raise Abort("この表は化学量論比を引数にとる。ocp を使う")
        return pybamm.Interpolant(self.soc, self.u, c_surf, name=name,
                                  interpolator="linear", extrapolate=False)

    def ocp_at(self, x):
        return float(np.interp(x, self.soc, self.u))
