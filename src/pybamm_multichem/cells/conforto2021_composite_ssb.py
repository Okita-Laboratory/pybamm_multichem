"""全固体電池の混ぜた正極 NCM811 + Li6PS5Cl（Conforto ら 2021）。土台 pybamm_dfn（半電池）。

出典
  [C] G. Conforto ら, J. Electrochem. Soc. 168, 070546 (2021)
  [T] K. Taghikhani ら, J. Mech. Phys. Solids 198, 106060 (2025)（機械の値）
  [L] J.-M. Lim ら, Sci. Rep. 7, 39669 (2017)（格子定数、H2 で使う）
  値と、こちらで決めた点は ssb_composite_v3 と同じである（値の一覧は C、手順は PROTOCOLS）。
  固体電解質は Li+ だけが動く（輸率 1）として、PyBaMM の DFN の半電池で解く。

論文の七つ組  E1 / S1 / N2 / F1 / G1 / T1 / X0
この組が値を持つ閉じ方  上に加えて、口 X の H1 と H2
"""

import csv

import numpy as np
import pybamm

from ..constants import F
from ..constants import R as RG
from ..errors import Abort
from .base import PyBaMMParameterSet, data_path, require_file

T = 298.15
C = {
    "rho_am": 4770.0, "E_se": 22.1e9, "nu_se": 0.37, "Gc_int": 1.0, "beta_iso": 1.5759e-7,
    "kappa_se": 0.07, "c_max": 51765.0, "sto0": 0.9729, "D_s": 5e-16,
    "R": {"pc": 4.8e-6, "sc": 3.9e-6}, "R_ct": 90.0, "sto_ct": 0.69,
    "rho_se": 1865.0, "area": 0.785e-4, "L_pos": 60e-6, "m_comp": 12e-6,
    "w_am": 70.0 / 101.0, "w_se": 30.0 / 101.0, "m_se_sep": 80e-6, "q_1C": 0.2,
    "sigma_e": 100.0, "i0_li": 1e3, "n_paris": 2.2 / 2.0,
}
PROTOCOLS = {
    "lowV": lambda rest: ("Charge at 0.1C until 3.77 V", "Hold at 3.77 V until C/100",
                          "Charge at 0.1C until 4.25 V", "Rest for 1 hour",
                          "Discharge at 0.1C until 2.6 V", "Rest for %g hours" % rest),
    "highV": lambda rest: ("Charge at 0.3C until 3.77 V", "Hold at 3.77 V until C/100",
                           "Charge at 0.3C until 4.5 V", "Rest for 1 hour",
                           "Discharge at 0.3C until 2.6 V", "Rest for %g hours" % rest),
    "fig5d": lambda rest: ("Charge at 0.1C until 4.25 V", "Discharge at 0.1C until 2.6 V"),
    # [Wu 2026] の条件（1C、4.3 V と 4.5 V）。[C] の値のまま窓と速さだけを替えたもの。
    "wu43": lambda rest: ("Charge at 1C until 3.77 V", "Hold at 3.77 V until C/100",
                          "Charge at 1C until 4.3 V", "Rest for 1 hour",
                          "Discharge at 1C until 2.6 V", "Rest for %g hours" % rest),
    "wu45": lambda rest: ("Charge at 1C until 3.77 V", "Hold at 3.77 V until C/100",
                          "Charge at 1C until 4.5 V", "Rest for 1 hour",
                          "Discharge at 1C until 2.6 V", "Rest for %g hours" % rest),
    "match1C": lambda rest: ("Charge at 1C until 3.77 V", "Hold at 3.77 V until C/100",
                             "Charge at 1C until 4.25 V", "Rest for 1 hour",
                             "Discharge at 1C until 2.6 V", "Rest for %g hours" % rest),
}
MEASURED = {"PC_lowV": ("PC", "4.25V_0.1C"), "PC_highV": ("PC", "4.5V_0.3C"),
            "SC_lowV": ("SC", "4.25V_0.1C"), "SC_highV": ("SC", "4.5V_0.3C")}
EPS_KEY = "Positive electrode active material volume fraction"


def read_measured(series, path=None):
    """[C] 図 6 の活物質の割合の読み取り（40 点）。{サイクル: 値} を返す。"""
    path = path or data_path("conforto2021_fig6_active_mass_v1.csv")
    require_file(path, "図 6 の読み取り")
    if series not in MEASURED:
        raise Abort("系列 %r は無い（%s）" % (series, "、".join(sorted(MEASURED))))
    cam, cond = MEASURED[series]
    rows = [r for r in csv.DictReader(open(path))
            if r["cathode"] == cam and r["charge_condition"] == cond]
    if len(rows) != 40:
        raise Abort("図 6 の系列 %s の点が 40 でない（%d）" % (series, len(rows)))
    return {int(r["cycle"]): float(r["active_mass_normalized"]) for r in rows}


def read_lattice(path=None):
    """[L] 図 3(a) の格子定数（13 点）。(x, eps_c - eps_a)。"""
    path = path or data_path("lim2017_fig3a_lattice_v1-1.csv")
    require_file(path, "格子定数の表")
    rows = list(csv.DictReader(open(path)))
    if len(rows) != 13 or "eps_c_minus_eps_a" not in rows[0]:
        raise Abort("格子定数の表の形が違う %s" % path)
    x = np.array([float(r["x_inverse_li"]) for r in rows])
    f = np.array([float(r["eps_c_minus_eps_a"]) for r in rows])
    return x, f


class ConfortoCompositeSSB(PyBaMMParameterSet):
    NAME = "Conforto2021_CompositeSSB"
    PUBLISHED_SPEC = {"elyte": "E1", "salt": "S1", "anode": "N2", "phases": "F1",
                      "geom": "G1", "thermo": "T1", "side": "X0", "temp": "K0"}
    PROVIDES = {"elyte": {"E1"}, "salt": {"S1"}, "anode": {"N2"}, "phases": {"F1"},
                "geom": {"G1"}, "thermo": {"T1"}, "side": {"X0", "H1", "H2", "H3"}, "temp": {"K0"}}
    REFERENCES = ("[C] Conforto ら, J. Electrochem. Soc. 168, 070546 (2021)",
                  "[T] Taghikhani ら, J. Mech. Phys. Solids 198, 106060 (2025)",
                  "[L] Lim ら, Sci. Rep. 7, 39669 (2017)")
    MODEL_CLASS = "DFN"
    VAR_PTS = {"x_n": 10, "x_s": 10, "x_p": 20, "r_p": 30}

    def __init__(self, cam):
        if cam not in ("pc", "sc"):
            raise Abort("正極の種類 cam は pc か sc（%r）" % cam)
        self.cam = cam
        self.C = C
        self.g = self.geometry()
        self.mu = C["E_se"] / (2.0 * (1.0 + C["nu_se"]))

    def geometry(self):
        cam = self.cam
        vol = C["area"] * C["L_pos"]
        m_am = C["m_comp"] * C["w_am"]
        eps_am = m_am / C["rho_am"] / vol
        eps_se = C["m_comp"] * C["w_se"] / C["rho_se"] / vol
        L_sep = C["m_se_sep"] / C["rho_se"] / C["area"]
        R = C["R"][cam]
        A_dfn = 3.0 * eps_am / R * C["L_pos"] * C["area"]
        i0_ct = RG * T / (F * C["R_ct"] * A_dfn)
        return dict(m_am=m_am, eps_am=eps_am, eps_se=eps_se, L_sep=L_sep, R=R,
                    A_dfn=A_dfn, i0_ct=i0_ct, Q=C["q_1C"] * m_am * 1e3)

    def parameter_values(self):
        from pybamm.input.parameters.lithium_ion.Chen2020 import nmc_LGM50_ocp_Chen2020
        g = self.g
        s0 = C["sto_ct"]
        i0_ct = g["i0_ct"]

        def i0(c_e, c_s_surf, c_s_max, T_):
            sto = c_s_surf / c_s_max
            return i0_ct * (sto * (1.0 - sto)) ** 0.5 / (s0 * (1.0 - s0)) ** 0.5

        pv = pybamm.ParameterValues("Xu2019")
        side = C["area"] ** 0.5
        pv.update({
            "Maximum concentration in positive electrode [mol.m-3]": C["c_max"],
            "Positive electrode OCP [V]": nmc_LGM50_ocp_Chen2020,
            "Positive electrode OCP entropic change [V.K-1]": 0.0,
            "Positive particle diffusivity [m2.s-1]": C["D_s"],
            "Positive particle radius [m]": g["R"],
            "Positive electrode thickness [m]": C["L_pos"],
            EPS_KEY: "[input]",
            "Positive electrode porosity": g["eps_se"],
            "Positive electrode Bruggeman coefficient (electrolyte)": 1.5,
            "Positive electrode exchange-current density [A.m-2]": i0,
            "Positive electrode charge transfer coefficient": 0.5,
            "Positive electrode conductivity [S.m-1]": C["sigma_e"],
            "Separator thickness [m]": g["L_sep"],
            "Separator porosity": 1.0,
            "Cation transference number": 1.0,
            "Thermodynamic factor": 1.0,
            "Electrolyte conductivity [S.m-1]": C["kappa_se"],
            "Electrolyte diffusivity [m2.s-1]": 1e-10,
            "Initial concentration in electrolyte [mol.m-3]": 1000.0,
            "Exchange-current density for lithium metal electrode [A.m-2]": C["i0_li"],
            "Electrode height [m]": side, "Electrode width [m]": side,
            "Number of electrodes connected in parallel to make a cell": 1.0,
            "Nominal cell capacity [A.h]": g["Q"],
            "Current function [A]": g["Q"],
            "Initial concentration in positive electrode [mol.m-3]": C["sto0"] * C["c_max"],
            "Lower voltage cut-off [V]": 2.5, "Upper voltage cut-off [V]": 4.6,
            "Open-circuit voltage at 0% SOC [V]": 2.5, "Open-circuit voltage at 100% SOC [V]": 4.6,
            "Ambient temperature [K]": T, "Initial temperature [K]": T,
            "Reference temperature [K]": T,
        }, check_already_exists=False)
        return pv

    def protocol(self, name, rest_after_discharge_h=1.0):
        # "wu:<上限の電圧>:<C レート>" は [Wu 2026] の形の手順で、上限の電圧と速さを名指しする。
        # 1 サイクル目の容量を [Wu 2026] にそろえる C レートで回すときに使う。
        if isinstance(name, str) and name.startswith("wu:"):
            try:
                _, v, c = name.split(":")
                v, c = float(v), float(c)
            except ValueError:
                raise Abort("手順 %r は wu:<上限の電圧>:<C レート> の形で書く" % name)
            if not (3.8 < v <= 4.6 and 0 < c <= 5):
                raise Abort("手順 %r の上限の電圧か C レートが範囲の外" % name)
            return ("Charge at %gC until 3.77 V" % c, "Hold at 3.77 V until C/100",
                    "Charge at %gC until %g V" % (c, v), "Rest for 1 hour",
                    "Discharge at %gC until 2.6 V" % c,
                    "Rest for %g hours" % rest_after_discharge_h)
        if name not in PROTOCOLS:
            raise Abort("手順 %r は無い（%s）" % (name, "、".join(sorted(PROTOCOLS))))
        return PROTOCOLS[name](rest_after_discharge_h)
