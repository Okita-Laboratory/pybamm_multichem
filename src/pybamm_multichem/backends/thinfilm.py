"""土台 thinfilm: 平らな薄膜の正極 + 単一イオンの固体電解質 + 金属の負極。

ssb_tianqi_v1 の式を写した（式は変えていない）。

書いている閉じ方
    E3 / S1 / N2 / F1 / G2 / T1 / X0、L1、L2（L1 と L2 は degradation が回す）

式（x は正極の薄膜の中、集電体の反対側の x = 0 が固体電解質との界面）
    負極      eta_n = (2/f) asinh(I / (2 i0n))、i0n = F k_neg (C+/C_all)^a_neg
    電解質    dC+/dt = kr ((delta C_all)^2 - C+^2)、電位の差 I L_e / kappa、
              kappa = F^2 D+ C+ / (R T)
    正極      i0p = F gamma k_pos th_hi^a th_c^a th_lo^(1-a)、
              BV の電流が -I に等しい（代数の式）
    薄膜の中  dCs/dt = D_s d2Cs/dx2、界面で流入 I / (F gamma)、集電体側で 0
gamma は正極と固体電解質の接触率。
"""

import numpy as np
import pybamm

from ..constants import F, R
from ..errors import Abort
from .base import check_supported

NAME = "thinfilm"
SUPPORTS = {
    "elyte": {"E3"},
    "salt": {"S1"},
    "anode": {"N2"},
    "phases": {"F1"},
    "geom": {"G2"},
    "thermo": {"T1"},
    "side": {"X0", "L1", "L2"},
    "temp": {"K0"},
}


def check(spec):
    check_supported(NAME, SUPPORTS, spec)


def build(spec, P, elyte, thermo, T, gamma, cs0, vmin, i0_ref="mobile",
          name="thin-film cell"):
    """(model, geometry) を返す。電流は Parameter "I" [A/m2]（放電を正）。

    P  {"C_all", "Cmax", "Cmin", "Ds", "k_pos", "k_neg", "a_pos", "a_neg", "L_c"}
    """
    check(spec)
    if elyte.id != "E3" or thermo.id != "T1":
        raise Abort("thinfilm は E3 と T1 で組む（%s、%s）" % (elyte.id, thermo.id))
    if not 0 < gamma <= 1:
        raise Abort("接触率 gamma は 0 より大きく 1 以下（%r）" % gamma)
    if not P["Cmin"] < cs0 < P["Cmax"]:
        raise Abort("初期の濃度 cs0 は Cmin と Cmax の間（%r）" % cs0)
    if cs0 < thermo.soc.min() or P["Cmax"] > thermo.soc.max() + 50:
        raise Abort("開回路電位の表の範囲（%.0f-%.0f）が計算の範囲を覆わない"
                    % (thermo.soc.min(), thermo.soc.max()))
    if i0_ref not in ("mobile", "all"):
        raise Abort("i0_ref は mobile か all（%r）" % i0_ref)
    f = F / (R * T)
    g = gamma
    Cp0 = elyte.c_plus0
    I_1C = (P["Cmax"] - P["Cmin"]) * P["L_c"] * F / 3600.0

    model = pybamm.BaseModel(name)
    cs = pybamm.Variable("cs", domain="positive electrode")
    cp = pybamm.Variable("c_plus")
    phis = pybamm.Variable("V")
    Q = pybamm.Variable("Q")
    Iv = pybamm.Parameter("I")

    model.rhs[cp] = elyte.kr * (Cp0 ** 2 - cp ** 2)
    model.rhs[cs] = pybamm.div(P["Ds"] * pybamm.grad(cs))
    model.boundary_conditions[cs] = {"left": (-Iv / (F * g * P["Ds"]), "Neumann"),
                                     "right": (pybamm.Scalar(0), "Neumann")}
    model.rhs[Q] = Iv

    i0n = F * P["k_neg"] * (cp / P["C_all"]) ** P["a_neg"]
    eta_n = 2 / f * pybamm.arcsinh(Iv / (2 * i0n))
    kappa = F ** 2 * elyte.D_plus * cp / (R * T)
    drop_e = Iv * elyte.L_e / kappa
    phi_ep_L = -eta_n - drop_e

    csurf = pybamm.boundary_value(cs, "left")
    dC = P["Cmax"] - P["Cmin"]
    cref = Cp0 if i0_ref == "mobile" else P["C_all"]
    th_hi = pybamm.maximum((P["Cmax"] - csurf) / dC, 1e-12)
    th_lo = pybamm.maximum((csurf - P["Cmin"]) / dC, 1e-12)
    i0p = F * g * P["k_pos"] * th_hi ** P["a_pos"] * (cp / cref) ** P["a_pos"] \
        * th_lo ** (1 - P["a_pos"])
    Eeq = thermo.ocp_conc(csurf, name="E_eq_LiCoO2")
    eta = phis - phi_ep_L - Eeq
    i_pos = i0p * (pybamm.exp(P["a_pos"] * f * eta) - pybamm.exp(-(1 - P["a_pos"]) * f * eta))
    model.algebraic[phis] = (i_pos + Iv) / I_1C

    E0 = thermo.ocp_at(cs0)
    model.initial_conditions[cs] = pybamm.Scalar(cs0)
    model.initial_conditions[cp] = pybamm.Scalar(Cp0)
    model.initial_conditions[phis] = pybamm.Scalar(E0)
    model.initial_conditions[Q] = pybamm.Scalar(0)
    model.variables = {"V": phis, "Q": Q, "cs_surf": csurf, "eta": eta, "drop_e": drop_e,
                       "c_plus": cp, "eta_n": eta_n}
    model.events = [pybamm.Event("V", phis - vmin),
                    pybamm.Event("Cmax", P["Cmax"] - 1.0 - csurf)]
    geometry = {"positive electrode": {"x_p": {"min": 0, "max": P["L_c"]}}}
    return model, geometry


def solve(model, geometry, I, t_eval, npts=60, rtol=1e-8, atol=1e-10):
    """ssb_tianqi_v1 と同じ設定で解く。"""
    pv = pybamm.ParameterValues({"I": I})
    pv.process_model(model)
    pv.process_geometry(geometry)
    mesh = pybamm.Mesh(geometry, {"positive electrode": pybamm.Uniform1DSubMesh},
                       {"x_p": npts})
    disc = pybamm.Discretisation(mesh, {"positive electrode": pybamm.FiniteVolume()})
    disc.process_model(model)
    return pybamm.IDAKLUSolver(rtol=rtol, atol=atol).solve(model, np.asarray(t_eval, float))
