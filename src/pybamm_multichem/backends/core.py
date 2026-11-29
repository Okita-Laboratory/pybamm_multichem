"""土台 core: 多孔質の正極 + 金属の負極の、保存則の核（cellcore_v4 の build を写した）。

書いている閉じ方
    E1、E2 / S1、S2、S3 / N2 / F1、F2 / G1 / T1 / X0、M1、D1、R1
    （M1、D1、R1 は degradation が回す）

核は五つの保存則（固相の電荷、電解質の電荷、電解質の物質、粒子の中の拡散、
Butler-Volmer の界面の電流）で、口 E と口 F の閉じ方が自分の変数と式を受け持つ。
式は cellcore_v4 と一字も変えていない。加えたのは次の二点だけである。
  (1) 口の検査を、この土台の SUPPORTS で行う。
  (2) 電解液のたまり（dualion_fade_v11 の add_reservoir）を、E1 の一般の形で足せる
      ようにした（add_reservoir）。たまりの式の s_c は負極の反応の sigma_+ - t+ で、
      Li 金属では dualion_fade_v11 と同じ 1 - t+ になる。
"""

import numpy as np
import pybamm

from ..constants import F, R
from ..errors import Abort
from ..reactions import (check_reaction, nernst_neg_from_sigma, salt_slot_of,
                         sigma_plus)
from .base import check_supported

NAME = "core"
SUPPORTS = {
    "elyte": {"E1", "E2"},
    "salt": {"S1", "S2", "S3"},
    "anode": {"N2"},
    "phases": {"F1", "F2"},
    "geom": {"G1"},
    "thermo": {"T1"},
    "side": {"X0", "M1", "D1", "R1"},
    "temp": {"K0"},
}


def check(spec):
    check_supported(NAME, SUPPORTS, spec)


def build(spec, p, elyte, solid, thermo, rx_pos, rx_neg, i0_fn, i0_neg,
          cs0, u0, D_s, particle_flux, events_fn, surface_form=False, cdl=None,
          nernst_neg=False, rext_in_ref=True, q_in_mAh=True, ce0_binary=None,
          current_sym=None, cdl_neg=None, eta_n0=None, name="cell"):
    """核を組む（cellcore_v4.build と同じ式）。(model, geometry) を返す。"""
    check(spec)
    if spec["elyte"] != elyte.id:
        raise Abort("spec の口 E は %s、渡されたのは %s" % (spec["elyte"], elyte.id))
    if spec["phases"] != solid.id:
        raise Abort("spec の口 F は %s、渡されたのは %s" % (spec["phases"], solid.id))
    if spec["thermo"] != thermo.id:
        raise Abort("spec の口 T は %s、渡されたのは %s" % (spec["thermo"], thermo.id))
    if spec["salt"] not in elyte.salt_slots:
        raise Abort("口 E %s は口 S %s と組み合わせられない" % (elyte.id, spec["salt"]))
    got = salt_slot_of(rx_pos)
    if got != spec["salt"]:
        raise Abort("正極の反応 %s からは口 S が %s、spec は %s" % (rx_pos, got, spec["salt"]))
    for k in (rx_pos, rx_neg):
        check_reaction(k)
    if surface_form and (cdl is None or cdl <= 0):
        raise Abort("二重層を入れるなら C_dl（0 より大きい値）が要る")
    if cdl_neg is not None and cdl_neg <= 0:
        raise Abort("負極の二重層の C_dl,neg は 0 より大きい値が要る（%r）" % cdl_neg)
    if events_fn is None:
        raise Abort("止める条件（events_fn）が無い。代わりの条件は置かない")

    T = p["T"]
    F_RT = F / (R * T)
    model = pybamm.BaseModel(name)
    I = (pybamm.Parameter("Current density [A.m-2]") if current_sym is None
         else current_sym)
    Q = pybamm.Variable("Q")
    eps = pybamm.concatenation(
        pybamm.PrimaryBroadcast(p["eps_sep"], "separator"),
        pybamm.PrimaryBroadcast(p["eps_pos"], "positive electrode"))
    tor = eps ** p["bg"]

    VE = elyte.make_vars()
    VS = solid.make_vars(surface_form)

    def bv(phi_sk, c_sk, dphi_k):
        U = thermo.ocp(c_sk, p["c_max"])
        eta = (dphi_k - U) if surface_form else (phi_sk - VE["phi_e_pos"] - U)
        i0 = i0_fn(pybamm.surf(c_sk), p["c_max"], VE["conc_pos"])
        return i0 * (pybamm.exp((1 - p["alpha"]) * F_RT * eta)
                     - pybamm.exp(-p["alpha"] * F_RT * eta))

    def particle_rhs(c_sk):
        Db, _Ds = D_s(c_sk, pybamm.surf(c_sk), p["c_max"])
        return -pybamm.div(-Db * pybamm.grad(c_sk))

    def particle_bcs(c_sk, j):
        _Db, Ds = D_s(c_sk, pybamm.surf(c_sk), p["c_max"])
        return {"left": (pybamm.Scalar(0), "Neumann"),
                "right": (particle_flux(j) / Ds, "Neumann")}

    sctx = dict(p=p, I=I, bv=bv, particle_rhs=particle_rhs,
                particle_bcs=particle_bcs, phi_e_pos=VE["phi_e_pos"],
                surface_form=surface_form, cdl=cdl, u0=u0, cs0=cs0)
    S = solid.build(sctx, VS)

    aj = pybamm.concatenation(pybamm.PrimaryBroadcast(0, "separator"),
                              S["aj_elyte"])
    ctx = dict(p=p, I=I, eps=eps, tor=tor, F_RT=F_RT, rx_pos=rx_pos,
               rx_neg=rx_neg, aj=aj, ce0_binary=ce0_binary)
    E = elyte.build(ctx, VE)

    model.rhs.update(E["rhs"]); model.rhs.update(S["rhs"])
    model.algebraic.update(S["alg"])
    model.boundary_conditions.update(E["bcs"]); model.boundary_conditions.update(S["bcs"])
    model.initial_conditions.update(E["init"]); model.initial_conditions.update(S["init"])

    # 負極（口 N2）。cdl_neg を渡さなければ抵抗だけ、渡せば二重層を持つ状態にする
    eta_ss = 2 / F_RT * pybamm.arcsinh(I / (2 * i0_neg))
    if cdl_neg is None:
        eta_n = eta_ss
    else:
        eta_n = pybamm.Variable("eta_n")
        j_n = 2 * i0_neg * pybamm.sinh(F_RT * eta_n / 2)
        model.rhs[eta_n] = (I - j_n) / cdl_neg
        if eta_n0 is None:
            if current_sym is not None:
                raise Abort("電流を記号で渡しているので、eta_n0 を渡すこと")
            model.initial_conditions[eta_n] = eta_ss
        else:
            model.initial_conditions[eta_n] = pybamm.Scalar(eta_n0)

    phi_e = VE["phi_e"]
    model.algebraic[phi_e] = (p["L_sep"] + p["L_pos"]) ** 2 * (pybamm.div(E["i_e"]) - aj)
    if nernst_neg:
        U_n = nernst_neg_from_sigma(rx_neg, E["extra"], F_RT)
    else:
        U_n = pybamm.Scalar(0)
    model.boundary_conditions[phi_e] = {"left": (-(eta_n + U_n), "Dirichlet"),
                                        "right": (pybamm.Scalar(0), "Neumann")}

    model.rhs[Q] = (I * p["A"] / 3600 * 1000) if q_in_mAh else I
    model.initial_conditions[Q] = pybamm.Scalar(0)

    phi_e_ref = pybamm.boundary_value(VE["phi_e_sep"], "right")
    V_cell = S["V_pos"] - p["R_ext"] * I
    V_ref = S["V_pos"] - phi_e_ref
    if rext_in_ref:
        V_ref = V_ref - p["R_ext"] * I
    model.variables = {"Q": Q, "Q [mAh]": Q, "V_cell": V_cell, "V_ref": V_ref,
                       "V": S["V_pos"], "i_e": E["i_e"], "aj": aj,
                       "U_n": U_n, "eta_n": eta_n}
    for d in (E["extra"], S["extra"]):
        for k_, v_ in d.items():
            if isinstance(v_, pybamm.Symbol):
                model.variables[k_] = v_

    model.events = events_fn(model.variables)
    if not model.events:
        raise Abort("止める条件が一つも無い。代わりの条件は置かない")

    geometry = {
        "separator": {"x_s": {"min": 0, "max": p["L_sep"]}},
        "positive electrode": {"x_p": {"min": p["L_sep"],
                                       "max": p["L_sep"] + p["L_pos"]}},
        "positive particle": {"r_p": {"min": 0, "max": p["R_p"]}},
    }
    return model, geometry


def add_reservoir(model, p, elyte, rx_neg, v_res, c0):
    """x = 0 につながった、よく混ざった電解液のたまりを足す（dualion_fade_v11 から）。

        境界 x = 0   c = c_res（Dirichlet）
        たまり       V_res dc_res/dt = -A (N(0) - s_c(c_res) I / F)
                     N(0) = -eps_sep^bg D(c_res) dc/dx|0、s_c = sigma_+(負極) - t+
    E1 のときだけ組める。初期の濃度 c0 は呼ぶ側が決める（空隙とたまりで同じ値）。
    """
    if elyte.id != "E1":
        raise Abort("たまりは E1 のときだけ組める（%s）" % elyte.id)
    if v_res <= 0:
        raise Abort("たまりの体積は 0 より大きい値が要る（%r）" % v_res)
    c = [k for k in model.rhs if isinstance(k, pybamm.ConcatenationVariable)]
    if len(c) != 1:
        raise Abort("電解液の塩の変数が見つからない")
    c = c[0]
    I = pybamm.Parameter("Current density [A.m-2]")
    c_res = pybamm.Variable("c_res")
    N0 = -p["eps_sep"] ** p["bg"] * elyte.D(c_res) * pybamm.BoundaryGradient(c, "left")
    s_c = sigma_plus(rx_neg) - elyte.tplus(c_res)
    model.boundary_conditions[c] = {"left": (c_res, "Dirichlet"),
                                    "right": (pybamm.Scalar(0), "Neumann")}
    model.rhs[c_res] = -p["A"] / v_res * (N0 - s_c * I / F)
    model.initial_conditions[c] = pybamm.Scalar(c0)
    model.initial_conditions[c_res] = pybamm.Scalar(c0)
    model.variables["c_res"] = c_res


def solve(model, geometry, I_dens, t_eval, npts=30, rtol=1e-6, atol=1e-8,
          t_interp=False):
    """有限体積法で離散化して IDAKLU で解く（元のスクリプトと同じ設定）。

    t_interp が True なら [t0, t_end] を解いて t_eval で内挿する（cellcore_check2 の形）。
    False なら t_eval をそのまま渡す（alion_appiah_v1、dualion_fade_v11 の形）。
    """
    pv = pybamm.ParameterValues({"Current density [A.m-2]": I_dens})
    pv.process_model(model)
    pv.process_geometry(geometry)
    sub = {k: pybamm.Uniform1DSubMesh for k in
           ("separator", "positive electrode", "positive particle")}
    mesh = pybamm.Mesh(geometry, sub, {"x_s": npts, "x_p": npts, "r_p": npts})
    disc = pybamm.Discretisation(mesh, {k: pybamm.FiniteVolume() for k in sub})
    disc.process_model(model)
    solver = pybamm.IDAKLUSolver(rtol=rtol, atol=atol)
    t_eval = np.asarray(t_eval, dtype=float)
    if t_interp:
        return solver.solve(model, [float(t_eval[0]), float(t_eval[-1])], t_interp=t_eval)
    return solver.solve(model, t_eval)
