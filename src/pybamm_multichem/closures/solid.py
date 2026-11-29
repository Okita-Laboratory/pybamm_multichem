"""口 F（固相の相の数）。cellcore_v3 と cellcore_v5 の式をそのまま写した。

F1Single   固相は一つの相
F2TwoPhase 繋がっている相（1）と繋がりにくい相（2）。体積あたりの繋がりやすさ g で結ぶ
             div(i_s1) = -( a1 j1 + g (phi_s1 - phi_s2) )
             div(i_s2) = -  a2 j2 + g (phi_s1 - phi_s2)
           集電体から電流が入るのは相 1 だけである。
F1Film     F1 に、界面の膜（直列の RC）を足したもの。口の記号は F1 のまま。
"""

import numpy as np
import pybamm

from ..errors import Abort


class F1Single:
    id = "F1"

    def __init__(self, solid_brugg):
        self.solid_brugg = solid_brugg

    def make_vars(self, surface_form):
        V = dict(
            phi_s=pybamm.Variable("phi_s", domain="positive electrode"),
            c_s=pybamm.Variable(
                "c_s", domain="positive particle",
                auxiliary_domains={"secondary": "positive electrode"}))
        if surface_form:
            V["dphi"] = pybamm.Variable("dphi", domain="positive electrode")
        return V

    def build(self, ctx, V):
        p, I = ctx["p"], ctx["I"]
        sig = (p["sigma"] * p["eps_s"] ** p["bg"] if self.solid_brugg
               else p["sigma"])
        phi_s, c_s = V["phi_s"], V["c_s"]
        j = ctx["bv"](phi_s, c_s, V.get("dphi"))
        aj_pos = p["a_s"] * j
        i_s = -sig * pybamm.grad(phi_s)
        rhs, alg = {}, {}
        if ctx["surface_form"]:
            aj_tot = -pybamm.div(i_s)
            rhs[V["dphi"]] = (aj_tot - aj_pos) / (p["a_s"] * ctx["cdl"])
            alg[phi_s] = V["dphi"] - (phi_s - ctx["phi_e_pos"])
            aj_elyte = aj_tot
        else:
            alg[phi_s] = p["L_pos"] ** 2 * (pybamm.div(i_s) + aj_pos)
            aj_elyte = aj_pos
        bcs = {phi_s: {"left": (pybamm.Scalar(0), "Neumann"),
                       "right": (I / (-sig), "Neumann")}}
        rhs[c_s] = ctx["particle_rhs"](c_s)
        bcs[c_s] = ctx["particle_bcs"](c_s, j)
        init = {phi_s: pybamm.Scalar(ctx["u0"]),
                c_s: pybamm.Scalar(ctx["cs0"])}
        if ctx["surface_form"]:
            init[V["dphi"]] = pybamm.Scalar(ctx["u0"])
        return dict(rhs=rhs, alg=alg, bcs=bcs, aj_elyte=aj_elyte, init=init,
                    V_pos=pybamm.boundary_value(phi_s, "right"),
                    extra={"sto_surf_min": pybamm.min(pybamm.surf(c_s)) / p["c_max"],
                           # 放電で埋まっていく正極（Al3+ が入る有機正極など）は、
                           # 上限に当たったところで止めたいので最大値も出す
                           "sto_surf_max": pybamm.max(pybamm.surf(c_s)) / p["c_max"],
                           "j1": j})


class F2TwoPhase:
    id = "F2"

    def __init__(self, solid_brugg, f2, sigma2, g):
        """f2      繋がりにくい相の活物質の割合
        sigma2  その相の伝導率 [S/m]
        g       二つの相の、体積あたりの繋がりやすさ [S/m3]
        """
        if not (0.0 <= f2 < 1.0):
            raise Abort("f2 が %r である。0 以上 1 未満でなければならない" % f2)
        if sigma2 <= 0 or g <= 0:
            raise Abort("sigma2 と g は 0 より大きくなければならない（%r、%r）"
                        % (sigma2, g))
        self.solid_brugg, self.f2, self.sigma2, self.g = solid_brugg, f2, sigma2, g

    def make_vars(self, surface_form):
        aux = {"secondary": "positive electrode"}
        V = dict(
            phi_s1=pybamm.Variable("phi_s1", domain="positive electrode"),
            phi_s2=pybamm.Variable("phi_s2", domain="positive electrode"),
            c_s1=pybamm.Variable("c_s1", domain="positive particle",
                                 auxiliary_domains=aux),
            c_s2=pybamm.Variable("c_s2", domain="positive particle",
                                 auxiliary_domains=aux))
        if surface_form:
            V["dphi1"] = pybamm.Variable("dphi1", domain="positive electrode")
            V["dphi2"] = pybamm.Variable("dphi2", domain="positive electrode")
        return V

    def build(self, ctx, V):
        p, I = ctx["p"], ctx["I"]
        f1 = 1.0 - self.f2
        sig1 = (p["sigma"] * p["eps_s"] ** p["bg"] if self.solid_brugg
                else p["sigma"])
        sig2 = (self.sigma2 * p["eps_s"] ** p["bg"] if self.solid_brugg
                else self.sigma2)
        a1, a2 = p["a_s"] * f1, p["a_s"] * self.f2
        ph1, ph2, cs1, cs2 = V["phi_s1"], V["phi_s2"], V["c_s1"], V["c_s2"]
        j1 = ctx["bv"](ph1, cs1, V.get("dphi1"))
        j2 = ctx["bv"](ph2, cs2, V.get("dphi2"))
        i_s1 = -sig1 * pybamm.grad(ph1)
        i_s2 = -sig2 * pybamm.grad(ph2)
        gx = self.g * (ph1 - ph2)

        rhs, alg, bcs = {}, {}, {}
        if ctx["surface_form"]:
            tot1 = -pybamm.div(i_s1) - gx
            tot2 = -pybamm.div(i_s2) + gx
            rhs[V["dphi1"]] = (tot1 - a1 * j1) / (a1 * ctx["cdl"])
            rhs[V["dphi2"]] = (tot2 - a2 * j2) / (a2 * ctx["cdl"])
            alg[ph1] = V["dphi1"] - (ph1 - ctx["phi_e_pos"])
            alg[ph2] = V["dphi2"] - (ph2 - ctx["phi_e_pos"])
            aj_elyte = tot1 + tot2
        else:
            alg[ph1] = p["L_pos"] ** 2 * (pybamm.div(i_s1) + a1 * j1 + gx)
            alg[ph2] = p["L_pos"] ** 2 * (pybamm.div(i_s2) + a2 * j2 - gx)
            aj_elyte = a1 * j1 + a2 * j2
        bcs[ph1] = {"left": (pybamm.Scalar(0), "Neumann"),
                    "right": (I / (-sig1), "Neumann")}
        bcs[ph2] = {"left": (pybamm.Scalar(0), "Neumann"),
                    "right": (pybamm.Scalar(0), "Neumann")}
        for cs, j in ((cs1, j1), (cs2, j2)):
            rhs[cs] = ctx["particle_rhs"](cs)
            bcs[cs] = ctx["particle_bcs"](cs, j)
        init = {ph1: pybamm.Scalar(ctx["u0"]), ph2: pybamm.Scalar(ctx["u0"]),
                cs1: pybamm.Scalar(ctx["cs0"]), cs2: pybamm.Scalar(ctx["cs0"])}
        if ctx["surface_form"]:
            init[V["dphi1"]] = pybamm.Scalar(ctx["u0"])
            init[V["dphi2"]] = pybamm.Scalar(ctx["u0"])
        return dict(rhs=rhs, alg=alg, bcs=bcs, aj_elyte=aj_elyte, init=init,
                    V_pos=pybamm.boundary_value(ph1, "right"),
                    extra={"sto_surf_min":
                           pybamm.min(pybamm.surf(cs1)) / p["c_max"],
                           "sto_surf_max":
                           pybamm.max(pybamm.surf(cs1)) / p["c_max"],
                           "sto_surf_min2":
                           pybamm.min(pybamm.surf(cs2)) / p["c_max"],
                           "j1": j1, "j2": j2,
                           "dphi12_max": pybamm.max(ph1 - ph2),
                           "dphi12_min": pybamm.min(ph1 - ph2)})


class F1Film(F1Single):
    """F1 に界面の膜（直列の RC、面積あたりの r_film [Ohm m2] と c_film [F/m2]）を足す。

    膜は時間の項を持つので、二重層を入れた形（surface_form）でしか組めない。
    """

    id = "F1"

    def __init__(self, solid_brugg, r_film, c_film):
        if r_film is None or c_film is None:
            raise Abort("膜を入れるなら R_film と C_film の両方が要る")
        if r_film <= 0 or c_film <= 0:
            raise Abort("R_film と C_film は 0 より大きくなければならない（%r、%r）"
                        % (r_film, c_film))
        super().__init__(solid_brugg)
        self.r_film, self.c_film = float(r_film), float(c_film)

    def make_vars(self, surface_form):
        if not surface_form:
            raise Abort("膜は surface_form でしか組めない")
        V = super().make_vars(surface_form)
        V["dphi_f"] = pybamm.Variable("dphi_f", domain="positive electrode")
        return V

    def build(self, ctx, V):
        p, I = ctx["p"], ctx["I"]
        if not ctx["surface_form"]:
            raise Abort("膜は surface_form でしか組めない")
        sig = (p["sigma"] * p["eps_s"] ** p["bg"] if self.solid_brugg
               else p["sigma"])
        phi_s, c_s, dphi, dphi_f = V["phi_s"], V["c_s"], V["dphi"], V["dphi_f"]
        j = ctx["bv"](phi_s, c_s, dphi)
        aj_pos = p["a_s"] * j
        i_s = -sig * pybamm.grad(phi_s)
        aj_tot = -pybamm.div(i_s)
        i_tot = aj_tot / p["a_s"]

        rhs, alg = {}, {}
        rhs[dphi] = (aj_tot - aj_pos) / (p["a_s"] * ctx["cdl"])
        rhs[dphi_f] = (i_tot - dphi_f / self.r_film) / self.c_film
        alg[phi_s] = (dphi + dphi_f) - (phi_s - ctx["phi_e_pos"])
        aj_elyte = aj_tot

        bcs = {phi_s: {"left": (pybamm.Scalar(0), "Neumann"),
                       "right": (I / (-sig), "Neumann")}}
        rhs[c_s] = ctx["particle_rhs"](c_s)
        bcs[c_s] = ctx["particle_bcs"](c_s, j)
        init = {phi_s: pybamm.Scalar(ctx["u0"]),
                c_s: pybamm.Scalar(ctx["cs0"]),
                dphi: pybamm.Scalar(ctx["u0"]),
                dphi_f: pybamm.Scalar(0.0)}
        return dict(rhs=rhs, alg=alg, bcs=bcs, aj_elyte=aj_elyte, init=init,
                    V_pos=pybamm.boundary_value(phi_s, "right"),
                    extra={"sto_surf_min": pybamm.min(pybamm.surf(c_s))
                           / p["c_max"], "j1": j,
                           "dphi_f_max": pybamm.max(dphi_f)})


def film_from_arc(p, diam, freq):
    """実測の弧（直径 [Ohm] と周波数 [Hz]）から (R_film, C_film) を出す（cellcore_v5）。"""
    area = p["a_s"] * p["L_pos"] * p["A"]
    r_film = diam * area
    c_film = 1.0 / (2 * np.pi * r_film * freq)
    return r_film, c_film
