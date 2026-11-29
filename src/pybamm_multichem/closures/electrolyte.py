"""口 E（電解質の閉じ方）。

E1Binary と E2Dilute は cellcore_v2 の式をそのまま写した（式は一字も変えていない）。
口 E は、どの変数を立てるか、その保存式、境界条件、電解質の電流 i_e、初期値を丸ごと
受け持つ。

E3SingleIon は ssb_tianqi_v1 の固体電解質の扱いを、値の入れ物として切り出したもの
である。動くのは陽イオンだけなので濃度の勾配が立たず、電解質は伝導率
kappa = F^2 D+ C+ / (R T) の直列の抵抗になる。式は backends/thinfilm.py が組む。
"""

import pybamm

from ..constants import F
from ..errors import Abort
from ..reactions import REACTIONS, sigma_plus


class E1Binary:
    """二成分の濃厚溶液（Newman）。kappa、D、tdf、tplus は濃度 c [mol/m3] の関数。"""

    id = "E1"
    salt_slots = {"S1", "S2"}

    def __init__(self, kappa, D, tdf, tplus, bg, c_ref):
        self.kappa, self.D, self.tdf, self.tplus = kappa, D, tdf, tplus
        self.bg, self.c_ref = bg, c_ref

    def make_vars(self):
        c_sep = pybamm.Variable("c_sep", domain="separator")
        c_pos = pybamm.Variable("c_pos", domain="positive electrode")
        phi_e_sep = pybamm.Variable("phi_e_sep", domain="separator")
        phi_e_pos = pybamm.Variable("phi_e_pos", domain="positive electrode")
        return dict(c=pybamm.concatenation(c_sep, c_pos), c_pos=c_pos,
                    phi_e=pybamm.concatenation(phi_e_sep, phi_e_pos),
                    phi_e_pos=phi_e_pos, phi_e_sep=phi_e_sep,
                    conc_pos={"c": c_pos})

    def build(self, ctx, V):
        p, I, aj = ctx["p"], ctx["I"], ctx["aj"]
        eps, tor, F_RT = ctx["eps"], ctx["tor"], ctx["F_RT"]
        sp_pos = sigma_plus(ctx["rx_pos"])
        sp_neg = sigma_plus(ctx["rx_neg"])
        c = V["c"]
        phi_e = V["phi_e"]

        # 口 S。s_c = sigma_+ - t+ の一本。
        s_c = sp_pos - self.tplus(c)
        N = -tor * self.D(c) * pybamm.grad(c)
        rhs = {c: (-pybamm.div(N) + s_c * aj / F) / eps}
        c_left = pybamm.boundary_value(c, "left")
        s_c_left = sp_neg - self.tplus(c_left)
        dcdx_left = -s_c_left * I / (F * p["eps_sep"] ** self.bg * self.D(c_left))
        bcs = {c: {"left": (dcdx_left, "Neumann"),
                   "right": (pybamm.Scalar(0), "Neumann")}}

        kap_eff = tor * self.kappa(c)
        i_e = (-kap_eff * pybamm.grad(phi_e)
               + 2 * kap_eff / F_RT * (1 - self.tplus(c)) * self.tdf(c)
               * pybamm.grad(c) / c)

        ce0 = ctx["ce0_binary"]
        if ce0 is None:
            raise Abort("二成分の初期濃度が渡されていない")
        return dict(rhs=rhs, bcs=bcs, i_e=i_e,
                    init={c: pybamm.Scalar(ce0), phi_e: pybamm.Scalar(0)},
                    extra={"c_e": c, "c_min": pybamm.min(c),
                           "c_max": pybamm.max(c), "tplus": self.tplus(c),
                           "kept": s_c * aj / F})


class E2Dilute:
    """多成分の希薄溶液（Nernst-Planck と電気的中性）。

    tracked  [(名前, z, D), ...]   自分の保存式を持つ化学種
    elim     (名前, z, D)          電気的中性で決まる化学種（1 つだけ）
    c0       {名前: 初期濃度}      追う化学種ぶん
    c_ref    {名前: 基準濃度}      負極の Nernst の項に使う
    """

    id = "E2"
    salt_slots = {"S3"}

    def __init__(self, tracked, elim, bg, c0, c_ref):
        self.tracked, self.elim, self.bg, self.c0 = tracked, elim, bg, c0
        self.c_ref = c_ref
        names = [t[0] for t in tracked]
        if len(set(names)) != len(names):
            raise Abort("追う化学種の名前が重なっている")
        if elim[0] in names:
            raise Abort("消す化学種 %s が追う側にも入っている" % elim[0])
        if elim[1] == 0:
            raise Abort("消す化学種の電荷が 0 である。電気的中性で解けない")

    def make_vars(self):
        conc, conc_pos = {}, {}
        for name, _z, _D in self.tracked:
            vs = pybamm.Variable("%s_sep" % name, domain="separator")
            vp = pybamm.Variable("%s_pos" % name, domain="positive electrode")
            conc[name] = pybamm.concatenation(vs, vp)
            conc_pos[name] = vp
        phi_e_sep = pybamm.Variable("phi_e_sep", domain="separator")
        phi_e_pos = pybamm.Variable("phi_e_pos", domain="positive electrode")
        return dict(conc=conc, conc_pos=conc_pos,
                    phi_e=pybamm.concatenation(phi_e_sep, phi_e_pos),
                    phi_e_pos=phi_e_pos, phi_e_sep=phi_e_sep)

    def build(self, ctx, V):
        p, I, aj = ctx["p"], ctx["I"], ctx["aj"]
        eps, tor, F_RT = ctx["eps"], ctx["tor"], ctx["F_RT"]
        _n_pos, sig_pos = REACTIONS[ctx["rx_pos"]]
        _n_neg, sig_neg = REACTIONS[ctx["rx_neg"]]
        all_names = [t[0] for t in self.tracked] + [self.elim[0]]
        for who, sig in (("正極", sig_pos), ("負極", sig_neg)):
            miss = [k for k in all_names if k not in sig]
            if miss:
                raise Abort("%s の反応に化学種 %s の化学量数が無い。0 と見なさない"
                            % (who, "、".join(miss)))

        conc, grads = V["conc"], {}
        phi_e = V["phi_e"]
        gphi = pybamm.grad(phi_e)

        z_e, D_e = self.elim[1], self.elim[2]
        c_elim = -sum(z * conc[n] for n, z, _ in self.tracked) / z_e

        def flux(c, z, D, gc):
            return -tor * D * (gc + z * c * F_RT * gphi)

        fluxes, rhs = {}, {}
        for name, z, D in self.tracked:
            grads[name] = pybamm.grad(conc[name])
            fluxes[name] = flux(conc[name], z, D, grads[name])
            # 口 S3。並びのまま入る。
            rhs[conc[name]] = (-pybamm.div(fluxes[name])
                               + sig_pos[name] * aj / F) / eps
        g_elim = -sum(z * grads[n] for n, z, _ in self.tracked) / z_e
        N_elim = flux(c_elim, z_e, D_e, g_elim)
        i_e = F * (z_e * N_elim
                   + sum(z * fluxes[n] for n, z, _ in self.tracked))

        # 壁（金属の負極）。流束が決まっているので勾配を解く
        tau_w = p["eps_sep"] ** self.bg
        cL = {n: pybamm.boundary_value(conc[n], "left") for n in conc}
        cL_elim = -sum(z * cL[n] for n, z, _ in self.tracked) / z_e
        N_w = {n: sig_neg[n] * I / F for n in all_names}
        num = N_w[self.elim[0]] + (D_e / z_e) * sum(
            z * N_w[n] / D for n, z, D in self.tracked)
        den = tau_w * D_e * ((1.0 / z_e) * sum(z ** 2 * cL[n]
                                               for n, z, _ in self.tracked)
                             + z_e * cL_elim)
        fg = -num / den
        bcs = {}
        for name, z, D in self.tracked:
            gw = -N_w[name] / (tau_w * D) - z * cL[name] * fg
            bcs[conc[name]] = {"left": (gw, "Neumann"),
                               "right": (pybamm.Scalar(0), "Neumann")}

        init = {phi_e: pybamm.Scalar(0)}
        for name, _z, _D in self.tracked:
            if name not in self.c0:
                raise Abort("化学種 %s の初期濃度が無い" % name)
            init[conc[name]] = pybamm.Scalar(self.c0[name])

        extra = {"c_elim": c_elim, "fg_wall": fg,
                 "wall_conc": dict(cL), "ref_conc": dict(self.c_ref)}
        for name, _z, _D in self.tracked:
            extra["c_%s_min" % name] = pybamm.min(conc[name])
            extra["c_%s_max" % name] = pybamm.max(conc[name])
            extra["c_%s_wall" % name] = cL[name]
        return dict(rhs=rhs, bcs=bcs, i_e=i_e, init=init, extra=extra)


class E3SingleIon:
    """単一イオンの導体（Tian と Qi の固体電解質）。

    D_plus   動ける Li+ の拡散係数 [m2/s]
    c_plus0  動ける Li+ の濃度 [mol/m3]（Tian と Qi では delta C_all）
    kr       解離と再結合の速さ [m3/(mol s)]。正味の生成 kr (c_plus0^2 - C+^2)
    L_e      厚さ [m]
    """

    id = "E3"
    salt_slots = {"S1"}

    def __init__(self, D_plus, c_plus0, kr, L_e):
        for name, v in (("D_plus", D_plus), ("c_plus0", c_plus0), ("L_e", L_e)):
            if v is None or v <= 0:
                raise Abort("E3 の %s は 0 より大きい値が要る（%r）" % (name, v))
        if kr is None or kr < 0:
            raise Abort("E3 の kr は 0 以上の値が要る（%r）" % kr)
        self.D_plus, self.c_plus0, self.kr, self.L_e = D_plus, c_plus0, kr, L_e
