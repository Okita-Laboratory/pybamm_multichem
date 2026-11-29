"""Cell: 七つ組とパラメータの組から電池を組み、放電と劣化を計算する入口。

    import pybamm_multichem as pm
    ps = pm.cells.InnocentiPTMA(registry_csv="param_registry_v36-1.csv",
                                data_dir="innocenti/Experimental and simulation results")
    cell = pm.Cell(ps.PUBLISHED_SPEC, ps)          # 論文の七つ組
    res = cell.discharge(c_rate=0.2)

七つ組は辞書で渡す。論文の七つ組から口を一つ替えるときは
    spec = dict(ps.PUBLISHED_SPEC, phases="F2")
    cell = pm.Cell(spec, ps)
    res = cell.discharge(c_rate=5, solid_opts={"f2": 0.2, "sigma2": 1e-3, "g": 1e4})

組めない七つ組（土台が書いていない閉じ方、パラメータの組が値を持たない閉じ方）は、
Cell を作るところで止まる。代わりの閉じ方や値では回さない。
"""

from dataclasses import dataclass, field

import numpy as np

from .backends import BACKENDS
from .errors import Abort
from .slots import check_spec, describe


def check_pybamm_version():
    """PyBaMM の版が固定の版（PYBAMM_VERSION）でなければ止める（v4）。"""
    import pybamm
    from . import PYBAMM_VERSION
    got = ".".join(pybamm.__version__.split(".")[:3])
    if got != PYBAMM_VERSION:
        raise Abort("PyBaMM の版が %s である。このパッケージは %s で数を出す"
                    "（版が違うと同じコードでも数が変わる）。~/venv/bin/pip install pybamm==%s"
                    % (pybamm.__version__, PYBAMM_VERSION, PYBAMM_VERSION))


@dataclass
class Result:
    """放電 1 回の結果。"""
    t: np.ndarray
    voltage: np.ndarray
    capacity: np.ndarray
    capacity_unit: str
    voltage_name: str
    termination: str
    extra: dict = field(default_factory=dict)
    solution: object = None

    @property
    def final_capacity(self):
        return float(self.capacity[-1])


class Cell:
    def __init__(self, spec, params):
        check_pybamm_version()
        check_spec(spec)
        if params.BACKEND not in BACKENDS:
            raise Abort("パラメータの組 %s の土台 %r は無い" % (params.NAME, params.BACKEND))
        self.backend = BACKENDS[params.BACKEND]
        self.backend.check(spec)
        params.check(spec)
        self.spec = dict(spec)
        self.params = params

    def __repr__(self):
        return "Cell(%s; %s; %s)" % (self.params.NAME, self.backend.NAME, describe(self.spec))

    # ------------------------------------------------------------------ core
    def build_core(self, params=None, surface_form=False, cdl=None, cdl_neg=None,
                   eta_n0=None, solid_opts=None, v_res=0.0, current_sym=None):
        """土台 core の模型を組む。(model, geometry) を返す。"""
        self._need("core")
        ps = params or self.params
        sp = self.spec
        el = ps.elyte(sp["elyte"])
        so = ps.solid(sp["phases"], **(solid_opts or {}))
        th = ps.thermo(sp["thermo"])
        cs0, u0, ce0 = ps.initial(v_res) if v_res else ps.initial()
        model, geometry = self.backend.build(
            sp, ps.p, el, so, th, ps.rx_pos, ps.rx_neg, ps.i0_fn, ps.i0_neg,
            cs0, u0, ps.D_s, ps.particle_flux, ps.events_fn,
            surface_form=surface_form, cdl=cdl, nernst_neg=ps.nernst_neg,
            rext_in_ref=ps.rext_in_ref, q_in_mAh=ps.q_in_mAh, ce0_binary=ce0,
            current_sym=current_sym, cdl_neg=cdl_neg, eta_n0=eta_n0, name=ps.NAME)
        if v_res:
            self.backend.add_reservoir(model, ps.p, el, ps.rx_neg, v_res, ce0)
        return model, geometry

    # ------------------------------------------------------------- thinfilm
    def build_thinfilm(self, gamma=1.0, params=None):
        self._need("thinfilm")
        ps = params or self.params
        sp = self.spec
        return self.backend.build(sp, ps.P, ps.elyte(sp["elyte"]), ps.thermo(sp["thermo"]),
                                  ps.T, gamma, ps.cs0, ps.vmin, ps.i0_ref, name=ps.NAME)

    # ----------------------------------------------------------- pybamm_dfn
    def make_pybamm_model(self, **xopts):
        self._need("pybamm_dfn")
        # 電池の組が MODEL_OPTIONS を持つなら、それも PyBaMM に渡す（接触抵抗など、
        # 七つ組では表せない選択肢。持たない組は今までどおり）
        extra = getattr(self.params, "MODEL_OPTIONS", None)
        return self.backend.make_model(self.spec, self.params.MODEL_CLASS,
                                       extra_options=extra, **xopts)

    # ------------------------------------------------------------- 放電
    def discharge(self, c_rate, t_end=None, n_t=None, vmin=None, voltage=None,
                  current_definition=None, solid_opts=None, v_res=0.0, gamma=1.0,
                  npts=None, rtol=None, atol=None, params=None, current_density=None,
                  t_interp=False):
        """定電流の放電を 1 回計算する。

        core      c_rate は current_definition の 1C で数える（PTMA は model か measured、
                  アルミニウムは paper）。vmin を渡すと、その電圧で後から切る。
        thinfilm  gamma は接触率。
        t_interp  True なら、解き手の点ではなく等間隔の n_t 点で結果を返す（core だけ）。
        """
        ps = params or self.params
        name = self.backend.NAME
        if name == "core":
            defs = {} if current_definition is None else {"definition": current_definition}
            I = current_density if current_density is not None else \
                ps.current_density(c_rate, **defs)
            model, geometry = self.build_core(params=ps, solid_opts=solid_opts, v_res=v_res)
            t_end = t_end or 3600.0 / c_rate * ps.T_END_FACTOR
            n_t = n_t or ps.N_T
            sol = self.backend.solve(model, geometry, I, np.linspace(0, t_end, n_t),
                                     npts=npts or 30, rtol=rtol or 1e-6, atol=atol or 1e-8,
                                     t_interp=t_interp)
            vname = voltage or ps.VOLTAGE
            V = sol[vname].entries
            cap, unit = ps.capacity(sol)
            t = sol.t
            n = len(V)
            if vmin is not None:
                cut = np.where(V <= vmin)[0]
                n = cut[0] + 1 if len(cut) else len(V)
            extra = {"current_density": I}
            return Result(t[:n], V[:n], cap[:n], unit, vname, sol.termination, extra, sol)
        if name == "thinfilm":
            I = current_density if current_density is not None else ps.current_density(c_rate)
            model, geometry = self.build_thinfilm(gamma=gamma, params=ps)
            t_end = t_end or 3600.0 / c_rate * 1.1
            sol = self.backend.solve(model, geometry, I, np.linspace(0, t_end, n_t or 4000),
                                     npts=npts or 60, rtol=rtol or 1e-8, atol=atol or 1e-10)
            cap, unit = ps.capacity(sol)
            return Result(sol.t, sol["V"].entries, cap, unit, "V", sol.termination,
                          {"current_density": I, "gamma": gamma}, sol)
        raise Abort("discharge は土台 core と thinfilm で使う。pybamm_dfn は simulate を使う")

    # ------------------------------------------------- PyBaMM の手順で回す
    def simulate(self, steps, cycles=1, inputs=None, save_at_cycles=None, var_pts=None,
                 starting_solution=None, **xopts):
        """土台 pybamm_dfn。PyBaMM の Experiment の手順 steps を cycles 回まわす。"""
        import pybamm
        self._need("pybamm_dfn")
        model = self.make_pybamm_model(**xopts)
        exp = pybamm.Experiment([tuple(steps)] * cycles)
        sim = pybamm.Simulation(model, parameter_values=self.params.parameter_values_for(self.spec),
                                experiment=exp, var_pts=var_pts)
        kw = {}
        if save_at_cycles is not None:
            kw["save_at_cycles"] = save_at_cycles
        if inputs is not None:
            kw["inputs"] = inputs
        if starting_solution is not None:
            kw["starting_solution"] = starting_solution
        return sim.solve(**kw)

    def _need(self, name):
        if self.backend.NAME != name:
            raise Abort("この計算は土台 %s で使う（この電池は %s）" % (name, self.backend.NAME))
