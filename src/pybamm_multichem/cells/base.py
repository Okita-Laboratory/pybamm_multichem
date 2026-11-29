"""パラメータの組（電池ごとの値と、口の閉じ方の中身）の共通部分。

パラメータの組は、次を持つ。
    NAME            名前（もとにした論文と版を入れる）
    BACKEND         どの土台で解くか（core、thinfilm、pybamm_dfn）
    PUBLISHED_SPEC  論文の電池を表す七つ組
    PROVIDES        口ごとに、この組が値を持っている閉じ方の集合
    REFERENCES      出典
    FITTED          実測の曲線に合わせて決めた値の並び。一つの値ごとに
                    (名前, 値, 単位, 合わせた実測) の組。合わせた値が無い組は空のまま

七つ組の中に、この組が値を持っていない閉じ方があれば止める
（たとえば E2 の値を持たない組に E2 を頼んだとき）。代わりの値は置かない。
"""

import os

from ..errors import Abort
from ..slots import SLOT_IMPL, SLOT_ORDER, check_spec

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")


def data_path(name):
    p = os.path.join(DATA_DIR, name)
    if not os.path.exists(p):
        raise Abort("同梱のデータのファイルが無い: %s" % p)
    return p


def require_file(path, what):
    if path is None or not os.path.exists(path):
        raise Abort("%s が無い: %s" % (what, path))
    return path


class ParameterSet:
    NAME = None
    BACKEND = None
    PUBLISHED_SPEC = None
    PROVIDES = None
    REFERENCES = ()
    FITTED = ()

    def check(self, spec):
        check_spec(spec)
        bad = []
        for slot in SLOT_ORDER:
            if spec[slot] not in self.PROVIDES[slot]:
                bad.append("口 %s の %s（%s。この組が値を持つのは %s）"
                           % (slot, spec[slot], SLOT_IMPL[slot][spec[slot]][0],
                              "、".join(sorted(self.PROVIDES[slot]))))
        if bad:
            raise Abort("パラメータの組 %s はこの七つ組の値を持たない: %s"
                        % (self.NAME, "；".join(bad)))


class CoreParameterSet(ParameterSet):
    """土台 core のパラメータの組。サブクラスが下の属性と関数を持つ。

    p            値の辞書（A, L_sep, L_pos, eps_sep, eps_pos, eps_s, c_max, bg, alpha,
                 a_s, R_p, sigma, R_ext, T）
    rx_pos, rx_neg  正極と負極の反応（reactions.REACTIONS の名前）
    i0_neg, nernst_neg, rext_in_ref, q_in_mAh, solid_brugg
    elyte(eid)、solid(fid, **opts)、thermo(tid)   口の閉じ方を作る
    i0_fn(cs_surf, c_max, conc_pos)、D_s(c_s, cs_surf, c_max)、particle_flux(j)、
    events_fn(variables)
    initial()    (cs0, u0, ce0_binary) を返す
    current_density(c_rate)   [A/m2]
    capacity(sol)             (容量の並び, 単位の文字列)
    VOLTAGE      既定で出す電圧の変数の名前
    """

    BACKEND = "core"

    def scaled_c_max(self, factor):
        """c_max に factor を掛けた写しを返す（劣化の式 M1 が使う）。"""
        import copy
        if not 0 < factor <= 1:
            raise Abort("c_max に掛ける割合は 0 より大きく 1 以下（%r）" % factor)
        new = copy.copy(self)
        new.p = dict(self.p)
        new.p["c_max"] = self.p["c_max"] * factor
        return new


class ThinFilmParameterSet(ParameterSet):
    BACKEND = "thinfilm"


LI_METAL_KEYS = ("Exchange-current density for lithium metal electrode [A.m-2]",
                 "Lithium metal partial molar volume [m3.mol-1]")


class PyBaMMParameterSet(ParameterSet):
    """土台 pybamm_dfn のパラメータの組。

    parameter_values_for(spec) が、七つ組に合わせたパラメータの値を返す（v3）。
    口 N が N2（金属の負極、PyBaMM の半電池）で、パラメータ集が金属の対極の値を持たないとき、
    Xu2019 の Li 金属の値（LI_METAL_KEYS）を足す（cell_compare_v2 の半電池と同じ）。
    Li 以外のイオンの電池（ナトリウムなど）でも Li 金属の値になる。その旨を half_cell_note に書く。
    """
    BACKEND = "pybamm_dfn"
    half_cell_note = ""

    def parameter_values_for(self, spec, **kw):
        pv = self.parameter_values(**kw)
        if spec["anode"] == "N2":
            add = {}
            x = None
            for k in LI_METAL_KEYS:
                if k not in pv.keys():
                    if x is None:
                        import pybamm
                        x = pybamm.ParameterValues("Xu2019")
                    add[k] = x[k]
            if add:
                pv.update(add, check_already_exists=False)
                self.half_cell_note = ("半電池の対極の値を Xu2019 の Li 金属から足した: %s"
                                       % "、".join(add))
        return pv
