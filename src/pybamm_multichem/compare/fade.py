"""電池の種類をまたいだ劣化の比較（v5）。1 サイクルあたりの減りを、シミュレータの出力として出す。

fade_compare_v12.py は、5 種類の電池のうち 3 種類（PTMA、薄膜 LiCoO2、混ぜた正極の全固体）を、
実測の曲線を合わせた値で並べていた。ここでは 5 種類とも、パッケージの Cell と口 X の式で
劣化を計算し、その容量（全固体は活物質の割合）から減りを出す。実測から出した値は、比べるために
同じ行に並べる（measured_pct）。

1 サイクルあたりの減り   f = 1 - (Q_b / Q_a)^(1 / (N_b - N_a))      [%/サイクル で返す]
全固体だけは活物質の割合の、fade_compare_v12 と同じ対数の最小二乗（N_a から）である。

電池（GROUPS）と、条件の幅の出どころ
  liion  PyBaMMLithiumIon（Mohtat2020、SPMe、口 X は X1）。0.5C 充電、C/20 までの保持、1C 放電、
         25 度、500 サイクル。幅は SEI の溶媒の拡散係数を 0.1、0.3、1、3、10 倍にする介入
         （sei_intervention_v6 と同じ）。中央は 1 倍。
  naion  ChayambukaNilugalNa（口 X は X1）。1C、保持の打ち切り C/20、C/50、C/100、1500 サイクル
         （na_sei_nilugal_v2 と同じ）。中央は中央値。
  ptma   InnocentiPTMA を各電池の目付に合わせ、口 X を M1 にする。k は 1 個の電池で決めた
         1.8479e-4（論文の値）を全部の電池に使う。各電池のなだらかな区間の始め（n0）と終わり
         （n_end）で放電し、その容量から f を出す。電解液 70 uL のたまりを入れる。
  lco    TianQiThinFilmLCO、口 X を L2 にする。Jang ら 2003 の 7 つの上限電圧ごとに L2 の f で
         接触率を減らし、N = 0 と 20（Jang らの各電圧のサイクル数）の放電の容量から f を出す。1C。
  ssb    ConfortoCompositeSSB、口 X を H2（多結晶）と H1（単結晶、粒界の項なし）にする。
         k = 0.00142、k_gb = 4.86（原稿 v180、PC の 4.25 V と SC の 4.25 V で合わせた値）。
         4.25 V 0.1C（lowV）と 4.5 V 0.3C（highV）の 2 条件 x 2 種類を 40 サイクル。
"""

import csv
import os

import numpy as np

from ..cell import Cell
from ..errors import Abort

GROUPS = ["liion", "naion", "ptma", "lco", "ssb"]
# 共通の条件（25 度、充電 1C、放電 1C、定電圧の保持なし。fade_condition_v2 と同じ）で回す組。
# 条件に応じて動く式を持つ三つだけ（A）。PTMA の M1 と薄膜の L1、L2 は式に条件が入っていない（B）。
COMMON_GROUPS = ["liion_common", "naion_common", "ssb_common"]
LIION_FACTORS = (0.1, 0.3, 1.0, 3.0, 10.0)
NAION_CUTOFFS = ("C/20", "C/50", "C/100")
PTMA_K = 1.8479e-4
SSB_K, SSB_KGB = 0.00142, 4.86
SOLVENT_D = "SEI solvent diffusivity [m2.s-1]"


def fade_two(qa, qb, na, nb):
    if nb <= na or qa <= 0 or qb <= 0:
        raise Abort("減りを出せない（N %s から %s、容量 %s から %s）" % (na, nb, qa, qb))
    return 100.0 * (1.0 - (qb / qa) ** (1.0 / (nb - na)))


def fade_logfit(N, m):
    """fade_compare_v12 の全固体と同じ。log(m/m0) を (N - N0) に原点を通る直線で合わせる。"""
    N, m = np.asarray(N, float), np.asarray(m, float)
    ok = m > 0
    b = np.sum((N[ok] - N[ok][0]) * np.log(m[ok] / m[ok][0])) / np.sum((N[ok] - N[ok][0]) ** 2)
    return 100.0 * (1.0 - np.exp(b))


def _read(path):
    if not os.path.exists(path):
        raise Abort("ファイルが無い: %s" % path)
    return list(csv.DictReader(open(path)))


# ---------------------------------------------------------------- リチウムイオン
def run_liion(factor, cycles=500, save_every=100, charge_rate=0.5, cv=True, group="liion",
              chunk=None):
    from ..cells import PyBaMMLithiumIon
    from ..degradation import run_fade
    ps = PyBaMMLithiumIon("Mohtat2020", "SPMe")
    spec = dict(ps.PUBLISHED_SPEC, side="X1")
    cell = Cell(spec, ps)
    base = float(ps.parameter_values()[SOLVENT_D])
    steps, di = ps.cycle(charge_rate, 1.0, cv)
    rows = run_fade(cell, steps=steps, discharge_index=di, cycles=cycles, save_every=save_every,
                    chunk=chunk, updates={SOLVENT_D: base * factor})
    g = [r for r in rows if r["discharge_Ah"] != ""]
    f = fade_two(g[0]["discharge_Ah"], g[-1]["discharge_Ah"], g[0]["cycle"], g[-1]["cycle"])
    return dict(group=group, condition="solvent D x%g" % factor, f_sim_pct=f, n_a=g[0]["cycle"],
                n_b=g[-1]["cycle"], q_a=g[0]["discharge_Ah"], q_b=g[-1]["discharge_Ah"], unit="A.h",
                measured_pct="", note=repr(cell)), rows


# ---------------------------------------------------------------- ナトリウムイオン
def run_naion(cutoff, cycles=1500, save_every=100, group="naion", chunk=None):
    from ..cells import ChayambukaNilugalNa
    from ..degradation import run_fade
    ps = ChayambukaNilugalNa()
    cell = Cell(ps.PUBLISHED_SPEC, ps)
    steps, di = ps.cycle(cutoff)
    rows = run_fade(cell, steps=steps, discharge_index=di, cycles=cycles, save_every=save_every,
                    chunk=chunk)
    g = [r for r in rows if r["discharge_Ah"] != ""]
    f = fade_two(g[0]["discharge_Ah"], g[-1]["discharge_Ah"], g[0]["cycle"], g[-1]["cycle"])
    return dict(group=group, condition="CV cutoff %s" % cutoff, f_sim_pct=f, n_a=g[0]["cycle"],
                n_b=g[-1]["cycle"], q_a=g[0]["discharge_Ah"], q_b=g[-1]["discharge_Ah"], unit="A.h",
                measured_pct="", note=repr(cell)), rows


# ---------------------------------------------------------------- PTMA
def ptma_cells(cells_csv, fade_csv):
    """Li 金属を対極にした 17 個の電池（ptma_fade の出力の順）。"""
    info = {r["id"]: r for r in _read(cells_csv)}
    out = []
    for r in _read(fade_csv):
        if r["id"] not in info:
            raise Abort("電池 %s が %s に無い" % (r["id"], cells_csv))
        c = info[r["id"]]
        rates = [float(x) for x in c["long_rates"].split()]
        out.append(dict(id=r["id"], role=r["role"], loading=float(r["loading_mg_cm2"]),
                        area_cm2=float(c["am_g"]) * 1e3 / float(c["loading_mg_cm2_mat"]),
                        rate=float(np.median(rates)), n0=int(r["n0"]), n_end=int(r["n_end"]),
                        measured_pct=float(r["fade_own_pct_per100"]) / 100.0))
    return out


def run_ptma(c, registry, innocenti_dir, k=PTMA_K, electrolyte_ul=70.0):
    from ..cells import InnocentiPTMA
    from ..degradation import run_fade
    ps = InnocentiPTMA(registry, innocenti_dir).for_coin(c["loading"], c["area_cm2"])
    cell = Cell(dict(ps.PUBLISHED_SPEC, side="M1"), ps)
    rows = run_fade(cell, k=k, cycles=[c["n0"], c["n_end"]], c_rate=c["rate"],
                    v_res=ps.coin_reservoir_volume(electrolyte_ul))
    f = fade_two(rows[0]["capacity"], rows[1]["capacity"], c["n0"], c["n_end"])
    return dict(group="ptma", condition="%s (%s, %.2f mg/cm2, %gC)" % (c["id"], c["role"], c["loading"], c["rate"]),
                f_sim_pct=f, n_a=c["n0"], n_b=c["n_end"], q_a=rows[0]["capacity"], q_b=rows[1]["capacity"],
                unit="mAh/g", measured_pct=c["measured_pct"], note=repr(cell)), rows


# ---------------------------------------------------------------- 薄膜 LiCoO2
def run_lco(cutoff_V, n_cycles=20, c_rate=1.0):
    from ..cells import TianQiThinFilmLCO
    from ..degradation import laws, run_fade
    ps = TianQiThinFilmLCO()
    cell = Cell(dict(ps.PUBLISHED_SPEC, side="L2"), ps)
    fit = laws.fit_lco()
    rows = run_fade(cell, cycles=[0, n_cycles], c_rate=c_rate, cutoff_V=cutoff_V, fit=fit)
    f = fade_two(rows[0]["capacity"], rows[1]["capacity"], 0, n_cycles)
    i = int(np.where(np.abs(fit["V"] - cutoff_V) < 1e-9)[0][0])
    return dict(group="lco", condition="upper %.2f V" % cutoff_V, f_sim_pct=f, n_a=0, n_b=n_cycles,
                q_a=rows[0]["capacity"], q_b=rows[1]["capacity"], unit="uAh/cm2",
                measured_pct=float(fit["measured"][i]), note=repr(cell)), rows


# ---------------------------------------------------------------- 混ぜた正極の全固体
def run_ssb(cam, protocol, cycles=40, k=SSB_K, k_gb=SSB_KGB, group="ssb"):
    from ..cells import ConfortoCompositeSSB
    from ..cells.conforto2021_composite_ssb import read_measured
    from ..degradation import run_fade
    ps = ConfortoCompositeSSB(cam)
    law = "H2" if cam == "pc" else "H1"
    cell = Cell(dict(ps.PUBLISHED_SPEC, side=law), ps)
    rows, stopped = run_fade(cell, protocol=protocol, cycles=cycles, k=k,
                             k_gb=k_gb if cam == "pc" else None)
    if stopped or len(rows) < cycles:
        raise Abort("全固体 %s %s が最後まで回らなかった（%s）" % (cam, protocol, stopped))
    N = [r[0] for r in rows]
    m = [r[1] for r in rows]
    f = fade_logfit(N, m)
    if protocol in ("lowV", "highV"):
        meas = read_measured("%s_%s" % (cam.upper(), protocol))
        f_meas = fade_logfit(sorted(meas), [meas[n] for n in sorted(meas)])
    else:
        f_meas = ""
    return dict(group=group, condition="%s %s (%s)" % (cam.upper(), protocol, law), f_sim_pct=f,
                n_a=N[0], n_b=N[-1], q_a=m[0], q_b=m[-1], unit="active mass fraction",
                measured_pct=f_meas, cap_first=rows[0][4], note=repr(cell)), rows


def run_common(group, cond, chunk=None):
    """共通の条件の一つの計算。"""
    if group == "liion_common":
        return run_liion(cond, charge_rate=1.0, cv=False, group=group, chunk=chunk)
    if group == "naion_common":
        return run_naion(cond, group=group, chunk=chunk)
    if group == "ssb_common":
        return run_ssb(cond[0], cond[1], group=group)
    raise Abort("知らない組 %r" % group)


def conditions(group, ptma_list=None):
    if group == "liion_common":
        return [1.0]
    if group == "naion_common":
        return ["none"]
    if group == "ssb_common":
        return [("pc", "match1C"), ("sc", "match1C")]
    if group == "liion":
        return list(LIION_FACTORS)
    if group == "naion":
        return list(NAION_CUTOFFS)
    if group == "lco":
        from ..degradation import laws
        return [float(v) for v in laws.fit_lco()["V"]]
    if group == "ssb":
        return [("pc", "lowV"), ("pc", "highV"), ("sc", "lowV"), ("sc", "highV")]
    if group == "ptma":
        if ptma_list is None:
            raise Abort("PTMA には電池の一覧が要る")
        return ptma_list
    raise Abort("知らない組 %r（%s）" % (group, "、".join(GROUPS)))


def summarize(rows):
    """組ごとに、シミュレータの f の最小、中央、最大と N80 を出す（fade_compare_v12 の表の形）。

    中央は、liion が 1 倍の行、ほかは中央値。PTMA は f が正の電池だけ（fade_compare_v12 と同じ）。
    """
    out = []
    for g in GROUPS + COMMON_GROUPS:
        rs = [r for r in rows if r["group"] == g]
        if not rs:
            continue
        v = np.array([r["f_sim_pct"] for r in rs], float)
        if g == "ptma":
            v = v[v > 0]
        if g in ("liion", "liion_common"):
            med = [r["f_sim_pct"] for r in rs if r["condition"] == "solvent D x1"]
            if len(med) != 1:
                raise Abort("リチウムイオンの 1 倍の行が無い")
            med = med[0]
        else:
            med = float(np.median(v))
        meas = [float(r["measured_pct"]) for r in rs if r["measured_pct"] != ""]
        meas = [x for x in meas if x > 0]
        out.append(dict(group=g, n=len(rs), f_min=float(v.min()), f_med=med, f_max=float(v.max()),
                        n80=float(np.log(0.8) / np.log(1 - med / 100)),
                        meas_min=min(meas) if meas else "", meas_med=float(np.median(meas)) if meas else "",
                        meas_max=max(meas) if meas else ""))
    return out
