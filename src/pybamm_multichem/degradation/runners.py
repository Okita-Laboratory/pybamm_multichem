"""口 X の劣化を、連続体の計算に入れて回す。七つ組の口 X で入口を選ぶ。

    run_fade(cell, ...)      口 X の値で、下のどれかを呼ぶ

    M1（土台 core）      fade_m1          各 N で c_max(N) にして、満充電から放電する
    D1（土台 core）      fade_d1          同じ。c_max(N) は溶け出しの式で決まる
    L1、L2（thinfilm）   fade_contact     各 N で接触率 gamma(N) にして放電する
    H1、H2（pybamm_dfn） fade_composite   1 サイクルずつ解き、間で活物質の割合を減らす
    X0、X1、X2（pybamm_dfn） cycle_pybamm  PyBaMM の SEI などを入れて手順を回す

どれも元のスクリプトと同じ手順で回す（dualion_fade_v11、ssb_tianqi_fade_v1、
ssb_composite_v3、na_sei_nilugal_v2、sei_intervention_v8）。
"""

import gc
import time

import numpy as np

from ..errors import Abort
from . import laws


def run_fade(cell, **kw):
    side = cell.spec["side"]
    if side == "M1":
        return fade_m1(cell, **kw)
    if side == "D1":
        return fade_d1(cell, **kw)
    if side == "R1":
        return fade_reservoir(cell, **kw)
    if side in ("L1", "L2"):
        return fade_contact(cell, **kw)
    if side in ("H1", "H2", "H3"):
        return fade_composite(cell, **kw)
    if side in ("X0", "X1", "X2") and cell.backend.NAME == "pybamm_dfn":
        return cycle_pybamm(cell, **kw)
    raise Abort("口 X の %s を回す入口は無い（土台 %s）" % (side, cell.backend.NAME))


# ---- M1 -------------------------------------------------------------------
def fade_m1(cell, k, cycles, c_rate, current_definition="measured", vmin=3.0,
            voltage="V_cell", v_res=0.0, say=None):
    """各 N で c_max(N) = c_max (1-k)^N とし、満充電から放電する（dualion_fade_v11）。

    電流は劣化の前の電池の 1C で決め、N によって変えない。容量は最初の質量で割る。
    戻り値  [{N, active_fraction, capacity, unit, v_avg, c_e0, c_e_min, reached_vmin}, ...]
    """
    if cell.spec["side"] != "M1":
        raise Abort("fade_m1 は口 X が M1 の七つ組で使う（%s）" % cell.spec["side"])
    return fade_sites(cell, lambda N: laws.m1_factor(k, N), cycles, c_rate,
                      current_definition=current_definition, vmin=vmin,
                      voltage=voltage, v_res=v_res, say=say)


def fade_d1(cell, a, k, cycles, c_rate, current_definition="measured", vmin=3.0,
            voltage="V_cell", v_res=0.0, say=None):
    """各 N で c_max(N) = c_max [(1-a) + a exp(-k N)] とし、満充電から放電する（D1）。

    溶け出しで活物質が減る電池のための口である。中身は M1 と同じで、残る割合の式だけが違う。
    """
    if cell.spec["side"] != "D1":
        raise Abort("fade_d1 は口 X が D1 の七つ組で使う（%s）" % cell.spec["side"])
    return fade_sites(cell, lambda N: laws.d1_factor(a, k, N), cycles, c_rate,
                      current_definition=current_definition, vmin=vmin,
                      voltage=voltage, v_res=v_res, say=say)


def _c_e_min(res, n):
    """電解質の濃度の最小。E1 は c_min、E2 は化学種ごとの c_<名前>_min を持つ。"""
    sol = res.solution
    try:
        return float(np.min(sol["c_min"].entries[:n]))
    except KeyError:
        keys = [k for k in sol.all_models[0].variables
                if k.startswith("c_") and k.endswith("_min")]
        if not keys:
            return float("nan")
        return float(min(np.min(sol[k].entries[:n]) for k in keys))


def fade_sites(cell, factor, cycles, c_rate, current_definition="measured", vmin=3.0,
               voltage="V_cell", v_res=0.0, say=None):
    """各 N で c_max を factor(N) 倍にして放電する（M1 と D1 の共通の中身）。"""
    ps0 = cell.params
    I = ps0.current_density(c_rate, definition=current_definition)
    rows = []
    for N in cycles:
        fac = float(factor(N))
        ps = ps0.scaled_c_max(fac)
        _cs0, _u0, ce0 = ps.initial(v_res) if v_res else ps.initial()
        res = cell.discharge(c_rate, vmin=vmin, voltage=voltage, v_res=v_res,
                             params=ps, current_density=I)
        V, Q = res.voltage, res.capacity
        vavg = (float(np.sum(0.5 * (V[1:] + V[:-1]) * np.diff(Q)) / Q[-1])
                if Q[-1] > 0 else float("nan"))
        hit = bool(V[-1] <= vmin)
        rows.append(dict(N=N, active_fraction=fac, capacity=float(Q[-1]),
                         unit=res.capacity_unit, v_avg=vavg, c_e0=ce0,
                         c_e_min=_c_e_min(res, len(V)),
                         reached_vmin=hit))
        if say:
            say("N %d  活物質の割合 %.4f  容量 %.2f %s" % (N, fac, Q[-1], res.capacity_unit))
    return rows


# ---- R1 -------------------------------------------------------------------
def fade_reservoir(cell, ce, c_rate, fractions=None, mass_g=None, say=None, **kw):
    """各 f で電解液の陰イオンを f 倍にして放電し、そこへ至るサイクル数を出す（R1）。

    ce        クーロン効率（図の読み取りの値）
    c_rate    回し続ける C レート
    fractions 電解液に残っている割合の並び（1 から下げる）
    mass_g    1 サイクルの電荷を出すときの正極の活物質の重さ [g]。省略するとこの電池の重さ。
              文献の電池の重さだけを差し替えて数えるときに渡す（alion_fade_v2 と同じ置き換え）。
    戻り値  [{f, capacity, unit, cycle, loss_mol_per_cycle, v_avg}, ...]
    """
    if cell.spec["side"] != "R1":
        raise Abort("fade_reservoir は口 X が R1 の七つ組で使う（%s）" % cell.spec["side"])
    ps0 = cell.params
    if not hasattr(ps0, "scaled_anions"):
        raise Abort("この組は電解液の陰イオンを減らせない（scaled_anions が無い）")
    if fractions is None:
        fractions = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05]
    I = ps0.current_density(c_rate)
    mass = float(mass_g if mass_g is not None else ps0.mass_area * ps0.p["A"])
    n_res = ps0.anion_mol()
    caps, rows = [], []
    for f in fractions:
        ps = ps0.scaled_anions(f)
        res = cell.discharge(c_rate, params=ps, current_density=I)
        V, Q = res.voltage, res.capacity
        vavg = (float(np.sum(0.5 * (V[1:] + V[:-1]) * np.diff(Q)) / Q[-1])
                if Q[-1] > 0 else float("nan"))
        caps.append(float(Q[-1]))
        rows.append(dict(f=f, capacity=caps[-1], unit=res.capacity_unit, v_avg=vavg,
                         loss_mol_per_cycle=laws.anion_loss_per_cycle(ce, caps[-1], mass)))
        if say:
            say("残り %.3f  容量 %.2f %s" % (f, caps[-1], res.capacity_unit))
    cycles = laws.reservoir_cycles(fractions, caps, mass, ce, n_res)
    for r, n in zip(rows, cycles):
        r["cycle"] = float(n)
    return rows


# ---- L1、L2 -----------------------------------------------------------------
def fade_contact(cell, cycles, c_rate, fade_pct=None, cutoff_V=None, fit=None, say=None):
    """各 N で接触率 gamma(N) = (1 - f)^N とし、満たされた状態から放電する（ssb_tianqi_fade_v1）。

    f は fade_pct [%/サイクル] で直接渡すか、cutoff_V を渡して口 X（L1 か L2）の式で決める。
    どちらか一つだけを渡す。
    """
    law = cell.spec["side"]
    if law not in ("L1", "L2"):
        raise Abort("fade_contact は口 X が L1 か L2 の七つ組で使う（%s）" % law)
    if (fade_pct is None) == (cutoff_V is None):
        raise Abort("fade_pct と cutoff_V のどちらか一つだけを渡す")
    if cutoff_V is not None:
        fit = fit or laws.fit_lco()
        fade_pct = laws.lco_fade_pct(law, cutoff_V, fit)
    rows = []
    for N in cycles:
        g = laws.contact_gamma(fade_pct / 100.0, N)
        res = cell.discharge(c_rate, gamma=g)
        rows.append(dict(N=N, gamma=g, fade_pct=fade_pct, capacity=res.final_capacity,
                         unit=res.capacity_unit, v_end=float(res.voltage[-1])))
        if say:
            say("N %d  gamma %.6f  容量 %.4f %s" % (N, g, res.final_capacity, res.capacity_unit))
    return rows


# ---- H1、H2 -----------------------------------------------------------------
def fade_composite(cell, protocol, cycles, k=None, k_gb=None, n=None, measured=None,
                   rest_after_discharge_h=1.0, lattice=None, gc_factor=1.0, say=None, _sim=None):
    """1 サイクルずつ解き、サイクルの間で活物質の割合を減らす（ssb_composite_v3.run_cycles）。

    口 X が X0 なら減らさない（measured に {サイクル: 割合} を渡せば、その値を与える）。
    戻り値  (rows, stopped)。rows は ssb_composite_v3 の csv と同じ列。
    """
    import pybamm
    from ..cells.conforto2021_composite_ssb import EPS_KEY, read_lattice
    ps = cell.params
    law = cell.spec["side"]
    if law not in ("X0", "H1", "H2", "H3"):
        raise Abort("fade_composite は口 X が X0、H1、H2、H3 の七つ組で使う（%s）" % law)
    if law == "H3" and ps.cam != "sc":
        raise Abort("H3（被覆つき）は単結晶だけ（%s）" % ps.cam)
    if law == "H3" and gc_factor <= 1.0:
        raise Abort("被覆の倍率 g_c は 1 より大きい（%r）" % gc_factor)
    if law != "H3" and gc_factor != 1.0:
        raise Abort("被覆の倍率 g_c を渡すのは H3 のときだけ")
    if law in ("H1", "H2", "H3") and k is None:
        raise Abort("%s には k が要る。既定値は置かない" % law)
    if law == "H2" and ps.cam == "pc" and k_gb is None:
        raise Abort("H2 の多結晶には k_gb が要る")
    if law == "H2" and ps.cam == "sc" and k_gb is not None:
        raise Abort("単結晶には粒界の項が無いので k_gb は渡さない")
    if law == "X0" and (k is not None or k_gb is not None):
        raise Abort("X0 には k と k_gb を渡さない")
    if measured is not None and law != "X0":
        raise Abort("実測の割合を与えるのは X0 のときだけ")
    n = ps.C["n_paris"] if n is None else n
    lat = lattice if lattice is not None else read_lattice()
    steps = ps.protocol(protocol, rest_after_discharge_h)
    g, C, mu = ps.g, ps.C, ps.mu
    if _sim is None:
        model = cell.make_pybamm_model()
        _sim = pybamm.Simulation(model, parameter_values=ps.parameter_values_for(cell.spec),
                                 experiment=pybamm.Experiment([steps]),
                                 var_pts=ps.VAR_PTS)
    sim = _sim
    frac = measured[1] if measured is not None else 1.0
    rows, skipped = [], []
    prev, stopped = None, None
    t0 = time.time()
    for N in range(1, cycles + 1):
        if measured is not None:
            frac = measured[N]
        eps = g["eps_am"] * frac
        try:
            sol = sim.solve(inputs={EPS_KEY: eps}, starting_solution=prev)
        except Exception as e:                                   # noqa: BLE001
            stopped = "サイクル %d でソルバーが止まった（%s）" % (N, str(e).splitlines()[0][:200])
            break
        cyc = sol.cycles[-1]
        if cyc is None or len(cyc.steps) < len(steps):
            stopped = "サイクル %d が最後まで回らなかった" % N
            break
        sto = cyc["Average positive particle stoichiometry"].entries
        smin = float(np.min(cyc["Minimum positive particle stoichiometry"].entries))
        smax = float(np.max(cyc["Maximum positive particle stoichiometry"].entries))
        x_lo, x_hi = 1.0 - smax, 1.0 - smin
        ch = dis = 0.0
        for st, txt in zip(cyc.steps, steps):
            if type(st).__name__ == "EmptySolution":
                skipped.append((N, txt))
                continue
            q = st["Discharge capacity [A.h]"].entries
            dq = (q[-1] - q[0]) / (g["m_am"] * 1e3) * 1e3
            if txt.startswith("Discharge"):
                dis += dq
            elif txt.startswith("Charge") or txt.startswith("Hold"):
                ch -= dq
        dsto = float(sto.max() - sto.min())
        L = laws.composite_loss(law, ps.cam, dsto, x_lo, x_hi, g["R"], mu, C, lat, k, k_gb, n,
                                gc_factor=gc_factor)
        if L["loss"] >= 1.0:
            stopped = "LOSS>=1 サイクル %d で 1 サイクルの損失が 1 以上（%.3g）" % (N, L["loss"])
            break
        rows.append([N, frac, eps, ch, dis, float(sto.min()), float(sto.max()), L["strain"],
                     L["G"], L["G"] / C["Gc_int"], x_lo, x_hi, L["dfaniso"], L["loss_int"],
                     L["loss_gb"], L["loss"]])
        if say and (N == 1 or N % 10 == 0 or N == cycles):
            say("サイクル %d: 活物質 %.4f、放電 %.2f mAh/g、損失 %.3g（%.0f 秒）"
                % (N, frac, dis, L["loss"], time.time() - t0))
        if law in ("H1", "H2", "H3"):
            frac *= (1.0 - L["loss"])
        prev = sol.last_state
    return rows, stopped


COMPOSITE_COLUMNS = ["cycle", "active_mass_fraction", "eps_am", "charge_mAh_g",
                     "discharge_mAh_g", "sto_min", "sto_max", "strain", "G_J_m2", "G_over_Gc",
                     "x_lo", "x_hi", "dfaniso", "loss_int", "loss_gb", "loss_after_cycle"]


def calibrate_composite(cell, protocol, target, which, k=None, k_gb=None, n=None,
                        say=None):
    """k（which = "k"）か k_gb（which = "k_gb"）を、40 サイクル目 / 1 サイクル目が target に
    なるように log10 の二分法で決める（ssb_composite_v3.bisect と同じ）。"""
    if which not in ("k", "k_gb"):
        raise Abort("which は k か k_gb（%r）" % which)
    lo, hi = -8.0, 4.0
    mid = None
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        v = 10 ** mid
        kk, kg = (v, k_gb) if which == "k" else (k, v)
        rows, st = fade_composite(cell, protocol, 40, k=kk, k_gb=kg, n=n)
        if st and st.startswith("LOSS>=1"):
            ratio = 0.0
        elif st or len(rows) < 40:
            raise Abort("%s を決める計算が止まった（%s = %.4g、%s）" % (which, which, v, st))
        else:
            ratio = rows[-1][1] / rows[0][1]
        if say:
            say("  log10 %s %.5f  40 サイクル目 / 1 サイクル目 %.5f" % (which, mid, ratio))
        if ratio > target:
            lo = mid
        else:
            hi = mid
        if abs(ratio - target) < 2e-4:
            return 10 ** mid
    raise Abort("%s が決まらなかった（最後の log10 %s = %.4f）" % (which, which, mid))


# ---- X0、X1、X2（PyBaMM の手順） -----------------------------------------------
def cycle_pybamm(cell, steps, discharge_index, cycles, save_every=100, updates=None,
                 chunk=100, t_interp=None, **xopts):
    """PyBaMM の Experiment を cycles 回まわし、サイクルごとの要約を返す。

    updates  パラメータの値を替える辞書（たとえば SEI の溶媒の拡散係数を何倍かにする介入）。
    chunk    何サイクルずつ解くか（既定 100。None か 0 なら全部を一度に）。小分けにすると、
             読み終えた塊を捨てるので、覚えておく量が塊の大きさで止まる（naion 1500 サイクルで
             36 GB → 4 GB の見込み）。続きは最後の状態（sol.last_state）から始める。
             Simulation は塊ごとに作り直さず使い回す。作り直すと模型を組み立て直すため、
             値が相対 1e-5 ほど動いてしまう（memcheck_v1.py で確かめた）。使い回せば、
             一度に解いた値と機械の桁（相対 1.5e-16）まで同じになる。
    戻り値は na_sei_nilugal_v2 と sei_intervention_v8 の csv と同じ列の辞書の並び。
    """
    import pybamm
    if cell.backend.NAME != "pybamm_dfn":
        raise Abort("cycle_pybamm は土台 pybamm_dfn で使う")
    pv = cell.params.parameter_values_for(cell.spec)
    if updates:
        miss = [k for k in updates if k not in pv.keys()]
        if miss:
            raise Abort("パラメータ集に無い値を替えようとした: %s" % "、".join(miss))
        pv.update(updates)
    keep = sorted({1, 2, cycles} | set(range(save_every, cycles + 1, save_every)))
    keep = [c for c in keep if 1 <= c <= cycles]
    model = cell.make_pybamm_model(**xopts)
    size = cycles if chunk in (None, 0) else min(int(chunk), cycles)
    has_sei = cell.spec["side"] in ("X1", "X2")
    rows, done, start, sims = [], 0, None, {}
    while done < cycles:
        n = min(size, cycles - done)
        # 同じ長さの塊では Simulation を使い回す（作り直すと模型を組み立て直すので、
        # 時間も、いちどに要るメモリの山も大きくなる）。
        if n not in sims:
            sims = {n: pybamm.Simulation(model, parameter_values=pv,
                                         experiment=pybamm.Experiment([tuple(steps)] * n))}
        sim = sims[n]
        kw = {} if t_interp is None else {"t_interp": t_interp}
        # 続きから解く塊では、PyBaMM が前の状態を 1 サイクル分として数えるので、残す番号が
        # 1 つずれる。どちらでも残るように両方渡す（余分に残る 1 本は読み飛ばすだけ）。
        want = sorted({c - done + d for c in keep if done < c <= done + n
                       for d in ((0,) if start is None else (0, 1))})
        sol = sim.solve(save_at_cycles=want, starting_solution=start, **kw)
        # 続きから解いたときは、前の分も sol に付いてくることがある。後ろの n 本だけ使う。
        if len(sol.cycles) < n:
            raise Abort("解のサイクル数 %d が指定 %d より少ない。途中で止まった"
                        % (len(sol.cycles), n))
        rows += _rows_from_cycles(sol, sol.cycles[-n:], done, keep, discharge_index, has_sei)
        start = sol.last_state if done + n < cycles else None
        # Simulation は解を抱えたままなので外す。これをしないと塊を捨てても減らない。
        if hasattr(sim, "_solution"):
            sim._solution = None
        del sol
        gc.collect()
        done += n
    if len(rows) != cycles:
        raise Abort("行が %d 本で、指定した %d サイクルと合わない" % (len(rows), cycles))
    return rows


def _rows_from_cycles(sol, cyc_list, offset, keep, discharge_index, has_sei):
    """解いた塊の cyc_list（offset+1 サイクル目から）を、csv の列の辞書にする。"""
    sv = sol.summary_variables
    n = len(cyc_list)

    def opt(key, c):
        # 続きから解いたときは前の分も入るので、後ろから n 本を取る
        return float(sv[key][len(sv[key]) - n + c]) if key in sv.all_variables else ""

    rows = []
    for c in range(n):
        cyc = cyc_list[c]
        dis, th = "", ""
        if cyc is not None:
            if len(cyc.steps) <= discharge_index:
                raise Abort("サイクル %d の放電の段が無い" % (offset + c + 1))
            q = cyc.steps[discharge_index]["Discharge capacity [A.h]"].entries
            dis = float(q[-1] - q[0])
            if has_sei:
                th = float(cyc["X-averaged negative SEI thickness [m]"].entries[-1]) * 1e9
        elif (offset + c + 1) in keep:
            raise Abort("残すはずのサイクル %d の解が無い" % (offset + c + 1))
        rows.append({"cycle": offset + c + 1, "discharge_Ah": dis,
                     "capacity_Ah": opt("Capacity [A.h]", c),
                     "lli_percent": opt("Loss of lithium inventory [%]", c),
                     "sei_loss_Ah": opt("Loss of capacity to negative SEI [A.h]", c),
                     "sei_thickness_nm": th,
                     "plating_loss_Ah": opt("Loss of capacity to negative lithium plating [A.h]", c),
                     "lam_neg_percent": opt("Loss of active material in negative electrode [%]", c),
                     "lam_pos_percent": opt("Loss of active material in positive electrode [%]", c)})
    return rows
