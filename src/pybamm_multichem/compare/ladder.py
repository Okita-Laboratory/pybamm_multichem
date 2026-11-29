"""リチウムイオン電池に劣化の機構を一つずつ足す（v6）。li_ladder_v1 と同じ段を、口 X で作る。

劣化の比較（compare/fade.py）のリチウムイオンの計算には、SEI の成長だけが入っていて、
Li の析出と活物質の損失が入っていない。ここでは、その二つを一つずつ足して、1 サイクルあたりの
減りと 80 % までのサイクル数がどう動くかを並べる。

段（STEPS。上から順に機構が増える）
  sei      口 X を X1（溶媒律速の SEI）
  plating  口 X を X2 にして Li の析出（partially reversible）を足す
  lam      さらに活物質の損失（stress-driven）を足す
  cold     lam と同じ式のまま、口 K を K1 にして温度を 0 度にする

共通の条件  OKane2022、SPMe、0.5C 充電、定電圧 C/20 まで、1C 放電、500 サイクル、
            25 度（cold だけ 0 度）

OKane2022 を使うのは、析出と活物質の損失の値を持っているからである。Mohtat2020 にはこの二つの
値が無い。そのため、ここの sei の段の値は、劣化の比較のリチウムイオンの行（Mohtat2020）とは
別の電池の値である。比べるのは、この 4 段のあいだである。

cold は、1 サイクルの全部（充電、放電、休止）を 0 度で回す。PyBaMM の手順では、段ごとに温度を
変えられないためである。
"""

import numpy as np

from ..cell import Cell
from ..errors import Abort

STEPS = ["sei", "plating", "lam", "cold"]
LABEL = {"sei": "SEI only (25 C)", "plating": "+ Li plating", "lam": "+ loss of active material",
         "cold": "same equations at 0 C"}
XOPTS = {"sei": dict(sei="solvent"),
         "plating": dict(sei="solvent", plating="partially reversible"),
         "lam": dict(sei="solvent", plating="partially reversible", lam="stress-driven"),
         "cold": dict(sei="solvent", plating="partially reversible", lam="stress-driven")}
SIDE = {"sei": "X1", "plating": "X2", "lam": "X2", "cold": "X2"}
COLD_K = 273.15


def run_step(step, cycles=500, save_every=100, charge_rate=0.5, discharge_rate=1.0, cv=True,
             parameter_set="OKane2022", model_class="SPMe", chunk=100):
    """1 つの段を回す。(1 行の辞書, サイクルごとの行) を返す。"""
    from ..cells import PyBaMMLithiumIon
    from ..degradation import run_fade
    if step not in STEPS:
        raise Abort("段 %r は無い（%s）" % (step, "、".join(STEPS)))
    cold = step == "cold"
    ps = PyBaMMLithiumIon(parameter_set, model_class,
                          temperature_k=COLD_K if cold else None)
    spec = dict(ps.PUBLISHED_SPEC, side=SIDE[step], temp="K1" if cold else "K0")
    cell = Cell(spec, ps)
    steps, di = ps.cycle(charge_rate, discharge_rate, cv)
    rows = run_fade(cell, steps=steps, discharge_index=di, cycles=cycles,
                    save_every=save_every, chunk=chunk, **XOPTS[step])
    g = [r for r in rows if r["discharge_Ah"] != ""]
    if len(g) < 2:
        raise Abort("段 %s に放電の行が %d 本しかない" % (step, len(g)))
    f = 100.0 * (1.0 - (g[-1]["discharge_Ah"] / g[0]["discharge_Ah"])
                 ** (1.0 / (g[-1]["cycle"] - g[0]["cycle"])))
    n80 = float(np.log(0.8) / np.log(1 - f / 100)) if f > 0 else float("inf")
    last = g[-1]
    # 入れていない機構の欄は空にする（PyBaMM は入れていない機構でも 0 を返す）
    on = XOPTS[step]
    pl = last["plating_loss_Ah"] if on.get("plating", "none") != "none" else ""
    lam_n = last["lam_neg_percent"] if on.get("lam", "none") != "none" else ""
    lam_p = last["lam_pos_percent"] if on.get("lam", "none") != "none" else ""
    return dict(step=step, label=LABEL[step], cycles=g[-1]["cycle"], fade_pct=f, n80=n80,
                q_first=g[0]["discharge_Ah"], q_last=g[-1]["discharge_Ah"],
                sei_Ah=last["sei_loss_Ah"], plating_Ah=pl,
                lam_neg_pct=lam_n, lam_pos_pct=lam_p,
                lli_pct=last["lli_percent"], note=repr(cell)), rows
