#!/usr/bin/env python3
"""temp_port_v2.py: 温度の口 K（v2）の確かめ。

1. 組めない指定が止まること
     K0 なのに温度を指定する / K1 なのに温度を指定しない / 土台 core に K1 を頼む
2. OKane2022（LG M50）、口 X は X2（溶媒律速の SEI + 部分的に可逆な析出 + 応力による活物質の損失）
   で、周囲の温度 -20、-10、4、24 C について、K1（等温）と K2（集中定数の熱）
   で同じ手順を回し、回り切ったサイクル数、容量、電池の最高温度を表にする。
   手順は電池の反実仮想データの生成器（gen_battery_counterfactual_v15）の baseline のブロック
   と同じ: 休止 10 分、1C 放電（2.5 V）、0.3C 充電（4.2 V）、4.2 V 保持（C/100）。
   これを N サイクル。

出力: temp_port_v2-<k>.csv と .log（上書きしない）
使い方: ~/venv/bin/python3 temp_port_v2.py [サイクル数（既定 30）]
"""
import csv
import gc
import os
import sys
import time

import numpy as np

import pybamm_multichem as pm
from pybamm_multichem.backends.base import next_free

N = int(sys.argv[1]) if len(sys.argv) > 1 else 30
STEPS = ("Rest for 10 minutes", "Discharge at 1C until 2.5 V",
         "Charge at 0.3C until 4.2 V", "Hold at 4.2 V until C/100")
# cracking=True は v1 の model_options で正極の粒子の力学が "none" になり、応力による活物質の
# 損失と組めない（PyBaMM の ModelError）。ここでは割れを入れない。
XOPTS = dict(sei="solvent", plating="partially reversible", lam="stress-driven", cracking=False)
SPEC = dict(pm.cells.PyBaMMLithiumIon.PUBLISHED_SPEC)

stem = next_free(".", "temp_port_v2")
log = open(stem + ".log", "w")


def say(msg):
    print(msg, flush=True)
    log.write(msg + "\n")
    log.flush()


say(f"pybamm_multichem {pm.__version__}, cycles {N}")

# 1. 組めない指定
for what, spec, ps in [
        ("K0 に温度を指定", dict(SPEC, temp="K0"), pm.cells.PyBaMMLithiumIon(temperature_k=253.15)),
        ("K1 に温度を指定しない", dict(SPEC, temp="K1"), pm.cells.PyBaMMLithiumIon()),
        ("K2 に温度を指定しない", dict(SPEC, temp="K2"), pm.cells.PyBaMMLithiumIon())]:
    try:
        pm.Cell(spec, ps)
        raise SystemExit(f"{what}: 止まらなかった")
    except pm.Abort as e:
        say(f"stop as expected ({what}): {e}")
tq = pm.cells.TianQiThinFilmLCO()
try:
    pm.Cell(dict(tq.PUBLISHED_SPEC, temp="K1"), tq)
    raise SystemExit("thinfilm の K1: 止まらなかった")
except pm.Abort as e:
    say(f"stop as expected (thinfilm に K1): {e}")

# 2. 温度と口 K
rows = []
for T_C in (-20.0, -10.0, 4.0, 24.0):
    for k in ("K1", "K2"):
        ps = pm.cells.PyBaMMLithiumIon(parameter_set="OKane2022", model_class="DFN",
                                       temperature_k=273.15 + T_C)
        cell = pm.Cell(dict(SPEC, temp=k), ps)
        t0 = time.time()
        try:
            sol = cell.simulate(STEPS, cycles=N, **XOPTS)
            done = [c for c in sol.cycles if c is not None]
            caps = [float(c["Discharge capacity [A.h]"].entries.max()) for c in done]
            Tmax = float(sol["X-averaged cell temperature [K]"].entries.max()) - 273.15
            plating = float(sol["Loss of capacity to negative lithium plating [A.h]"].entries[-1])
            row = dict(T_amb_C=T_C, temp=k, cycles_done=len(done), cycles_asked=N,
                       first_capacity_Ah=caps[0] if caps else np.nan,
                       last_capacity_Ah=caps[-1] if caps else np.nan,
                       T_max_C=Tmax, plating_loss_Ah=plating, termination=sol.termination,
                       seconds=time.time() - t0)
            del sol, done   # 解を残すとメモリが足りなくなる（8 GB の計算機で 3 件目で止まった）
            gc.collect()
        except Exception as e:
            row = dict(T_amb_C=T_C, temp=k, cycles_done=0, cycles_asked=N,
                       first_capacity_Ah=np.nan, last_capacity_Ah=np.nan, T_max_C=np.nan,
                       plating_loss_Ah=np.nan, termination=f"{type(e).__name__}: {str(e)[:80]}",
                       seconds=time.time() - t0)
        rows.append(row)
        say(f"T_amb {T_C:6.1f} C {k}: {row['cycles_done']}/{N} cycles, capacity "
            f"{row['first_capacity_Ah']:.3f} -> {row['last_capacity_Ah']:.3f} Ah, "
            f"T_max {row['T_max_C']:.1f} C, plating {row['plating_loss_Ah']:.4f} Ah, "
            f"{row['seconds']:.0f} s, {row['termination']}")

with open(stem + ".csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
say(f"saved {os.path.basename(stem)}.csv")
