#!/usr/bin/env python3
"""ssb_coating_sim_v1.py -- 被覆を入れた全固体電池（単結晶 + ポリイミド）を、口 X の H3 で回す。

論文の付録の表 tab:appadd の 6 本のうちの 1 本である。付録では「被覆は界面の破壊エネルギー
G_c を大きくするか、固体電解質にたまるひずみのエネルギーを小さくする形で入る。どちらの形に
するかが残る作業」と書いた。ここでは前者（G_c を g_c 倍にする）を口 X の H3 として入れる。

H3 の式  1 サイクルの活物質の損失 = k (G / (g_c G_c))^n
H1 と違うのは G_c に g_c が掛かることだけである。損失は g_c^-n 倍になるので、
1 サイクルあたりの減りは g_c^n 分の 1 になる。n は Paris 則の指数（既定 1.1）である。

g_c の決め方  [Wu 2026] は同じ正極で被覆あり（0.0448 %/サイクル）と被覆なし（0.275 %/サイクル）
を測っている。その比 6.14 倍が g_c^n にあたるとして g_c を決める。1 点で決めて、ほかの条件を
予言する形は、本文の PTMA と薄膜 LiCoO2 と同じである。

この計算の限り  使う値は [Conforto 2021] の単結晶の電池のものである。[Wu 2026] は担持量、温度、
加圧を書いていないので、その電池の値は作れない。そのため、ここで出せるのは被覆の効き方の倍率で
あり、[Wu 2026] の電池の 1 サイクルあたりの減りそのものではない。1C で回したときの 1 サイクル目の
容量が [Conforto 2021] の値では 39.5 mAh/g、[Wu 2026] の実測では 118.7 mAh/g と違うことが、
その食い違いの大きさを表している。

出力（上書きしない）
  <out-dir>/ssb_coating_sim_v1-<n>.csv   手順ごとの 1 行
  <out-dir>/ssb_coating_sim_v1-<n>.log

使い方
  python3 scripts/ssb_coating_sim_v1.py --out-dir runs_ssb
  python3 scripts/ssb_coating_sim_v1.py --gc 8 --protocols lowV wu43 --out-dir runs_ssb
"""

import argparse
import csv
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))

import pybamm  # noqa: E402

import pybamm_multichem as pm  # noqa: E402
from pybamm_multichem.cell import Cell  # noqa: E402
from pybamm_multichem.cells import ConfortoCompositeSSB  # noqa: E402
from pybamm_multichem.compare.fade import SSB_K, fade_logfit  # noqa: E402

COLS = ["protocol", "law", "gc", "fade_pct", "cap_first_mAh_g", "frac_last", "cycles", "seconds"]
WU_UNCOATED = 0.275      # %/サイクル。[Wu 2026] 4.3 V、1C、400 サイクルで 33.2 %
WU_COATED = 0.0448       # %/サイクル。同じ電池に被覆を入れて 83.6 %
WU_COATED_45 = 0.0516    # %/サイクル。4.5 V、200 サイクルで 90.2 %
WU_CAP_1C = 118.7        # mAh/g。[Wu 2026] の被覆ありの 1C の容量


def next_base(out_dir, stem):
    n = 1
    while True:
        base = os.path.join(out_dir, "%s_v1-%d" % (stem, n))
        if not os.path.exists(base + ".csv"):
            try:
                os.close(os.open(base + ".log", os.O_CREAT | os.O_EXCL | os.O_WRONLY))
                return base
            except FileExistsError:
                pass
        n += 1


def run_one(ps, law, protocol, cycles, gc):
    cell = Cell(dict(ps.PUBLISHED_SPEC, side=law), ps)
    kw = dict(gc_factor=gc) if law == "H3" else {}
    t0 = time.time()
    rows, stopped = pm.degradation.run_fade(cell, protocol=protocol, cycles=cycles, k=SSB_K, **kw)
    if stopped or len(rows) < cycles:
        raise SystemExit("中止: %s %s が最後まで回らなかった（%s）" % (law, protocol, stopped))
    f = fade_logfit([r[0] for r in rows], [r[1] for r in rows])
    return dict(protocol=protocol, law=law, gc=gc, fade_pct=f, cap_first_mAh_g=rows[0][4],
                frac_last=rows[-1][1], cycles=cycles, seconds=round(time.time() - t0, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocols", nargs="*", default=["lowV", "wu43", "wu45"])
    ap.add_argument("--cycles", type=int, default=40)
    ap.add_argument("--gc", type=float, default=None,
                    help="被覆の倍率。省略すると [Wu 2026] の被覆ありと被覆なしの比から決める")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    pybamm.set_logging_level("ERROR")
    base = next_base(a.out_dir, "ssb_coating_sim")
    print("出力 %s.csv、.log" % base, flush=True)
    ps = ConfortoCompositeSSB("sc")
    n = ps.C["n_paris"]
    ratio = WU_UNCOATED / WU_COATED
    gc = a.gc if a.gc else ratio ** (1.0 / n)
    log = ["ssb_coating_sim_v1.py  %s  PyBaMM %s  pybamm_multichem %s"
           % (time.strftime("%Y-%m-%d %H:%M:%S"), pybamm.__version__,
              pm.__version__), "引数 " + " ".join(sys.argv[1:]),
           "値は [Conforto 2021] の単結晶。k = %.5g、n = %.3f" % (SSB_K, n),
           "[Wu 2026] の実測  被覆なし %.4f、被覆あり %.4f %%/サイクル（比 %.2f）"
           % (WU_UNCOATED, WU_COATED, ratio),
           "被覆の倍率 g_c = %.3f（比の %.3f 乗根。%s）"
           % (gc, 1.0 / n, "指定" if a.gc else "比から決めた"), "",
           "  %-6s %-4s %6s %14s %16s %12s" % ("手順", "口X", "g_c", "減り [%/サイクル]",
                                               "1 サイクル目 [mAh/g]", "40 サイクル後")]
    rows = []
    for proto in a.protocols:
        for law, g in (("H1", 1.0), ("H3", gc)):
            r = run_one(ps, law, proto, a.cycles, g)
            rows.append(r)
            line = ("  %-6s %-4s %6.3f %14.5f %16.1f %12.4f"
                    % (proto, law, g, r["fade_pct"], r["cap_first_mAh_g"], r["frac_last"]))
            print(line, flush=True)
            log.append(line)
    by = {(r["protocol"], r["law"]): r for r in rows}
    log.append("")
    for proto in a.protocols:
        h1, h3 = by[(proto, "H1")], by[(proto, "H3")]
        log.append("  %-6s  被覆で %.2f 倍良くなる（式のとおり g_c^n = %.2f）"
                   % (proto, h1["fade_pct"] / h3["fade_pct"], gc ** n))
    if "wu43" in a.protocols and "wu45" in a.protocols:
        r43, r45 = by[("wu43", "H3")], by[("wu45", "H3")]
        log += ["", "電圧の窓を 4.3 から 4.5 V へ広げたときの変わり方",
                "  シミュレータ %.5f から %.5f %%/サイクル（%.2f 倍）"
                % (r43["fade_pct"], r45["fade_pct"], r45["fade_pct"] / r43["fade_pct"]),
                "  [Wu 2026] の実測 %.4f から %.4f %%/サイクル（%.2f 倍）"
                % (WU_COATED, WU_COATED_45, WU_COATED_45 / WU_COATED),
                "  ただし 1C の 1 サイクル目の容量が、この値では %.1f mAh/g、[Wu 2026] の実測では"
                " %.1f mAh/g である。同じ電池ではないので、この比べ方は弱い。"
                % (r43["cap_first_mAh_g"], WU_CAP_1C)]
    with open(base + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    log += ["保存 %s.csv" % base, "保存 %s.log" % base]
    open(base + ".log", "w").write("\n".join(log) + "\n")
    print("\n".join(log[len(log) - 8:]))


if __name__ == "__main__":
    main()
