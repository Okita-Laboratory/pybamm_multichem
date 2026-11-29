#!/usr/bin/env python3
"""ssb_coating_matched_v1.py -- 被覆つきの全固体電池~[Wu 2026] を、1 サイクル目の容量を実測にそろえた速さで回す。

ssb_coating_sim_v1.py は [Wu 2026] と同じ 1C で回した。値は [Conforto 2021] の単結晶の電池のもので、
1C の 1 サイクル目の容量は 39.5 mAh/g と、[Wu 2026] の 118.7 mAh/g の 3 分の 1 しか出ない。
式 H1 と H3 の損失は、粒子の中の Li の出入りの幅で決まるので、容量が 3 分の 1 では減りも小さく出る。

ここでは、4.3 V の上限で 1 サイクル目の放電容量が 118.7 mAh/g になる C レートを二分法で探し、
その速さで 4.3 V と 4.5 V を回す。粒子の中の Li の出入りの幅を [Wu 2026] にそろえた比べである。

比べるもの
  H1（被覆なし）4.3 V の減り   と [Wu 2026] の被覆なし 0.275 %/サイクル。k は [Conforto 2021] の単結晶の系列で
                                決めた値で、[Wu 2026] には合わせていない（予測）
  H3（被覆あり）4.3 V の減り   と [Wu 2026] の被覆あり 0.0448 %/サイクル。g_c は被覆なしと被覆ありの比から
                                決めたので、H1 との比は合わせた値である
  4.5 V / 4.3 V の減りの比      と [Wu 2026] の被覆ありの 1.15 倍（予測）

出力（上書きしない）
  <out-dir>/ssb_coating_matched_v1-<n>.csv
  <out-dir>/ssb_coating_matched_v1-<n>.log

使い方
  python3 scripts/ssb_coating_matched_v1.py --out-dir scripts/logs/ssb_coating
"""

import argparse
import csv
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))

import numpy as np  # noqa: E402
import pybamm  # noqa: E402

import pybamm_multichem as pm  # noqa: E402
from pybamm_multichem.cell import Cell  # noqa: E402
from pybamm_multichem.cells import ConfortoCompositeSSB  # noqa: E402
from pybamm_multichem.compare.fade import SSB_K, fade_logfit  # noqa: E402
from ssb_coating_sim_v1 import WU_CAP_1C, WU_COATED, WU_COATED_45, WU_UNCOATED  # noqa: E402

COLS = ["v_upper", "c_rate", "law", "gc", "fade_pct", "cap_first_mAh_g", "frac_last", "cycles"]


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


def run(ps, law, v, c, cycles, gc):
    cell = Cell(dict(ps.PUBLISHED_SPEC, side=law), ps)
    kw = dict(gc_factor=gc) if law == "H3" else {}
    rows, stopped = pm.degradation.run_fade(cell, protocol="wu:%g:%.6g" % (v, c), cycles=cycles,
                                            k=SSB_K, **kw)
    if stopped or len(rows) < cycles:
        raise SystemExit("中止: %s %g V %g C が最後まで回らなかった（%s）" % (law, v, c, stopped))
    return rows


def first_cap(ps, v, c):
    return float(run(ps, "H1", v, c, 1, 1.0)[0][4])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cycles", type=int, default=40)
    ap.add_argument("--target", type=float, default=WU_CAP_1C,
                    help="そろえる 1 サイクル目の容量 [mAh/g]（既定は [Wu 2026] の 1C）")
    ap.add_argument("--bracket", nargs=2, type=float, default=[0.1, 1.0])
    ap.add_argument("--tol", type=float, default=0.3, help="容量の許し [mAh/g]")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    pybamm.set_logging_level("ERROR")
    base = next_base(a.out_dir, "ssb_coating_matched")
    print("出力 %s.csv、.log" % base, flush=True)
    ps = ConfortoCompositeSSB("sc")
    n = ps.C["n_paris"]
    gc = (WU_UNCOATED / WU_COATED) ** (1.0 / n)
    log = ["ssb_coating_matched_v1.py  %s  PyBaMM %s  pybamm_multichem %s"
           % (time.strftime("%Y-%m-%d %H:%M:%S"), pybamm.__version__,
              pm.__version__), "引数 " + " ".join(sys.argv[1:]),
           "値は [Conforto 2021] の単結晶。k = %.5g、n = %.3f、g_c = %.3f（被覆なしと被覆ありの比から）"
           % (SSB_K, n, gc), ""]

    lo, hi = a.bracket
    q_lo, q_hi = first_cap(ps, 4.3, lo), first_cap(ps, 4.3, hi)
    log.append("4.3 V の 1 サイクル目の容量  %.3g C で %.1f、%.3g C で %.1f mAh/g" % (lo, q_lo, hi, q_hi))
    if not q_hi < a.target < q_lo:
        raise SystemExit("中止: そろえる容量 %.1f が範囲 %.1f から %.1f の外。--bracket を広げる"
                         % (a.target, q_hi, q_lo))
    c = None
    for _ in range(30):
        mid = float(np.sqrt(lo * hi))
        q = first_cap(ps, 4.3, mid)
        log.append("  %.4f C  %.2f mAh/g" % (mid, q))
        if abs(q - a.target) <= a.tol:
            c = mid
            break
        if q > a.target:
            lo = mid
        else:
            hi = mid
    if c is None:
        raise SystemExit("中止: 30 回で容量がそろわなかった")
    log += ["そろえた C レート %.4f C（1 サイクル目 %.2f mAh/g、[Wu 2026] %.1f mAh/g）" % (c, q, a.target), "",
            "  %-6s %-4s %6s %14s %16s %12s" % ("上限", "口X", "g_c", "減り [%/サイクル]",
                                               "1 サイクル目 [mAh/g]", "%d サイクル後" % a.cycles)]
    out = []
    for v in (4.3, 4.5):
        for law, g in (("H1", 1.0), ("H3", gc)):
            rows = run(ps, law, v, c, a.cycles, g)
            f = fade_logfit([r[0] for r in rows], [r[1] for r in rows])
            rec = dict(v_upper=v, c_rate=c, law=law, gc=g, fade_pct=f, cap_first_mAh_g=rows[0][4],
                       frac_last=rows[-1][1], cycles=a.cycles)
            out.append(rec)
            line = ("  %-6s %-4s %6.3f %14.5f %16.1f %12.4f"
                    % ("%g V" % v, law, g, f, rec["cap_first_mAh_g"], rec["frac_last"]))
            print(line, flush=True)
            log.append(line)
    by = {(r["v_upper"], r["law"]): r for r in out}
    h1, h3 = by[(4.3, "H1")]["fade_pct"], by[(4.3, "H3")]["fade_pct"]
    r45 = by[(4.5, "H3")]["fade_pct"] / h3
    log += ["",
            "4.3 V の被覆なし（H1、予測）  シミュレータ %.4f、[Wu 2026] %.4f %%/サイクル（%.2f 倍）"
            % (h1, WU_UNCOATED, h1 / WU_UNCOATED),
            "4.3 V の被覆あり（H3）        シミュレータ %.4f、[Wu 2026] %.4f %%/サイクル（%.2f 倍）"
            % (h3, WU_COATED, h3 / WU_COATED),
            "被覆による改善（合わせた値）  シミュレータ %.2f 倍、[Wu 2026] %.2f 倍"
            % (h1 / h3, WU_UNCOATED / WU_COATED),
            "4.5 V / 4.3 V（被覆あり、予測） シミュレータ %.2f 倍、[Wu 2026] %.2f 倍"
            % (r45, WU_COATED_45 / WU_COATED)]
    with open(base + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(out)
    log += ["保存 %s.csv" % base, "保存 %s.log" % base]
    open(base + ".log", "w").write("\n".join(log) + "\n")
    print("\n".join(log[-7:]))


if __name__ == "__main__":
    main()
