#!/usr/bin/env python3
"""memcheck_v1.py -- 長いサイクルの計算が覚えておく量を測り、小分けにしても数が変わらないかを見る。

PyBaMM の Experiment を 1500 サイクル続けて解くと、解いた分を持ち続けるので、1 つの計算が
数十 GB まで太る。cycle_pybamm の chunk で小分けにすると、読み終えた分を捨てられる。
この道具は、同じ条件を (a) 一度に解く (b) chunk ずつ解く で回し、
  ・最大常駐量（ru_maxrss）
  ・かかった時間
  ・サイクルごとの値が一致するか（違えば最初に違う行を出す）
を出す。(b) で数が変わらないことを確かめてから、本番を小分けにする。

使い方（1 回の実行で 1 つの形。別の過程にするのは、最大常駐量が混ざらないようにするため）
  python3 scripts/memcheck_v1.py --group naion --cycles 12 --save-every 5 --chunk 0 --out /tmp/a.json
  python3 scripts/memcheck_v1.py --group naion --cycles 12 --save-every 5 --chunk 4 --out /tmp/b.json
  python3 scripts/memcheck_v1.py --compare /tmp/a.json /tmp/b.json
"""

import argparse
import json
import os
import resource
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))


def peak_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576.0


def run(group, cycles, save_every, chunk, t_interp=None):
    import pybamm
    pybamm.set_logging_level("ERROR")
    from pybamm_multichem.cell import Cell
    from pybamm_multichem.degradation import run_fade
    if group == "naion":
        from pybamm_multichem.cells import ChayambukaNilugalNa
        ps = ChayambukaNilugalNa()
        cell = Cell(ps.PUBLISHED_SPEC, ps)
        steps, di = ps.cycle("C/20")
        kw = {}
    elif group == "liion":
        from pybamm_multichem.cells import PyBaMMLithiumIon
        ps = PyBaMMLithiumIon("Mohtat2020", "SPMe")
        cell = Cell(dict(ps.PUBLISHED_SPEC, side="X1"), ps)
        steps, di = ps.cycle(0.5, 1.0, True)
        kw = dict(sei="solvent")
    else:
        raise SystemExit("group は naion か liion")
    t0 = time.time()
    rows = run_fade(cell, steps=steps, discharge_index=di, cycles=cycles,
                    save_every=save_every, chunk=(None if chunk in (0, None) else chunk),
                    t_interp=t_interp, **kw)
    return dict(group=group, cycles=cycles, save_every=save_every, chunk=chunk,
                seconds=round(time.time() - t0, 1), peak_gb=round(peak_gb(), 3), rows=rows)


def compare(pa, pb):
    a, b = json.load(open(pa)), json.load(open(pb))
    for x, p in ((a, pa), (b, pb)):
        print("%-28s chunk %-4s  %6.1f 秒  最大常駐 %6.3f GB  %d 行"
              % (os.path.basename(p), x["chunk"], x["seconds"], x["peak_gb"], len(x["rows"])))
    if len(a["rows"]) != len(b["rows"]):
        print("行数が違う"); return 1
    bad, extra, worst = 0, 0, []
    for ra, rb in zip(a["rows"], b["rows"]):
        for k in ra:
            if ra[k] == rb[k]:
                continue
            if ra[k] == "" or rb[k] == "":
                extra += 1          # 残したサイクルの数が違うだけ（値の違いではない）
                continue
            if bad == 0:
                print("値の違い（最初の 1 つ）  サイクル %s  %s  %.17g → %.17g"
                      % (ra["cycle"], k, ra[k], rb[k]))
            rel = abs(rb[k] - ra[k]) / abs(ra[k]) if ra[k] else abs(rb[k] - ra[k])
            worst.append((rel, ra["cycle"], k, ra[k], rb[k]))
            bad += 1
    if bad:
        worst.sort()
        rel, c, k, va, vb = worst[-1]
        print("両方にある値のうち %d 個が違う。いちばん大きい違いは 相対 %.2g"
              "（サイクル %s の %s、%.17g → %.17g）" % (bad, rel, c, k, va, vb))
        for lim in (1e-9, 1e-7, 1e-5, 1e-3):
            print("    相対 %7.0e より大きい違い %d 個 / %d"
                  % (lim, sum(1 for w in worst if w[0] > lim), bad))
        return 1
    print("両方にある値はすべて一致（空欄の数の違いが %d 個。残すサイクルが増えるだけ）" % extra)
    print("覚えておく量 %.3f GB → %.3f GB（%.2f 倍）、時間 %.1f 倍"
          % (a["peak_gb"], b["peak_gb"], b["peak_gb"] / a["peak_gb"], b["seconds"] / a["seconds"]))
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compare", nargs=2, default=None)
    ap.add_argument("--group", default="naion")
    ap.add_argument("--cycles", type=int, default=12)
    ap.add_argument("--save-every", type=int, default=5)
    ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--t-interp", choices=["none"], default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.compare:
        raise SystemExit(compare(*a.compare))
    r = run(a.group, a.cycles, a.save_every, a.chunk,
            t_interp=[] if a.t_interp == "none" else None)
    print("%s %d サイクル chunk %d  %.1f 秒  最大常駐 %.3f GB"
          % (r["group"], r["cycles"], r["chunk"], r["seconds"], r["peak_gb"]), flush=True)
    if a.out:
        json.dump(r, open(a.out, "w"))
        print("保存 %s" % a.out)


if __name__ == "__main__":
    main()
