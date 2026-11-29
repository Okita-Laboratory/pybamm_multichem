#!/usr/bin/env python3
"""rate_table_v2.py -- cell_compare_v3.py のログを集めて、C レート特性の表（1 つの csv）にする。

v1 からの変更（v33）
  ログの 1 行目に計算機の名前を書かなくなったので、1 行目からは PyBaMM の版とパッケージの版だけを取る。
  csv の machine の列を外した。

C レートを増やした放電は、計算機に分けて回している（0.1C と 5C、0.2 から 2C、
PTMA は帳簿が要るので手元）。この道具は、それぞれのログを読んで 1 つの csv にまとめる。
どのログのどの行から来たかを残すので、PyBaMM の版とパッケージの版が行ごとに分かる。

ログの 1 行目から PyBaMM の版とパッケージの版を取り、
「<電池> <形> <レート>C  容量 ... mAh/g = ... mAh/cm2、平均電圧 ... V、... Wh/kg」の行から数を取る。

出力（上書きしない）  <out-dir>/rate_table_v2-<n>.csv と .log
  列  system, mode, rate, cap_mAh_g, cap_mAh_cm2, v_avg, e_Wh_kg, pybamm, package, source

使い方
  python3 scripts/rate_table_v2.py --logs scripts/logs/cell_compare_v3-1_0p1C_5C.log \\
      runs/cell_compare_v3-1.log runs_ptma_rates/cell_compare_v3-1.log --out-dir runs_rate
"""

import argparse
import csv
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))

from pybamm_multichem.errors import Abort  # noqa: E402

COLS = ["system", "mode", "rate", "cap_mAh_g", "cap_mAh_cm2", "v_avg", "e_Wh_kg",
        "pybamm", "package", "source"]
HEAD = re.compile(r"PyBaMM (\S+)\s+pybamm_multichem (\S+)")
ROW = re.compile(r"^(\w+) (half|full) ([\d.]+)C\s+容量 ([\d.]+) mAh/g = ([\d.]+) mAh/cm2、"
                 r"平均電圧 ([\d.]+) V、([\d.]+) Wh/kg")


def next_base(out_dir, stem):
    n = 1
    while any(os.path.exists(os.path.join(out_dir, "%s-%d%s" % (stem, n, e))) for e in (".csv", ".log")):
        n += 1
    return os.path.join(out_dir, "%s-%d" % (stem, n))


def read_log(path):
    """1 つのログから、行の並びと来歴を返す。"""
    lines = open(path, encoding="utf-8", errors="replace").read().splitlines()
    m = HEAD.search(lines[0]) if lines else None
    if m is None:
        raise Abort("ログの 1 行目に版が無い: %s" % path)
    pybamm_v, pkg = m.groups()
    out = []
    for ln in lines:
        r = ROW.match(ln.strip())
        if r is None:
            continue
        s, mode, rate, cg, cc, v, e = r.groups()
        out.append(dict(system=s, mode=mode, rate=float(rate), cap_mAh_g=float(cg),
                        cap_mAh_cm2=float(cc), v_avg=float(v), e_Wh_kg=float(e),
                        pybamm=pybamm_v, package=pkg,
                        source=os.path.basename(path)))
    if not out:
        raise Abort("容量の行が無い: %s" % path)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", nargs="+", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    rows, seen, log = [], {}, ["rate_table_v2.py", "入力 " + " ".join(a.logs), ""]
    for p in a.logs:
        got = read_log(p)
        log.append("%s  PyBaMM %s  パッケージ %s  %d 行"
                   % (os.path.basename(p), got[0]["pybamm"],
                      got[0]["package"], len(got)))
        for r in got:
            key = (r["system"], r["mode"], r["rate"])
            if key in seen:
                raise Abort("同じ電池、形、レートが二つのログにある: %s（%s と %s）"
                            % (key, seen[key], r["source"]))
            seen[key] = r["source"]
            rows.append(r)
    rows.sort(key=lambda r: (r["system"], r["mode"], r["rate"]))
    systems = sorted({r["system"] for r in rows})
    rates = sorted({r["rate"] for r in rows})
    log += ["", "電池 %d 種、レート %s" % (len(systems), "、".join("%g" % x for x in rates)), ""]
    log.append("半電池の容量 [mAh/g]（0.1C を 100 % としたときの残りを括弧に書く）")
    for s in systems:
        d = {r["rate"]: r for r in rows if r["system"] == s and r["mode"] == "half"}
        if not d:
            continue
        base = d[min(d)]["cap_mAh_g"]
        log.append("  %-22s " % s + "  ".join(
            "%gC %6.2f (%3.0f %%)" % (x, d[x]["cap_mAh_g"], 100.0 * d[x]["cap_mAh_g"] / base)
            for x in sorted(d)))
        miss = [x for x in rates if x not in d]
        if miss:
            log.append("    足りないレート " + "、".join("%g" % x for x in miss))
    base_out = next_base(a.out_dir, "rate_table_v2")
    with open(base_out + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    open(base_out + ".log", "w").write("\n".join(log) + "\n")
    print("\n".join(log))
    print("保存 %s.csv、%s.log" % (base_out, base_out))


if __name__ == "__main__":
    main()
