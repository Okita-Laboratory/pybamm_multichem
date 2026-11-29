#!/usr/bin/env python3
"""extract_bitenc2021_v1.py -- [Bitenc 2021] の図 1 を読み取る。

[B] Bitenc ら、Electrochemical Mechanism of Al Metal-Organic Battery Based on
    Phenanthrenequinone、Energy Material Advances 2021, 9793209（CC BY 4.0）

この図は画素の絵ではなく、PDF の中に線の形のまま入っている。だから色の画素を拾う
これまでのやり方ではなく、線そのものを取り出す。読み取りの誤差はほぼ無い。

4 ページの図 1
  左の枠   サイクルごとの放電容量（濃い青の丸）と、クーロン効率（薄い青の星）
  右の枠   0.5C の充放電曲線。サイクル 1、2、3、5、10、20 が色で分かれている

軸の較正は、目盛りの数字の置かれている所から最小二乗で出す（目盛りの線は枠と
一つの図形になっていて取り出せない）。数字の中心は目盛りの位置に合う。

出力（上書きしない）
  <out-dir>/bitenc2021_fig1_cycles_v1-<n>.csv   cycle, branch, capacity_mAh_g, voltage_V
  <out-dir>/bitenc2021_fig1_ocv_v1-<n>.csv      cycle, capacity_mAh_g, charge_V, discharge_V,
                                                mid_V, hysteresis_V
  <out-dir>/bitenc2021_fig1_fade_v1-<n>.csv     cycle, capacity_mAh_g, coulombic_efficiency
  <out-dir>/bitenc2021_fig1_v1-<n>.log
  <out-dir>/fig_bitenc2021_dig_v1-<n>.png       確かめの図

使い方
  python3 scripts/extract_bitenc2021_v1.py --pdf bitenc2021.pdf \
      --out-dir src/pybamm_multichem/data
"""

import argparse
import csv
import os
import sys
import time

try:
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pymupdf
except ImportError as e:
    sys.exit("中止: numpy、matplotlib、pymupdf のどれかが読み込めない（%s）" % e)

PAGE = 4                      # 図 1 のページ
CYCLE_COLORS = [              # 凡例の色（PDF の中の値）とサイクル番号
    (1, (0.16499580442905426, 0.2239871770143509, 0.49799343943595886)),
    (2, (0.8309910893440247, 0.15298695862293243, 0.2509956657886505)),
    (3, (0.04299992322921753, 0.5449912548065186, 0.2079957276582718)),
    (5, (0.5449912548065186, 0.24299992620944977, 0.7179980278015137)),
    (10, (0.8119935989379883, 0.7839933037757874, 0.038986802101135254)),
    (20, (0.4899977147579193, 0.7489891052246094, 0.019989319145679474)),
]
STAR_COLOR = (0.21599145233631134, 0.5369954705238342, 0.7689936757087708)
DOT_COLOR = (0.16499580442905426, 0.2239871770143509, 0.49799343943595886)
LEGEND_X = 500.0              # これより右にある短い線は凡例
MIN_PTS = 6                   # これより点の少ない図形は曲線とみなさない
GRID = 60                     # 中点を出すときの刻み


def die(msg):
    sys.exit("中止: " + msg)


def next_base(out_dir, stem):
    n = 1
    while True:
        base = os.path.join(out_dir, "%s_v1-%d" % (stem, n))
        if not os.path.exists(base + ".csv") and not os.path.exists(base + ".log"):
            return base, n
        n += 1


def spans(page):
    out = []
    for b in page.get_text("dict")["blocks"]:
        for line in b.get("lines", []):
            for s in line["spans"]:
                out.append((s["text"].strip(), s["bbox"]))
    return out


def calib(labels, values, axis, box):
    """目盛りの数字の中心（axis=0 なら x、1 なら y）から、点 -> 値 の直線を出す。

    box は (x0, x1, y0, y1) で、その枠の目盛りだけを見る。同じ数字が別の枠にもあるため。
    """
    x0, x1, y0, y1 = box
    labels = [(t, bb) for t, bb in labels
              if x0 <= 0.5 * (bb[0] + bb[2]) <= x1 and y0 <= 0.5 * (bb[1] + bb[3]) <= y1]
    pos, val = [], []
    for txt, want in values:
        hit = [bb for t, bb in labels if t == txt]
        if len(hit) != 1:
            die("目盛りの数字 %r が %d 個ある（1 個であるはず）" % (txt, len(hit)))
        bb = hit[0]
        pos.append(0.5 * (bb[0] + bb[2]) if axis == 0 else 0.5 * (bb[1] + bb[3]))
        val.append(want)
    a, b = np.polyfit(np.array(pos), np.array(val), 1)
    resid = np.abs(np.array(val) - (a * np.array(pos) + b))
    return (lambda p: a * np.asarray(p, dtype=float) + b), float(resid.max())


def path_points(group):
    out = []
    for it in group["items"]:
        if it[0] == "l":
            out += [tuple(it[1]), tuple(it[2])]
        elif it[0] == "c":
            out += [tuple(it[k]) for k in (1, 2, 3, 4)]
        elif it[0] == "re":
            r = it[1]
            out += [(r.x0, r.y0), (r.x1, r.y1)]
    return out


def centroid(group):
    q = path_points(group)
    return (float(np.mean([a[0] for a in q])), float(np.mean([a[1] for a in q])))


def small(group, lim=6.0):
    """印（丸や星）かどうか。矢印や線は大きいので外れる。"""
    q = path_points(group)
    if not q:
        return False
    w = max(a[0] for a in q) - min(a[0] for a in q)
    h = max(a[1] for a in q) - min(a[1] for a in q)
    return w <= lim and h <= lim


def dedup(xy):
    """同じ点が続くところを詰め、容量の向きにそろえる。"""
    out = []
    for p in xy:
        if not out or abs(p[0] - out[-1][0]) > 1e-9 or abs(p[1] - out[-1][1]) > 1e-9:
            out.append(p)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    if not os.path.exists(a.pdf):
        die("無い %s" % a.pdf)
    os.makedirs(a.out_dir, exist_ok=True)
    doc = pymupdf.open(a.pdf)
    if len(doc) < PAGE:
        die("%s は %d ページしかない" % (a.pdf, len(doc)))
    page = doc[PAGE - 1]
    lab = spans(page)
    draw = page.get_drawings()

    # 軸の較正。右の枠（充放電曲線）と左の枠（サイクルごとの容量）
    B_X = (340.0, 560.0, 235.0, 252.0)      # 右の枠の下の数字
    B_Y = (318.0, 340.0, 80.0, 240.0)       # 右の枠の左の数字
    A_X = (60.0, 290.0, 235.0, 252.0)       # 左の枠の下の数字
    A_YL = (60.0, 80.0, 70.0, 240.0)        # 左の枠の左の数字（容量）
    A_YR = (275.0, 300.0, 70.0, 245.0)      # 左の枠の右の数字（クーロン効率）
    cap_x, r1 = calib(lab, [("0", 0.0), ("50", 50.0), ("100", 100.0),
                            ("150", 150.0), ("200", 200.0)], 0, B_X)
    volt_y, r2 = calib(lab, [("0.8", 0.8), ("1.0", 1.0), ("1.2", 1.2),
                             ("1.4", 1.4), ("1.6", 1.6), ("1.8", 1.8)], 1, B_Y)
    cyc_x, r3 = calib(lab, [("0", 0.0), ("10", 10.0), ("20", 20.0), ("30", 30.0),
                            ("40", 40.0), ("50", 50.0)], 0, A_X)
    dcap_y, r4 = calib(lab, [("300", 300.0), ("250", 250.0), ("200", 200.0),
                             ("150", 150.0), ("100", 100.0), ("50", 50.0),
                             ("0", 0.0)], 1, A_YL)
    ce_y, r5 = calib(lab, [("1.05", 1.05), ("1.00", 1.00), ("0.95", 0.95),
                           ("0.90", 0.90), ("0.85", 0.85), ("0.80", 0.80),
                           ("0.75", 0.75), ("0.70", 0.70), ("0.65", 0.65),
                           ("0.60", 0.60), ("0.55", 0.55), ("0.50", 0.50)], 1, A_YR)

    log = ["extract_bitenc2021_v1.py  %s" % time.strftime("%Y-%m-%d %H:%M:%S"),
           "入力 %s（%d ページの図 1）" % (a.pdf, PAGE),
           "PDF の中の線をそのまま取り出した（画素は使っていない）",
           "軸の較正の残り  容量 %.2f mAh/g、電圧 %.4f V、サイクル %.3f、"
           "サイクルごとの容量 %.2f mAh/g、クーロン効率 %.5f" % (r1, r2, r3, r4, r5), ""]

    # 右の枠。色ごとに、凡例でない図形を取り出す
    rows, ocv_rows = [], []
    log.append("  %6s %8s %8s %12s %12s" % ("周回", "点の数", "枝", "容量の端", "電圧の幅"))
    curves = {}
    for cyc, col in CYCLE_COLORS:
        got = []
        for g in draw:
            if g["color"] != col:
                continue
            q = dedup(path_points(g))
            if len(q) < MIN_PTS or min(p[0] for p in q) > LEGEND_X:
                continue
            cap = cap_x([p[0] for p in q])
            vol = volt_y([p[1] for p in q])
            got.append(np.array([cap, vol]))
        if not got:
            die("周回 %d の曲線が見つからない" % cyc)
        # 平均の電圧が高い方が充電、低い方が放電
        got.sort(key=lambda c: float(np.mean(c[1])))
        names = ["discharge"] if len(got) == 1 else ["discharge", "charge"]
        if len(got) > 2:
            die("周回 %d の曲線が %d 本ある（2 本までのはず）" % (cyc, len(got)))
        curves[cyc] = {}
        for name, c in zip(names, got):
            curves[cyc][name] = c
            for x, y in zip(c[0], c[1]):
                rows.append(dict(cycle=cyc, branch=name, capacity_mAh_g=round(float(x), 3),
                                 voltage_V=round(float(y), 4)))
            log.append("  %6d %8d %8s %12.1f %6.2f-%.2f"
                       % (cyc, c.shape[1], name, float(np.max(c[0])),
                          float(np.min(c[1])), float(np.max(c[1]))))

    # 中点（開回路電位のもと）。両方の枝がある周回だけ
    for cyc, br in sorted(curves.items()):
        if "charge" not in br:
            continue
        top = min(float(np.max(br["charge"][0])), float(np.max(br["discharge"][0])))
        grid = np.linspace(0.0, top, GRID)

        def interp(c):
            o = np.argsort(c[0])
            return np.interp(grid, c[0][o], c[1][o])

        ch, di = interp(br["charge"]), interp(br["discharge"])
        for q, c, d in zip(grid, ch, di):
            ocv_rows.append(dict(cycle=cyc, capacity_mAh_g=round(float(q), 3),
                                 charge_V=round(float(c), 4), discharge_V=round(float(d), 4),
                                 mid_V=round(float(0.5 * (c + d)), 4),
                                 hysteresis_V=round(float(c - d), 4)))

    # 左の枠。濃い青の丸（容量）と薄い青の星（クーロン効率）
    dots = [centroid(g) for g in draw
            if g["color"] is None and g.get("fill") == DOT_COLOR
            and len(path_points(g)) >= 4 and small(g) and centroid(g)[0] < LEGEND_X - 200]
    stars = [centroid(g) for g in draw if g["color"] == STAR_COLOR and small(g)]
    fade = {}
    for x, y in dots:
        n = int(round(float(cyc_x(x))))
        if 1 <= n <= 60:
            fade.setdefault(n, {})["capacity_mAh_g"] = round(float(dcap_y(y)), 2)
    for x, y in stars:
        n = int(round(float(cyc_x(x))))
        if 1 <= n <= 60:
            fade.setdefault(n, {})["coulombic_efficiency"] = round(float(ce_y(y)), 4)
    fade_rows = [dict(cycle=n, **v) for n, v in sorted(fade.items())]
    log += ["", "サイクルごとの容量 %d 点、クーロン効率 %d 点" % (len(dots), len(stars))]
    dup = [n for n in fade if sum(1 for x, _ in dots
                                  if int(round(float(cyc_x(x)))) == n) > 1]
    if dup:
        die("同じ周回に丸が二つ以上ある %s（印でないものを拾っている）" % dup[:5])
    for n in (1, 2, 3, 5, 10, 20, 50):
        if n in fade:
            log.append("  %3d 周  容量 %7s mAh/g  クーロン効率 %s"
                       % (n, fade[n].get("capacity_mAh_g", "-"),
                          fade[n].get("coulombic_efficiency", "-")))

    base, n = next_base(a.out_dir, "bitenc2021_fig1_cycles")
    saved = []
    for stem, data, cols in (
            ("bitenc2021_fig1_cycles", rows, ["cycle", "branch", "capacity_mAh_g", "voltage_V"]),
            ("bitenc2021_fig1_ocv", ocv_rows, ["cycle", "capacity_mAh_g", "charge_V",
                                               "discharge_V", "mid_V", "hysteresis_V"]),
            ("bitenc2021_fig1_fade", fade_rows, ["cycle", "capacity_mAh_g",
                                                 "coulombic_efficiency"])):
        path = os.path.join(a.out_dir, "%s_v1-%d.csv" % (stem, n))
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(data)
        saved.append(path)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for cyc, br in sorted(curves.items()):
        for name, c in br.items():
            ax[0].plot(c[0], c[1], lw=1,
                       label=("cycle %d" % cyc) if name == "discharge" else None)
    ax[0].set_xlabel("Capacity [mAh/g]")
    ax[0].set_ylabel("Cell voltage [V]")
    ax[0].legend(fontsize=7)
    cy = [r["cycle"] for r in fade_rows if "capacity_mAh_g" in r]
    cp = [r["capacity_mAh_g"] for r in fade_rows if "capacity_mAh_g" in r]
    ax[1].plot(cy, cp, "o", ms=3)
    ax[1].set_xlabel("Cycle number")
    ax[1].set_ylabel("Discharge capacity [mAh/g]")
    tw = ax[1].twinx()
    ce = [(r["cycle"], r["coulombic_efficiency"]) for r in fade_rows
          if "coulombic_efficiency" in r]
    tw.plot([t[0] for t in ce], [t[1] for t in ce], "*", ms=4, color="tab:cyan")
    tw.set_ylabel("Coulombic efficiency")
    fig.tight_layout()
    png = os.path.join(a.out_dir, "fig_bitenc2021_dig_v1-%d.png" % n)
    fig.savefig(png, dpi=150)
    saved.append(png)

    log += [""] + ["保存 %s" % p for p in saved]
    logp = os.path.join(a.out_dir, "bitenc2021_fig1_v1-%d.log" % n)
    open(logp, "w").write("\n".join(log) + "\n")
    print("\n".join(log))
    print("保存 %s" % logp)


if __name__ == "__main__":
    main()
