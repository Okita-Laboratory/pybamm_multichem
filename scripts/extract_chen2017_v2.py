#!/usr/bin/env python3
"""extract_chen2017_v2.py -- Chen ほか 2017（Science Advances 3, eaao7233）の充放電曲線を読み取る。

v1 からの変更（2026-11-27）
  (a) 本文の図 3B だけでなく、補足の図 S11B（0.1 から 5 A/g）も読めるようにした。--panel で選ぶ。
  (b) 枠の見つけ方を、決めた大きさに近い線の組を選ぶ形にした。

Al | AlCl3-[EMIm]Cl | グラフェン膜（GF-HC）の電池の充電と放電の曲線である。
正極の開回路電位の表を作るために読み取る。開回路電位は充電と放電の中点で見積もる。
遅い放電ほど分極が小さいので、図 S11B の 0.1 A/g（1C を 120 mA/g とすると約 0.8C）が
いちばん良い。本文の図 3B は 6 A/g（約 50C）であり、中点と開回路電位の差が大きい。

読み取りのしかた（決めたこと）
  (1) 図は PDF の中では画素の絵である。ページの中でいちばん大きい絵を取り、決めた範囲の中で
      縦と横の長い黒い線を探し、決めた大きさに近い組を枠とする。枠の四辺が軸の端である。
  (2) 重なった曲線は 1 本ずつ色で分けられないので、色のついた画素すべてを 1 本の帯として扱い、
      その真ん中を値とする。黒い曲線と黒い字は使わない。帯の太さをログに出す。
  (3) 凡例の色見本は枠の中の決まった場所にあるので、その範囲を外す。
  (4) 充電と放電は、二つが交わる列の左右で上下を割り当てて分ける。近いかたまりは
      同じ 1 本が細切れになっているだけなのでまとめ、片方の曲線しか無い列は、
      直前の値に近い方へ入れる。放電は電圧が下がる一方、
      充電は上がる一方なので、交わる列より左では放電が上、右では充電が上になる。
      交わる列は、かたまりが 1 つになる列である。たどらないので、曲線が垂直に近く落ちる
      ところでも外れない。

出力（上書きしない）
  <out-dir>/chen2017_<panel>_v2-<n>.csv   capacity_mAh_g, charge_V, discharge_V, mid_V, hysteresis_V
  <out-dir>/chen2017_<panel>_v2-<n>.log
  <out-dir>/fig_chen2017_<panel>_dig_v2-<n>.png  読み取りを元の絵に重ねた確かめの図

使い方
  python3 scripts/extract_chen2017_v2.py --panel fig3b   --pdf chen2017.pdf    --out-dir data
  python3 scripts/extract_chen2017_v2.py --panel figS11b --pdf chen2017_sm.pdf --out-dir data
"""

import argparse
import csv
import os
import sys

import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pymupdf
    from PIL import Image
except ImportError as e:                                    # noqa: BLE001
    sys.exit("中止: numpy、matplotlib、Pillow、pymupdf のどれかが読み込めない（%s）" % e)

PANELS = {
    # page     ページ（1 から）
    # region   枠を探す範囲（y の始め、y の終わり、x の始め、x の終わり。絵の大きさに対する割合）
    # size     枠のおよその大きさ（幅、高さ。画素）
    # x_max    横軸の右端 [mAh/g]、v    縦軸（下端、上端）[V]
    # legend   凡例の色見本の範囲（枠の中の行の始め、終わり、列の始め、終わり）
    # rate     この曲線の電流密度
    "fig3b": dict(page=6, region=(0.0, 0.26, 0.62, 1.0), size=(191, 165), x_max=150.0,
                  v=(0.5, 2.5), legend=(68, 166, 0, 31), rate="6 A/g（約 50C）",
                  what="本文の図 3B（サイクル 500 から 16,000）"),
    "figS11b": dict(page=14, region=(0.30, 0.68, 0.0, 0.42), size=(281, 267), x_max=140.0,
                    v=(0.5, 2.5), legend=(150, 267, 14, 53), rate="0.1 から 5 A/g（約 0.8 から 42C）",
                    what="補足の図 S11B（GF-HC、低い電流密度）"),
}
SAT = 40                   # 色の濃さ（最大 - 最小）がこれより大きければ曲線の画素とみなす
FIG_MIN_PIXELS = 500_000


def die(msg):
    sys.exit("中止: " + msg)


def _groups(idx, gap=3):
    out = []
    for i in idx:
        if out and i - out[-1][-1] <= gap:
            out[-1].append(i)
        else:
            out.append([i])
    return out


def figure_image(pdf_path, page_no):
    doc = pymupdf.open(pdf_path)
    if page_no > len(doc):
        die("PDF のページが %d しかない" % len(doc))
    best = None
    for info in doc[page_no - 1].get_images(full=True):
        pix = pymupdf.Pixmap(doc, info[0])
        if pix.width * pix.height < FIG_MIN_PIXELS:
            continue
        if best is None or pix.width * pix.height > best.width * best.height:
            best = pix
    if best is None:
        die("%d ページに大きい絵が無い" % page_no)
    return np.asarray(Image.frombytes("RGB", (best.width, best.height), best.samples)).astype(int)


def panel_box(im, panel):
    """決めた範囲の中で、決めた大きさに近い線の組を枠とする。"""
    H, W, _ = im.shape
    fy0, fy1, fx0, fx1 = panel["region"]
    y0, y1 = int(H * fy0), int(H * fy1)
    x0, x1 = int(W * fx0), int(W * fx1)
    sub = (im[y0:y1, x0:x1].max(axis=2) < 110)
    h, w = sub.shape
    cols = _groups([j for j in range(w) if sub[:, j].sum() > 0.35 * panel["size"][1]])
    rows = _groups([i for i in range(h) if sub[i, :].sum() > 0.35 * panel["size"][0]])
    if len(cols) < 2 or len(rows) < 2:
        die("枠の線が足りない（縦 %d、横 %d）" % (len(cols), len(rows)))
    cc = [int(round(np.mean(g))) for g in cols]
    rr = [int(round(np.mean(g))) for g in rows]
    want_w, want_h = panel["size"]
    pair_c = min(((a, b) for i, a in enumerate(cc) for b in cc[i + 1:]),
                 key=lambda p: abs((p[1] - p[0]) - want_w))
    pair_r = min(((a, b) for i, a in enumerate(rr) for b in rr[i + 1:]),
                 key=lambda p: abs((p[1] - p[0]) - want_h))
    if abs((pair_c[1] - pair_c[0]) - want_w) > 0.15 * want_w:
        die("横の枠が %d 画素で、見込みの %d 画素と違う" % (pair_c[1] - pair_c[0], want_w))
    if abs((pair_r[1] - pair_r[0]) - want_h) > 0.15 * want_h:
        die("縦の枠が %d 画素で、見込みの %d 画素と違う" % (pair_r[1] - pair_r[0], want_h))
    return x0 + pair_c[0], x0 + pair_c[1], y0 + pair_r[0], y0 + pair_r[1]


def column_runs(ink, w):
    """列ごとに、画素のかたまりの中心と太さを返す。"""
    out = []
    for j in range(w):
        idx = np.where(ink[:, j])[0]
        if len(idx) == 0:
            out.append([])
            continue
        runs = _groups(list(idx), gap=2)
        out.append([(float(np.mean(r)), len(r)) for r in runs])
    return out


MIN_SEP = 8          # 二つの曲線とみなす、かたまりどうしの最小の隔たり（画素）


def split_branches(cols, w, min_sep=MIN_SEP):
    """2 本の曲線を、交わる列の左右で上下に割り当てる。

    放電は電圧が下がる一方、充電は上がる一方なので、交わる列より左では放電が上、
    右では充電が上になる。交わる列は、かたまりが 1 つになる列（真ん中あたり）である。
    どちらの曲線も通らない列（端）は空にする。
    """
    mid = [j for j in range(int(0.2 * w), int(0.8 * w)) if len(cols[j]) == 1]
    if not mid:
        die("二つの曲線が交わる列が見つからない")
    cross = mid[len(mid) // 2]
    dis, cha = {}, {}
    last_d = last_c = None
    for j, runs in enumerate(cols):
        if not runs:
            continue
        top = min(runs, key=lambda r: r[0])        # 画素の行が小さい = 電圧が高い
        bot = max(runs, key=lambda r: r[0])
        if len(runs) > 1 and bot[0] - top[0] < min_sep:
            # 離れていないかたまりは、同じ 1 本が細切れになっているだけなのでまとめる
            runs = [(float(np.mean([r[0] for r in runs])), sum(r[1] for r in runs))]
            top = bot = runs[0]
        if len(runs) == 1 and j != cross:
            # かたまりが 1 つしかない列。片方の曲線がもう終わっている（端）か、重なっている。
            # 直前の値に近い方へ入れ、もう片方はその列では空にする。
            one = runs[0][0]
            if last_d is None or last_c is None:
                dis[j] = cha[j] = runs[0]
            elif abs(one - last_d) <= abs(one - last_c):
                dis[j] = runs[0]
            else:
                cha[j] = runs[0]
        elif j <= cross:
            dis[j], cha[j] = top, bot
        else:
            dis[j], cha[j] = bot, top
        last_d = dis[j][0] if j in dis else last_d
        last_c = cha[j][0] if j in cha else last_c
    return dis, cha, cross


def monotone(seq, kind, tol):
    """曲線の向きに合わない点を落とす。放電は下がる一方、充電は上がる一方である。"""
    out, last = [], None
    for q, v, wd in seq:
        if last is None or (v <= last + tol if kind == "discharge" else v >= last - tol):
            out.append((q, v, wd))
            last = v if last is None else (min(last, v) if kind == "discharge" else max(last, v))
    return out


def to_values(d, w, h, panel):
    v_bot, v_top = panel["v"]
    return [(panel["x_max"] * j / (w - 1), v_top - (v_top - v_bot) * d[j][0] / (h - 1), d[j][1])
            for j in sorted(d)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", required=True, choices=sorted(PANELS))
    ap.add_argument("--pdf", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    if not os.path.exists(a.pdf):
        die("無い %s" % a.pdf)
    os.makedirs(a.out_dir, exist_ok=True)
    panel = PANELS[a.panel]
    im = figure_image(a.pdf, panel["page"])
    left, right, top, bottom = panel_box(im, panel)
    box = im[top:bottom + 1, left:right + 1]
    h, w, _ = box.shape
    ink = (box.max(axis=2) - box.min(axis=2)) > SAT
    ink[:3, :] = ink[-3:, :] = False
    ink[:, :3] = ink[:, -3:] = False
    r0, r1, c0, c1 = panel["legend"]
    ink[r0:min(r1, h), c0:min(c1, w)] = False
    cols = column_runs(ink, w)
    d_idx, c_idx, cross = split_branches(cols, w)
    v_tol = 3.0 * (panel["v"][1] - panel["v"][0]) / (h - 1)      # 帯の太さ 3 画素ぶん
    dis_all = to_values(d_idx, w, h, panel)
    cha_all = to_values(c_idx, w, h, panel)
    dis = monotone(dis_all, "discharge", v_tol)
    cha = monotone(cha_all, "charge", v_tol)
    dropped = (len(dis_all) - len(dis), len(cha_all) - len(cha))
    if len(dis) < 80 or len(cha) < 80:
        die("読み取れた点が少ない（放電 %d、充電 %d）" % (len(dis), len(cha)))
    v_bot, v_top = panel["v"]
    v_per_px = (v_top - v_bot) / (h - 1)
    # 両方の曲線がある列だけを表にする（端は片方しか無い）
    dmap = {round(q, 4): v for q, v, _w in dis}
    cmap = {round(q, 4): v for q, v, _w in cha}
    rows = [dict(capacity_mAh_g=q, charge_V=round(cmap[q], 4), discharge_V=round(dmap[q], 4),
                 mid_V=round(0.5 * (cmap[q] + dmap[q]), 4),
                 hysteresis_V=round(cmap[q] - dmap[q], 4))
            for q in sorted(set(dmap) & set(cmap))]
    band = float(np.mean([x[2] for x in dis] + [x[2] for x in cha]))
    log = ["extract_chen2017_v2.py", "入力 %s（%d ページの絵）、パネル %s = %s"
           % (a.pdf, panel["page"], a.panel, panel["what"]),
           "電流密度 %s" % panel["rate"],
           "枠 左 %d、右 %d、上 %d、下 %d（幅 %d、高さ %d 画素）"
           % (left, right, top, bottom, right - left, bottom - top),
           "軸  横 0 から %g mAh/g、縦 %g から %g V。1 画素 %.4f V、%.3f mAh/g"
           % (panel["x_max"], v_bot, v_top, v_per_px, panel["x_max"] / (w - 1)),
           "帯の太さの平均 %.1f 画素 = %.3f V（重なった曲線のばらつきと線の太さ）"
           % (band, band * v_per_px),
           "読み取った点 %d（二つの曲線が交わる列は左から %d 番目）" % (len(rows), cross),
           "向きに合わないので落とした点  放電 %d、充電 %d" % dropped, ""]
    for frac in (0.0, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9, 1.0):
        r = rows[min(int(frac * (len(rows) - 1)), len(rows) - 1)]
        log.append("  %6.1f mAh/g  放電 %.3f V  充電 %.3f V  中点 %.3f V  開き %+.3f V"
                   % (r["capacity_mAh_g"], r["discharge_V"], r["charge_V"], r["mid_V"],
                      r["hysteresis_V"]))
    hys = [abs(r["hysteresis_V"]) for r in rows]
    log += ["", "開きの大きさ  中央 %.3f V、最大 %.3f V" % (float(np.median(hys)), max(hys))]
    n = 1
    while os.path.exists(os.path.join(a.out_dir, "chen2017_%s_v2-%d.csv" % (a.panel, n))):
        n += 1
    base = os.path.join(a.out_dir, "chen2017_%s_v2-%d" % (a.panel, n))
    with open(base + ".csv", "w", newline="") as f:
        wtr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wtr.writeheader()
        wtr.writerows(rows)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].imshow(box)
    to_px = lambda v: (v_top - v) / (v_top - v_bot) * (h - 1)
    px = lambda seq: [x[0] / panel["x_max"] * (w - 1) for x in seq]
    ax[0].plot(px(dis), [to_px(x[1]) for x in dis], "r-", lw=1)
    ax[0].plot(px(cha), [to_px(x[1]) for x in cha], "b-", lw=1)
    ax[0].set_title("digitized on the figure (%s)" % a.panel)
    ax[1].plot([x[0] for x in dis], [x[1] for x in dis], "r-", label="discharge")
    ax[1].plot([x[0] for x in cha], [x[1] for x in cha], "b-", label="charge")
    q = [r["capacity_mAh_g"] for r in rows]
    ax[1].plot(q, [r["mid_V"] for r in rows], "k--", label="midpoint")
    ax[1].set_xlabel("Specific capacity [mAh/g]")
    ax[1].set_ylabel("Voltage [V]")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    png = os.path.join(a.out_dir, "fig_chen2017_%s_dig_v2-%d.png" % (a.panel, n))
    fig.savefig(png, dpi=150)
    log += ["保存 %s.csv" % base, "保存 %s" % png, "保存 %s.log" % base]
    open(base + ".log", "w").write("\n".join(log) + "\n")
    print("\n".join(log))


if __name__ == "__main__":
    main()
