#!/usr/bin/env python3
"""extract_zhou2021_v1.py -- Zhou ほか 2021（Cell Reports Physical Science 2, 100354）の図 2A を読み取る。

Al | AlCl3-[EMIm]Cl | アントラキノン（AQ）の電池の、20 mA/g での充電と放電の曲線である。
正極の開回路電位の表を作るために読み取る。

この図は読み取りやすい。曲線が 2 本だけで、放電が黒、充電が赤に分かれているので、色で分けられる。
20 mA/g は遅く（1C を 257 mA/g とすると 0.08C）、充電と放電の開きも 0.1 V と小さいので、
中点は開回路電位に近い。

読み取りのしかた（決めたこと）
  (1) 5 ページ目の絵のうち、いちばん大きいものを取り、パネル A の枠を縦横の長い黒い線から決める。
      この図は枠と軸の端が一致していない（0 V は枠の下ではなく内側にある）ので、枠の外に出ている
      目盛りの位置から較正する。目盛りは縦が 0 から 3 V の 7 本、横が 0 から 250 mAh/g の 6 本である。
  (2) 枠の中にある差し込み図（dQ/dV）と凡例（discharge と charge の字と線）は、曲線と重ならない
      場所にあるので、その範囲を外す。
  (3) 放電は黒（色が薄くて暗い画素）、充電は赤（赤が強い画素）で分ける。
  (4) 列ごとに、その色の画素のかたまりの真ん中を値とする。曲線の向きに合わない点は落とす。

出力（上書きしない）
  <out-dir>/zhou2021_fig2a_v1-<n>.csv   capacity_mAh_g, charge_V, discharge_V, mid_V, hysteresis_V
  <out-dir>/zhou2021_fig2a_v1-<n>.log
  <out-dir>/fig_zhou2021_dig_v1-<n>.png  読み取りを元の絵に重ねた確かめの図

使い方
  python3 scripts/extract_zhou2021_v1.py --pdf zhou2021.pdf --out-dir src/pybamm_multichem/data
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

PAGE = 5                   # 図 2 のあるページ
REGION = (0.0, 0.37, 0.0, 0.52)     # パネル A を探す範囲（絵に対する割合）
SIZE = (494, 401)          # 枠のおよその大きさ（幅、高さ）
X_MAX = 250.0              # mAh/g（横の目盛りの右端）
N_TICK_X = 6               # 横の目盛りの数（0、50、...、250）
V_BOT, V_TOP = 0.0, 3.0    # V（縦の目盛りの下端と上端）
N_TICK_Y = 7               # 縦の目盛りの数（0、0.5、...、3.0）
INSET = (3, 180, 127, 343)  # 差し込み図の枠（行 5-176、列 129-341）の少し外まで
LEGEND = (298, 368, 165, 365)       # 凡例（discharge と charge の字と線）の範囲
FIG_MIN_PIXELS = 300_000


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
    if best.n > 3:
        best = pymupdf.Pixmap(pymupdf.csRGB, best)
    return np.asarray(Image.frombytes("RGB", (best.width, best.height), best.samples)).astype(int)


def panel_box(im):
    H, W, _ = im.shape
    fy0, fy1, fx0, fx1 = REGION
    y0, y1, x0, x1 = int(H * fy0), int(H * fy1), int(W * fx0), int(W * fx1)
    sub = (im[y0:y1, x0:x1].max(axis=2) < 110)
    h, w = sub.shape
    cols = _groups([j for j in range(w) if sub[:, j].sum() > 0.4 * h])
    rows = _groups([i for i in range(h) if sub[i, :].sum() > 0.4 * w])
    if len(cols) < 2 or len(rows) < 2:
        die("枠の線が足りない（縦 %d、横 %d）" % (len(cols), len(rows)))
    cc = [int(round(np.mean(g))) for g in cols]
    rr = [int(round(np.mean(g))) for g in rows]
    left, right = cc[0], cc[-1]
    pair_r = min(((a, b) for i, a in enumerate(rr) for b in rr[i + 1:]),
                 key=lambda p: abs((p[1] - p[0]) - SIZE[1]))
    if abs((right - left) - SIZE[0]) > 0.15 * SIZE[0]:
        die("横の枠が %d 画素で、見込みの %d と違う" % (right - left, SIZE[0]))
    return x0 + left, x0 + right, y0 + pair_r[0], y0 + pair_r[1]


def ticks(im, left, right, top, bottom):
    """枠の外に出ている目盛りの位置から、画素と値の対応を作る。

    戻り値は (col -> mAh/g の関数, row -> V の関数, 目盛りの間隔のばらつき)。
    """
    out_l = (im[top:bottom + 1, left - 12:left - 2].max(axis=2) < 140)
    rows = _groups([i for i in range(out_l.shape[0]) if out_l[i].sum() >= 5], gap=2)
    out_b = (im[bottom + 2:bottom + 12, left:right + 1].max(axis=2) < 140)
    cols = _groups([j for j in range(out_b.shape[1]) if out_b[:, j].sum() >= 5], gap=2)
    if len(rows) != N_TICK_Y or len(cols) != N_TICK_X:
        die("目盛りの数が合わない（縦 %d（%d のはず）、横 %d（%d のはず））"
            % (len(rows), N_TICK_Y, len(cols), N_TICK_X))
    ry = np.array([float(np.mean(g)) for g in rows])          # 上から 3.0、2.5、...、0.0 V
    cx = np.array([float(np.mean(g)) for g in cols])          # 左から 0、50、...、250 mAh/g
    vy = np.linspace(V_TOP, V_BOT, N_TICK_Y)
    vx = np.linspace(0.0, X_MAX, N_TICK_X)
    py = np.polyfit(ry, vy, 1)
    px = np.polyfit(cx, vx, 1)
    res = max(float(np.max(np.abs(np.polyval(py, ry) - vy))),
              float(np.max(np.abs(np.polyval(px, cx) - vx)) / X_MAX * (V_TOP - V_BOT)))
    return (lambda c: float(np.polyval(px, c)), lambda r: float(np.polyval(py, r)), res)


def curve(mask, w, h, kind, to_x, to_v, tol_px=6):
    """列ごとにかたまりの真ん中を取り、曲線の向きに合わない点を落とす。"""
    out, last = [], None
    for j in range(w):
        idx = np.where(mask[:, j])[0]
        if len(idx) == 0:
            continue
        runs = _groups(list(idx), gap=3)
        cen = float(np.mean(max(runs, key=len)))       # いちばん太いかたまり
        if last is not None:
            ok = cen >= last - tol_px if kind == "discharge" else cen <= last + tol_px
            if not ok:
                continue
        out.append((to_x(j), to_v(cen)))
        last = cen if last is None else (max(last, cen) if kind == "discharge" else min(last, cen))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    if not os.path.exists(a.pdf):
        die("無い %s" % a.pdf)
    os.makedirs(a.out_dir, exist_ok=True)
    im = figure_image(a.pdf, PAGE)
    left, right, top, bottom = panel_box(im)
    box = im[top:bottom + 1, left:right + 1]
    h, w, _ = box.shape
    r, g, b = box[:, :, 0], box[:, :, 1], box[:, :, 2]
    sat = box.max(axis=2) - box.min(axis=2)
    black = (box.max(axis=2) < 130) & (sat < 45)
    red = (r > 110) & (r - g > 45) & (r - b > 45)
    for m in (black, red):
        m[:4, :] = m[-4:, :] = False
        m[:, :4] = m[:, -4:] = False
        for r0, r1, c0, c1 in (INSET, LEGEND):
            m[r0:min(r1, h), c0:min(c1, w)] = False
    # 目盛りの位置は枠の中の座標で測っているので、そのまま使う
    to_x, to_v, res = ticks(im, left, right, top, bottom)
    dis = curve(black, w, h, "discharge", to_x, to_v)
    cha = curve(red, w, h, "charge", to_x, to_v)
    if len(dis) < 80 or len(cha) < 80:
        die("読み取れた点が少ない（放電 %d、充電 %d）" % (len(dis), len(cha)))
    dmap = {round(q, 4): v for q, v in dis}
    cmap = {round(q, 4): v for q, v in cha}
    rows = [dict(capacity_mAh_g=q, charge_V=round(cmap[q], 4), discharge_V=round(dmap[q], 4),
                 mid_V=round(0.5 * (cmap[q] + dmap[q]), 4),
                 hysteresis_V=round(cmap[q] - dmap[q], 4))
            for q in sorted(set(dmap) & set(cmap))]
    if not rows:
        die("充電と放電の両方がある容量が無い")
    v_per_px = abs(to_v(1) - to_v(0))
    hys = [abs(x["hysteresis_V"]) for x in rows]
    log = ["extract_zhou2021_v1.py", "入力 %s（%d ページの絵）、パネル A（20 mA/g）" % (a.pdf, PAGE),
           "枠 左 %d、右 %d、上 %d、下 %d（幅 %d、高さ %d 画素）"
           % (left, right, top, bottom, right - left, bottom - top),
           "軸（目盛りから較正）  横 0 から %g mAh/g、縦 %g から %g V。"
           "1 画素 %.4f V、%.3f mAh/g。目盛りの当てはめの残り %.4f V"
           % (X_MAX, V_BOT, V_TOP, v_per_px, abs(to_x(1) - to_x(0)), res),
           "放電 %d 点（%.1f から %.1f mAh/g）、充電 %d 点（%.1f から %.1f mAh/g）"
           % (len(dis), dis[0][0], dis[-1][0], len(cha), cha[0][0], cha[-1][0]),
           "両方ある点 %d。開き 中央 %.3f V、最大 %.3f V"
           % (len(rows), float(np.median(hys)), max(hys)), ""]
    for frac in (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0):
        x = rows[min(int(frac * (len(rows) - 1)), len(rows) - 1)]
        log.append("  %6.1f mAh/g  放電 %.3f V  充電 %.3f V  中点 %.3f V  開き %+.3f V"
                   % (x["capacity_mAh_g"], x["discharge_V"], x["charge_V"], x["mid_V"],
                      x["hysteresis_V"]))
    n = 1
    while os.path.exists(os.path.join(a.out_dir, "zhou2021_fig2a_v1-%d.csv" % n)):
        n += 1
    base = os.path.join(a.out_dir, "zhou2021_fig2a_v1-%d" % n)
    with open(base + ".csv", "w", newline="") as f:
        wtr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wtr.writeheader()
        wtr.writerows(rows)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].imshow(box)
    inv_v = np.polyfit([to_v(0), to_v(h - 1)], [0, h - 1], 1)
    inv_x = np.polyfit([to_x(0), to_x(w - 1)], [0, w - 1], 1)
    ax[0].plot([np.polyval(inv_x, q) for q, _ in dis], [np.polyval(inv_v, v) for _, v in dis],
               "c-", lw=1)
    ax[0].plot([np.polyval(inv_x, q) for q, _ in cha], [np.polyval(inv_v, v) for _, v in cha],
               "b-", lw=1)
    ax[0].set_title("digitized on the figure")
    ax[1].plot([x["capacity_mAh_g"] for x in rows], [x["discharge_V"] for x in rows], "k-",
               label="discharge")
    ax[1].plot([x["capacity_mAh_g"] for x in rows], [x["charge_V"] for x in rows], "r-",
               label="charge")
    ax[1].plot([x["capacity_mAh_g"] for x in rows], [x["mid_V"] for x in rows], "g--",
               label="midpoint")
    ax[1].set_xlabel("Specific capacity [mAh/g]")
    ax[1].set_ylabel("Potential [V vs Al3+/Al]")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    png = os.path.join(a.out_dir, "fig_zhou2021_dig_v1-%d.png" % n)
    fig.savefig(png, dpi=150)
    log += ["保存 %s.csv" % base, "保存 %s" % png, "保存 %s.log" % base]
    open(base + ".log", "w").write("\n".join(log) + "\n")
    print("\n".join(log))


if __name__ == "__main__":
    main()
