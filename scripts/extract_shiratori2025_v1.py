#!/usr/bin/env python3
"""extract_shiratori2025_v1.py -- Shiratori ほか 2025（Advanced Materials 37, 2505649）の図 6a-1 を読み取る。

LiCoO2 正極 / 3D-SLISE（ホウ酸と水の準固体電解質）/ Li4Ti5O12 負極の電池の、
C レートを変えた充電と放電の曲線である（縦は電池の電圧、横は LTO の重さあたりの容量）。

この図は色で分かれているので、色ごとに 1 本の曲線として取れる。取れるのは次の 4 色である。
  橙、緑  いちばん右まで伸びる（0.5C）
  青      その次（1C）
  紫      さらに内側（3C か 5C）
黒（10C）は、枠の中の字（Cw = ~7wt% やレートの札）と同じ黒なので、この道具では取らない。

読み取りのしかた（決めたこと）
  (1) 10 ページ目の絵のうちいちばん大きいものを取り、パネル a-1 の枠を縦横の長い黒い線から決める。
  (2) この図の目盛りは枠の内側を向いているので、枠のすぐ内側で目盛りを探して較正する。
      横は 0 から 200 mAh/g の 11 本、縦は 1.4 から 3.0 V の 17 本である。
      縦の目盛りは曲線と重なって拾えないことがあるので、拾えた目盛りの間隔から較正する。
  (3) 充電と放電は、二つの枝を同時に追って分ける。離れている列から始め、右と左へ歩いて、
      列ごとに近い方の枝へ入れる。追う向きに条件を置かないので、端で垂直に落ちても外れない。

出力（上書きしない）
  <out-dir>/shiratori2025_fig6a_<色>_v1-<n>.csv  capacity_mAh_g, charge_V, discharge_V, mid_V, hysteresis_V
  <out-dir>/shiratori2025_fig6a_v1-<n>.log
  <out-dir>/fig_shiratori2025_dig_v1-<n>.png

使い方
  python3 scripts/extract_shiratori2025_v1.py --pdf shiratori2025.pdf --out-dir src/pybamm_multichem/data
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

PAGE = 10
REGION = (0.0, 0.26, 0.0, 0.55)
SIZE = (581, 341)                   # 枠のおよその大きさ（幅、高さ）
X_MAX, N_TICK_X = 200.0, 11         # 0、20、...、200 mAh/g
V_BOT, V_TOP, N_TICK_Y = 1.4, 3.0, 17   # 1.4、1.5、...、3.0 V
FIG_MIN_PIXELS = 500_000
COLORS = {
    "orange": lambda r, g, b: (r > 180) & (g > 80) & (g < 180) & (b < 90),
    "green": lambda r, g, b: (g > 110) & (r < 110) & (b < 110),
    "blue": lambda r, g, b: (b > 130) & (r < 110) & (g < 140),
    "purple": lambda r, g, b: (r > 90) & (r < 190) & (b > 130) & (g < 110),
}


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
        if pix.width * pix.height < FIG_MIN_PIXELS or pix.n < 3:
            continue
        if best is None or pix.width * pix.height > best.width * best.height:
            best = pix
    if best is None:
        die("%d ページに色のついた大きい絵が無い" % page_no)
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
    left = int(round(np.mean(cols[0])))
    right = int(round(np.mean(cols[-1])))
    top = int(round(np.mean(rows[0])))
    bottom = int(round(np.mean(rows[-1])))
    for got, want, name in ((right - left, SIZE[0], "横"), (bottom - top, SIZE[1], "縦")):
        if abs(got - want) > 0.15 * want:
            die("%s の枠が %d 画素で、見込みの %d と違う" % (name, got, want))
    return x0 + left, x0 + right, y0 + top, y0 + bottom


def calibrate(im, left, right, top, bottom):
    """枠の内側を向いた目盛りから、画素と値の対応を作る。"""
    inl = (im[top:bottom + 1, left + 3:left + 12].max(axis=2) < 140)
    ry = [float(np.mean(g)) for g in
          _groups([i for i in range(inl.shape[0]) if inl[i].sum() >= 5], gap=2)]
    inb = (im[bottom - 12:bottom - 3, left:right + 1].max(axis=2) < 140)
    cx = [float(np.mean(g)) for g in
          _groups([j for j in range(inb.shape[1]) if inb[:, j].sum() >= 5], gap=2)]
    if len(cx) != N_TICK_X:
        die("横の目盛りが %d 本で、%d 本のはずと違う" % (len(cx), N_TICK_X))
    px = np.polyfit(cx, np.linspace(0.0, X_MAX, N_TICK_X), 1)
    # 縦の目盛りは曲線と重なって拾えないことがある。先頭から等間隔に並んでいる分だけ使う。
    keep = [ry[0]]
    for v in ry[1:]:
        step = v - keep[-1]
        if abs(step - (keep[1] - keep[0] if len(keep) > 1 else step)) > 3:
            break
        keep.append(v)
    if len(keep) < 3:
        die("縦の目盛りが %d 本しか拾えない" % len(keep))
    dv = (V_TOP - V_BOT) / (N_TICK_Y - 1)
    py = np.polyfit(keep, [V_TOP - dv * i for i in range(len(keep))], 1)
    res = float(np.max(np.abs(np.polyval(px, cx) - np.linspace(0.0, X_MAX, N_TICK_X))))
    return (lambda c: float(np.polyval(px, c)), lambda r: float(np.polyval(py, r)),
            res, len(keep))


def split_branches(mask, w, min_sep=15.0):
    """色ごとの画素を、充電と放電に分ける。

    二つの枝を同時に追う。まず、二つのかたまりが min_sep 以上離れている列から始め、上を放電、
    下を充電とする（図の左側では放電が上にある）。そこから右へ、そして左へ歩き、列ごとに
    近い方の枝へ入れる。かたまりが一つしかない列は、近い方の枝だけに入れる。
    追う向きに条件を置かないので、曲線が垂直に近く落ちるところでも外れない。
    """
    cols = []
    for j in range(w):
        idx = np.where(mask[:, j])[0]
        cols.append([float(np.mean(r)) for r in _groups(list(idx), gap=3)] if len(idx) else [])
    start = None
    for j in range(int(0.05 * w), int(0.9 * w)):
        if len(cols[j]) >= 2 and max(cols[j]) - min(cols[j]) >= min_sep:
            start = j
            break
    if start is None:
        return {}, {}
    # 画素の行が小さい = 電圧が高い。同じ容量では充電の曲線が上、放電が下である。
    cha, dis = {start: min(cols[start])}, {start: max(cols[start])}
    for rng in (range(start + 1, w), range(start - 1, -1, -1)):
        d, c = dis[start], cha[start]
        for j in rng:
            cen = cols[j]
            if not cen:
                continue
            if len(cen) == 1:
                one = cen[0]
                if abs(one - d) <= abs(one - c):
                    dis[j] = d = one
                else:
                    cha[j] = c = one
                continue
            pick_d = min(cen, key=lambda v: abs(v - d))
            pick_c = min(cen, key=lambda v: abs(v - c))
            if pick_d == pick_c:                      # 同じかたまりに寄った（交わるところ）
                dis[j] = cha[j] = pick_d
                d = c = pick_d
            else:
                dis[j], cha[j] = pick_d, pick_c
                d, c = pick_d, pick_c
    return dis, cha


def monotone(d, kind, tol_px=3.0):
    """曲線の向きに合わない点を落とす。放電は電圧が下がる一方（行が増える一方）、充電は逆。

    色の画素が切れている列では、もう一方の枝を拾ってとげが出る。向きで落とすと消える。
    """
    out, last = {}, None
    for j in sorted(d):
        v = d[j]
        if last is None or (v >= last - tol_px if kind == "discharge" else v <= last + tol_px):
            out[j] = v
            last = v if last is None else (max(last, v) if kind == "discharge" else min(last, v))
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
    to_x, to_v, res, n_keep = calibrate(im, left, right, top, bottom)
    box = im[top:bottom + 1, left:right + 1]
    h, w, _ = box.shape
    r, g, b = box[:, :, 0], box[:, :, 1], box[:, :, 2]
    n = 1
    while os.path.exists(os.path.join(a.out_dir, "shiratori2025_fig6a_v1-%d.log" % n)):
        n += 1
    log = ["extract_shiratori2025_v1.py", "入力 %s（%d ページの絵）、パネル a-1" % (a.pdf, PAGE),
           "枠 左 %d、右 %d、上 %d、下 %d（幅 %d、高さ %d 画素）"
           % (left, right, top, bottom, right - left, bottom - top),
           "軸（枠の内側の目盛りから較正）  横 0 から %g mAh/g（%d 本）、縦 %g から %g V"
           "（%d 本のうち %d 本を使った）。横の当てはめの残り %.3f mAh/g"
           % (X_MAX, N_TICK_X, V_BOT, V_TOP, N_TICK_Y, n_keep, res), ""]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    ax[0].imshow(box)
    saved = []
    for name, fn in COLORS.items():
        m = fn(r, g, b).copy()
        m[:4, :] = m[-4:, :] = False
        m[:, :4] = m[:, -4:] = False
        if m.sum() < 500:
            log.append("  %-7s 画素が %d しかないので飛ばす" % (name, int(m.sum())))
            continue
        dis, cha = split_branches(m, w)
        n_raw = (len(dis), len(cha))
        both = sorted(set(dis) & set(cha))
        if len(both) < 50:
            log.append("  %-7s 充電と放電の両方がある列が %d しかないので飛ばす" % (name, len(both)))
            continue
        rows = [dict(capacity_mAh_g=round(to_x(j), 3), charge_V=round(to_v(cha[j]), 4),
                     discharge_V=round(to_v(dis[j]), 4),
                     mid_V=round(0.5 * (to_v(cha[j]) + to_v(dis[j])), 4),
                     hysteresis_V=round(to_v(cha[j]) - to_v(dis[j]), 4)) for j in both]
        path = os.path.join(a.out_dir, "shiratori2025_fig6a_%s_v1-%d.csv" % (name, n))
        with open(path, "w", newline="") as f:
            wtr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wtr.writeheader()
            wtr.writerows(rows)
        saved.append(path)
        hys = [abs(x["hysteresis_V"]) for x in rows]
        qmax = max(x["capacity_mAh_g"] for x in rows)
        plat = float(np.median([x["mid_V"] for x in rows]))
        log.append("  %-7s 点 %3d、容量 %.1f mAh/g まで、中点の中央 %.3f V、開き 中央 %.3f V"
                   "（拾った列 放電 %d、充電 %d）"
                   % (name, len(rows), qmax, plat, float(np.median(hys)), *n_raw))
        ax[0].plot([j for j in both], [dis[j] for j in both], "k-", lw=0.8)
        ax[0].plot([j for j in both], [cha[j] for j in both], "w-", lw=0.8)
        ax[1].plot([x["capacity_mAh_g"] for x in rows], [x["discharge_V"] for x in rows], "-",
                   label="%s discharge" % name)
        ax[1].plot([x["capacity_mAh_g"] for x in rows], [x["charge_V"] for x in rows], "--",
                   label="%s charge" % name)
    ax[0].set_title("digitized on the figure")
    ax[1].set_xlabel("Capacity [mAh/g, LTO basis]")
    ax[1].set_ylabel("Cell voltage [V]")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    png = os.path.join(a.out_dir, "fig_shiratori2025_dig_v1-%d.png" % n)
    fig.savefig(png, dpi=150)
    log += [""] + ["保存 %s" % p for p in saved] + ["保存 %s" % png]
    base = os.path.join(a.out_dir, "shiratori2025_fig6a_v1-%d.log" % n)
    open(base, "w").write("\n".join(log) + "\n")
    print("\n".join(log))


if __name__ == "__main__":
    main()
