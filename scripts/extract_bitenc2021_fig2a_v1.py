#!/usr/bin/env python3
"""extract_bitenc2021_fig2a_v1.py -- [Bitenc 2021] の図 2(a)（重合体 pPQ の 500 サイクル）を読み取る。

[B] Bitenc ら、Energy Material Advances 2021, 9793209（CC BY 4.0）の 5 ページ。
図 1 と違い、図 2 のデータの部分は画素の絵として PDF に入っている（1683 x 584 画素、
左右の 2 枚組）。軸と目盛りの数字は線と文字なので、較正は目盛りの数字の位置から出し、
データは絵の中の濃い青の画素から取る。

読み取るもの  0.5C で 500 サイクル回したときのサイクルごとの放電容量（濃い青の丸）
              クーロン効率（薄い青の星）は読まない

1 サイクルあたりの減りは、fade_compare と同じ式 f = 1 - (Q_N1 / Q_N0)^(1/(N1 - N0)) で、
容量が最大になったサイクルから最後までについて出す（[B] の本文の「容量が落ち着いた後」と同じ区間）。
[B] の本文は「平均で 1 サイクルあたり 0.025 mAh/g の低下」「最大 168 mAh/g（180 サイクル目）」と
書いており、読み取りをこれと突き合わせる。

出力（上書きしない）
  <out-dir>/bitenc2021_fig2a_v1-<n>.csv    cycle, capacity_mAh_g
  <out-dir>/bitenc2021_fig2a_v1-<n>.log
  <out-dir>/fig_bitenc2021_fig2a_dig_v1-<n>.png   確かめの図

使い方
  python3 scripts/extract_bitenc2021_fig2a_v1.py --pdf bitenc2021.pdf --out-dir src/pybamm_multichem/data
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

PAGE = 5
PANEL_X_MAX = 290.0          # PDF の座標。これより左が (a)
CAP_Y_MAX = 150.0            # 画素の y。これより上の濃い青はクーロン効率の星の取りこぼし
NAVY_MIN_B = 90              # 濃い青の画素の条件
NAVY_MAX_R = 90
NAVY_MAX_G = 110


def die(msg):
    sys.exit("中止: " + msg)


def next_n(out_dir):
    n = 1
    while any(os.path.exists(os.path.join(out_dir, f % n)) for f in (
            "bitenc2021_fig2a_v1-%d.csv", "bitenc2021_fig2a_v1-%d.log")):
        n += 1
    return n


def spans(page):
    out = []
    for b in page.get_text("dict")["blocks"]:
        for line in b.get("lines", []):
            for s in line["spans"]:
                out.append((s["text"].strip(), s["bbox"]))
    return out


def calib(labels, values, axis, box):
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
    a, b = np.polyfit(pos, val, 1)
    resid = float(np.max(np.abs(np.array(val) - (a * np.array(pos) + b))))
    return (lambda p: a * np.asarray(p, dtype=float) + b), resid


def fade(n0, q0, n1, q1):
    return 100 * (1 - (q1 / q0) ** (1.0 / (n1 - n0)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    if not os.path.exists(a.pdf):
        die("無い %s" % a.pdf)
    os.makedirs(a.out_dir, exist_ok=True)
    doc = pymupdf.open(a.pdf)
    page = doc[PAGE - 1]
    lab = spans(page)
    cyc_of_x, r1 = calib(lab, [("0", 0.0), ("100", 100.0), ("200", 200.0), ("300", 300.0),
                               ("400", 400.0), ("500", 500.0)], 0, (90, 290, 228, 240))
    cap_of_y, r2 = calib(lab, [("250", 250.0), ("200", 200.0), ("150", 150.0),
                               ("100", 100.0), ("50", 50.0), ("0", 0.0)], 1, (75, 93, 70, 232))

    infos = [im for im in page.get_image_info(xrefs=True) if im["bbox"][1] < 240]
    if len(infos) != 1:
        die("図 2 の上の段の絵が %d 枚ある（1 枚であるはず）" % len(infos))
    info = infos[0]
    pix = pymupdf.Pixmap(doc, info["xref"])
    if pix.n < 3:
        die("絵が RGB ではない")
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, :3]
    img = img.astype(int)
    bx0, by0, bx1, by1 = info["bbox"]
    sx = (bx1 - bx0) / pix.width
    sy = (by1 - by0) / pix.height
    navy = ((img[:, :, 2] > NAVY_MIN_B) & (img[:, :, 0] < NAVY_MAX_R)
            & (img[:, :, 1] < NAVY_MAX_G) & (img[:, :, 2] - img[:, :, 0] > 50))
    xmax_px = int((PANEL_X_MAX - bx0) / sx)
    navy[:, xmax_px:] = False
    navy[:int(CAP_Y_MAX), :] = False
    cols = {}
    ys, xs = np.nonzero(navy)
    for x, y in zip(xs, ys):
        cols.setdefault(x, []).append(y)
    pts = []
    for x, yy in sorted(cols.items()):
        px = bx0 + (x + 0.5) * sx
        py = by0 + (float(np.mean(yy)) + 0.5) * sy
        pts.append((float(cyc_of_x(px)), float(cap_of_y(py))))
    pts = np.array(pts)
    rows = []
    for n in range(1, 501):
        sel = np.abs(pts[:, 0] - n) <= 0.5
        if sel.any():
            rows.append(dict(cycle=n, capacity_mAh_g=round(float(np.median(pts[sel, 1])), 2)))
    if len(rows) < 400:
        die("読み取れたサイクルが %d しかない" % len(rows))
    N = np.array([r["cycle"] for r in rows], dtype=float)
    Q = np.array([r["capacity_mAh_g"] for r in rows])
    ipk = int(np.argmax(Q))
    f_peak = fade(N[ipk], Q[ipk], N[-1], Q[-1])
    slope = np.polyfit(N[ipk:], Q[ipk:], 1)[0]
    i100 = int(np.argmin(np.abs(N - (N[-1] - 100))))
    f_last = fade(N[i100], Q[i100], N[-1], Q[-1])

    n = next_n(a.out_dir)
    base = os.path.join(a.out_dir, "bitenc2021_fig2a_v1-%d" % n)
    with open(base + ".csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["cycle", "capacity_mAh_g"])
        w.writeheader()
        w.writerows(rows)
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.plot(N, Q, ".", ms=2)
    ax.plot(N[ipk], Q[ipk], "o", mfc="none", color="tab:red")
    ax.set_xlabel("Cycle number")
    ax.set_ylabel("Discharge capacity [mAh/g]")
    ax.set_ylim(0, 250)
    fig.tight_layout()
    png = os.path.join(a.out_dir, "fig_bitenc2021_fig2a_dig_v1-%d.png" % n)
    fig.savefig(png, dpi=150)
    log = ["extract_bitenc2021_fig2a_v1.py  %s" % time.strftime("%Y-%m-%d %H:%M:%S"),
           "入力 %s（%d ページの図 2(a)、絵 %d x %d 画素）" % (a.pdf, PAGE, pix.width, pix.height),
           "軸の較正の残り  サイクル %.3f、容量 %.3f mAh/g" % (r1, r2),
           "読み取れたサイクル %d（1 から 500 のうち）" % len(rows), "",
           "  1 サイクル目       %.1f mAh/g（[B] 本文 24 mAh/g）" % Q[0],
           "  20 サイクル目      %.1f mAh/g（[B] 本文 116 mAh/g）" % Q[np.argmin(np.abs(N - 20))],
           "  最大               %.1f mAh/g、%d サイクル目（[B] 本文 168 mAh/g、180 サイクル目）"
           % (Q[ipk], N[ipk]),
           "  500 サイクル目     %.1f mAh/g" % Q[-1],
           "  最大の後の傾き     %.4f mAh/g/サイクル（[B] 本文 0.025 mAh/g/サイクルの低下）" % -slope,
           "",
           "1 サイクルあたりの減り（f = 1 - (Q1/Q0)^(1/(N1-N0))）",
           "  最大から最後まで      %.5f %%/サイクル" % f_peak,
           "  最後の 100 サイクル   %.5f %%/サイクル" % f_last,
           "", "保存 %s.csv" % base, "保存 %s" % png, "保存 %s.log" % base]
    open(base + ".log", "w").write("\n".join(log) + "\n")
    print("\n".join(log))


if __name__ == "__main__":
    main()
