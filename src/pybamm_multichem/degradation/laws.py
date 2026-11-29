"""口 X の劣化の式（1 サイクルごとの式）。連続体の計算とは別に、式だけを置く。

M1  活物質の席の減り（ptma_fade_v2、dualion_fade_v11）
        c_max(N) = c_max (1 - k)^N
L1、L2  接触率の減り（lco_fade_v2、ssb_tianqi_fade_v1）
        gamma(N) = (1 - f)^N
        L1  f = k dx^n
        L2  f = k dx^n + k_pt max(0, x_pt - x_min)^m、x_min = 1 - dx
        dx は 1 サイクルで抜ける Li の割合。Jang ら 2003 の図 2 の容量に比例するとし、
        dx(V) = DX_44 Q(V) / Q(4.4 V)、DX_44 = 170 / 274
R1  電解液の陰イオンの消費（alion_fade_v2）
        1 サイクルで失う量  dn = (1 - CE) Q mass 3.6 / F
        残り n = f n_res が尽きるまでのサイクル数を、容量 Q(f) の変化を入れて足し上げる
H1、H2  混ぜた正極の活物質の割合（ssb_composite_v3）
        e_N = beta_iso c_max dsto_N、G_N = 2 mu_SE e_N^2 R
        H1  m_{N+1} = m_N (1 - k (G_N / G_c)^n)
        H2  H1 に k_gb dfaniso_N^(2n) を足す（多結晶だけ）
"""

import csv

import numpy as np

from ..constants import F

from ..errors import Abort
from ..cells.base import data_path, require_file

DX_44 = 170.0 / 274.0      # 4.4 V で抜ける Li の割合（[J] の 170 mAh/g / 274 mAh/g）
N_EXP = 1.1                # H1 と同じ指数（LiCoO2 の Paris 則の指数 2.2 の半分）


# ---- M1 ------------------------------------------------------------------
def m1_factor(k, N):
    if not 0 <= k < 1:
        raise Abort("M1 の k は 0 以上 1 未満（%r）" % k)
    return (1.0 - k) ** N


# ---- D1 ------------------------------------------------------------------
def d1_factor(a, k, N):
    """溶け出しの残り。c_max(N) = c_max [(1-a) + a exp(-k N)]。

    有限の量の電解液に、溶解度まで溶け出す形である。活物質の質量を m、電解液の体積を V、
    溶解度を c_sat とすると、溶けていく速さは「まだ溶かせる分」に比例する。

        dm/dN = -k_0 (c_sat V - (m_0 - m))

    a = c_sat V / m_0（溶けきる割合）と置くと、m(N)/m_0 = (1-a) + a exp(-k N) になる。
    a = 1 なら全部溶ける。a = 0 なら溶けない（重合体はこちら）。
    """
    if not 0 <= a <= 1:
        raise Abort("D1 の a は 0 以上 1 以下（%r）" % a)
    if k < 0:
        raise Abort("D1 の k は 0 以上（%r）" % k)
    out = (1.0 - a) + a * np.exp(-k * np.asarray(N, dtype=float))
    return float(out) if np.ndim(out) == 0 else out


def fit_d1(cycles, capacities):
    """測った容量の並びから (a, k, 1 周目の容量) を当てはめる（最小二乗）。

    1 周目の容量を Q1 とし、Q(N) = Q1 [(1-a) + a exp(-k (N-1))] に合わせる。
    a は細かく刻んで走らせ、k は対数を取った一次の当てはめで出す。
    """
    N = np.asarray(cycles, dtype=float)
    Q = np.asarray(capacities, dtype=float)
    if N.size < 3 or Q.size != N.size:
        raise Abort("D1 の当てはめには 3 点以上の (サイクル, 容量) が要る")
    q1 = float(Q[np.argmin(N)])
    best = None
    for a in np.linspace(0.05, 1.0, 191):
        y = Q / q1 - (1.0 - a)
        ok = y > 1e-6
        if ok.sum() < 3:
            continue
        k = -np.polyfit(N[ok] - N.min(), np.log(y[ok] / a), 1)[0]
        if k <= 0:
            continue
        pred = q1 * ((1.0 - a) + a * np.exp(-k * (N - N.min())))
        rms = float(np.sqrt(np.mean((pred - Q) ** 2)))
        if best is None or rms < best[0]:
            best = (rms, float(a), float(k))
    if best is None:
        raise Abort("D1 の当てはめができない（容量の並びが合わない）")
    return best[1], best[2], q1, best[0]


# ---- L1、L2 ----------------------------------------------------------------
def contact_gamma(f, N):
    """f は 1 サイクルあたりの減り（割合。%ではない）。"""
    if not 0 <= f < 1:
        raise Abort("接触率の減り f は 0 以上 1 未満の割合（%r）" % f)
    return (1.0 - f) ** N


def read_jang(fade_csv=None, bands_csv=None):
    """[J] 図 5 の減り [%/サイクル] と、図 2 の帯の始めの容量 [uAh]。"""
    fade_csv = fade_csv or data_path("jang2003_fig5_fade_v1-1.csv")
    bands_csv = bands_csv or data_path("jang2003_fig2_bands_v1-1.csv")
    require_file(fade_csv, "[J] 図 5 の読み取り")
    require_file(bands_csv, "[J] 図 2 の読み取り")
    fade = [(float(r["cutoff_V"]), float(r["fade_pct_per_cycle"]))
            for r in csv.DictReader(open(fade_csv))]
    cap = {}
    for r in csv.DictReader(open(bands_csv)):
        v = float(r["cutoff_V"])
        if v not in cap:                    # 最後にもう一度 4.2 V に戻した帯は使わない
            cap[v] = float(r["cap_start_uAh"])
    if 4.4 not in cap:
        raise Abort("[J] 図 2 に 4.4 V の帯が無い")
    V = np.array([f[0] for f in fade])
    Fm = np.array([f[1] for f in fade])
    missing = [v for v in V if v not in cap]
    if missing:
        raise Abort("[J] 図 2 に無い電圧がある: %s" % missing)
    Q = np.array([cap[v] for v in V])
    return V, Fm, Q, cap[4.4]


def fit_lco(calib=4.2, calib_pt=4.5, n=N_EXP, m=None, x_pt=None,
            fade_csv=None, bands_csv=None):
    """L1 と L2 の係数を [J] の 1 点（L1）と 2 点（L2）で決める（lco_fade_v2 と同じ）。

    戻り値は辞書。f は %/サイクル（[J] 図 5 と同じ単位）。
    """
    V, Fm, Q, q44 = read_jang(fade_csv, bands_csv)
    m = 2 * n if m is None else m
    x_pt = (1.0 - DX_44) if x_pt is None else x_pt
    dx = DX_44 * Q / q44
    xmin = 1.0 - dx
    i_c = int(np.argmin(np.abs(V - calib)))
    k = Fm[i_c] / dx[i_c] ** n
    L1 = k * dx ** n
    i_p = int(np.argmin(np.abs(V - calib_pt)))
    d_pt = np.maximum(0.0, x_pt - xmin)
    if d_pt[i_p] <= 0:
        raise Abort("相転移の項を合わせる点 %g V が境目より下にある" % calib_pt)
    k_pt = (Fm[i_p] - L1[i_p]) / d_pt[i_p] ** m
    L2 = L1 + k_pt * d_pt ** m
    return dict(V=V, measured=Fm, cap=Q, dx=dx, x_min=xmin, L1=L1, L2=L2,
                k=k, k_pt=k_pt, n=n, m=m, x_pt=x_pt, calib=V[i_c], calib_pt=V[i_p])


def lco_fade_pct(law, cutoff_V, fit):
    """L1 か L2 の、充電の上限電圧 cutoff_V での減り [%/サイクル]。表の電圧だけ受け付ける。"""
    if law not in ("L1", "L2"):
        raise Abort("law は L1 か L2（%r）" % law)
    i = np.where(np.abs(fit["V"] - cutoff_V) < 1e-9)[0]
    if len(i) != 1:
        raise Abort("上限電圧 %g V は [J] の表に無い（%s）"
                    % (cutoff_V, ", ".join("%g" % v for v in fit["V"])))
    return float(fit[law][i[0]])


# ---- H1、H2 ----------------------------------------------------------------
def dfaniso_of(lat, x_lo, x_hi):
    """x の範囲 [x_lo, x_hi] の中での f = eps_c - eps_a の最大 - 最小（13 点を直線でつなぐ）。"""
    xs, fs = lat
    pts = [x_lo, x_hi] + [v for v in xs if x_lo < v < x_hi]
    vals = np.interp(pts, xs, fs)
    return float(vals.max() - vals.min())


def composite_loss(law, cam, dsto, x_lo, x_hi, R, mu, C, lat, k, k_gb, n, gc_factor=1.0):
    """1 サイクルの活物質の損失（割合）と内訳。ssb_composite_v3.run_cycles と同じ式。

    gc_factor は被覆による界面の破壊エネルギーの倍率（口 X が H3 のとき 1 より大きい）。
    被覆は界面のはがれを起こりにくくするので、Gc を g_c 倍すると損失は g_c^-n 倍になる。
    """
    strain = C["beta_iso"] * C["c_max"] * dsto
    G = 2.0 * mu * strain ** 2 * R
    dfa = dfaniso_of(lat, x_lo, x_hi) if lat is not None else float("nan")
    loss_int = loss_gb = 0.0
    if law in ("H1", "H2", "H3"):
        loss_int = k * (G / (C["Gc_int"] * gc_factor)) ** n
    if law == "H2" and cam == "pc":
        loss_gb = k_gb * dfa ** (2.0 * n)
    return dict(strain=strain, G=G, dfaniso=dfa, loss_int=loss_int, loss_gb=loss_gb,
                loss=loss_int + loss_gb)


# ---- R1（電解液の陰イオンの消費） -----------------------------------------
def anion_loss_per_cycle(ce, capacity_mAh_g, mass_g):
    """1 サイクルで電解液から失われる陰イオンの量 [mol]。

    1 サイクルに流れた電荷のうち、クーロン効率の足りない分 (1 - ce) が戻らない反応に使われ、
    電子 1 個につき陰イオンが 1 個失われるとする（alion_fade_v2 の仮説 A1）。
    capacity_mAh_g は正極の活物質の重さあたりの容量、mass_g はその重さである。
    """
    if not 0 < ce < 1:
        raise Abort("クーロン効率は 0 と 1 の間（%r）" % ce)
    return (1.0 - ce) * capacity_mAh_g * mass_g * 3.6 / F


def reservoir_cycles(fractions, capacities, mass_g, ce, n_res):
    """残っている割合ごとの容量から、そこへ至るまでのサイクル数を出す。

    陰イオンの残り n = f n_res が 1 サイクルあたり dn(f) = (1-ce) Q(f) mass 3.6 / F ずつ減るので、
        dN = - n_res df / dn(f)
    である。f の並び（1 から下げる）と、そのときの容量 Q(f) から、台形で足し上げる。
    容量が減れば 1 サイクルに失う量も減るので、使い切るまでのサイクル数は、
    容量を一定とみなした数え方（alion_fade_v2）より長くなる。
    戻り値は fractions と同じ長さのサイクル数の並び（最初は 0）。
    """
    f = np.asarray(fractions, dtype=float)
    q = np.asarray(capacities, dtype=float)
    if f.shape != q.shape:
        raise Abort("割合と容量の数が違う（%d と %d）" % (f.size, q.size))
    if f.size < 2 or np.any(np.diff(f) >= 0):
        raise Abort("割合は 1 から下へ並べる")
    if np.any(q <= 0):
        raise Abort("容量が 0 以下の点がある。打ち切り電圧に届いていない")
    rate = np.array([anion_loss_per_cycle(ce, x, mass_g) for x in q])   # mol/サイクル
    out = [0.0]
    for i in range(1, f.size):
        df = f[i - 1] - f[i]
        out.append(out[-1] + n_res * df * 0.5 * (1.0 / rate[i - 1] + 1.0 / rate[i]))
    return np.array(out)
