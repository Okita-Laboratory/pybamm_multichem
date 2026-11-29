"""口 S の中身。電極反応ごとの化学量数 sigma_i だけを置く（cellcore_v2 から）。

電極の反応を酸化の向きに書き、放出する電子 1 個あたりに電解質へ出る化学種 i の
モル数を sigma_i とする（食われる場合は負）。

    多孔質の電極の中   R_i = a sigma_i j / F
    金属の電極の壁     N_i . n = sigma_i I / F
    負極の平衡電位     U_n = (RT/F) sum_i sigma_i ln(c_i / c_i,ref)

電荷の条件 sum_i z_i sigma_i = 1 は、どの反応でも成り立たなければならない。

新しい反応を加えるときは register_reaction を使う。電荷の条件を満たさなければ止まる。
"""

import pybamm

from .errors import Abort

CHARGE = {"cation": +1, "anion": -1,
          "AlCl4-": -1, "Al2Cl7-": -1, "EMI+": +1}

REACTIONS = {
    "Li_metal": ("Li -> Li+ + e-",
                 {"cation": 1.0, "anion": 0.0}),
    "Li_insert": ("Li(host) -> Li+ + e-",
                  {"cation": 1.0, "anion": 0.0}),
    "PTMA_anion": ("PTMA + A- -> PTMA+[A-] + e-",
                   {"cation": 0.0, "anion": -1.0}),
    "Al_metal": ("Al + 7 AlCl4- -> 4 Al2Cl7- + 3 e-",
                 {"AlCl4-": -7.0 / 3.0, "Al2Cl7-": 4.0 / 3.0, "EMI+": 0.0}),
    "graphite_anion": ("Cn + AlCl4- -> Cn[AlCl4] + e-",
                       {"AlCl4-": -1.0, "Al2Cl7-": 0.0, "EMI+": 0.0}),
    # 有機正極への Al3+ の挿入（[Zhou 2021] の AQ）。酸化の向き（充電）で書くと、
    # 蓄えていた Al が電解液へ出ていく。電解液で起きることは Al 金属の溶解と同じなので、
    # 化学量数は Al_metal と同じである。電解液の組成は正味で変わらない（揺り椅子）。
    "AQ_Al_insert": ("Al[AQ] + 7 AlCl4- -> AQ + 4 Al2Cl7- + 3 e-",
                     {"AlCl4-": -7.0 / 3.0, "Al2Cl7-": 4.0 / 3.0, "EMI+": 0.0}),
    # 有機正極への AlCl2+ の挿入（[Bitenc 2021] の PQ）。入るのは Al3+ でも AlCl4- でもなく、
    # 塩素を一つだけ連れた二価の陽イオン AlCl2+ である（XPS、SEM-EDS、27Al NMR）。
    # 還元の向き（放電）  PQ + 2 e- + 3 Al2Cl7- -> PQ(AlCl) + 5 AlCl4-
    # 酸化の向き（充電。こちらの向きで化学量数を置く）
    #                    PQ(AlCl) + 5 AlCl4- -> PQ + 3 Al2Cl7- + 2 e-
    # 負極（Al 金属）と化学量数が打ち消し合わないので、放電のたびに電解液の Al2Cl7- が
    # 減って AlCl4- が増える（電子 1 個あたり 1/6 モルずつ）。揺り椅子ではない。
    "PQ_AlCl_insert": ("PQ(AlCl) + 5 AlCl4- -> PQ + 3 Al2Cl7- + 2 e-",
                       {"AlCl4-": -5.0 / 2.0, "Al2Cl7-": 3.0 / 2.0, "EMI+": 0.0}),
}


def register_charge(species, z):
    """化学種の電荷を足す。既にあって値が違えば止める。"""
    if species in CHARGE and CHARGE[species] != z:
        raise Abort("化学種 %s の電荷は既に %r である（%r を頼まれた）"
                    % (species, CHARGE[species], z))
    CHARGE[species] = z


def register_reaction(key, text, sigma):
    """反応を足す。電荷の条件を満たさなければ止める。既にある名前は上書きしない。"""
    if key in REACTIONS:
        raise Abort("反応 %s は既にある。上書きしない" % key)
    REACTIONS[key] = (text, dict(sigma))
    try:
        q = charge_made(key)
    except Abort:
        del REACTIONS[key]
        raise
    if abs(q - 1.0) > 1e-12:
        del REACTIONS[key]
        raise Abort("反応 %s の電荷が合わない（電子 1 個あたり %r）" % (key, q))


def charge_made(rx_key):
    """電子 1 個あたりに電解質で増える正味の電荷。1 でなければならない。"""
    if rx_key not in REACTIONS:
        raise Abort("反応 %s は登録されていない" % rx_key)
    _name, sig = REACTIONS[rx_key]
    bad = [k for k in sig if k not in CHARGE]
    if bad:
        raise Abort("化学種の電荷が分からない: %s" % "、".join(bad))
    return sum(CHARGE[k] * v for k, v in sig.items())


def sigma_plus(rx_key):
    _name, sig = REACTIONS[rx_key]
    if set(sig) != {"cation", "anion"}:
        raise Abort("反応 %s は二成分ではない（化学種 %s）"
                    % (rx_key, "、".join(sorted(sig))))
    return sig["cation"]


def salt_slot_of(rx_key):
    """反応の化学量数から、口 S の閉じ方を決める。表から引かない。"""
    _name, sig = REACTIONS[rx_key]
    if set(sig) != {"cation", "anion"}:
        return "S3"
    sp = sig["cation"]
    if sp == 1.0:
        return "S1"
    if sp == 0.0:
        return "S2"
    raise Abort("sigma_+ が %r である。S1 か S2 に寄せない" % sp)


def check_reaction(rx_key):
    q = charge_made(rx_key)
    if abs(q - 1.0) > 1e-12:
        raise Abort("反応 %s の電荷が合わない（%r）" % (rx_key, q))


def nernst_neg_from_sigma(rx_neg, extra, F_RT):
    """負極の平衡電位を、同じ化学量数の並びから組む（cellcore_v2 と同じ式）。

        U_n = (RT/F) sum_i sigma_i ln(c_i / c_i,ref)
    """
    _name, sig = REACTIONS[rx_neg]
    if "wall_conc" not in extra or "ref_conc" not in extra:
        raise Abort("この電解質の閉じ方は、壁の濃度と基準濃度を出していない。"
                    "Nernst の項を組めない。代わりに 0 を置くことはしない")
    wc, rc = extra["wall_conc"], extra["ref_conc"]
    term = None
    for name, s_i in sorted(sig.items()):
        if s_i == 0.0:
            continue
        if name not in wc or name not in rc:
            raise Abort("化学種 %s の壁の濃度か基準濃度が無い" % name)
        t = s_i * pybamm.log(wc[name] / rc[name])
        term = t if term is None else term + t
    if term is None:
        return pybamm.Scalar(0)
    return term / F_RT
