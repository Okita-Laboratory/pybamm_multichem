"""七つの口（slot）と、その閉じ方の一覧。

電池は、口ごとの選択の組（七つ組）として書く。

    spec = {"elyte": "E1", "salt": "S2", "anode": "N2", "phases": "F1",
            "geom": "G1", "thermo": "T1", "side": "X0", "temp": "K0"}

口の一覧と閉じ方の名前は model_slots_v1.py の SLOTS を写したものである。
口 X（副反応と劣化）だけは、論文の劣化の式（M1、L1、L2、H1、H2）を閉じ方として加えた。
model_slots_v1 の X3（連続体を使わず劣化の式だけ）は、劣化の式を連続体に入れられる
ようになったので、ここでは置かない。

一覧にあっても、どの計算の土台（backend）も書いていない閉じ方がある（T2、T3 など）。
その閉じ方を頼まれたら止まる。
"""

from .errors import Abort

# 口 id -> (日本語の名前、英語の名前、{閉じ方 id: (日本語、英語、説明)})
SLOTS = [
    ("elyte", "電解質の閉じ方", "electrolyte closure", {
        "E1": ("二成分の濃厚溶液", "binary concentrated",
               "Newman の濃厚溶液の理論。塩の濃度 1 つと電位 1 つ"),
        "E2": ("多成分の希薄溶液", "multi-species dilute",
               "Nernst-Planck を化学種ごとに立て、電気的中性で閉じる"),
        "E3": ("単一イオンの導体", "single-ion conductor",
               "動くのは陽イオンだけ。濃度の勾配が立たず、直列の抵抗になる"),
    }),
    ("salt", "塩の収支", "salt balance", {
        "S1": ("揺り椅子", "rocking chair", "sigma_+ = 1"),
        "S2": ("陰イオンの挿入", "anion insertion", "sigma_+ = 0"),
        "S3": ("化学量数ごとの湧き出し", "stoichiometric source",
               "化学種ごとの sigma_i の並び"),
    }),
    ("anode", "負極の閉じ方", "negative electrode", {
        "N1": ("挿入の粒子", "insertion particle", "負極も多孔質の電極"),
        "N2": ("金属（境界条件）", "metal, boundary condition",
               "平らな金属。場が消え、境界条件 1 本になる"),
    }),
    ("phases", "固相の相の数", "solid phases", {
        "F1": ("一相", "one phase", "固相を一つの連続体として扱う"),
        "F2": ("二相", "two phases", "繋がっている相と繋がりにくい相に分ける"),
    }),
    ("geom", "粒子の形", "particle geometry", {
        "G1": ("球", "sphere", "球座標の拡散"),
        "G2": ("平板", "plate", "直交座標の拡散。平らな薄膜"),
    }),
    ("thermo", "粒子の熱力学", "particle thermodynamics", {
        "T1": ("固溶体と開回路電位", "solid solution + U(sto)", "表の内挿"),
        "T2": ("相場", "phase field", "Cahn-Hilliard。どの土台もまだ書いていない"),
        "T3": ("独立な挿入反応の和", "MSMR", "どの土台もまだ書いていない"),
    }),
    ("side", "副反応と劣化", "side reaction and degradation", {
        "X0": ("無し", "none", "副反応も劣化も入れない"),
        "X1": ("溶媒律速の SEI", "solvent-diffusion limited SEI",
               "PyBaMM の SEI（溶媒拡散律速）"),
        "X2": ("SEI + 析出 + 応力による活物質の損失", "SEI + plating + LAM",
               "PyBaMM の SEI、lithium plating、loss of active material"),
        "M1": ("活物質の席の減り", "loss of active sites",
               "c_max(N) = c_max (1 - k)^N"),
        "L1": ("接触率の減り（抜ける深さ）", "contact loss, depth",
               "gamma(N) = (1 - f)^N、f = k dx^n"),
        "L2": ("接触率の減り（抜ける深さ + 相転移）", "contact loss, depth + transition",
               "f = k dx^n + k_pt max(0, x_pt - x_min)^m"),
        "H1": ("混ぜた正極の界面のはがれ", "interfacial debonding",
               "m_{N+1} = m_N (1 - k (G_N/G_c)^n)"),
        "H2": ("界面のはがれ + 粒界の割れ", "debonding + grain-boundary cracking",
               "H1 に k_gb dfaniso_N^(2n) を足す（多結晶だけ）"),
        "H3": ("界面のはがれ（被覆つき）", "interfacial debonding with a coating",
               "H1 の界面の破壊エネルギーを被覆の倍率 g_c 倍にする。単結晶だけ"),
        "D1": ("正極の溶け出し（溶解度まで）", "cathode dissolution up to saturation",
               "c_max(N) = c_max [(1-a) + a exp(-k N)]。a は電解液に溶けきる割合"),
        "R1": ("電解液の陰イオンの消費", "electrolyte anion consumption",
               "1 サイクルに (1-CE) Q/F モルの陰イオンが戻らない反応で失われ、"
               "電解液の濃度がその分だけ下がる"),
    }),
    # v2: 温度の口。口 X の H1、H2 と名前が重ならないよう K とする。
    ("temp", "温度", "temperature", {
        "K0": ("等温（基準の温度）", "isothermal at the reference temperature",
               "パラメータの組の基準の温度のまま。温度を指定しない"),
        "K1": ("等温（指定した温度）", "isothermal at a given temperature",
               "周囲と初期の温度を指定し，計算の間は一定。温度依存はパラメータの組の式（アレニウス則）"),
        "K2": ("集中定数の熱", "lumped thermal",
               "電池全体を一つの温度で表す熱の式。自己発熱と周囲への放熱で温度が変わる"),
    }),
]

SLOT_ORDER = [s[0] for s in SLOTS]
SLOT_IMPL = {s[0]: s[3] for s in SLOTS}
SLOT_JA = {s[0]: s[1] for s in SLOTS}
SLOT_EN = {s[0]: s[2] for s in SLOTS}


def check_spec(spec, where=""):
    """七つ組の形を確かめる。口が欠けている、知らない口や閉じ方がある、なら止める。"""
    if not isinstance(spec, dict):
        raise Abort("七つ組は辞書で渡す（%r）%s" % (type(spec).__name__, where))
    for slot in SLOT_ORDER:
        if slot not in spec:
            raise Abort("口 %s（%s）の選択が無い%s" % (slot, SLOT_JA[slot], where))
        if spec[slot] not in SLOT_IMPL[slot]:
            raise Abort("口 %s の %r は一覧に無い閉じ方である（あるのは %s）%s"
                        % (slot, spec[slot], "、".join(sorted(SLOT_IMPL[slot])), where))
    extra = [k for k in spec if k not in SLOT_ORDER]
    if extra:
        raise Abort("知らない口がある: %s%s" % ("、".join(extra), where))


def describe(spec):
    """七つ組を一行の文字列にする（ログ用）。"""
    check_spec(spec)
    return " ".join("%s=%s(%s)" % (s, spec[s], SLOT_IMPL[s][spec[s]][0])
                    for s in SLOT_ORDER)
