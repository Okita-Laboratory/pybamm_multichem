"""土台 pybamm_dfn: PyBaMM の lithium_ion の模型（DFN、SPMe）をそのまま使う。

書いている閉じ方
    E1 / S1 / N1、N2（N2 は PyBaMM の半電池 {"working electrode": "positive"}）/
    F1 / G1 / T1 / X0、X1、X2、H1、H2（H1 と H2 は degradation が回す）/ K0、K1、K2（v2）

口 X と PyBaMM の設定の対応（sei_intervention_v8 と na_sei_nilugal_v2 から）
    X0  劣化の設定を入れない
    X1  {"SEI": "solvent-diffusion limited", "SEI film resistance": "distributed"}
    X2  X1 の形の SEI（成長則は選べる）+ "lithium plating" + "loss of active material"
    H1、H2  PyBaMM の劣化の設定は入れない。サイクルの間で正極の活物質の体積分率を
            変える（degradation/composite.py）
"""

import pybamm

from ..errors import Abort
from .base import check_supported

NAME = "pybamm_dfn"
SUPPORTS = {
    "elyte": {"E1"},
    "salt": {"S1"},
    "anode": {"N1", "N2"},
    "phases": {"F1"},
    "geom": {"G1"},
    "thermo": {"T1"},
    "side": {"X0", "X1", "X2", "H1", "H2", "H3"},
    "temp": {"K0", "K1", "K2"},
}

# 口 K と PyBaMM の設定の対応（v2）
#   K0、K1  PyBaMM の既定（等温）。K1 の温度はパラメータの組が周囲と初期の温度に入れる
#   K2      {"thermal": "lumped"}（電池全体を一つの温度で表す熱の式）
THERMAL_OPTION = {"K0": None, "K1": None, "K2": "lumped"}

SEI_MODELS = {
    "solvent": "solvent-diffusion limited",
    "reaction": "reaction limited",
    "electron": "electron-migration limited",
    "interstitial": "interstitial-diffusion limited",
}

MODEL_CLASSES = {"DFN": "DFN", "SPMe": "SPMe", "SPM": "SPM"}


def check(spec):
    check_supported(NAME, SUPPORTS, spec)


def model_options(spec, sei="solvent", plating="none", lam="none", cracking=False):
    """七つ組から PyBaMM の options を組む。X2 の中身（sei、plating、lam）は呼ぶ側が選ぶ。"""
    check(spec)
    opts = {}
    if spec["anode"] == "N2":
        opts["working electrode"] = "positive"
    if THERMAL_OPTION[spec["temp"]] is not None:
        opts["thermal"] = THERMAL_OPTION[spec["temp"]]
    side = spec["side"]
    if side in ("X0", "H1", "H2", "H3"):
        if (sei, plating, lam, cracking) != ("solvent", "none", "none", False):
            raise Abort("口 X が %s のとき、SEI、析出、活物質の損失の設定は渡さない" % side)
        return opts
    if spec["anode"] != "N1":
        raise Abort("口 X の %s は負極の SEI なので、負極が挿入の粒子（N1）のときだけ組める"
                    % side)
    if sei not in SEI_MODELS:
        raise Abort("SEI の成長則 %r は無い（%s）" % (sei, "、".join(sorted(SEI_MODELS))))
    if side == "X1":
        if sei != "solvent" or plating != "none" or lam != "none" or cracking:
            raise Abort("X1 は溶媒律速の SEI だけである。ほかの設定は X2 で渡す")
    opts["SEI"] = SEI_MODELS[sei]
    opts["SEI film resistance"] = "distributed"
    if side == "X2":
        if cracking:
            opts["SEI on cracks"] = "true"
            opts["particle mechanics"] = ("swelling and cracking", "none")
        if plating != "none":
            opts["lithium plating"] = plating
            opts["lithium plating porosity change"] = "true"
        if lam != "none":
            opts["loss of active material"] = lam
            if "stress" in lam and not cracking:
                opts["particle mechanics"] = ("swelling only", "swelling only")
    return opts


def make_model(spec, model_class="DFN", extra_options=None, **xopts):
    """extra_options は、七つ組では表せない PyBaMM の選択肢（接触抵抗など）。

    電池の組が MODEL_OPTIONS で持つ。七つ組が決める選択肢と重なるときは止める。
    """
    if model_class not in MODEL_CLASSES:
        raise Abort("PyBaMM の模型 %r は使えない（%s）" % (model_class, "、".join(MODEL_CLASSES)))
    opts = model_options(spec, **xopts)
    for k, v in (extra_options or {}).items():
        if k in opts:
            raise Abort("選択肢 %r は七つ組が決めるので、電池の組からは渡せない" % k)
        opts[k] = v
    cls = getattr(pybamm.lithium_ion, MODEL_CLASSES[model_class])
    return cls(opts) if opts else cls()
