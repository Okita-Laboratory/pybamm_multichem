"""リチウムイオン電池（PyBaMM 同梱のパラメータ集）。土台 pybamm_dfn。

出典
  OKane2022（LG M50、NMC811 | 黒鉛）と Mohtat2020 など、PyBaMM 同梱のパラメータ集。
  値と、こちらで決めた点は sei_intervention_v8 と同じである。
      1 サイクル  充電、（定電圧 C/20 まで）、休止 10 分、放電、休止 10 分
      電圧の範囲はパラメータ集の上限と下限

論文の七つ組  E1 / S1 / N1 / F1 / G1 / T1 / X2（v2 では 8 つ目の口 K を K0 として加えた）
この組が値を持つ閉じ方  口 N の N1 と N2（v3。N2 は正極の半電池で、対極は Li 金属）、
                        口 X の X0、X1、X2（パラメータ集が SEI の値を持つとき）、
                        口 K の K0、K1、K2（v2。温度依存はパラメータ集の式。OKane2022 では
                        電解質の伝導率と拡散係数、粒子の拡散係数、交換電流密度、割れの速さ、
                        SEI の成長がアレニウス則を持つ）
"""

import pybamm

from ..errors import Abort
from .base import PyBaMMParameterSet

EA_NAME = "SEI growth activation energy [J.mol-1]"
TEMP_NAMES = ("Ambient temperature [K]", "Initial temperature [K]")
# 口 K の K2（集中定数の熱の式）が使う値（v2）。
THERMAL_NAMES = ("Total heat transfer coefficient [W.m-2.K-1]", "Cell cooling surface area [m2]",
                 "Cell volume [m3]", "Negative electrode specific heat capacity [J.kg-1.K-1]",
                 "Positive electrode specific heat capacity [J.kg-1.K-1]",
                 "Separator specific heat capacity [J.kg-1.K-1]",
                 "Negative electrode density [kg.m-3]", "Positive electrode density [kg.m-3]",
                 "Separator density [kg.m-3]")


class PyBaMMLithiumIon(PyBaMMParameterSet):
    NAME = "PyBaMM_LithiumIon"
    PUBLISHED_SPEC = {"elyte": "E1", "salt": "S1", "anode": "N1", "phases": "F1",
                      "geom": "G1", "thermo": "T1", "side": "X2", "temp": "K0"}
    PROVIDES = {"elyte": {"E1"}, "salt": {"S1"}, "anode": {"N1", "N2"}, "phases": {"F1"},
                "geom": {"G1"}, "thermo": {"T1"}, "side": {"X0", "X1", "X2"},
                "temp": {"K0", "K1", "K2"}}
    REFERENCES = ("PyBaMM 同梱のパラメータ集（OKane2022、Mohtat2020 など）",)

    def __init__(self, parameter_set="OKane2022", model_class="DFN",
                 temperature_k=None, ea=None):
        if model_class not in ("DFN", "SPMe"):
            raise Abort("model_class は DFN か SPMe（%r）" % model_class)
        self.parameter_set = parameter_set
        self.MODEL_CLASS = model_class
        self.temperature_k, self.ea = temperature_k, ea
        self.NAME = "PyBaMM_LithiumIon_%s" % parameter_set

    def check(self, spec):
        """v2: 口 K と温度の指定が合っているかも確かめる。

        K0  温度を指定しない（パラメータ集の基準の温度のまま）
        K1  温度を指定する（等温）
        K2  温度を指定する（周囲の温度。電池の温度は熱の式で変わる）。
            パラメータ集が熱の式の値（THERMAL_NAMES）を持たなければ止める
        """
        super().check(spec)
        k = spec["temp"]
        if k == "K0" and self.temperature_k is not None:
            raise Abort("口 K が K0 のときは温度を指定しない（temperature_k=%r）。"
                        "温度を変えるなら K1 か K2" % self.temperature_k)
        if k in ("K1", "K2") and self.temperature_k is None:
            raise Abort("口 K が %s のときは temperature_k（周囲の温度 [K]）が要る" % k)
        if k == "K2":
            p = pybamm.ParameterValues(self.parameter_set)
            missing = [n for n in THERMAL_NAMES if n not in p.keys()]
            if missing:
                raise Abort("パラメータ集 %s に熱の式の値が無い: %s"
                            % (self.parameter_set, "、".join(missing)))

    def parameter_values(self):
        p = pybamm.ParameterValues(self.parameter_set)
        if self.temperature_k is not None:
            for k in TEMP_NAMES:
                if k not in p.keys():
                    raise Abort("パラメータ集 %s に %r が無い" % (self.parameter_set, k))
            p.update({k: self.temperature_k for k in TEMP_NAMES})
        if self.ea is not None:
            if EA_NAME not in p.keys():
                raise Abort("パラメータ集 %s に %r が無い" % (self.parameter_set, EA_NAME))
            p.update({EA_NAME: self.ea})
        return p

    def cycle(self, charge_rate, discharge_rate, cv):
        """1 サイクルの手順と、放電の段の番号（sei_intervention_v8.build_cycle と同じ）。"""
        p = self.parameter_values()
        for k in ("Lower voltage cut-off [V]", "Upper voltage cut-off [V]"):
            if k not in p.keys():
                raise Abort("パラメータ集に %r が無い" % k)
        vmin = float(p["Lower voltage cut-off [V]"])
        vmax = float(p["Upper voltage cut-off [V]"])
        steps = ["Charge at %gC until %.4g V" % (charge_rate, vmax)]
        if cv:
            steps.append("Hold at %.4g V until C/20" % vmax)
        steps.append("Rest for 10 minutes")
        discharge_index = len(steps)
        steps.append("Discharge at %gC until %.4g V" % (discharge_rate, vmin))
        steps.append("Rest for 10 minutes")
        return tuple(steps), discharge_index
