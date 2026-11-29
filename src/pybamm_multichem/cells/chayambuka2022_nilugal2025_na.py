"""ナトリウムイオン電池 ハードカーボン | NaPF6 EC:PC | NVPF（Chayambuka ら 2022）に、
Nilugal と Ramadesigan 2025 の SEI の値を加えたもの。土台 pybamm_dfn。

出典
  [C] Chayambuka ら 2022（PyBaMM 同梱の Chayambuka2022）
  [N] Nilugal, Ramadesigan 2025（SEI の値、Table 2、3）
  値と、こちらで決めた点は na_sei_nilugal_v2 と同じである。
      電圧 2.0 から 4.15 V、1C は [C] 第 I 部の 8.3 A/m2 x 2.54 cm2 = 2.108 mA

論文の七つ組  E1 / S1 / N1 / F1 / G1 / T1 / X1
この組が値を持つ閉じ方  上に加えて、口 X の X0、口 N の N2（v3。正極の半電池。PyBaMM の対極の式は
                        Li 金属用で、交換電流密度は Xu2019 の Li 金属の値になる）
"""

import pybamm

from ..errors import Abort
from .base import PyBaMMParameterSet

SEI_VALUES = [
    ("SEI solvent diffusivity [m2.s-1]", 8.05e-23, "[N] Table 3（[Y] に合わせた値）"),
    ("Bulk solvent concentration [mol.m-3]", 7500.0, "[N] Table 2（計算値）"),
    ("SEI partial molar volume [m3.mol-1]", 5.72e-5, "[N] Table 2（計算値）"),
    ("SEI resistivity [Ohm.m]", 2e5, "[N] Table 2"),
    ("Initial SEI thickness [m]", 1e-9, "[N] 2.1 節（仮定）"),
    ("Ratio of lithium moles to SEI moles", 2.0, "[N] 式 (11)"),
    ("SEI growth activation energy [J.mol-1]", 0.0, "[N] に記載なし。25 度で回すので効かない"),
]
NEG_INIT = {"pybamm": None, "nilugal": 14520.0}
CURRENT_1C_A = {"nominal": None, "chayambuka": 8.3 * 2.54e-4}
VMAX = 4.15
VMIN = 2.0


class ChayambukaNilugalNa(PyBaMMParameterSet):
    NAME = "Chayambuka2022_Nilugal2025_NaIon"
    PUBLISHED_SPEC = {"elyte": "E1", "salt": "S1", "anode": "N1", "phases": "F1",
                      "geom": "G1", "thermo": "T1", "side": "X1", "temp": "K0"}
    PROVIDES = {"elyte": {"E1"}, "salt": {"S1"}, "anode": {"N1", "N2"}, "phases": {"F1"},
                "geom": {"G1"}, "thermo": {"T1"}, "side": {"X0", "X1"}, "temp": {"K0"}}
    REFERENCES = ("[C] Chayambuka ら 2022", "[N] Nilugal, Ramadesigan 2025")
    MODEL_CLASS = "DFN"

    def __init__(self, neg_init="pybamm", current="chayambuka"):
        if neg_init not in NEG_INIT:
            raise Abort("neg_init は %s のどれか（%r）" % ("、".join(NEG_INIT), neg_init))
        if current not in CURRENT_1C_A:
            raise Abort("current は %s のどれか（%r）" % ("、".join(CURRENT_1C_A), current))
        self.neg_init, self.current = neg_init, current

    def parameter_values(self, with_sei=True, voltage_window=True):
        """with_sei        [N] の SEI の値を足す（口 X が X0 なら使われない）
        voltage_window  電圧の範囲を 2.0 から 4.15 V にする（na_sei_nilugal_v2）。
                        False ならパラメータ集の範囲のまま（cell_compare_v2）
        1C の電流は [C] 第 I 部の 2.108 mA（current = chayambuka のとき）を公称容量に入れる（v3）。
        """
        p = pybamm.ParameterValues("Chayambuka2022")
        if with_sei:
            for name, value, _ in SEI_VALUES:
                if name in p.keys():
                    raise Abort("Chayambuka2022 に %r が既にある。上書きの判断が要る" % name)
                p.update({name: value}, check_already_exists=False)
        key = "Initial concentration in negative electrode [mol.m-3]"
        if key not in p.keys():
            raise Abort("Chayambuka2022 に %r が無い" % key)
        if NEG_INIT[self.neg_init] is not None:
            p.update({key: NEG_INIT[self.neg_init]})
        if voltage_window:
            p.update({"Upper voltage cut-off [V]": VMAX, "Lower voltage cut-off [V]": VMIN})
        return p

    def nominal_1c_values(self):
        """cell_compare_v2 と同じく、1C を公称容量として入れる値（current = chayambuka のとき）。"""
        amp = CURRENT_1C_A[self.current]
        if amp is None:
            raise Abort("current = nominal のときは公称容量を替えない")
        return {"Nominal cell capacity [A.h]": amp, "Current function [A]": amp}

    def cycle(self, cv_cutoff, rest_min=0.0):
        """1 サイクルの手順（na_sei_nilugal_v2.build_cycle と同じ）。"""
        amp = CURRENT_1C_A[self.current]
        rate = "1C" if amp is None else "%.6g A" % amp
        steps = ["Discharge at %s until %g V" % (rate, VMIN)]
        if rest_min > 0:
            steps.append("Rest for %g minutes" % rest_min)
        steps.append("Charge at %s until %g V" % (rate, VMAX))
        if cv_cutoff.endswith("h"):
            steps.append("Hold at %g V for %s hours" % (VMAX, cv_cutoff[:-1]))
        elif cv_cutoff != "none":
            if amp is not None and cv_cutoff.startswith("C/"):
                steps.append("Hold at %g V until %.6g A" % (VMAX, amp / float(cv_cutoff[2:])))
            else:
                steps.append("Hold at %g V until %s" % (VMAX, cv_cutoff))
        if rest_min > 0:
            steps.append("Rest for %g minutes" % rest_min)
        return tuple(steps), 0
