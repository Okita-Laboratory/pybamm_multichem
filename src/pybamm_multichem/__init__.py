"""pybamm_multichem: 保存則の核と差し替えの口（v1 は七つ、v2 で温度の口 K を加えて八つ）で、
多様な電池の放電と劣化を計算する。

    import pybamm_multichem as pm
    ps = pm.cells.TianQiThinFilmLCO()
    cell = pm.Cell(ps.PUBLISHED_SPEC, ps)
    res = cell.discharge(c_rate=1, gamma=0.8)

口の一覧は pm.slots.SLOTS、土台ごとに書いている閉じ方は pm.backends.supports_table()、
劣化の式を連続体に入れて回す入口は pm.degradation.run_fade にある。
"""

__version__ = "34.0.0"

# 数を出す PyBaMM の版（v4）。版が違うと、同じコードでも数が変わる（ナトリウムの 5C の残りが
# 26.6.2 で 57 %、26.10.1.1 で 28 %）。論文の数は 26.6.2 で出しているので、この版に固定する。
PYBAMM_VERSION = "26.6.2"

from . import backends, cells, closures, compare, degradation, reactions, slots  # noqa: F401,E402
from .cell import Cell, Result  # noqa: F401,E402
from .errors import Abort  # noqa: F401,E402
