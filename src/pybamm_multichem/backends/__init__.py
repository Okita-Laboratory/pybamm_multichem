"""計算の土台。七つ組の閉じ方を、どの土台が書いているかは各モジュールの SUPPORTS にある。"""

from . import core, pybamm_dfn, thinfilm

BACKENDS = {core.NAME: core, thinfilm.NAME: thinfilm, pybamm_dfn.NAME: pybamm_dfn}


def supports_table():
    """{土台の名前: {口: 閉じ方の集合}}"""
    return {k: dict(v.SUPPORTS) for k, v in BACKENDS.items()}
