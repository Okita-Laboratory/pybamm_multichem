"""パラメータの組（電池ごとの値と、口の閉じ方の中身）。

土台 core        InnocentiPTMA、AppiahAlGraphite
土台 thinfilm    TianQiThinFilmLCO
土台 pybamm_dfn  ConfortoCompositeSSB、ChayambukaNilugalNa、PyBaMMLithiumIon
"""

from .appiah2023_al_graphite import AppiahAlGraphite
from .chen2017_al_graphene import ChenAlGraphene
from .zhou2021_al_aq import ZhouAlAQ
from .shiratori2025_slime import ShiratoriSlime  # noqa: F401
from .bitenc2021_al_pq import BitencAlPQ  # noqa: F401
from .chayambuka2022_nilugal2025_na import ChayambukaNilugalNa  # noqa: F401
from .conforto2021_composite_ssb import ConfortoCompositeSSB  # noqa: F401
from .innocenti2023_ptma import InnocentiPTMA  # noqa: F401
from .pybamm_lib import PyBaMMLithiumIon  # noqa: F401
from .tianqi2017_thinfilm_lco import TianQiThinFilmLCO  # noqa: F401

ALL = [InnocentiPTMA, AppiahAlGraphite, TianQiThinFilmLCO, ConfortoCompositeSSB,
       ChayambukaNilugalNa, PyBaMMLithiumIon]
