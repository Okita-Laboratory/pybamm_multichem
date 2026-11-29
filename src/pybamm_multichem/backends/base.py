"""計算の土台（backend）の共通部分。

土台は、口ごとに自分が書いている閉じ方を SUPPORTS に宣言する。七つ組の中に、
土台が書いていない閉じ方があれば止める。代わりの閉じ方では回さない。
"""

from ..errors import Abort
from ..slots import SLOT_IMPL, SLOT_ORDER, check_spec


def check_supported(name, supports, spec):
    check_spec(spec)
    bad = []
    for slot in SLOT_ORDER:
        if spec[slot] not in supports[slot]:
            bad.append("口 %s の %s（%s。この土台が書いているのは %s）"
                       % (slot, spec[slot], SLOT_IMPL[slot][spec[slot]][0],
                          "、".join(sorted(supports[slot]))))
    if bad:
        raise Abort("土台 %s はこの七つ組を組めない: %s" % (name, "；".join(bad)))


def next_free(out_dir, stem, exts=(".csv", ".log")):
    """上書きしない名前 <stem>-<n> を返す（n = 1, 2, ...）。"""
    import os
    n = 1
    while any(os.path.exists(os.path.join(out_dir, "%s-%d%s" % (stem, n, e)))
              for e in exts):
        n += 1
    return os.path.join(out_dir, "%s-%d" % (stem, n))
