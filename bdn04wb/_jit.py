"""Optional numba JIT with an identical pure-Python fallback.

Set BDN04WB_NO_NUMBA=1 to force the fallback (the tests run both paths on short
inputs and require bit-identical results). fastmath stays off so that no
reassociation or FMA contraction can make results differ from the TypeScript port.
"""
from __future__ import annotations

import os

HAVE_NUMBA = False
if os.environ.get("BDN04WB_NO_NUMBA", "") != "1":
    try:
        from numba import njit as _njit
        HAVE_NUMBA = True
    except ImportError:  # pragma: no cover - exercised when numba is absent
        HAVE_NUMBA = False


def jit(fn):
    """Decorate a kernel. Compiled with numba when available, else returned as is."""
    if HAVE_NUMBA:
        return _njit(cache=True, fastmath=False, nogil=True)(fn)
    return fn
