"""Package-wide options.

``matlab_compat`` makes results reproduce the original MATLAB code where its
numerics differ from the exact answer. At present this covers one case:

* **Kernel density** (``ksdensity``). By default the Gaussian kernel density
  is evaluated exactly. MATLAB does the same only while (data points) ×
  (evaluation points) <= 30,000. Above that it uses a faster method: only the
  data within 4 bandwidths of each evaluation point, plus the first data
  point above that window (or the largest point if there is none above).
  With ``matlab_compat`` that method is reproduced; on Data1.mat it matches
  MATLAB to about 1e-14, against about 1e-4 for the exact density.

Not covered: the order of exactly tied centralities in the hybrid score.
MATLAB breaks those ties on the last-digit noise of its own libraries (Intel
MKL, its shortest-path code), which Python cannot reproduce. Ranking on raw
values in Python matched MATLAB *less* often than averaging tied ranks, so
the default (ties averaged) is used in both modes. See the README.

Set it globally, for a block, or per call::

    nf.set_matlab_compat(True)
    with nf.matlab_compat():
        ...
    nf.correlation_analysis(..., matlab_compat=True)
"""

from __future__ import annotations

from contextlib import contextmanager

_OPTIONS = {"matlab_compat": False}


def get_matlab_compat() -> bool:
    """Current global setting."""
    return _OPTIONS["matlab_compat"]


def set_matlab_compat(on: bool = True) -> bool:
    """Turn MATLAB-compatible numerics on or off globally. Returns the previous setting."""
    previous = _OPTIONS["matlab_compat"]
    _OPTIONS["matlab_compat"] = bool(on)
    return previous


@contextmanager
def matlab_compat(on: bool = True):
    """Use MATLAB-compatible numerics inside a ``with`` block."""
    previous = set_matlab_compat(on)
    try:
        yield
    finally:
        set_matlab_compat(previous)


def resolve(flag) -> bool:
    """A per-call ``matlab_compat`` argument, falling back to the global setting."""
    return get_matlab_compat() if flag is None else bool(flag)
