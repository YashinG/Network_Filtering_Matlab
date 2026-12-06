"""Time-scale aggregation of returns and a multiplex with one layer per time scale.

Returns (or prices) are aggregated into non-overlapping calendar periods
(weekly, monthly, quarterly, ...). Each time scale then gives one network,
built with the same dependence measure and filter, so the layers differ only
in the sampling frequency. The result has the same structure as
:func:`netfilter.multiplex.build_multiplex`, so it can be passed straight to
:func:`netfilter.multiplex.multiplex_analysis`.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .estimation import ewma_weights

# frequency code -> (pandas period frequency, layer name, typical days per period)
SCALES = {
    "D": ("D", "daily", 1),
    "W": ("W", "weekly", 7),
    "M": ("M", "monthly", 30.4),
    "Q": ("Q", "quarterly", 91.3),
    "Y": ("Y", "yearly", 365.25),
}
_ORDER = list(SCALES)


def infer_frequency(dates) -> str:
    """Native frequency of ``dates`` as one of ``SCALES`` ('D', 'W', 'M', 'Q', 'Y').

    Uses the median gap between consecutive dates; business-daily data counts as 'D'.
    """
    dates = pd.DatetimeIndex(pd.to_datetime(dates))
    if len(dates) < 2:
        raise ValueError("Need at least two dates to infer a frequency")
    gap = np.median(np.diff(dates.values).astype("timedelta64[s]").astype(float)) / 86400
    for code in _ORDER:
        if gap <= SCALES[code][2] * 1.5:
            return code
    return "Y"


def _check_scale(freq):
    code = str(freq).upper()
    if code not in SCALES:
        raise ValueError(f"Unknown time scale '{freq}'. Use one of {_ORDER}")
    return code


def resample_returns(returns, dates, freq, return_type="simple", input_kind="returns",
                     drop_incomplete=True):
    """Aggregate returns (or prices) into non-overlapping calendar periods.

    Parameters
    ----------
    returns : (n, p) array or DataFrame of returns (or prices if
        ``input_kind='prices'``), in date order, without missing values.
    dates : (n,) dates of the rows.
    freq : target time scale, one of ``SCALES`` ('D', 'W', 'M', 'Q', 'Y').
        It must not be finer than the native frequency of ``dates``.
    return_type : 'simple' (period return = prod(1 + r) - 1) or 'log'
        (period return = sum of log returns). For prices, the type of
        return to compute.
    input_kind : 'returns' or 'prices'. Prices are sampled at the last date
        of each period, and the period return is computed from consecutive
        period-end prices.
    drop_incomplete : drop the first and last period if they hold fewer
        observations than every complete (interior) period, so a period that
        is only partly covered by the data does not enter the sample.

    Returns
    -------
    rets : (m, p) array of period returns
    period_dates : DatetimeIndex of length m: the last observed date in each period
    n_obs : (m,) number of native observations in each period (for prices:
        the number of price dates in the period)
    """
    if return_type not in ("simple", "log"):
        raise ValueError("return_type must be 'simple' or 'log'")
    if input_kind not in ("returns", "prices"):
        raise ValueError("input_kind must be 'returns' or 'prices'")
    code = _check_scale(freq)
    X = np.asarray(returns, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    dates = pd.DatetimeIndex(pd.to_datetime(dates))
    if len(dates) != X.shape[0]:
        raise ValueError("dates and returns have different lengths")
    if not dates.is_monotonic_increasing:
        raise ValueError("dates must be in increasing order")
    if np.isnan(X).any():
        raise ValueError("returns contain NaN; fill or drop them first")
    native = infer_frequency(dates)
    if _ORDER.index(code) < _ORDER.index(native):
        raise ValueError(f"Can't resample {SCALES[native][1]} data to the finer "
                         f"{SCALES[code][1]} scale")
    if input_kind == "prices" and (X <= 0).any():
        raise ValueError("prices must be positive")

    periods = dates.to_period(SCALES[code][0])
    keys, start = np.unique(periods.asi8, return_index=True)
    order = np.argsort(start)
    keys, start = keys[order], start[order]
    stop = np.r_[start[1:], len(dates)]
    counts = stop - start

    if input_kind == "returns":
        if return_type == "simple":
            agg = np.vstack([np.prod(1 + X[a:b], axis=0) - 1 for a, b in zip(start, stop)])
        else:
            agg = np.vstack([X[a:b].sum(axis=0) for a, b in zip(start, stop)])
        last = stop - 1
    else:
        last = stop - 1
        P = X[last]
        agg = np.full_like(P, np.nan)
        agg[1:] = P[1:] / P[:-1] - 1 if return_type == "simple" else np.log(P[1:] / P[:-1])

    keep = np.ones(len(keys), dtype=bool)
    if input_kind == "prices":
        keep[0] = False  # no return for the first period
    if drop_incomplete and len(keys) > 2:
        full = counts[1:-1].min()
        if counts[0] < full:
            keep[0] = False
        if counts[-1] < full:
            keep[-1] = False
    return agg[keep], dates[last[keep]], counts[keep]


def build_multiplex_timescales(returns, dates, names, scales=("W", "M"), measure="pearson",
                               network_filter="PMFG", standardise=True, remove_market_mode=True,
                               shrinkage=True, return_type="simple", input_kind="returns",
                               ewma_alpha=0.0, drop_incomplete=True, min_periods=None):
    """Build a multiplex whose layers are time scales.

    The same dependence ``measure`` and ``network_filter`` are applied to the
    returns aggregated at each time scale (see :func:`resample_returns`); each
    time scale gives one layer, named 'daily', 'weekly', 'monthly', ...

    Parameters
    ----------
    returns, dates : native-frequency returns (or prices) and their dates.
    names : asset names.
    scales : time scales to use, from ``SCALES``. 'native' (or the native
        code) uses the input frequency as it is.
    measure : a built-in measure name or a :class:`netfilter.multiplex.Layer`
        (its name is replaced by the time-scale name).
    ewma_alpha : EWMA decay for the time weights, a float used at every scale
        or a dict ``{scale: alpha}`` keyed by
        code ('M'), name ('monthly') or 'native'; unknown keys raise an error. The decay is per period, so the same
        alpha discounts monthly data much faster in calendar time than weekly
        data; 0 (equal weights) is the default.
    min_periods : warn when a scale has fewer periods than this
        (default: the number of assets).

    Returns
    -------
    dict with the same keys as :func:`build_multiplex` (``layers``, ``matrix``,
    ``adjacency``, ``specs``, ``corr``) plus
      ``scales``  – ``{layer name: {'freq', 'returns', 'dates', 'n_obs', 'weights', 'inputs'}}``
      ``inputs``  – the arguments used and the native frequency.
    """
    from .multiplex import Layer, build_multiplex  # local import: multiplex imports estimation

    names = list(names)
    p = len(names)
    native = infer_frequency(dates)
    if min_periods is None:
        min_periods = p
    alphas = None
    if isinstance(ewma_alpha, dict):
        # keys may be codes ('M'), labels ('monthly') or 'native'
        labels = {v[1]: k for k, v in SCALES.items()}
        alphas = {}
        for key, val in ewma_alpha.items():
            k = str(key)
            if k.lower() == "native":
                c = native
            elif k.lower() in labels:
                c = labels[k.lower()]
            else:
                c = _check_scale(k)
            alphas[c] = val
    out = {"layers": {}, "matrix": {}, "adjacency": {}, "specs": {}, "scales": {}}
    seen = set()
    for s in scales:
        code = native if str(s).lower() == "native" else _check_scale(s)
        if code in seen:
            continue
        seen.add(code)
        label = SCALES[code][1]
        if code == native and input_kind == "returns":
            R = np.asarray(returns, dtype=float)
            d = pd.DatetimeIndex(pd.to_datetime(dates))
            n_obs = np.ones(len(d), dtype=int)
        else:
            R, d, n_obs = resample_returns(returns, dates, code, return_type, input_kind,
                                           drop_incomplete)
        if R.shape[0] < min_periods:
            warnings.warn(f"{label}: only {R.shape[0]} periods for {p} assets; the "
                          "dependence estimates (and the network) will be noisy", stacklevel=2)
        alpha = alphas.get(code, 0.0) if alphas is not None else ewma_alpha
        w, _ = ewma_weights(R.shape[0], alpha)
        if isinstance(measure, Layer):
            spec = Layer(label, measure.source, measure.kind, measure.network_filter,
                         measure.raw_returns, measure.params)
        else:
            spec = Layer(label, measure)
        m = build_multiplex(R, w, names, [spec], network_filter, standardise,
                            remove_market_mode, shrinkage)
        for key in ("layers", "matrix", "adjacency", "specs"):
            out[key][label] = m[key][label]
        out["scales"][label] = {"freq": code, "returns": R, "dates": d, "n_obs": n_obs,
                                "weights": w, "inputs": m["inputs"]}
    out["corr"] = out["matrix"]
    out["inputs"] = {"native_freq": native, "scales": list(out["scales"]), "measure": measure,
                     "network_filter": network_filter, "standardise": standardise,
                     "remove_market_mode": remove_market_mode, "shrinkage": shrinkage,
                     "return_type": return_type, "input_kind": input_kind,
                     "ewma_alpha": ewma_alpha, "drop_incomplete": drop_incomplete}
    return out
