"""Tests for netfilter.timescale (non-overlapping resampling and time-scale multiplex)."""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import netfilter as nf  # noqa: E402
from netfilter import Layer  # noqa: E402


@pytest.fixture(scope="module")
def daily():
    """Two years of business-daily simple returns for 4 assets."""
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2020-01-01", "2021-12-31")
    rets = rng.normal(0, 0.01, size=(len(dates), 4))
    return rets, dates


@pytest.fixture(scope="module")
def data():
    return nf.load_data()


def test_infer_frequency(daily, data):
    assert nf.infer_frequency(daily[1]) == "D"
    assert nf.infer_frequency(data["dates"]) == "W"
    assert nf.infer_frequency(pd.date_range("2000-01-31", periods=24, freq=MONTH_END)) == "M"
    assert nf.infer_frequency(pd.date_range("2000-03-31", periods=12, freq=QUARTER_END)) == "Q"


# offset objects rather than 'ME'/'QE' strings, which need pandas >= 2.2
MONTH_END = pd.offsets.MonthEnd()
QUARTER_END = pd.offsets.QuarterEnd(startingMonth=12)


@pytest.mark.parametrize("freq,rule", [("W", "W-SUN"), ("M", MONTH_END), ("Q", QUARTER_END)])
def test_simple_returns_compound(daily, freq, rule):
    rets, dates = daily
    R, d, n = nf.resample_returns(rets, dates, freq, drop_incomplete=False)
    df = pd.DataFrame(rets, index=dates)
    ref = (1 + df).resample(rule).prod() - 1
    ref = ref[df.resample(rule).size() > 0]
    np.testing.assert_allclose(R, ref.values, rtol=1e-12, atol=1e-14)
    assert n.sum() == len(dates)
    # each label is the last observed date in its period
    last = df.index.to_series().resample(rule).max().dropna()
    assert (d == pd.DatetimeIndex(last.values)).all()


def test_log_returns_sum(daily):
    rets, dates = daily
    lr = np.log1p(rets)
    R, _, _ = nf.resample_returns(lr, dates, "M", return_type="log", drop_incomplete=False)
    ref = pd.DataFrame(lr, index=dates).resample(MONTH_END).sum()
    np.testing.assert_allclose(R, ref.values, rtol=1e-12)
    # summing log returns and compounding simple returns agree
    S, _, _ = nf.resample_returns(rets, dates, "M", drop_incomplete=False)
    np.testing.assert_allclose(np.log1p(S), R, rtol=1e-10)


def test_prices_match_returns(daily):
    rets, dates = daily
    prices = 100 * np.cumprod(1 + rets, axis=0)
    Rp, dp, _ = nf.resample_returns(prices, dates, "M", input_kind="prices",
                                    drop_incomplete=False)
    Rr, dr, _ = nf.resample_returns(rets, dates, "M", drop_incomplete=False)
    # the first month has no previous price, so prices give one month fewer
    np.testing.assert_allclose(Rp, Rr[1:], rtol=1e-10)
    assert (dp == dr[1:]).all()


def test_incomplete_periods_dropped(data):
    # weekly data starting 14 Oct 2012: October has only 3 weeks, so it is dropped
    R, d, n = nf.resample_returns(data["rets"], data["dates"], "M")
    full, _, nf_ = nf.resample_returns(data["rets"], data["dates"], "M", drop_incomplete=False)
    assert d[0] >= pd.Timestamp("2012-11-01")
    assert len(R) < len(full)
    assert n.min() >= nf_[1:-1].min()


def test_finer_scale_and_bad_input_raise(data, daily):
    with pytest.raises(ValueError, match="finer"):
        nf.resample_returns(data["rets"], data["dates"], "D")
    with pytest.raises(ValueError, match="Unknown"):
        nf.resample_returns(daily[0], daily[1], "H")
    bad = daily[0].copy()
    bad[3, 1] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        nf.resample_returns(bad, daily[1], "W")


def test_build_multiplex_timescales(data):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        m = nf.build_multiplex_timescales(data["rets"], data["dates"], data["names"],
                                          scales=("native", "W", "M", "Q"))
    # 'native' and 'W' are the same scale for weekly data, so it appears once
    assert list(m["layers"]) == ["weekly", "monthly", "quarterly"]
    p = len(data["names"])
    for name, G in m["layers"].items():
        assert G.number_of_edges() == 3 * (p - 2)
        assert m["matrix"][name].shape == (p, p)
    # the weekly layer equals a plain one-layer multiplex on the input returns
    ref = nf.build_multiplex(data["rets"], None, data["names"], ["pearson"])
    np.testing.assert_allclose(m["matrix"]["weekly"], ref["matrix"]["pearson"])
    assert set(m["layers"]["weekly"].edges) == set(ref["layers"]["pearson"].edges)
    # the monthly layer is the multiplex of the resampled returns
    R, _, _ = nf.resample_returns(data["rets"], data["dates"], "M")
    np.testing.assert_allclose(m["scales"]["monthly"]["returns"], R)
    res = nf.multiplex_analysis(m["layers"])
    assert set(res["degrees"].columns) >= set(m["layers"])


def test_timescales_warns_and_custom_layer(data):
    with pytest.warns(UserWarning, match="quarterly"):
        m = nf.build_multiplex_timescales(data["rets"], data["dates"], data["names"],
                                          scales=("M", "Q"),
                                          measure=Layer("x", "kendall", network_filter="MST"),
                                          ewma_alpha={"monthly": 0.02})
    assert list(m["layers"]) == ["monthly", "quarterly"]
    assert m["layers"]["monthly"].number_of_edges() == len(data["names"]) - 1
    w = m["scales"]["monthly"]["weights"]
    assert w[-1] > w[0] and np.allclose(m["scales"]["quarterly"]["weights"],
                                        m["scales"]["quarterly"]["weights"][0])


def test_ewma_alpha_keys(data):
    kw = dict(scales=("native", "M"), shrinkage=False)
    a = nf.build_multiplex_timescales(data["rets"], data["dates"], data["names"],
                                      ewma_alpha={"native": 0.02}, **kw)
    b = nf.build_multiplex_timescales(data["rets"], data["dates"], data["names"],
                                      ewma_alpha={"W": 0.02}, **kw)
    w = a["scales"]["weekly"]["weights"]
    assert w[-1] > w[0]
    np.testing.assert_allclose(w, b["scales"]["weekly"]["weights"])
    with pytest.raises(ValueError, match="Unknown"):
        nf.build_multiplex_timescales(data["rets"], data["dates"], data["names"],
                                      ewma_alpha={"fortnightly": 0.02}, **kw)
