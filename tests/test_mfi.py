from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from amt_profile.mfi import cross, divergence, drop_unclosed, mfi_block, mfi_series, volume_problem, zone


def bars(tp, vol, start="2026-11-02"):
    """Daily bars with high = low = close = TP, so the typical price is exactly ``tp``."""
    tp = np.asarray(tp, float)
    idx = pd.bdate_range(start, periods=len(tp))
    return pd.DataFrame({"open": tp, "high": tp, "low": tp, "close": tp, "volume": vol}, index=idx)


def test_mfi_hand_computed():
    # TP  10 11 10.5 12 12 11 ; V 100 200 100 50 80 100 ; raw 1000 2200 1050 600 960 1100
    # dir  -  +   -   +  =  -   -> pos 2200@1, 600@3 ; neg 1050@2, 1100@5 ; TP 12->12 is ignored
    m = mfi_series(bars([10, 11, 10.5, 12, 12, 11], [100, 200, 100, 50, 80, 100]), n=3)
    assert m.iloc[:3].isna().all()
    assert m.iloc[3] == pytest.approx(100 - 100 / (1 + 2800 / 1050))   # 72.727
    assert m.iloc[4] == pytest.approx(100 - 100 / (1 + 600 / 1050))    # 36.364
    assert m.iloc[5] == pytest.approx(100 - 100 / (1 + 600 / 1100))    # 35.294


def test_mfi_typical_price_uses_hlc():
    df = pd.DataFrame({"open": [0, 0, 0], "high": [12, 15, 12], "low": [6, 9, 9], "close": [9, 12, 9],
                       "volume": [1, 2, 4]}, index=pd.bdate_range("2026-11-02", periods=3))
    # TP 9, 12, 10 -> pos 24, neg 40
    assert mfi_series(df, n=2).iloc[2] == pytest.approx(100 - 100 / (1 + 24 / 40))


def test_mfi_negative_flow_zero_is_100():
    m = mfi_series(bars([1, 2, 3, 4, 5], [10, 10, 10, 10, 10]), n=3)
    assert (m.iloc[3:] == 100).all()


def test_mfi_both_zero_is_nan_flat_tp():
    m = mfi_series(bars([5, 5, 5, 5, 5], [10, 10, 10, 10, 10]), n=3)
    assert m.isna().all()


def test_mfi_zero_volume():
    # rising TP but no volume -> no flow at all -> NaN
    assert np.isnan(mfi_series(bars([1, 2, 3, 2], [10, 0, 0, 0]), n=3).iloc[3])
    # zero-volume bar contributes nothing: pos = 2*3 = 6, neg = 1*5 = 5
    m = mfi_series(bars([1, 2, 1, 2], [1, 0, 5, 3]), n=3)
    assert m.iloc[3] == pytest.approx(100 - 100 / (1 + 6 / 5))
    # only negative flow -> 0
    assert mfi_series(bars([4, 3, 2, 1], [1, 1, 1, 1]), n=3).iloc[3] == pytest.approx(0.0)


def test_zone_and_cross():
    assert zone(80.1) == "overbought" and zone(80) == "neutral" and zone(19.9) == "oversold" and zone(None) is None
    assert cross(78, 81) == "above_80"
    assert cross(81, 78) == "below_80"
    assert cross(19, 21) == "above_20"
    assert cross(21, 19) == "below_20"
    assert cross(49, 50) == "above_50"
    assert cross(55, 45) == "below_50"
    assert cross(15, 85) == "above_80"          # nearest level to the new value
    assert cross(60, 70) is None and cross(None, 50) is None


def test_divergence():
    # two swing highs 5 bars apart: price higher high, MFI lower high -> bearish
    c = [10, 11, 12, 15, 12, 11, 12, 13, 16, 14, 13]
    m = [50, 55, 60, 80, 60, 55, 60, 65, 70, 60, 55]
    assert divergence(c, m) == "bearish"
    assert divergence(c, [50, 55, 60, 70, 60, 55, 60, 65, 80, 60, 55]) is None
    # mirror: lower low in price, higher low in MFI -> bullish
    c2 = [20, 19, 18, 15, 18, 19, 18, 17, 14, 16, 17]
    m2 = [50, 45, 40, 20, 40, 45, 40, 35, 30, 40, 45]
    assert divergence(c2, m2) == "bullish"


def test_divergence_needs_gap():
    # swing highs only 2 bars apart -> not compared
    c = [10, 11, 15, 13, 16, 14, 13, 12, 11, 10, 9]
    m = [50, 55, 80, 60, 70, 60, 55, 50, 45, 40, 35]
    assert divergence(c, m) is None


def test_drop_unclosed():
    d = bars(np.arange(5) + 1.0, [1] * 5, start="2026-11-23")  # Mon..Fri 27/11
    before = datetime(2026, 11, 27, 15, 0, tzinfo=timezone.utc)   # 16:00 Berlin, still open
    after = datetime(2026, 11, 27, 18, 0, tzinfo=timezone.utc)    # 19:00 Berlin, closed
    assert len(drop_unclosed(d, "Europe/Berlin", "17:35", now=before)) == 4
    assert len(drop_unclosed(d, "Europe/Berlin", "17:35", now=after)) == 5
    # a bar dated after the local date (CME next trading day) is always dropped
    assert len(drop_unclosed(d, "America/Chicago", "16:00", now=datetime(2026, 11, 26, 23, 30, tzinfo=timezone.utc))) == 4


def test_volume_problem():
    assert volume_problem(bars(np.arange(10.0), [0] * 10)) == "volume is all 0/NaN"
    assert "30%" in volume_problem(bars(np.arange(10.0), [0, 0, 0, 1, 1, 1, 1, 1, 1, 1]))
    assert volume_problem(bars(np.arange(10.0), [0, 1, 1, 1, 1, 1, 1, 1, 1, 1])) is None
    # 3 of 10 weekdays missing from the data -> rejected
    gappy = bars(np.arange(10.0), [1] * 10).drop(pd.bdate_range("2026-11-03", periods=3))
    assert "30%" in volume_problem(gappy)


def test_mfi_block_shape():
    rng = np.random.default_rng(1)
    tp = 100 + np.cumsum(rng.normal(0, 1, 120))
    b = mfi_block(bars(tp, rng.integers(100, 1000, 120)), "test")
    assert len(b["series"]) == 60 and b["error"] is None
    assert b["last_date"] == b["series"][-1]["d"] and b["value"] == b["series"][-1]["mfi"]
    assert b["prev"] == b["series"][-2]["mfi"]
    assert list(b["series"][0]) == ["d", "mfi", "c", "v"] and all(isinstance(x["v"], int) for x in b["series"])
    assert set(b) == {"period", "timeframe", "source", "last_date", "value", "prev", "zone", "cross",
                      "divergence", "divergence_points", "series", "error"}
    short = mfi_block(bars(tp[:10], [1] * 10), "test")
    assert short["value"] is None and "not enough" in short["error"]


def test_divergence_points_index_full_series():
    from amt_profile.mfi import divergence_points
    # 30 flat bars, then a bearish divergence in the last window: higher high in close, lower MFI
    c = [10] * 30 + [11, 12, 15, 13, 12, 13, 16, 14, 13]
    m = [50] * 30 + [55, 60, 80, 70, 60, 62, 70, 60, 55]
    kind, p1, p2 = divergence_points(c, m)
    assert kind == "bearish" and (p1, p2) == (32, 36)
    assert divergence(c, m) == "bearish"


def test_mfi_block_divergence_points_are_series_entries():
    c = list(100 + np.r_[np.linspace(0, 5, 60), [6, 7, 10, 8, 7, 8, 11, 9, 8, 7]])
    v = [100] * 60 + [100, 100, 300, 50, 50, 50, 20, 50, 50, 50]
    b = mfi_block(bars(c, v), "test")
    assert b["divergence"] == "bearish"
    p1, p2 = b["divergence_points"]
    assert p1 in b["series"] and p2 in b["series"] and p1["d"] < p2["d"]
    assert p2["c"] > p1["c"] and p2["mfi"] < p1["mfi"]          # higher high, lower MFI
    assert mfi_block(bars(np.arange(80.0) + 1, [100] * 80), "up")["divergence_points"] is None
