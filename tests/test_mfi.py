from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

import amt_profile.mfi as mfi_mod
from amt_profile.mfi import (confirmed_swings, cross, divergence, divergence_points, drop_unclosed, mfi_block,
                             mfi_h4_block, mfi_series, volume_problem, zone)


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


# Hand-made OHLC (o, h, l, c). Swings: high 0 (confirmed 1), low 2 (conf 4), high 5 (conf 6), low 7 (conf 9).
BULL = [
    (110, 111, 108, 109),   # 0  high candidate, confirmed by bar 1 closing below its low 108
    (109, 109, 104, 105),   # 1
    (105, 106, 100, 101),   # 2  LOW 1: low 100, high 106
    (101, 105, 101, 104),   # 3  close 104 < 106: not yet
    (104, 108, 103, 107),   # 4  close 107 > 106: confirms low 2
    (107, 109, 106, 108),   # 5  high candidate: high 109, low 106
    (108, 108, 103, 104),   # 6  close 104 < 106: confirms high 5
    (104, 105, 98, 99),     # 7  LOW 2: low 98 < 100, high 105
    (99, 104, 99, 103.5),   # 8  close 103.5 < 105: not yet
    (103, 107, 102, 106),   # 9  close 106 > 105: confirms low 7
]
BULL_MFI = [60, 40, 20, 30, 40, 50, 40, 30, 35, 45]          # MFI 30 at low 7 > 20 at low 2


def ohlc(rows):
    return [np.array(x, float) for x in zip(*rows)]


def mirror(rows, mfi):
    """Price mirrored (300 - x, high <-> low) and MFI mirrored (100 - x): lows become highs."""
    return [(300 - o, 300 - l, 300 - h, 300 - c) for o, h, l, c in rows], [100 - m for m in mfi]


def test_confirmed_swings_alternate():
    assert confirmed_swings(*ohlc(BULL)[1:]) == [("high", 0, 1), ("low", 2, 4), ("high", 5, 6), ("low", 7, 9)]


def test_divergence_bullish_confirmed_lows():
    assert divergence_points(*ohlc(BULL), BULL_MFI) == ("bullish", 2, 7, 4, 9)
    assert divergence(*ohlc(BULL), BULL_MFI) == "bullish"
    # MFI lower at the lower low: no divergence
    assert divergence(*ohlc(BULL), [60, 40, 20, 30, 40, 50, 40, 15, 35, 45]) is None


def test_divergence_needs_confirmation_of_second_low():
    # bar 9 (the close above the high of low 7) has not happened yet: low 7 is only a candidate
    assert divergence(*ohlc(BULL[:9]), BULL_MFI[:9]) is None


def test_noise_bar_does_not_make_a_swing():
    rows = BULL[:9] + [
        (103, 104, 96, 97),     # 9  bar 8 closed below 105 (no swing), decline goes on: new low 96
        (97, 106, 97, 105),     # 10 close 105 > 104: confirms low 9, not low 7
    ]
    sw = confirmed_swings(*ohlc(rows)[1:])
    assert [x for x in sw if x[0] == "low"] == [("low", 2, 4), ("low", 9, 10)]
    m = BULL_MFI[:9] + [25, 40]
    assert divergence_points(*ohlc(rows), m) == ("bullish", 2, 9, 4, 10)


def test_divergence_bearish_mirror():
    rows, m = mirror(BULL, BULL_MFI)
    assert confirmed_swings(*ohlc(rows)[1:]) == [("low", 0, 1), ("high", 2, 4), ("low", 5, 6), ("high", 7, 9)]
    assert divergence_points(*ohlc(rows), m) == ("bearish", 2, 7, 4, 9)


BOTH = BULL + [
    (106, 112, 105, 111),   # 10 high candidate 112 > 109 (high 5)
    (111, 111, 104, 104.5), # 11 close 104.5 < 105: confirms high 10
]
BOTH_MFI = BULL_MFI + [45, 40]                                 # MFI 45 at high 10 < 50 at high 5


def test_divergence_both_most_recent_confirmation_wins():
    # bullish: lows 2/7, confirmed at 9; bearish: highs 5/10, confirmed at 11 -> bearish
    assert divergence_points(*ohlc(BOTH), BOTH_MFI) == ("bearish", 5, 10, 6, 11)
    assert divergence_points(*ohlc(BOTH[:10]), BOTH_MFI[:10])[0] == "bullish"
    rows, m = mirror(BOTH, BOTH_MFI)
    assert divergence_points(*ohlc(rows), m) == ("bullish", 5, 10, 6, 11)


def test_divergence_skips_swings_without_mfi():
    m = list(BULL_MFI)
    m[7] = np.nan
    assert divergence(*ohlc(BULL), m) is None
    # NaN at high 5: the previous high with MFI (bar 0) is compared with high 10 instead
    m = list(BOTH_MFI)
    m[5] = np.nan
    assert divergence_points(*ohlc(BOTH), m) == ("bearish", 0, 10, 1, 11)


def test_divergence_points_index_full_input():
    flat = [(110, 110, 110, 110)] * 50
    rows = flat + BULL
    m = [50] * 50 + BULL_MFI
    assert divergence_points(*ohlc(rows), m, window=30) == ("bullish", 52, 57, 54, 59)
    # a window too short to hold both lows
    assert divergence_points(*ohlc(rows), m, window=6) is None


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
                      "divergence", "divergence_points", "divergence_method", "series", "error"}
    assert b["divergence_method"] == "confirmed_swing"
    short = mfi_block(bars(tp[:10], [1] * 10), "test")
    assert short["value"] is None and "not enough" in short["error"]


def _fake_mfi(monkeypatch, values):
    monkeypatch.setattr(mfi_mod, "mfi_series", lambda b, n=14: pd.Series(values, index=b.index, dtype=float))


def test_mfi_block_divergence_points_are_series_entries(monkeypatch):
    rows = [(110, 110, 110, 110)] * 40 + BULL
    o, h, l, c = ohlc(rows)
    df = pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "volume": 100},
                      index=pd.bdate_range("2026-09-01", periods=len(rows)))
    _fake_mfi(monkeypatch, [50] * 40 + BULL_MFI)
    b = mfi_block(df, "test")
    assert b["divergence"] == "bullish" and b["divergence_method"] == "confirmed_swing"
    p1, p2 = b["divergence_points"]
    s = b["series"]
    d = [str(x.date()) for x in df.index]
    assert {k: p1[k] for k in ("d", "mfi", "c", "v")} == s[-10 + 2] and p1["d"] == d[42]
    assert {k: p2[k] for k in ("d", "mfi", "c", "v")} == s[-10 + 7] and p2["d"] == d[47]
    assert (p1["p"], p2["p"]) == (100.0, 98.0)                    # low wicks, not closes
    assert (p1["confirm_d"], p2["confirm_d"]) == (d[44], d[49])
    assert list(p1) == ["d", "mfi", "c", "v", "p", "confirm_d"]
    assert "h" not in s[0] and "l" not in s[0]                     # series stays d/mfi/c/v
    # bearish: p is the high wick
    rows, m = mirror(BULL, BULL_MFI)
    o, h, l, c = ohlc([(190, 190, 190, 190)] * 40 + rows)
    _fake_mfi(monkeypatch, [50] * 40 + m)
    b = mfi_block(df.assign(open=o, high=h, low=l, close=c), "test")
    assert b["divergence"] == "bearish" and [x["p"] for x in b["divergence_points"]] == [200.0, 202.0]
    # no confirmed swings on a straight line
    _fake_mfi(monkeypatch, list(np.linspace(10, 90, 80)))
    assert mfi_block(bars(np.arange(80.0) + 1, [100] * 80), "up")["divergence_points"] is None


def test_mfi_h4_block_divergence_fields(monkeypatch):
    rows = [(110, 110, 110, 110)] * 40 + BULL
    o, h, l, c = ohlc(rows)
    idx = pd.date_range("2026-11-02 08:00", periods=len(rows), freq="4h")
    df = pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "volume": 100,
                       "date": idx.normalize()}, index=idx)
    _fake_mfi(monkeypatch, [50] * 40 + BULL_MFI)
    b = mfi_h4_block(df, "test")
    assert b["divergence"] == "bullish" and b["divergence_method"] == "confirmed_swing"
    p1, p2 = b["divergence_points"]
    assert list(p2) == ["t", "d", "mfi", "c", "v", "p", "confirm_d", "confirm_t"]
    assert (p1["t"], p2["t"]) == (f"{idx[42]:%Y-%m-%d %H:%M}", f"{idx[47]:%Y-%m-%d %H:%M}")
    assert (p1["confirm_t"], p2["confirm_t"]) == (f"{idx[44]:%Y-%m-%d %H:%M}", f"{idx[49]:%Y-%m-%d %H:%M}")
    assert p2["confirm_d"] == str(idx[49].date())
    # the H4 window (40) reaches further back than the D1 one (30)
    _fake_mfi(monkeypatch, [50] * 40 + BULL_MFI + [50] * 25)
    late = pd.concat([df, df.iloc[[-1] * 25].set_axis(pd.date_range(idx[-1] + pd.Timedelta("4h"), periods=25,
                                                                     freq="4h"))])
    assert mfi_h4_block(late, "test")["divergence"] == "bullish"
    assert mfi_block(late.drop(columns="date"), "test")["divergence"] is None
