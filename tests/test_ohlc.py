import json
import re
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

import run_levels
from amt_profile.ohlc import N_BARS, ohlc_block, ohlc_problems
from amt_profile.periods import daily_bars

SUN = datetime(2026, 11, 29, 12, 0, tzinfo=timezone.utc)   # every market closed


def intraday(days=70, start="2026-08-03", vol=True, seed=0):
    """Hourly random-walk bars, 08:00-15:00 UTC on weekdays."""
    rng = np.random.default_rng(seed)
    idx = [ts for d in pd.bdate_range(start, periods=days)
           for ts in pd.date_range(d + pd.Timedelta(hours=8), periods=8, freq="1h", tz="UTC")]
    c = 7000 + np.cumsum(rng.normal(0, 5, len(idx)))
    o = np.r_[c[0], c[:-1]]
    h = np.maximum(o, c) + rng.uniform(0, 3, len(idx))
    l = np.minimum(o, c) - rng.uniform(0, 3, len(idx))
    v = rng.integers(100, 1000, len(idx)) if vol else np.zeros(len(idx))
    return pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "volume": v}, index=pd.DatetimeIndex(idx))


def block(**kw):
    d = daily_bars(intraday(**{k: kw.pop(k) for k in ("days", "vol") if k in kw}), "UTC", 0)
    args = dict(source="yfinance:ES=F D1 from 1h", levels_in="futures", tz="America/Chicago", close="16:00", now=SUN)
    args.update(kw)
    return d, ohlc_block(d, **args)


def test_block_fields_and_consistency():
    d, b = block()
    assert set(b) == {"timeframe", "source", "levels_in", "bars"}
    assert b["timeframe"] == "D1" and b["levels_in"] == "futures" and b["source"].startswith("yfinance:ES=F")
    assert len(b["bars"]) == N_BARS
    for x in b["bars"]:
        assert set(x) == {"d", "o", "h", "l", "c", "v"}
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", x["d"])
        assert x["h"] >= max(x["o"], x["c"]) and x["l"] <= min(x["o"], x["c"])
        assert all(x[k] == round(x[k], 2) for k in "ohlc")
        assert isinstance(x["v"], int) and x["v"] > 0
    dates = [x["d"] for x in b["bars"]]
    assert dates == sorted(dates) and len(set(dates)) == len(dates)
    assert ohlc_problems(b) == []
    # last candle = last daily close (what run_levels writes as last_close_futures)
    assert b["bars"][-1]["c"] == round(float(d["close"].iloc[-1]), 2)
    assert b["bars"][-1]["d"] == str(d.index[-1].date())


def test_no_volume_is_null():
    _, b = block(vol=False)
    assert all(x["v"] is None for x in b["bars"])
    assert ohlc_problems(b) == []


def test_short_history_keeps_all_bars():
    _, b = block(days=10)
    assert len(b["bars"]) == 10


def test_unclosed_session_dropped():
    d = daily_bars(intraday(), "UTC", 0)
    last = d.index[-1]
    during = pd.Timestamp(last.date()).tz_localize("America/Chicago") + pd.Timedelta(hours=11)   # 11:00 CT
    b = ohlc_block(d, "x", "futures", "America/Chicago", "16:00", now=during.to_pydatetime())
    assert b["bars"][-1]["d"] == str(d.index[-2].date())
    after = pd.Timestamp(last.date()).tz_localize("America/Chicago") + pd.Timedelta(hours=16, minutes=30)
    b = ohlc_block(d, "x", "futures", "America/Chicago", "16:00", now=after.to_pydatetime())
    assert b["bars"][-1]["d"] == str(last.date())


def test_shift_applied_to_prices():
    d, b0 = block()
    _, b1 = block(shift=12.5, levels_in="cfd")
    assert b1["levels_in"] == "cfd"
    for x, y in zip(b0["bars"], b1["bars"]):
        for k in "ohlc":
            assert y[k] == pytest.approx(x[k] + 12.5, abs=0.011)
        assert y["h"] >= max(y["o"], y["c"]) and y["l"] <= min(y["o"], y["c"])


def test_problems_detected():
    _, b = block(days=5)
    bars = b["bars"]
    bad = dict(b, bars=[dict(bars[1]), dict(bars[0]), dict(bars[2], h=bars[2]["l"] - 1)])
    probs = ohlc_problems(bad)
    assert any("increasing" in p for p in probs) and any("h/l" in p for p in probs)
    assert ohlc_problems({"error": "boom"}) == ["error: boom"]
    assert ohlc_problems(dict(b, bars=[{k: v for k, v in bars[0].items() if k != "v"}]))


def test_run_ohlc_error_does_not_raise(monkeypatch):
    def boom(*a, **k):
        raise ValueError("bad data")
    monkeypatch.setattr(run_levels, "ohlc_block", boom)
    d = daily_bars(intraday(), "UTC", 0)
    out = run_levels.run_ohlc("ES", d, "yfinance:ES=F", "futures", 0.0, 1.0)
    assert out == {"error": "ValueError: bad data"}


def test_run_ohlc_labels():
    d = daily_bars(intraday(), "UTC", 0)
    assert run_levels.run_ohlc("ES", d, "yfinance:ES=F", "futures", 0.0, 1.0)["source"] == "yfinance:ES=F D1 from 1h"
    a50 = run_levels.run_ohlc("A50", d, "yfinance:2823.HK", "etf", 0.0, 1.0)
    assert a50["source"] == "yfinance:2823.HK D1 from 1h (ETF price, HKD)" and a50["levels_in"] == "etf"
    assert run_levels.run_ohlc("FDAX", d, "file:FDAX.csv", "futures", 0.0, 1.0)["source"] == "file:FDAX.csv D1 from bars"


def test_dump_levels_one_bar_per_line_and_valid_json():
    _, b = block()
    combined = {"generated_utc": "x", "symbols": {"ES": {"ohlc": b, "mfi": {"series": [{"d": "2026-11-27", "mfi": 1.0,
                                                                                         "c": 2.0}]}}}}
    text = run_levels.dump_levels(combined)
    assert json.loads(text) == combined
    lines = [ln for ln in text.splitlines() if '"o":' in ln]
    assert len(lines) == N_BARS and all(ln.strip().startswith('{"d":') for ln in lines)
