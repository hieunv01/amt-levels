import json

import numpy as np
import pandas as pd

import run_levels
from amt_profile.ohlc import N_H4, h4_bars, ohlc_h4_block, ohlc_h4_problems
from amt_profile.periods import daily_bars

SUN = pd.Timestamp("2026-11-29 12:00", tz="UTC").to_pydatetime()


def cme_hourly(days=30, seed=1):
    """Globex-like 1h bars: 17:00 CT (previous evening) .. 15:00 CT, Mon-Fri trading dates."""
    rng = np.random.default_rng(seed)
    idx = []
    for d in pd.bdate_range("2026-10-12", periods=days):
        s = (d - pd.Timedelta(days=1) + pd.Timedelta(hours=17)).tz_localize("America/Chicago")
        idx += list(pd.date_range(s, periods=23, freq="1h"))
    idx = pd.DatetimeIndex(idx).tz_convert("UTC")
    c = 7000 + np.cumsum(rng.normal(0, 5, len(idx)))
    o = np.r_[c[0], c[:-1]]
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) + 1, "low": np.minimum(o, c) - 1, "close": c,
                         "volume": rng.integers(100, 1000, len(idx))}, index=idx)


def test_h4_buckets_anchor_on_roll_and_match_daily():
    b = cme_hourly()
    h4 = h4_bars(b, "America/Chicago", 17)
    assert sorted(set(h4.index.hour)) == [1, 5, 9, 13, 17, 21]
    # 6 buckets per trading date, and aggregating H4 by date gives the D1 candles back
    assert (h4.groupby("date").size() == 6).all()
    d = daily_bars(b, "America/Chicago", 17)
    g = h4.groupby("date")
    assert np.allclose(g["high"].max(), d["high"]) and np.allclose(g["low"].min(), d["low"])
    assert np.allclose(g["close"].last(), d["close"]) and np.allclose(g["open"].first(), d["open"])
    assert np.allclose(g["volume"].sum(), d["volume"])


def test_block_fields_and_limit():
    b = ohlc_h4_block(cme_hourly(), "yfinance:ES=F H4 from 1h", "futures", "America/Chicago", 17,
                      "America/Chicago", "16:00", now=SUN)
    assert b["timeframe"] == "H4" and b["tz"] == "America/Chicago"
    assert len(b["bars"]) == N_H4
    assert list(b["bars"][0]) == ["t", "d", "o", "h", "l", "c", "v"]
    assert ohlc_h4_problems(b) == []
    first = b["bars"][-6]
    assert first["t"].endswith("17:00") and first["d"] > first["t"][:10]   # evening bar = next trading date


def test_unclosed_h4_dropped():
    bars = cme_hourly()
    last = daily_bars(bars, "America/Chicago", 17).index[-1]
    ct = lambda hm: pd.Timestamp(f"{last.date()} {hm}", tz="America/Chicago").to_pydatetime()
    args = ("x", "futures", "America/Chicago", 17, "America/Chicago", "16:00")
    t = [x["t"][-5:] for x in ohlc_h4_block(bars, *args, now=ct("11:00"))["bars"][-2:]]
    assert t == ["01:00", "05:00"]              # 09:00 bucket still open at 11:00
    assert ohlc_h4_block(bars, *args, now=ct("16:10"))["bars"][-1]["t"][-5:] == "09:00"
    assert ohlc_h4_block(bars, *args, now=ct("16:25"))["bars"][-1]["t"][-5:] == "13:00"   # close + 20 min


def test_forming_h4_kept_apart():
    bars = cme_hourly()
    last = daily_bars(bars, "America/Chicago", 17).index[-1]
    now = pd.Timestamp(f"{last.date()} 11:00", tz="America/Chicago").to_pydatetime()
    b = ohlc_h4_block(bars[bars.index <= pd.Timestamp(now)], "x", "futures", "America/Chicago", 17,
                      "America/Chicago", "16:00", now=now)
    f = b["forming"]
    assert b["bars"][-1]["t"][-5:] == "05:00" and f["t"][-5:] == "09:00"   # in progress, not in bars
    assert f["last"][-5:] == "11:00" and f["d"] == str(last.date())
    assert ohlc_h4_problems(b) == []
    assert ohlc_h4_problems(dict(b, forming=dict(f, t=b["bars"][-1]["t"]))) == ["forming: not after the last closed bar"]
    # everything closed (weekend): no forming candle
    assert ohlc_h4_block(cme_hourly(), "x", "futures", "America/Chicago", 17, "America/Chicago", "16:00",
                         now=SUN)["forming"] is None
    # written on one line like the closed bars
    text = run_levels.dump_levels({"ohlc_h4": b})
    assert sum('"last"' in ln and '"o"' in ln for ln in text.splitlines()) == 1


def test_plot_h4_draws_forming_candle():
    from amt_profile.plot import plot_h4
    bars = cme_hourly(days=10)
    last = daily_bars(bars, "America/Chicago", 17).index[-1]
    now = pd.Timestamp(f"{last.date()} 11:00", tz="America/Chicago").to_pydatetime()
    b = ohlc_h4_block(bars[bars.index <= pd.Timestamp(now)], "x", "futures", "America/Chicago", 17,
                      "America/Chicago", "16:00", now=now)
    n = len(b["bars"])
    fig = plot_h4(b)
    ax, axv = fig.axes[0], fig.axes[1]
    assert ax.get_xlim()[1] == n + 1.5                      # room for the forming candle at x = n
    assert len(ax.patches) == n + 1 and len(axv.patches) == n + 1
    lab = next(t for t in ax.texts if t.get_text().startswith("đang chạy"))
    near = b["bars"][-9:] + [b["forming"]]
    y, (y0, y1) = lab.xyann[1], ax.get_ylim()
    assert y0 < y < y1                                              # inside the axes
    assert y > max(x["h"] for x in near) or y < min(x["l"] for x in near)   # clear of the candles it spans
    assert any(t.get_text() == f"{b['forming']['c']:,.2f}" for t in ax.texts)   # last price = forming close
    assert len(plot_h4(dict(b, forming=None)).axes[0].patches) == n


def test_plot_h4_price_label_does_not_overlap_val():
    from amt_profile.plot import LABEL_GAP, plot_h4
    b = ohlc_h4_block(cme_hourly(days=10), "x", "futures", "America/Chicago", 17, "America/Chicago", "16:00", now=SUN)
    last = b["bars"][-1]["c"]
    ref = {"start": b["bars"][-12]["d"], "val": last + 0.5, "poc": last + 30, "vah": last + 60}   # price right at VAL
    fig = plot_h4(b, ref=ref)
    ax = fig.axes[0]
    texts = {t.get_text(): t.xyann[1] for t in ax.texts}
    price, val = texts[f"{last:,.2f}"], texts[f"VAL {ref['val']:,.2f}"]
    lo, hi = ax.get_ylim()
    assert abs(price - val) >= (hi - lo) / 1.08 * LABEL_GAP * 0.99   # pushed apart (ylim adds 4% pad each side)
    assert price < val                                               # order kept: price below VAL


def test_plot_h4_drops_date_of_partial_first_week():
    from amt_profile.plot import plot_h4
    b = ohlc_h4_block(cme_hourly(days=30), "x", "futures", "America/Chicago", 17, "America/Chicago", "16:00", now=SUN)
    d = pd.to_datetime([x["d"] for x in b["bars"]]).to_period("W-SUN")
    starts = [i for i in range(1, len(d)) if d[i] != d[i - 1]]
    k = starts[0] - 2                                   # keep only the last 2 candles of the first week
    short = dict(b, bars=b["bars"][k:])
    labels = [t.get_text() for t in plot_h4(short).axes[-1].get_xticklabels()]
    assert labels[0] == f"{pd.Timestamp(b['bars'][starts[0]]['d']):%d/%m}"      # partial week has no label
    assert len(labels) == len(starts)
    full = [t.get_text() for t in plot_h4(dict(b, bars=b["bars"][starts[0]:])).axes[-1].get_xticklabels()]
    assert full == labels                               # a full first week keeps its label


def test_problems_detected():
    b = ohlc_h4_block(cme_hourly(days=3), "x", "futures", "America/Chicago", 17, "America/Chicago", "16:00", now=SUN)
    x = b["bars"]
    probs = ohlc_h4_problems(dict(b, bars=[x[1], x[0], dict(x[2], h=x[2]["l"] - 1)]))
    assert any("increasing" in p for p in probs) and any("h/l" in p for p in probs)
    assert ohlc_h4_problems({"error": "boom"}) == ["error: boom"]


def test_end_to_end_file(tmp_path):
    data, out = tmp_path / "data", tmp_path / "out"
    data.mkdir()
    out.mkdir()
    b = cme_hourly(days=35)   # 12/10 .. 27/11, before today
    b.rename_axis("time").reset_index().to_csv(data / "ES.csv", index=False)
    r = run_levels.run_symbol("ES", data, out, None)
    h4 = r["ohlc_h4"]
    assert ohlc_h4_problems(h4) == [] and h4["source"] == "file:ES.csv H4 from bars"
    assert (out / "ES_h4.png").stat().st_size > 10_000
    assert all(x["v"] is not None for x in h4["bars"])
    m4 = r["mfi_h4"]
    assert m4["error"] is None and m4["source"] == "file:ES.csv H4 from bars"
    assert m4["series"][-1]["t"] == h4["bars"][-1]["t"]        # MFI H4 ends on the last H4 candle
    # H4 and D1 come from the same bars: last H4 close of a day = that day's D1 close
    d1 = {x["d"]: x["c"] for x in r["ohlc"]["bars"]}
    last_h4 = {}
    for x in h4["bars"]:
        last_h4[x["d"]] = x["c"]
    assert all(d1[k] == v for k, v in last_h4.items() if k in d1)
    text = run_levels.dump_levels({"symbols": {"ES": r}})
    assert json.loads(text)["symbols"]["ES"]["ohlc_h4"] == json.loads(json.dumps(h4))
    assert sum(ln.strip().startswith('{"t":') and '"o":' in ln for ln in text.splitlines()) == len(h4["bars"])
    assert sum(ln.strip().startswith('{"t":') and '"mfi":' in ln for ln in text.splitlines()) == \
        len(m4["series"]) + len(m4["divergence_points"] or [])


def test_mfi_h4_block_and_local_file(tmp_path):
    from amt_profile.mfi import N_SERIES_H4, h4_volume_problem, mfi_h4_block
    b = cme_hourly(days=40)
    h4 = h4_bars(b, "America/Chicago", 17)
    m = mfi_h4_block(h4, "test")
    assert m["timeframe"] == "H4" and len(m["series"]) == N_SERIES_H4 and m["error"] is None
    assert list(m["series"][0]) == ["t", "d", "mfi", "c", "v"]
    assert m["series"][-1]["v"] == int(h4["volume"].iloc[-1])           # MFI source's own H4 volume
    assert m["last_time"] == m["series"][-1]["t"] and m["last_date"] == m["series"][-1]["d"]
    assert all(0 <= x["mfi"] <= 100 for x in m["series"])
    assert m["series"][-1]["c"] == round(float(h4["close"].iloc[-1]), 2)
    assert h4_volume_problem(h4) is None
    assert h4_volume_problem(h4.assign(volume=0)) == "volume is all 0/NaN"
    assert "H4 bars" in h4_volume_problem(h4.assign(volume=np.where(np.arange(len(h4)) % 3 == 0, 0, 1)))
    # run_mfi_h4 reads data/<SYM>.csv and lines up with the ohlc_h4 candles
    (tmp_path / "data").mkdir()
    b.rename_axis("time").reset_index().to_csv(tmp_path / "data" / "ES.csv", index=False)
    r = run_levels.run_mfi_h4("ES", tmp_path / "data")
    assert r["error"] is None and r["source"] == "file:ES.csv H4 from bars" and r["last_time"].endswith(":00")


def test_mfi_h4_no_volume_is_error(tmp_path):
    (tmp_path / "data").mkdir()
    cme_hourly(days=40).assign(volume=0).rename_axis("time").reset_index().to_csv(tmp_path / "data" / "ES.csv",
                                                                                  index=False)
    r = run_levels.run_mfi_h4("ES", tmp_path / "data")
    assert r["value"] is None and "volume is all 0/NaN" in r["error"] and r["timeframe"] == "H4"


def test_run_mfi_h4_reuses_profile_bars_and_tries_proxies(monkeypatch, tmp_path):
    calls = []
    b = cme_hourly(days=40)

    def fake(ticker, interval):
        calls.append(ticker)
        if ticker == "EXS1.DE":
            raise RuntimeError("no data")
        return b
    monkeypatch.setattr(run_levels, "load_yfinance", fake)
    es = run_levels.run_mfi_h4("ES", tmp_path, own_bars=b)
    assert calls == [] and es["source"] == "yfinance:ES=F H4 from 1h" and es["error"] is None
    fdax = run_levels.run_mfi_h4("FDAX", tmp_path)
    assert calls == ["EXS1.DE", "DBXD.DE"] and fdax["source"] == "yfinance:DBXD.DE H4 from 1h (ETF proxy)"


def test_plot_h4_volume_panel_falls_back_to_mfi_source(tmp_path):
    from amt_profile.mfi import mfi_h4_block
    from amt_profile.plot import plot_h4
    b = cme_hourly(days=40)
    blk = ohlc_h4_block(b, "x", "futures", "America/Chicago", 17, "America/Chicago", "16:00", now=SUN)
    m = mfi_h4_block(h4_bars(b, "America/Chicago", 17), "proxy")
    no_vol = dict(blk, bars=[dict(x, v=None) for x in blk["bars"]])       # cash index: no volume
    for blk_, mfi, n_axes in ((blk, None, 2), (no_vol, m, 3), (no_vol, None, 1), (blk, m, 3)):
        fig = plot_h4(blk_, mfi=mfi)
        assert len(fig.axes) == n_axes
    fig = plot_h4(no_vol, mfi=m)
    assert fig.axes[1].get_title(loc="left") == "Volume H4: proxy"
    assert max(p.get_height() for p in fig.axes[1].patches) == max(x["v"] for x in m["series"])


def test_plot_h4_divergence_on_index_wicks_and_dump():
    from amt_profile.plot import plot_h4
    b = cme_hourly(days=10)
    blk = ohlc_h4_block(b, "x", "futures", "America/Chicago", 17, "America/Chicago", "16:00", now=SUN)
    x = blk["bars"]
    pt = lambda i, k: {"t": x[i]["t"], "d": x[i]["d"], "mfi": 20.0 + i % 7, "c": 50.0, "v": 10,
                       "p": 49.0, "confirm_d": x[k]["d"], "confirm_t": x[k]["t"]}
    mfi = {"period": 14, "timeframe": "H4", "source": "proxy", "divergence": "bullish",
           "divergence_method": "confirmed_swing", "divergence_points": [pt(5, 7), pt(12, 14)],
           "series": [{"t": b_["t"], "d": b_["d"], "mfi": 40.0, "c": 50.0, "v": 10} for b_ in x], "error": None}
    fig = plot_h4(blk, mfi=mfi)
    ax = fig.axes[0]
    # swing segment on the index candles' low wicks (the ETF price 49 is not used), ticks on confirm candles
    seg, ticks = ax.lines[-2], ax.lines[-1]
    assert list(seg.get_xdata()) == [5, 12] and list(seg.get_ydata()) == [x[5]["l"], x[12]["l"]]
    assert list(ticks.get_xdata()) == [7, 14] and list(ticks.get_ydata()) == [x[7]["l"], x[14]["l"]]
    # divergence points with the new fields are still written one per line
    text = run_levels.dump_levels({"mfi_h4": mfi})
    lines = [ln for ln in text.splitlines() if '"confirm_t"' in ln]
    assert len(lines) == 2 and all(ln.strip().startswith('{"t":') for ln in lines)
