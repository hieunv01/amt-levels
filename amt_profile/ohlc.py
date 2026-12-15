"""D1 candles (``ohlc`` block of levels_latest.json) on the SAME data and price scale as the levels.

The candles are aggregated from the very intraday bars the monthly profile is built from (same ticker,
same session roll, same ETF->CFD rescale / CFD shift), so POC/VAH/VAL and the candles share one axis
and the last candle's close equals ``last_close_futures`` once that session has closed. Yahoo's own
1d bars are not used: for CME futures they follow another session and differ from the intraday data.
"""
from __future__ import annotations

from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd

from .mfi import drop_unclosed

N_BARS = 60
PRICE_ND = 2   # same rounding as poc/vah/val in levels_latest.json
FIELDS = ("d", "o", "h", "l", "c", "v")


def _num(x, nd=PRICE_ND):
    return None if x is None or pd.isna(x) else round(float(x), nd)


def _vol(x):
    if x is None or pd.isna(x) or float(x) <= 0:
        return None
    x = float(x)
    return int(x) if x.is_integer() else round(x, 2)


def ohlc_block(daily: pd.DataFrame, source: str, levels_in: str, tz: str, close: str,
               shift: float = 0.0, n: int = N_BARS, now: Optional[datetime] = None) -> dict:
    """``ohlc`` block from daily bars (index = trading date). ``shift`` is added to prices (CFD basis).

    The last bar is dropped if its session has not closed yet (``close`` = session close, local ``tz``).
    Volume is null when 0/NaN (cash indices on Yahoo report no volume).
    """
    d = daily.dropna(subset=["open", "high", "low", "close"]).sort_index()
    d = drop_unclosed(d, tz, close, now=now).tail(n)
    bars = []
    for ts, r in d.iterrows():
        o, h, l, c = (float(r[k]) + shift for k in ("open", "high", "low", "close"))
        # aggregated bars always satisfy this; rounding/shift must not break it
        h, l = max(h, o, c), min(l, o, c)
        bars.append({"d": str(pd.Timestamp(ts).date()), "o": _num(o), "h": _num(h), "l": _num(l), "c": _num(c),
                     "v": _vol(r.get("volume"))})
    return {"timeframe": "D1", "source": source, "levels_in": levels_in, "bars": bars}


def ohlc_problems(block: dict, n: int = N_BARS) -> list[str]:
    """Consistency checks of an ``ohlc`` block; empty list = OK."""
    if "error" in block:
        return [f"error: {block['error']}"]
    errs = [f"missing {k}" for k in ("timeframe", "source", "levels_in", "bars") if k not in block]
    bars = block.get("bars") or []
    if not bars:
        errs.append("no bars")
    if len(bars) > n:
        errs.append(f"{len(bars)} bars > {n}")
    prev = None
    for b in bars:
        miss = [k for k in FIELDS if k not in b]
        if miss:
            errs.append(f"{b.get('d')}: missing {miss}")
            continue
        if any(b[k] is None or not np.isfinite(b[k]) for k in "ohlc"):
            errs.append(f"{b['d']}: null price")
            continue
        if b["h"] < max(b["o"], b["c"]) or b["l"] > min(b["o"], b["c"]) or b["l"] > b["h"]:
            errs.append(f"{b['d']}: h/l outside o/c")
        if b["v"] is not None and b["v"] < 0:
            errs.append(f"{b['d']}: negative volume")
        if prev is not None and b["d"] <= prev:
            errs.append(f"{b['d']}: dates not strictly increasing")
        prev = b["d"]
    return errs


# --------------------------------------------------------------------------- #
# H4 candles (``ohlc_h4`` block)
# --------------------------------------------------------------------------- #
N_H4 = 120
H4 = pd.Timedelta(hours=4)
H4_FIELDS = ("t", "d", "o", "h", "l", "c", "v")


def h4_bars(bars: pd.DataFrame, tz: str = "UTC", roll_hour: float = 0.0, src_tz: str = "UTC") -> pd.DataFrame:
    """4-hour OHLCV from intraday bars, buckets anchored on the session roll in exchange time.

    Index = bucket start, naive wall-clock time in ``tz`` (CME roll 17 -> 17:00, 21:00, 01:00, ...;
    roll 0 -> 00:00, 04:00, 08:00, ...). Column ``date`` = trading date, same convention as ``daily_bars``.
    """
    from .periods import to_local, trading_dates

    b = bars.dropna(subset=["open", "high", "low", "close"])
    wall = to_local(b.index, tz, src_tz).tz_localize(None)
    off = pd.Timedelta(hours=roll_hour)
    start = (wall - off).floor("4h") + off
    g = b.groupby(start)
    out = pd.DataFrame({
        "open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(), "close": g["close"].last(),
        "volume": g["volume"].sum() if "volume" in b else np.nan,
    })
    td = pd.Series(trading_dates(b.index, tz, roll_hour, src_tz), index=start)
    out["date"] = td.groupby(level=0).first()
    out.index.name = "start"
    return out.sort_index()


def h4_closed(h4: pd.DataFrame, tz: str, close_tz: str, close: str, now: Optional[datetime] = None) -> np.ndarray:
    """True for H4 bars that are finished: the 4 hours have passed, or (for the bucket holding the
    session close) the session closed ``UNCLOSED_GRACE`` ago. ``close`` is HH:MM in ``close_tz``."""
    from datetime import time, timezone

    from .mfi import UNCLOSED_GRACE

    now = pd.Timestamp(now or datetime.now(timezone.utc))
    now = now.tz_localize("UTC") if now.tzinfo is None else now.tz_convert("UTC")
    hh, mm = map(int, close.split(":"))
    keep = []
    for s in h4.index:
        s0 = pd.Timestamp(s).tz_localize(tz, ambiguous=True, nonexistent="shift_forward")
        end = (pd.Timestamp(s) + H4).tz_localize(tz, ambiguous=True, nonexistent="shift_forward")
        cl = pd.Timestamp(datetime.combine(s0.tz_convert(close_tz).date(), time(hh, mm))).tz_localize(close_tz)
        if s0 < cl < end:
            end = cl + UNCLOSED_GRACE
        keep.append(end <= now)
    return np.asarray(keep, dtype=bool)


def ohlc_h4_block(bars: pd.DataFrame, source: str, levels_in: str, tz: str, roll_hour: float,
                  close_tz: str, close: str, shift: float = 0.0, n: int = N_H4,
                  now: Optional[datetime] = None, src_tz: str = "UTC") -> dict:
    """``ohlc_h4`` block: last ``n`` finished H4 candles, ``t`` = bucket start in exchange time ``tz``.

    ``forming``: the H4 candle still in progress (the last bucket, if not finished), same fields plus
    ``last`` = start of the newest source bar in it (exchange time ``tz``); ``None`` when every bucket is
    closed. It is only for drawing: ``bars`` (and MFI / divergence) never include it.
    """
    from .periods import to_local

    h4 = h4_bars(bars, tz, roll_hour, src_tz)
    closed = h4_closed(h4, tz, close_tz, close, now=now)
    forming = None
    if len(h4) and not closed[-1]:
        ts, r = h4.index[-1], h4.iloc[-1]
        b = bars.dropna(subset=["open", "high", "low", "close"])
        last = to_local(b.index[-1:], tz, src_tz).tz_localize(None)[0]
        forming = dict(_h4_row(ts, r, shift), last=f"{pd.Timestamp(last):%Y-%m-%d %H:%M}")
    out = [_h4_row(ts, r, shift) for ts, r in h4[closed].tail(n).iterrows()]
    return {"timeframe": "H4", "tz": tz, "source": source, "levels_in": levels_in, "bars": out,
            "forming": forming}


def _h4_row(ts, r, shift: float) -> dict:
    o, h, l, c = (float(r[k]) + shift for k in ("open", "high", "low", "close"))
    h, l = max(h, o, c), min(l, o, c)
    return {"t": f"{pd.Timestamp(ts):%Y-%m-%d %H:%M}", "d": str(pd.Timestamp(r["date"]).date()),
            "o": _num(o), "h": _num(h), "l": _num(l), "c": _num(c), "v": _vol(r.get("volume"))}


def ohlc_h4_problems(block: dict, n: int = N_H4) -> list[str]:
    """Consistency checks of an ``ohlc_h4`` block; empty list = OK."""
    if "error" in block:
        return [f"error: {block['error']}"]
    errs = [f"missing {k}" for k in ("timeframe", "tz", "source", "levels_in", "bars") if k not in block]
    bars = block.get("bars") or []
    if not bars:
        errs.append("no bars")
    if len(bars) > n:
        errs.append(f"{len(bars)} bars > {n}")
    prev = None
    for b in bars:
        miss = [k for k in H4_FIELDS if k not in b]
        if miss:
            errs.append(f"{b.get('t')}: missing {miss}")
            continue
        if any(b[k] is None or not np.isfinite(b[k]) for k in "ohlc"):
            errs.append(f"{b['t']}: null price")
            continue
        if b["h"] < max(b["o"], b["c"]) or b["l"] > min(b["o"], b["c"]):
            errs.append(f"{b['t']}: h/l outside o/c")
        if prev is not None and (b["t"] <= prev[0] or b["d"] < prev[1]):
            errs.append(f"{b['t']}: times not increasing")
        prev = (b["t"], b["d"])
    f = block.get("forming")
    if f:
        miss = [k for k in H4_FIELDS + ("last",) if k not in f]
        if miss:
            errs.append(f"forming: missing {miss}")
        elif any(f[k] is None or not np.isfinite(f[k]) for k in "ohlc"):
            errs.append("forming: null price")
        elif f["h"] < max(f["o"], f["c"]) or f["l"] > min(f["o"], f["c"]):
            errs.append("forming: h/l outside o/c")
        elif prev is not None and f["t"] <= prev[0]:
            errs.append("forming: not after the last closed bar")
    return errs
