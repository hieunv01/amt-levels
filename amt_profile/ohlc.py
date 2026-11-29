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
