"""Money Flow Index (MFI) on D1 / H4 bars, with zone / cross / divergence reads.

MFI needs real volume. Yahoo reports zero volume for most cash indices, so for
``yf_kind="tpo"`` presets the MFI is computed on a futures/ETF proxy, taking OHLC
AND volume from the same ticker so the indicator stays self-consistent.
"""
from __future__ import annotations

from datetime import datetime, time, timedelta, timezone
from typing import Optional, Sequence

import numpy as np
import pandas as pd

PERIOD = 14
N_SERIES = 60
DIV_WINDOW_D1 = 30           # bars searched for confirmed swings (divergence), D1
DIV_WINDOW_H4 = 40           # same, H4
DIV_METHOD = "confirmed_swing"
MAX_BAD_VOLUME = 0.20       # share of sessions with 0/NaN volume above which a ticker is rejected
UNCLOSED_GRACE = timedelta(minutes=20)

# Volume source per symbol: candidates tried in order, (ticker, kind, exchange tz, session close).
# kind: "futures" / "cash" / "etf" (the preset's own ticker) or "etf proxy" (stand-in for a cash index).
# Checked 2026-11: 2833.HK (all-zero volume) and 3040.HK (54% zero-volume sessions) were rejected.
MFI_SOURCES: dict[str, list[tuple[str, str, str, str]]] = {
    "ES":  [("ES=F", "futures", "America/Chicago", "16:00")],
    "NQ":  [("NQ=F", "futures", "America/Chicago", "16:00")],
    "YM":  [("YM=F", "futures", "America/Chicago", "16:00")],
    "RTY": [("RTY=F", "futures", "America/Chicago", "16:00")],
    "NKD": [("NKD=F", "futures", "America/Chicago", "16:00")],
    "NIY": [("NIY=F", "futures", "America/Chicago", "16:00")],
    "KOSPI":  [("^KS11", "cash", "Asia/Seoul", "15:30")],
    "CSI300": [("000300.SS", "cash", "Asia/Shanghai", "15:00")],
    "A50":    [("2823.HK", "etf", "Asia/Hong_Kong", "16:10")],
    "HSI":    [("2800.HK", "etf proxy", "Asia/Hong_Kong", "16:10")],
    "HSCEI":  [("2828.HK", "etf proxy", "Asia/Hong_Kong", "16:10")],
    "HSTECH": [("3033.HK", "etf proxy", "Asia/Hong_Kong", "16:10"), ("3032.HK", "etf proxy", "Asia/Hong_Kong", "16:10"),
               ("3067.HK", "etf proxy", "Asia/Hong_Kong", "16:10")],
    "SPI":    [("STW.AX", "etf proxy", "Australia/Sydney", "16:12"), ("IOZ.AX", "etf proxy", "Australia/Sydney", "16:12")],
    "FDAX":   [("EXS1.DE", "etf proxy", "Europe/Berlin", "17:35"), ("DBXD.DE", "etf proxy", "Europe/Berlin", "17:35")],
    "FESX":   [("EXW1.DE", "etf proxy", "Europe/Berlin", "17:35"), ("FEZ", "etf proxy", "America/New_York", "16:00")],
    "Z":      [("ISF.L", "etf proxy", "Europe/London", "16:35"), ("VUKE.L", "etf proxy", "Europe/London", "16:35")],
    "CAC40":  [("CAC.PA", "etf proxy", "Europe/Paris", "17:35"), ("C40.PA", "etf proxy", "Europe/Paris", "17:35")],
    "IBEX35": [("BBVAI.MC", "etf proxy", "Europe/Madrid", "17:35"), ("LYXIB.MC", "etf proxy", "Europe/Madrid", "17:35")],
    "FTSEMIB": [("ETFMIB.MI", "etf proxy", "Europe/Rome", "17:35"), ("IMIB.MI", "etf proxy", "Europe/Rome", "17:35")],
}


# --------------------------------------------------------------------------- #
# Core maths
# --------------------------------------------------------------------------- #
def mfi_series(daily: pd.DataFrame, n: int = PERIOD) -> pd.Series:
    """MFI(n) for every bar; NaN for the first n bars and wherever both flow sums are 0.

    TP = (H+L+C)/3, raw flow = TP x volume. A bar's flow is positive if TP > previous TP,
    negative if TP < previous TP, ignored if equal. MFI = 100 - 100/(1 + pos/neg) over the last
    n bars; neg = 0 -> 100; pos = neg = 0 -> NaN.
    """
    tp = (daily["high"] + daily["low"] + daily["close"]) / 3.0
    raw = tp * daily["volume"].fillna(0.0)
    d = tp.diff()
    pos = raw.where(d > 0, 0.0)
    neg = raw.where(d < 0, 0.0)
    pos.iloc[0] = neg.iloc[0] = np.nan          # first bar has no previous TP
    ps = pos.rolling(n, min_periods=n).sum()
    ns = neg.rolling(n, min_periods=n).sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        m = 100.0 - 100.0 / (1.0 + ps / ns)
    m = m.where(ns > 0, np.where(ps > 0, 100.0, np.nan))
    m[ps.isna() | ns.isna()] = np.nan
    return m.astype(float)


def zone(v: Optional[float]) -> Optional[str]:
    if v is None:
        return None
    return "overbought" if v > 80 else "oversold" if v < 20 else "neutral"


def cross(prev: Optional[float], cur: Optional[float]) -> Optional[str]:
    """Level crossed between the last two sessions. If several are crossed in one session, the one
    nearest the current value is reported (highest going up, lowest going down)."""
    if prev is None or cur is None:
        return None
    if cur > prev:
        for lv in (80, 50, 20):
            if prev < lv <= cur:
                return f"above_{lv}"
    elif cur < prev:
        for lv in (20, 50, 80):
            if prev > lv >= cur:
                return f"below_{lv}"
    return None


def confirmed_swings(h: Sequence[float], l: Sequence[float], c: Sequence[float]) -> list[tuple[str, int, int]]:
    """Alternating swing lows / highs confirmed by a later close, as ``(kind, p, conf)``.

    ``kind`` is "low" or "high", ``p`` the bar that makes the swing, ``conf`` the bar that confirms it.
    Low candidate = lowest low since the last confirmed high (or the start); it is confirmed by the first
    later bar that closes above the candidate bar's HIGH. High candidate = highest high since the last
    confirmed low; confirmed by the first later bar that closes below the candidate bar's LOW. After a
    low only a high is searched for (among bars after the low), and vice versa. At the start both are
    tracked and the first to confirm wins (the earlier swing bar if both confirm on the same bar).
    Equal lows / highs keep the earlier bar. Unconfirmed candidates are not returned.
    """
    h, l, c = (np.asarray(x, float) for x in (h, l, c))
    out: list[tuple[str, int, int]] = []
    want = None                     # None: both, "low" / "high": only that one
    lo = hi = None
    for i in range(len(c)):
        if want in (None, "low") and not np.isnan(l[i]) and (lo is None or l[i] < l[lo]):
            lo = i
        if want in (None, "high") and not np.isnan(h[i]) and (hi is None or h[i] > h[hi]):
            hi = i
        ok_lo = want in (None, "low") and lo is not None and lo < i and c[i] > h[lo]
        ok_hi = want in (None, "high") and hi is not None and hi < i and c[i] < l[hi]
        if ok_lo and ok_hi:
            ok_lo, ok_hi = lo < hi, hi < lo
        if ok_lo:
            out.append(("low", lo, i))
            want, p = "high", lo
        elif ok_hi:
            out.append(("high", hi, i))
            want, p = "low", hi
        else:
            continue
        # new candidate: extreme of the bars after the swing just confirmed, up to and including this one
        lo = hi = None
        for j in range(p + 1, i + 1):
            if want == "high" and not np.isnan(h[j]) and (hi is None or h[j] > h[hi]):
                hi = j
            if want == "low" and not np.isnan(l[j]) and (lo is None or l[j] < l[lo]):
                lo = j
    return out


def divergence_points(o: Sequence[float], h: Sequence[float], l: Sequence[float], c: Sequence[float],
                      mfi: Sequence[float], window: int = DIV_WINDOW_D1) -> Optional[tuple[str, int, int, int, int]]:
    """``(kind, p1, p2, c1, c2)`` of the divergence found by ``divergence``: p = swing bars, c = their
    confirmation bars, all indexing the full input. ``o`` is accepted for a complete OHLC signature."""
    n = len(c)
    off = max(n - window, 0)
    h, l, c, m = (np.asarray(x, float)[off:] for x in (h, l, c, mfi))
    sw = confirmed_swings(h, l, c)
    found = []
    for kind, name in (("low", "bullish"), ("high", "bearish")):
        pts = [(p, k) for t, p, k in sw if t == kind and not np.isnan(m[p])][-2:]
        if len(pts) < 2:
            continue
        (p1, c1), (p2, c2) = pts
        bull = kind == "low" and l[p2] < l[p1] and m[p2] > m[p1]
        bear = kind == "high" and h[p2] > h[p1] and m[p2] < m[p1]
        if bull or bear:
            found.append((c2, name, p1, p2, c1))
    if not found:
        return None
    c2, name, p1, p2, c1 = max(found)
    return name, p1 + off, p2 + off, c1 + off, c2 + off


def divergence(o: Sequence[float], h: Sequence[float], l: Sequence[float], c: Sequence[float],
               mfi: Sequence[float], window: int = DIV_WINDOW_D1) -> Optional[str]:
    """Divergence on candle-confirmed swings (``confirmed_swings``) of the last ``window`` bars.
    Bullish: the last two confirmed lows with a valid MFI make a lower low (by the low wick) while MFI at
    the later one is higher. Bearish: mirror on confirmed highs (high wick, lower MFI). If both appear,
    the one whose later swing was confirmed more recently wins."""
    r = divergence_points(o, h, l, c, mfi, window)
    return r[0] if r else None


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def drop_unclosed(daily: pd.DataFrame, tz: str, close: str, now: Optional[datetime] = None) -> pd.DataFrame:
    """Drop the last bar if its session has not closed yet (exchange local time)."""
    if not len(daily):
        return daily
    now = (now or datetime.now(timezone.utc)).astimezone(pd.Timestamp.now(tz=tz).tzinfo)
    last = pd.Timestamp(daily.index[-1]).date()
    hh, mm = map(int, close.split(":"))
    end = pd.Timestamp(datetime.combine(last, time(hh, mm))).tz_localize(tz) + UNCLOSED_GRACE
    if last > now.date() or pd.Timestamp(now) < end:
        return daily.iloc[:-1]
    return daily


def load_daily_yf(ticker: str, period: str = "1y") -> pd.DataFrame:
    import yfinance as yf  # optional dependency

    df = yf.download(ticker, period=period, interval="1d", auto_adjust=False, progress=False)
    if df is None or df.empty:
        raise RuntimeError(f"yfinance returned no daily data for {ticker}")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]]
    idx = pd.DatetimeIndex(df.index)
    df.index = (idx.tz_localize(None) if idx.tz is not None else idx).normalize()
    return df.dropna(subset=["high", "low", "close"]).sort_index()


def volume_problem(daily: pd.DataFrame, lookback: int = 120) -> Optional[str]:
    """Why a ticker's D1 volume is unusable, or None. Counts sessions with 0/NaN volume plus weekdays
    missing from the data (holidays included, hence the 20% tolerance)."""
    v = daily["volume"].tail(lookback)
    if not len(v):
        return "no bars"
    zero = int(((v <= 0) | v.isna()).sum())
    if zero == len(v):
        return "volume is all 0/NaN"
    weekdays = len(pd.bdate_range(v.index[0], v.index[-1]))
    missing = max(weekdays - len(v), 0)
    bad = (zero + missing) / max(weekdays, len(v))
    if bad > MAX_BAD_VOLUME:
        return f"volume 0/NaN or session missing on {bad:.0%} of {max(weekdays, len(v))} weekdays"
    return None


# --------------------------------------------------------------------------- #
# JSON block
# --------------------------------------------------------------------------- #
def _v(x):
    """Volume for JSON: None if 0/NaN, int when whole."""
    if x is None or pd.isna(x) or float(x) <= 0:
        return None
    x = float(x)
    return int(x) if x.is_integer() else round(x, 2)


def _r(x, nd=1):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), nd)


def empty_block(source: Optional[str] = None, error: Optional[str] = None, timeframe: str = "D1") -> dict:
    out = {"period": PERIOD, "timeframe": timeframe, "source": source, "last_date": None, "value": None,
           "prev": None, "zone": None, "cross": None, "divergence": None, "divergence_points": None,
           "divergence_method": DIV_METHOD, "series": [], "error": error}
    if timeframe == "H4":
        out["last_time"] = None
    return out


def _block(bars: pd.DataFrame, source: str, n: int, n_series: int, timeframe: str, label, div_window: int) -> dict:
    m = mfi_series(bars, n)
    first = m.first_valid_index()
    if first is None:
        return empty_block(source, f"not enough data for MFI({n}): {len(bars)} bars", timeframe)
    tail = pd.DataFrame({"mfi": m, "o": bars["open"], "h": bars["high"], "l": bars["low"], "c": bars["close"],
                         "v": bars["volume"]}).loc[first:].tail(n_series)
    keys = [label(ts) for ts in tail.index]
    series = [{**k, "mfi": _r(r.mfi), "c": _r(r.c, 2), "v": _v(r.v)} for k, (_, r) in zip(keys, tail.iterrows())]
    value = series[-1]["mfi"]
    prev = series[-2]["mfi"] if len(series) > 1 else None
    out = empty_block(source, timeframe=timeframe)
    # swings on the OHLC of the MFI ticker itself (futures, cash, ETF or ETF proxy)
    dv = divergence_points(*(tail[k].to_numpy(float) for k in ("o", "h", "l", "c", "mfi")), window=div_window)
    points = None
    if dv:
        wick = tail["l" if dv[0] == "bullish" else "h"].to_numpy(float)
        points = []
        for p, k in ((dv[1], dv[3]), (dv[2], dv[4])):
            conf = {f"confirm_{key}": keys[k][key] for key in ("d", "t") if key in keys[k]}
            points.append({**series[p], "p": _r(wick[p], 2), **conf})
    out.update(last_date=series[-1]["d"], value=value, prev=prev, zone=zone(value), cross=cross(prev, value),
               divergence=dv[0] if dv else None, divergence_points=points, series=series)
    if timeframe == "H4":
        out["last_time"] = series[-1]["t"]
    if len(series) < n_series:
        out["error"] = f"only {len(series)} MFI points (wanted {n_series})"
    return out


def mfi_block(daily: pd.DataFrame, source: str, n: int = PERIOD, n_series: int = N_SERIES) -> dict:
    """The ``mfi`` JSON block from closed daily bars of ONE ticker."""
    return _block(daily, source, n, n_series, "D1", lambda ts: {"d": str(pd.Timestamp(ts).date())}, DIV_WINDOW_D1)


# --------------------------------------------------------------------------- #
# H4
# --------------------------------------------------------------------------- #
N_SERIES_H4 = 120


def h4_volume_problem(h4: pd.DataFrame, lookback: int = N_SERIES_H4) -> Optional[str]:
    """Why a ticker's H4 volume is unusable, or None (share of 0/NaN-volume H4 bars)."""
    v = h4["volume"].tail(lookback)
    if not len(v):
        return "no bars"
    zero = int(((v <= 0) | v.isna()).sum())
    if zero == len(v):
        return "volume is all 0/NaN"
    if zero / len(v) > MAX_BAD_VOLUME:
        return f"volume 0/NaN on {zero / len(v):.0%} of {len(v)} H4 bars"
    return None


def mfi_h4_block(h4: pd.DataFrame, source: str, n: int = PERIOD, n_series: int = N_SERIES_H4) -> dict:
    """The ``mfi_h4`` JSON block from closed H4 bars of ONE ticker (``ohlc.h4_bars`` output:
    index = bucket start in exchange time, column ``date`` = trading date)."""
    dates = h4["date"]
    return _block(h4, source, n, n_series, "H4",
                  lambda ts: {"t": f"{pd.Timestamp(ts):%Y-%m-%d %H:%M}", "d": str(pd.Timestamp(dates[ts]).date())},
                  DIV_WINDOW_H4)
