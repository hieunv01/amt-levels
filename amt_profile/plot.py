"""Matplotlib view: last N profiles side by side, plus daily closes of each period."""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd

from .profile import Profile

VA_COLOR = "#6250d6"
OUT_COLOR = "#b4b2a9"
POC_COLOR = "#2a78d6"
PRICE_COLOR = "#e34948"


def plot_profiles(profiles: Sequence[Profile], daily: Optional[pd.DataFrame] = None, last: int = 4,
                  title: str = "", path: Optional[str] = None, cfd_shift: float = 0.0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ps = list(profiles)[-last:]
    if not ps:
        raise ValueError("no profiles to plot")
    if cfd_shift:
        ps = [p.shifted(cfd_shift) for p in ps]
    lo = min(p.prices[0] for p in ps)
    hi = max(p.prices[-1] + p.row_size for p in ps)
    fig, axes = plt.subplots(1, len(ps), figsize=(3.2 * len(ps), 6.5), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, p in zip(axes, ps):
        inva = np.zeros(len(p.volumes), dtype=bool)
        inva[p.va_lo_idx:p.va_hi_idx + 1] = True
        ax.barh(p.prices + p.row_size / 2, p.volumes, height=p.row_size,
                color=np.where(inva, VA_COLOR, OUT_COLOR), alpha=0.85, linewidth=0)
        xmax = p.volumes.max()
        ax.set_xlim(0, xmax * 1.55)
        ax.axhline(p.poc, color=POC_COLOR, lw=1.4, xmax=1 / 1.55)
        ax.axhline(p.vah, color="#555", lw=0.9, ls="--", xmax=1 / 1.55)
        ax.axhline(p.val, color="#555", lw=0.9, ls="--", xmax=1 / 1.55)
        # labels in the right margin, pushed apart so they never overlap
        gap = (hi - lo) * 0.028
        labels = sorted(((p.val, "VAL"), (p.poc, "POC"), (p.vah, "VAH")))
        ys, last_y = [], -np.inf
        for y, _ in labels:
            last_y = max(y, last_y + gap)
            ys.append(last_y)
        for (y, t), yl in zip(labels, ys):
            ax.annotate(f"{t} {y:,.1f}", xy=(xmax, y), xytext=(xmax * 1.03, yl), fontsize=7.5,
                        va="center", ha="left", arrowprops=dict(arrowstyle="-", lw=0.5, color="#888"))
        if daily is not None and p.start is not None:
            d = daily.loc[pd.Timestamp(p.start):pd.Timestamp(p.end)]
            if len(d):
                xs = np.linspace(xmax * 0.15, xmax * 0.95, len(d))
                ax.plot(xs, d["close"].to_numpy() + cfd_shift, color=PRICE_COLOR, lw=1, marker="o", ms=2.5)
        state = "" if p.complete else " (đang hình thành)"
        mig = p.meta.get("migration", "")
        ax.set_title(f"{p.label}{state}\n{p.meta.get('shape', '')}  {mig}", fontsize=8.5)
        ax.set_xticks([])
        ax.set_ylim(lo, hi)
        ax.spines[["top", "right", "bottom"]].set_visible(False)
    if title:
        fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=130)
        plt.close(fig)
    return fig


MFI_COLOR = POC_COLOR
ZONE_COLOR = "#b4b2a9"


def plot_mfi(block: dict, title: str = "", path: Optional[str] = None):
    """Two panels from an ``mfi`` JSON block: close of the MFI ticker (top), MFI with 20/50/80 (bottom).
    Same canvas (16 x 6.5 in, dpi 130) and default fonts as the weekly profile image."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    s = block.get("series") or []
    if not s:
        raise ValueError("no MFI series to plot")
    d = pd.to_datetime([x["d"] for x in s])
    c = np.array([np.nan if x["c"] is None else x["c"] for x in s], float)
    m = np.array([np.nan if x["mfi"] is None else x["mfi"] for x in s], float)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 6.5), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    ax1.plot(d, c, color=PRICE_COLOR, lw=1.2, marker="o", ms=2.5)
    ax1.annotate(f"{c[-1]:,.2f}", xy=(d[-1], c[-1]), xytext=(6, 0), textcoords="offset points",
                 fontsize=8.5, va="center")
    ax1.set_ylabel("close", fontsize=8.5)
    _mfi_axes(ax2, d, m, block)
    dp = block.get("divergence_points") or []
    if block.get("divergence") and len(dp) == 2:
        xs = pd.to_datetime([p["d"] for p in dp])
        # price panel: the swing's wick (low for bullish, high for bearish), older blocks only carry "c"
        ys = [p.get("p", p["c"]) for p in dp]
        at = {x: i for i, x in enumerate(d)}
        conf = [pd.Timestamp(p["confirm_d"]) for p in dp if p.get("confirm_d")]
        cx = [x for x in conf if x in at]
        _divergence_lines(ax1, ax2, xs, ys, [p["mfi"] for p in dp], block["divergence"],
                          confirm=(cx, [c[at[x]] for x in cx]))
    for ax in (ax1, ax2):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
        ax.grid(axis="y", color="#e6e4dd", lw=0.6)
    if title:
        fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=130)
        plt.close(fig)
    return fig


FORMING_CLEAR = 9   # closed candles left of the forming one that its label spans (kept clear of)
UP_COLOR = "#2f9e6e"
DOWN_COLOR = PRICE_COLOR
DIV_COLOR = {"bearish": DOWN_COLOR, "bullish": UP_COLOR}


def _mfi_axes(ax, x, m, block: dict):
    """MFI panel: 20/50/80 lines, shaded extremes, last value."""
    ax.axhspan(80, 100, color=ZONE_COLOR, alpha=0.25, lw=0)
    ax.axhspan(0, 20, color=ZONE_COLOR, alpha=0.25, lw=0)
    for lv, ls in ((20, "--"), (50, ":"), (80, "--")):
        ax.axhline(lv, color="#555", lw=0.8, ls=ls)
    ax.plot(x, m, color=MFI_COLOR, lw=1.4)
    ok = np.flatnonzero(~np.isnan(m))
    if len(ok):
        ax.annotate(f"{m[ok[-1]]:.1f}", xy=(x[ok[-1]], m[ok[-1]]), xytext=(6, 0), textcoords="offset points",
                    fontsize=8.5, va="center")
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 20, 50, 80, 100])
    ax.set_ylabel(f"MFI({block.get('period', 14)}) {block.get('timeframe', '')}", fontsize=8.5)


def _divergence_lines(ax_price, ax_mfi, xs, ps, ms, kind: str, confirm=None):
    """Line between the two swing points on the price panel (at the swing wicks ``ps``) and on the MFI
    panel, labelled. ``confirm`` = (xs, ys): a small mark just beyond the wick of each confirmation bar
    (a triangle pointing up under the low for bullish, down over the high for bearish)."""
    from matplotlib.transforms import offset_copy

    col = DIV_COLOR.get(kind, "#555")
    ax_price.plot(xs, ps, color=col, lw=1.6, marker="o", ms=4, zorder=5)
    if confirm and len(confirm[0]):
        bull = kind == "bullish"
        tr = offset_copy(ax_price.transData, fig=ax_price.figure, y=-6 if bull else 6, units="points")
        ax_price.plot(confirm[0], confirm[1], ls="none", color=col, marker="^" if bull else "v", ms=5,
                      transform=tr, zorder=5)
    ax_mfi.plot(xs, ms, color=col, lw=1.6, marker="o", ms=4, zorder=5)
    ax_mfi.annotate(f"phân kỳ {'giảm' if kind == 'bearish' else 'tăng'}", xy=(xs[-1], ms[-1]),
                    xytext=(0, 9 if kind == "bearish" else -12), textcoords="offset points",
                    fontsize=8, ha="center", color=col)


MIN_TICK_GAP = 5    # candles between two date labels on the x axis, below which the first one is dropped
LABEL_GAP = 0.035   # min vertical distance between right-margin labels, as a share of the price range


def _stack_labels(rows, gap: float):
    """Text y for labels sorted by price: each at its own price, pushed apart to at least ``gap``,
    spread evenly around the cluster so a label moves as little as possible."""
    ys = [r[0] for r in rows]
    out = list(ys)
    for _ in range(50):   # relax: push neighbours apart symmetrically until no pair is closer than gap
        moved = False
        for i in range(1, len(out)):
            d = out[i] - out[i - 1]
            if d < gap - 1e-9:
                shift = (gap - d) / 2
                out[i - 1] -= shift
                out[i] += shift
                moved = True
        if not moved:
            break
    return rows, out


def plot_h4(block: dict, weeks: Sequence[dict] = (), ref: Optional[dict] = None, mfi: Optional[dict] = None,
            title: str = "", path: Optional[str] = None):
    """H4 candles from an ``ohlc_h4`` block, with each week's value area shaded over its own sessions.

    ``weeks``: dicts with ``start``/``end`` (trading dates), ``poc``/``vah``/``val``, ``complete``; a
    developing week is drawn hatched. ``ref``: the reference (last completed) week, whose POC/VAH/VAL are
    extended to the right edge and labelled. ``mfi``: an ``mfi_h4`` block, drawn in a panel below and
    matched to the candles by ``t``; its divergence (if any) is drawn on both panels. Candles are placed
    by index (no gaps for nights / weekends); vertical lines separate weeks. A volume panel shows the
    candles' own volume, or, when they have none (cash indices), the MFI source's volume (ETF proxy).
    ``block["forming"]`` (the H4 candle still in progress), if any, is drawn hollow with a dashed outline
    right of the last closed candle and labelled; it has no MFI point.
    Canvas 16 x 6.5 in, +1.6 in with volume, +2 in with MFI, dpi 130.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker

    bars = block.get("bars") or []
    if not bars:
        raise ValueError("no H4 bars to plot")
    o, h, l, c = (np.array([b[k] for b in bars], float) for k in "ohlc")
    fm = block.get("forming")
    days = pd.to_datetime([b["d"] for b in bars] + ([fm["d"]] if fm else []))
    pos = {b["t"]: i for i, b in enumerate(bars)}
    x = np.arange(len(bars))
    edge = len(bars) + (1 if fm else 0) + 0.5   # right edge of the candle area
    has_mfi = bool(mfi and mfi.get("series"))
    # volume: the candles' own, else the MFI source's (ETF proxy for cash indices without volume)
    vol = np.array([np.nan if b.get("v") is None else b["v"] for b in bars], float)
    vol_src = block.get("source", "")
    if np.isnan(vol).all() and has_mfi:
        vol = np.full(len(bars), np.nan)
        for pt in mfi["series"]:
            if pt["t"] in pos and pt.get("v") is not None:
                vol[pos[pt["t"]]] = pt["v"]
        vol_src = mfi.get("source", "")
    has_vol = not np.isnan(vol).all()
    ratios = [3] + ([0.9] if has_vol else []) + ([1.3] if has_mfi else [])
    fig, axes = plt.subplots(len(ratios), 1, figsize=(16, 6.5 + 1.6 * has_vol + 2.0 * has_mfi), sharex=True,
                             gridspec_kw={"height_ratios": ratios})
    axes = list(np.atleast_1d(axes))
    ax = axes[0]
    axv = axes[1] if has_vol else None
    ax2 = axes[-1] if has_mfi else None

    for w in weeks:
        if w.get("start") is None or w.get("vah") is None:
            continue
        idx = np.flatnonzero((days >= pd.Timestamp(w["start"])) & (days <= pd.Timestamp(w["end"])))
        if not len(idx):
            continue
        x0, x1 = idx[0] - 0.5, idx[-1] + 0.5
        done = w.get("complete", True)
        ax.fill_between([x0, x1], w["val"], w["vah"], color=VA_COLOR, alpha=0.13 if done else 0.07, lw=0,
                        hatch=None if done else "///", edgecolor=VA_COLOR)
        ax.hlines(w["poc"], x0, x1, color=POC_COLOR, lw=1.2, ls="-" if done else ":")

    up = c >= o
    col = np.where(up, UP_COLOR, DOWN_COLOR)
    ax.vlines(x, l, h, color=col, lw=0.8)
    body = np.maximum(np.abs(c - o), (np.nanmax(h) - np.nanmin(l)) * 0.0015)
    ax.bar(x, body, bottom=np.minimum(o, c), width=0.65, color=col, lw=0)
    if fm:  # candle still in progress: hollow, dashed outline, labelled
        xf, fcol = len(bars), UP_COLOR if fm["c"] >= fm["o"] else DOWN_COLOR
        ax.vlines(xf, fm["l"], fm["h"], color=fcol, lw=0.8, ls=(0, (2, 1.5)))
        ax.bar(xf, max(abs(fm["c"] - fm["o"]), body.min()), bottom=min(fm["o"], fm["c"]), width=0.65,
               facecolor=fcol, alpha=0.4, edgecolor=fcol, lw=1.0, ls="--")
        # label right-aligned on the forming candle, above or below the candles it spans (the side
        # closer to the forming candle), with a thin leader line to it: never over candles or the
        # right-edge price / VAH / POC / VAL labels
        span = np.nanmax(np.r_[h, fm["h"]]) - np.nanmin(np.r_[l, fm["l"]])
        up_y = max(np.nanmax(h[-FORMING_CLEAR:]), fm["h"]) + span * 0.03
        dn_y = min(np.nanmin(l[-FORMING_CLEAR:]), fm["l"]) - span * 0.03
        above = up_y - fm["h"] <= fm["l"] - dn_y
        label_y = up_y if above else dn_y
        ax.annotate(f"đang chạy (1h cuối {fm['last'][-5:]})", xy=(xf, fm["h"] if above else fm["l"]),
                    xytext=(xf + 0.3, label_y), textcoords="data", fontsize=7.5, ha="right",
                    va="bottom" if above else "top", color="#666",
                    arrowprops=dict(arrowstyle="-", lw=0.6, color="#999", shrinkA=0, shrinkB=2))

    # week separators and one date label per trading week
    wk = days.to_period("W-SUN")
    first = np.r_[0, np.flatnonzero(wk[1:] != wk[:-1]) + 1]
    for a in axes:
        for i in first[1:]:
            a.axvline(i - 0.5, color="#d3d1c7", lw=0.8)
    # a partial week at the left edge (a few candles) would put its date right on top of the next one
    ticks = first[1:] if len(first) > 1 and first[1] - first[0] < MIN_TICK_GAP else first
    axes[-1].set_xticks(ticks, [f"{days[i]:%d/%m}" for i in ticks])

    if has_vol:
        axv.bar(x, np.nan_to_num(vol), width=0.65, color=col, alpha=0.6, lw=0)
        fv = fm.get("v") if fm and vol_src == block.get("source", "") else None
        if fv is not None:
            axv.bar(len(bars), fv, width=0.65, facecolor=fcol, alpha=0.4, edgecolor=fcol, lw=1.0, ls="--")
        vmax = max(np.nanmax(vol), fv or 0)
        axv.set_ylim(0, vmax * 1.1)
        div, unit = next(((d, u) for d, u in ((1e9, "B"), (1e6, "M"), (1e3, "K")) if vmax >= d), (1, ""))
        axv.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda y, _: f"{y / div:g}{unit}" if y else "0"))
        axv.set_ylabel("volume", fontsize=8.5)
        axv.set_title(f"Volume H4: {vol_src}", fontsize=8.5, loc="left")

    lo, hi = np.nanmin(l), np.nanmax(h)
    if fm:  # room for the "đang chạy" label (one line of text beyond label_y)
        lo, hi = min(lo, fm["l"], label_y - span * 0.05), max(hi, fm["h"], label_y + span * 0.05)
    # right margin labels: last price + reference POC/VAH/VAL, stacked so none overlap
    lx, lc, lup = (len(bars), fm["c"], fm["c"] >= fm["o"]) if fm else (x[-1], c[-1], up[-1])
    labels = [(lc, f"{lc:,.2f}", UP_COLOR if lup else DOWN_COLOR, lx)]
    if ref and ref.get("vah") is not None:
        lo, hi = min(lo, ref["val"]), max(hi, ref["vah"])
        x0 = len(bars) - 0.5
        if ref.get("start") is not None:
            ri = np.flatnonzero(days >= pd.Timestamp(ref["start"]))
            x0 = ri[0] - 0.5 if len(ri) else x0
        for y, t, cc in ((ref["val"], "VAL", "#555"), (ref["poc"], "POC", POC_COLOR), (ref["vah"], "VAH", "#555")):
            ax.hlines(y, x0, edge, color=cc, lw=1.1 if t == "POC" else 0.9, ls="-" if t == "POC" else "--")
            labels.append((y, f"{t} {y:,.2f}", cc, edge))
    for (y, text, cc, ax_x), ty in zip(*_stack_labels(sorted(labels, key=lambda r: r[0]), (hi - lo) * LABEL_GAP)):
        ax.annotate(text, xy=(ax_x, y), xytext=(edge + 1, ty), fontsize=8.5 if ax_x != edge else 8, va="center",
                    ha="left", color=cc if ax_x != edge else "black", annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", lw=0.5, color="#888", shrinkA=0, shrinkB=0))
    pad = (hi - lo) * 0.04
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_xlim(-1, edge)

    if has_mfi:
        m = np.full(len(bars), np.nan)
        for pt in mfi["series"]:
            if pt["t"] in pos and pt["mfi"] is not None:
                m[pos[pt["t"]]] = pt["mfi"]
        _mfi_axes(ax2, x, m, mfi)
        dp = mfi.get("divergence_points") or []
        if mfi.get("divergence") and len(dp) == 2 and all(p["t"] in pos for p in dp):
            xs = [pos[p["t"]] for p in dp]
            # price panel: the wick of the drawn candle with the same t (low for bullish, high for bearish).
            # Same ticker: equals the swing's own "p"; ETF proxy: the index candle at the ETF swing time.
            wick = l if mfi["divergence"] == "bullish" else h
            cx = [pos[p["confirm_t"]] for p in dp if p.get("confirm_t") in pos]
            _divergence_lines(ax, ax2, xs, [wick[i] for i in xs], [p["mfi"] for p in dp], mfi["divergence"],
                              confirm=(cx, [wick[i] for i in cx]))
        src = mfi.get("source") or ""
        ax2.set_title(f"MFI({mfi.get('period', 14)}) H4: {src}" + (f"  |  {mfi['error']}" if mfi.get("error") else ""),
                      fontsize=8.5, loc="left")

    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
        a.tick_params(labelsize=8)
        a.grid(axis="y", color="#e6e4dd", lw=0.6)
    if title:
        fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.subplots_adjust(right=0.92)
    if path:
        fig.savefig(path, dpi=130)
        plt.close(fig)
    return fig
