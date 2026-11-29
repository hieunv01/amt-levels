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
    ax2.axhspan(80, 100, color=ZONE_COLOR, alpha=0.25, lw=0)
    ax2.axhspan(0, 20, color=ZONE_COLOR, alpha=0.25, lw=0)
    for lv, ls in ((20, "--"), (50, ":"), (80, "--")):
        ax2.axhline(lv, color="#555", lw=0.8, ls=ls)
    ax2.plot(d, m, color=MFI_COLOR, lw=1.4)
    if not np.isnan(m[-1]):
        ax2.annotate(f"{m[-1]:.1f}", xy=(d[-1], m[-1]), xytext=(6, 0), textcoords="offset points",
                     fontsize=8.5, va="center")
    ax2.set_ylim(0, 100)
    ax2.set_yticks([0, 20, 50, 80, 100])
    ax2.set_ylabel(f"MFI({block.get('period', 14)})", fontsize=8.5)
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


UP_COLOR = "#2f9e6e"
DOWN_COLOR = PRICE_COLOR


def plot_h4(block: dict, weeks: Sequence[dict] = (), ref: Optional[dict] = None, title: str = "",
            path: Optional[str] = None):
    """H4 candles from an ``ohlc_h4`` block, with each week's value area shaded over its own sessions.

    ``weeks``: dicts with ``start``/``end`` (trading dates), ``poc``/``vah``/``val``, ``complete``; a
    developing week is drawn hatched. ``ref``: the reference (last completed) week, whose POC/VAH/VAL are
    extended to the right edge and labelled. Candles are placed by index (no gaps for nights / weekends);
    vertical lines separate weeks. Same canvas (16 x 6.5 in, dpi 130) as the other images.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bars = block.get("bars") or []
    if not bars:
        raise ValueError("no H4 bars to plot")
    o, h, l, c = (np.array([b[k] for b in bars], float) for k in "ohlc")
    days = pd.to_datetime([b["d"] for b in bars])
    x = np.arange(len(bars))
    fig, ax = plt.subplots(figsize=(16, 6.5))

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

    # week separators and one date label per trading week
    wk = days.to_period("W-SUN")
    first = np.r_[0, np.flatnonzero(wk[1:] != wk[:-1]) + 1]
    for i in first[1:]:
        ax.axvline(i - 0.5, color="#d3d1c7", lw=0.8)
    ax.set_xticks(first, [f"{days[i]:%d/%m}" for i in first])

    lo, hi = np.nanmin(l), np.nanmax(h)
    if ref and ref.get("vah") is not None:
        lo, hi = min(lo, ref["val"]), max(hi, ref["vah"])
        x0 = len(bars) - 0.5
        if ref.get("start") is not None:
            ri = np.flatnonzero(days >= pd.Timestamp(ref["start"]))
            x0 = ri[0] - 0.5 if len(ri) else x0
        gap = (hi - lo) * 0.03
        labels = sorted(((ref["val"], "VAL", "#555"), (ref["poc"], "POC", POC_COLOR), (ref["vah"], "VAH", "#555")))
        last_y = -np.inf
        for y, t, cc in labels:
            ax.hlines(y, x0, len(bars) + 0.5, color=cc, lw=1.1 if t == "POC" else 0.9, ls="-" if t == "POC" else "--")
            last_y = max(y, last_y + gap)
            ax.annotate(f"{t} {y:,.2f}", xy=(len(bars) + 0.5, y), xytext=(len(bars) + 1.5, last_y), fontsize=8,
                        va="center", ha="left", annotation_clip=False,
                        arrowprops=dict(arrowstyle="-", lw=0.5, color="#888"))
    ax.annotate(f"{c[-1]:,.2f}", xy=(x[-1], c[-1]), xytext=(8, 0), textcoords="offset points", fontsize=8.5,
                va="center", color=UP_COLOR if up[-1] else DOWN_COLOR)
    pad = (hi - lo) * 0.04
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_xlim(-1, len(bars) + 0.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8)
    ax.grid(axis="y", color="#e6e4dd", lw=0.6)
    if title:
        fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.subplots_adjust(right=0.92)
    if path:
        fig.savefig(path, dpi=130)
        plt.close(fig)
    return fig
