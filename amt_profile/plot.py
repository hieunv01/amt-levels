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
