"""ipads_charts — helper library for IPADS-style matplotlib evaluation figures.

    import ipads_charts as ic
    ic.setup()                                  # rcParams from assets/ipads.mplstyle
    fig, axes = plt.subplots(1, 2, figsize=ic.figsize("single", aspect=2.4))
    ...
    ic.save(fig, "fig_name")                    # fig_name.pdf + fig_name.png

All sizes are absolute pt at the final column width; include the PDF with
width=\\columnwidth (single) or width=\\textwidth (double) and nothing else.
"""
from __future__ import annotations

import os
from typing import Iterable, Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
STYLE = os.path.join(_HERE, "..", "assets", "ipads.mplstyle")

PT = 1.0 / 72.0
COLUMN_PT = 240.0   # \columnwidth in USENIX/ACM two-column classes (~3.33 in)
TEXT_PT = 505.0     # \textwidth for figure* (~7.0 in)

# ---------------------------------------------------------------- palettes
PALETTES = {
    # different systems (matplotlib default; most common in the corpus)
    "tab": ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"],
    # variants / ablations of ONE system, baseline -> ours (ours darkest)
    "blues": ["#deebf7", "#9ecae1", "#6baed6", "#3182bd", "#104680"],
    # soft multi-system comparison
    "morandi": ["#82b0d2", "#fa7f6f", "#ffbe7a", "#beb8dc", "#8ecfc9", "#e7dad2"],
    # breakdowns / stacked bars
    "muted": ["#e7dad2", "#dbc0af", "#a5c2cd", "#7e8cad", "#3d3d3d"],
    # grayscale-safe bars; hatches carry identity
    "grays": ["#ffffff", "#c8c8c8", "#8c8c8c", "#3d3d3d"],
}
# accent ink for annotations only (never fills)
RED, BLUE, GREEN, GRAY = "#cc0000", "#0066cc", "#008000", "#888888"

HATCHES = ["", "///", "\\\\\\", "xxx", "...", "+++", "ooo"]
MARKERS = ["o", "s", "^", "D", "v", "x", "P"]


def palette(name_or_list="tab", n: int | None = None) -> list[str]:
    """Return n colors. For 'blues' with n < 5, take the darker end (ours darkest)."""
    cols = PALETTES[name_or_list] if isinstance(name_or_list, str) else list(name_or_list)
    if n is None:
        return list(cols)
    if isinstance(name_or_list, str) and name_or_list == "blues" and n < len(cols):
        return cols[-n:]
    if n <= len(cols):
        return cols[:n]
    # cycle if more series than colors (should be rare: corpus caps at ~6-7 series)
    return [cols[i % len(cols)] for i in range(n)]


# ---------------------------------------------------------------- setup / size
def setup(font: str = "sans", base: float | None = None) -> None:
    """Apply the IPADS style. font: 'sans' (house default) or 'serif'.
    base: override font.size (labels); ticks/legend follow at -0.5pt."""
    import logging
    logging.getLogger("fontTools").setLevel(logging.ERROR)   # macOS Helvetica .dfont chatter
    plt.style.use(STYLE)
    if font == "serif":
        mpl.rcParams["font.family"] = "serif"
        mpl.rcParams["mathtext.fontset"] = "stix"
    if base is not None:
        mpl.rcParams.update({
            "font.size": base, "axes.labelsize": base, "axes.titlesize": base,
            "xtick.labelsize": base - 0.5, "ytick.labelsize": base - 0.5,
            "legend.fontsize": base - 0.5,
        })


def figsize(span: str = "single", aspect: float | None = None,
            height_pt: float | None = None, width_pt: float | None = None):
    """Physical size in inches. span: 'single' (240pt) | 'double' (505pt) | 'custom'.
    Give either aspect (w/h; defaults 2.4 single, 4.0 double) or height_pt."""
    w = width_pt if width_pt else (COLUMN_PT if span == "single" else TEXT_PT)
    if height_pt is None:
        if aspect is None:
            aspect = 2.4 if span == "single" else 4.0
        height_pt = w / aspect
    return (w * PT, height_pt * PT)


# ---------------------------------------------------------------- bars
def grouped_bars(ax, groups: Sequence[str], series: Sequence[str], values,
                 colors=None, hatches: bool | Sequence[str] = True,
                 errors=None, width: float = 0.8, edgecolor: str = "black",
                 linewidth: float = 0.6, ours_last: bool = True, **bar_kw):
    """values: shape (len(series), len(groups)). Returns list of BarContainers
    (one per series) in series order. Legend handles = the containers."""
    values = np.asarray(values, dtype=float)
    ns, ng = values.shape
    assert ns == len(series) and ng == len(groups), "values must be (series, groups)"
    colors = colors or palette("tab" if ns > 3 or not ours_last else "blues", ns)
    if hatches is True:
        hs = HATCHES[:ns] if ns >= 3 else [""] * ns
    elif hatches is False or hatches is None:
        hs = [""] * ns
    else:
        hs = list(hatches)
    x = np.arange(ng)
    bw = width / ns
    conts = []
    for i, name in enumerate(series):
        off = (i - (ns - 1) / 2) * bw
        err = None if errors is None else np.asarray(errors, dtype=float)[i]
        c = ax.bar(x + off, values[i], bw, label=name, color=colors[i], hatch=hs[i],
                   edgecolor=edgecolor, linewidth=linewidth, yerr=err,
                   error_kw=dict(elinewidth=0.6, capsize=1.5, capthick=0.6, ecolor="black"),
                   **bar_kw)
        conts.append(c)
    ax.set_xticks(x, groups)
    ax.set_xlim(-0.5 - (1 - width) / 2, ng - 0.5 + (1 - width) / 2)
    return conts


def bar_labels(ax, containers, fmt: str = "{:.1f}", suffix: str = "", fontsize: float = 5.8,
               rotation: int = 0, pad: float = 1.2, only: Iterable[int] | None = None,
               color: str = "black", **kw):
    """Write values on top of bars. only: indices of containers to label (e.g. [ns-1]
    for ours only). Use fmt='{:.2f}', suffix='×' for speedups."""
    for i, c in enumerate(containers):
        if only is not None and i not in set(only):
            continue
        ax.bar_label(c, labels=[fmt.format(v) + suffix for v in c.datavalues],
                     fontsize=fontsize, rotation=rotation, padding=pad, color=color, **kw)


def headroom(ax, frac: float = 0.15) -> None:
    """Add headroom above the tallest artist so labels don't hit the top spine."""
    lo, hi = ax.get_ylim()
    if ax.get_yscale() == "log":
        ax.set_ylim(lo, hi * (1 + frac) ** 3)
    else:
        ax.set_ylim(min(lo, 0), hi * (1 + frac))


def stacked_bars(ax, groups: Sequence[str], components: Sequence[str], values,
                 colors=None, hatches=None, width: float = 0.6, horizontal: bool = False,
                 edgecolor: str = "black", linewidth: float = 0.6):
    """values: shape (len(components), len(groups)); stacked bottom->top in
    component order. Returns containers in component order."""
    values = np.asarray(values, dtype=float)
    nc, ng = values.shape
    colors = colors or palette("muted", nc)
    hs = list(hatches) if hatches else [""] * nc
    x = np.arange(ng)
    base = np.zeros(ng)
    conts = []
    for i, name in enumerate(components):
        if horizontal:
            c = ax.barh(x, values[i], width, left=base, label=name, color=colors[i],
                        hatch=hs[i], edgecolor=edgecolor, linewidth=linewidth)
        else:
            c = ax.bar(x, values[i], width, bottom=base, label=name, color=colors[i],
                       hatch=hs[i], edgecolor=edgecolor, linewidth=linewidth)
        base = base + values[i]
        conts.append(c)
    if horizontal:
        ax.set_yticks(x, groups)
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", linestyle="--", linewidth=0.4, color="#cccccc")
    else:
        ax.set_xticks(x, groups)
    return conts


# ---------------------------------------------------------------- lines / cdf
def lines(ax, x, ys, labels: Sequence[str], colors=None, markers: bool | Sequence[str] = True,
          markevery=None, linewidth: float = 1.2, **kw):
    """Plot several series over the same x with one marker per series."""
    ys = np.asarray(ys, dtype=float)
    colors = colors or palette("tab", len(labels))
    mk = MARKERS if markers is True else (list(markers) if markers else [None] * len(labels))
    hs = []
    for i, lab in enumerate(labels):
        h, = ax.plot(x, ys[i], label=lab, color=colors[i], marker=mk[i], linewidth=linewidth,
                     markevery=markevery, markersize=3.5, markeredgewidth=0.6, **kw)
        hs.append(h)
    return hs


def ecdf(ax, data, label=None, percent: bool = False, **kw):
    """Empirical CDF as a step-free line. percent=True -> 0..100 and 'CDF (%)'."""
    d = np.sort(np.asarray(data, dtype=float))
    y = np.arange(1, len(d) + 1) / len(d)
    if percent:
        y = y * 100
    h, = ax.plot(d, y, label=label, **kw)
    ax.set_ylim(0, 102 if percent else 1.02)
    ax.set_ylabel("CDF (%)" if percent else "CDF")
    return h


def mark_percentile(ax, p: float, data=None, x=None, percent: bool = False, text: str | None = None,
                    color: str = GRAY, fontsize: float = 6):
    """Dashed horizontal line at percentile p (0..1) and optional vertical line at
    the value (from data or x). text defaults to 'P99'-style label."""
    yv = p * (100 if percent else 1)
    ax.axhline(yv, color=color, linestyle="--", linewidth=0.6, zorder=0)
    if data is not None:
        x = float(np.percentile(np.asarray(data, dtype=float), p * 100))
    if x is not None:
        ax.axvline(x, color=color, linestyle="--", linewidth=0.6, zorder=0)
    lab = text if text is not None else f"P{int(round(p * 100))}"
    # label sits just below the line at the left edge (inside the axes)
    ax.annotate(lab, xy=(0, yv), xycoords=("axes fraction", "data"), xytext=(2, -1.5),
                textcoords="offset points", fontsize=fontsize, va="top", ha="left", color=color)


# ---------------------------------------------------------------- legend / labels
def top_legend(fig_or_ax, handles=None, labels=None, ncol: int | None = None, y: float = 1.0,
               pad: float = 0.02, frameon: bool = False, **kw):
    """One frameless row centered above the axes (default corpus placement).
    Pass a Figure to share one legend across panels (anchored above the axes row)."""
    if handles is None:
        if isinstance(fig_or_ax, mpl.figure.Figure):
            hs, ls = [], []
            for ax in fig_or_ax.axes:
                h, l = ax.get_legend_handles_labels()
                for hh, ll in zip(h, l):
                    if ll not in ls:
                        hs.append(hh); ls.append(ll)
            handles, labels = hs, ls
        else:
            handles, labels = fig_or_ax.get_legend_handles_labels()
    ncol = ncol or len(labels)
    if isinstance(fig_or_ax, mpl.figure.Figure):
        # anchor above the top-most axes, centered on the union of axes
        leg = fig_or_ax.legend(handles, labels, loc="lower center", bbox_to_anchor=_axes_top_anchor(fig_or_ax, pad),
                               bbox_transform=fig_or_ax.transFigure, ncol=ncol, frameon=frameon, **kw)
        leg._ipads_top_pad = pad          # re-anchored by save() after width fitting
        return leg
    return fig_or_ax.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, y + pad),
                            ncol=ncol, frameon=frameon, **kw)


def _axes_top_anchor(fig, pad):
    boxes = [ax.get_position() for ax in fig.axes if ax.get_visible()]
    x0 = min(b.x0 for b in boxes); x1 = max(b.x1 for b in boxes); top = max(b.y1 for b in boxes)
    return ((x0 + x1) / 2, top + pad)


def panel_label(ax, text: str, dy_pt: float | None = None, bold: bool = True, fontsize: float = 7):
    """'(a) Short noun phrase' centered below the panel, under the x-axis label.
    dy_pt: distance below the axes bottom in points; default = tick labels + x label
    (~25pt) or ~12pt when the axes has no x label. Independent of axes height."""
    if dy_pt is None:
        has_xlabel = bool(ax.get_xlabel())
        tick = mpl.rcParams["xtick.labelsize"] + mpl.rcParams["xtick.major.size"] + mpl.rcParams["xtick.major.pad"]
        dy_pt = tick + (mpl.rcParams["axes.labelsize"] + mpl.rcParams["axes.labelpad"] + 3.5 if has_xlabel else 2.5)
    return ax.annotate(text, xy=(0.5, 0), xycoords="axes fraction", xytext=(0, -dy_pt),
                       textcoords="offset points", ha="center", va="top", fontsize=fontsize,
                       fontweight="bold" if bold else "normal", annotation_clip=False)


def event_line(ax, x, text: str | None = None, color: str = "black", y: float = 0.95,
               fontsize: float = 6, side: str = "right", **kw):
    """Dashed vertical marker for an event in a time series, label beside it."""
    ax.axvline(x, color=color, linestyle="--", linewidth=0.7, zorder=1, **kw)
    if text:
        dx = 0.01 * (ax.get_xlim()[1] - ax.get_xlim()[0])
        ax.text(x + (dx if side == "right" else -dx), ax.get_ylim()[0] + y * (ax.get_ylim()[1] - ax.get_ylim()[0]),
                text, fontsize=fontsize, color=color, ha="left" if side == "right" else "right", va="top")


def better_arrow(ax, direction: str = "up", xy=(0.06, 0.9), length: float = 0.18,
                 text: str = "Better", color: str = GREEN, fontsize: float = 6.5):
    """Small 'Better' arrow in a corner (axes fraction), used on scatter/Pareto plots."""
    dx, dy = {"up": (0, length), "down": (0, -length), "right": (length, 0), "left": (-length, 0)}[direction]
    ax.annotate("", xy=(xy[0] + dx, xy[1] + dy), xytext=xy, xycoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>", color=color, lw=0.8, mutation_scale=7))
    tx, ty = xy[0] + dx / 2, xy[1] + dy / 2
    ha = "left" if direction in ("up", "down") else "center"
    va = "center" if direction in ("up", "down") else "bottom"
    off = (0.02, 0) if direction in ("up", "down") else (0, 0.02)
    ax.text(tx + off[0], ty + off[1], text, transform=ax.transAxes, color=color,
            fontsize=fontsize, ha=ha, va=va)


def annotate(ax, text: str, xy, xytext=None, color: str = RED, fontsize: float = 6, arrow: bool = True):
    """Short red/blue in-plot note (the ONE thing the caption talks about)."""
    if xytext is None or not arrow:
        ax.text(*xy, text, color=color, fontsize=fontsize, ha="center", va="bottom")
        return
    ax.annotate(text, xy=xy, xytext=xytext, color=color, fontsize=fontsize, ha="center",
                arrowprops=dict(arrowstyle="-|>", color=color, lw=0.6, mutation_scale=6))


def log_ticks(ax, axis: str = "y") -> None:
    """Plain 10^k tick labels on a log axis, no minor labels."""
    a = ax.yaxis if axis == "y" else ax.xaxis
    a.set_major_formatter(mpl.ticker.LogFormatterMathtext())
    a.set_minor_formatter(mpl.ticker.NullFormatter())


# ---------------------------------------------------------------- save
def fit_width(fig, target_in: float, iterations: int = 2) -> None:
    """Widen/narrow the axes area so the tight bounding box is exactly target_in wide,
    keeping the text margins (y labels, tick labels) as they are. Re-anchors any
    figure legend created by top_legend()."""
    for _ in range(iterations):
        # Measure only (no glyph rasterisation): a low-dpi Agg draw can trip FreeType
        # on tiny mathtext superscripts with some system fonts.
        try:
            r = fig.canvas.get_renderer()
        except AttributeError:                        # non-Agg canvas
            fig.canvas.draw(); r = fig.canvas.get_renderer()
        tb = fig.get_tightbbox(r)                     # inches
        sp = fig.subplotpars
        fw = fig.get_figwidth()
        left_margin = sp.left * fw - tb.x0            # inches of ink left of the axes
        right_margin = tb.x1 - sp.right * fw
        fig.set_figwidth(target_in)
        left = max(left_margin, 0) / target_in
        right = 1 - max(right_margin, 0) / target_in
        if right - left > 0.2:
            fig.subplots_adjust(left=left, right=right)
        for leg in fig.legends:
            pad = getattr(leg, "_ipads_top_pad", None)
            if pad is not None:
                leg.set_bbox_to_anchor(_axes_top_anchor(fig, pad), transform=fig.transFigure)


def save(fig, stem: str, width="auto", png: bool = True, dpi: int = 300, **kw) -> tuple[str, str | None]:
    """Save stem.pdf (vector, fonttype 42) and stem.png (dpi). Returns paths.
    width: 'auto' (snap to 240/505pt from the figure width) | 'single' | 'double' |
    a number in pt | None (no fitting, plain tight bbox)."""
    stem = os.path.splitext(stem)[0]
    target = None
    if width == "auto":
        w = fig.get_figwidth() / PT
        target = COLUMN_PT if abs(w - COLUMN_PT) < 40 else TEXT_PT if abs(w - TEXT_PT) < 80 else None
    elif width == "single":
        target = COLUMN_PT
    elif width == "double":
        target = TEXT_PT
    elif isinstance(width, (int, float)):
        target = float(width)
    if target:
        fit_width(fig, target * PT - 2 * 0.02)      # tight pad adds 0.02in per side
    fig.savefig(stem + ".pdf", bbox_inches="tight", pad_inches=0.02, **kw)
    p = None
    if png:
        p = stem + ".png"
        fig.savefig(p, dpi=dpi, bbox_inches="tight", pad_inches=0.02, **kw)
    return stem + ".pdf", p
