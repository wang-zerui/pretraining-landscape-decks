#!/usr/bin/env python3
"""Generate publication-grade IPADS-style matplotlib charts for Deck 2 (arXiv:2612.47176 Toner).
Every number is verified from arXiv:2612.47176v1 text or Table 1. No fabricated curves.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = os.path.join(os.path.dirname(__file__), "figures")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["FreeSans", "DejaVu Sans", "Liberation Sans"],
    "axes.linewidth": 1.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

NAVY = "#1F4E79"
BLUE = "#3182BD"
TEAL = "#2E7D32"
RED = "#C00000"
ORANGE = "#D97706"
GRAY = "#8C8C8C"
LGRAY = "#D0D0D0"


def style_axes(ax, grid_axis="y"):
    for sp in ax.spines.values():
        sp.set_color("#333333")
        sp.set_linewidth(1.0)
    ax.grid(axis=grid_axis, linestyle="--", linewidth=0.7, color="#CCCCCC", zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", labelsize=13.5, colors="#222222", width=1.0, length=4)


def chart_anisotropy():
    """d2_chart_anisotropy.png — 872x300pt."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(872 / 72, 300 / 72),
                                   gridspec_kw={"width_ratios": [1.2, 1.0]})

    # Panel (a): 37 vs 475 directions share of tr(C) (Marin 130M, 32 attn layers)
    cats = ["Top 37 dirs\n(7.2% of d_in)", "Other 475 dirs\n(92.8% of d_in)"]
    vals = [50.0, 50.0]
    x = np.arange(2)
    bars = ax1.bar(x, vals, width=0.52, color=[RED, LGRAY], edgecolor="#111111", linewidth=1.0, zorder=3)
    bars[0].set_hatch("///")
    ax1.set_ylim(0, 72)
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=13.5, fontweight="bold")
    ax1.set_ylabel("Share of trace tr(C) (%)", fontsize=14.5, fontweight="bold")
    style_axes(ax1, "y")
    ax1.text(0, 53, "50% of energy\n(c_1 = 85-156x mean!)", ha="center", va="bottom",
             fontsize=12.5, fontweight="bold", color=RED)
    ax1.text(1, 53, "50% of energy\n(~80% eigs < mean)", ha="center", va="bottom",
             fontsize=12.5, color="#444444")
    ax1.text(0.5, -0.25, "(a) Marin 130M spectrum (32 layers, d=512)", transform=ax1.transAxes,
             ha="center", va="top", fontsize=13, fontweight="bold")

    # Panel (b): Leading direction median share of E[||dW x||^2]
    b_labels = ["Muon / b = 0\n(no outer scale)", "MuonT / b = 1/8\n(default outer)"]
    b_vals = [21.0, 7.9]
    x2 = np.arange(2)
    bars2 = ax2.bar(x2, b_vals, width=0.50, color=[RED, TEAL], edgecolor="#111111", linewidth=1.0, zorder=3)
    ax2.set_ylim(0, 28)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(b_labels, fontsize=13.5, fontweight="bold")
    ax2.set_ylabel("Median share of E[||dW x||^2] (%)", fontsize=14, fontweight="bold")
    style_axes(ax2, "y")
    ax2.text(0, 21.8, "21.0%", ha="center", va="bottom", fontsize=14, fontweight="bold", color=RED)
    ax2.text(1, 8.7, "7.9%  (-62.4%*)", ha="center", va="bottom", fontsize=13.5, fontweight="bold", color=TEAL)
    ax2.text(0.5, -0.25, "(b) Leading dir e_1 output-change share", transform=ax2.transAxes,
             ha="center", va="top", fontsize=13, fontweight="bold")

    fig.text(0.5, 0.015, "*Derived relative drop: (21.0 - 7.9)/21.0 = 62.4%. Source: arXiv:2612.47176v1 Sec. 2.2 & 3.2.",
             ha="center", va="bottom", fontsize=11, color="#555555", style="italic")
    fig.subplots_adjust(left=0.08, right=0.98, top=0.93, bottom=0.31, wspace=0.26)
    fig.savefig(os.path.join(OUT, "d2_chart_anisotropy.png"), dpi=220, facecolor="white")
    plt.close(fig)


def chart_marin():
    """d2_chart_marin.png — 872x305pt. Verified Marin 1.2B val losses & estimated token savings."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(872 / 72, 305 / 72),
                                   gridspec_kw={"width_ratios": [1.05, 1.25]})

    # Panel (a): Marin 1.2B (24.16B tok) verified C4 val losses (nats/tok)
    labels = ["Muon\n8M", "MuonT\n8M", "Muon\n2M", "MuonT\n4M (½ upd)"]
    losses = [2.9492, 2.9117, 2.8986, 2.8936]
    colors = [LGRAY, TEAL, LGRAY, BLUE]
    x = np.arange(len(labels))
    ax1.bar(x, losses, width=0.58, color=colors, edgecolor="#111111", linewidth=1.0, zorder=3)
    ax1.set_ylim(2.86, 2.976)  # clearly annotated zoomed axis!
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=11.5, fontweight="bold")
    ax1.set_ylabel("C4 val loss (nats/tok, zoomed)", fontsize=13.5, fontweight="bold")
    style_axes(ax1, "y")
    for xi, v, tc in zip(x, losses, ["#444444", TEAL, "#444444", NAVY]):
        ax1.text(xi, v + 0.003, f"{v:.4f}", ha="center", va="bottom", fontsize=11.5, fontweight="bold", color=tc)
    ax1.text(0.5, 2.963, "-37.5 mnats*", ha="center", fontsize=11.5, fontweight="bold", color=TEAL)
    ax1.text(2.5, 2.912, "beats 2M in\nhalf updates", ha="center", fontsize=10.5, fontweight="bold", color=NAVY)
    ax1.text(0.5, -0.24, "(a) Marin 1.2B C4 val loss (zoomed y)", transform=ax1.transAxes,
             ha="center", va="top", fontsize=13, fontweight="bold")

    # Panel (b): Estimated token savings (%) — point estimates + verified sensitivity/range intervals
    cats = ["130M OT (8x,\n21.5B tok)", "1.2B @ 4M\n(vs control)", "All 4 models\n@ 4M batch", "1.2B @ 8M\n(extrapolated)"]
    lows  = [10.0, 13.0, 13.0, 20.1]
    highs = [13.0, 13.0, 24.0, 26.4]
    pts   = [11.5, 13.0, 18.5, 22.5]
    y = np.arange(len(cats))
    for yi, lo, hi, pt in zip(y, lows, highs, pts):
        if hi > lo:
            ax2.barh(yi, hi - lo, left=lo, height=0.42, color="#dae8fc", edgecolor=NAVY, linewidth=1.4, zorder=3)
            if yi == 3:
                ax2.plot(pt, yi, "o", color=TEAL, markersize=10, markeredgecolor="#111111", zorder=4)
                ax2.text(hi + 0.6, yi, "22.5%\n[20.1-26.4%]", va="center", ha="left", fontsize=11.2, fontweight="bold", color=TEAL)
            else:
                ax2.text(hi + 0.6, yi, f"{lo:.0f}-{hi:.0f}%", va="center", ha="left", fontsize=12, fontweight="bold", color=NAVY)
        else:
            ax2.barh(yi, pt, height=0.42, color=TEAL, edgecolor="#111111", linewidth=1.0, zorder=3)
            ax2.text(pt + 0.6, yi, "13.0%", va="center", ha="left", fontsize=12.5, fontweight="bold", color=TEAL)
    ax2.set_xlim(0, 35)
    ax2.set_yticks(y)
    ax2.set_yticklabels(cats, fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("Estimated token savings vs Muon (%)", fontsize=13, fontweight="bold")
    style_axes(ax2, "x")
    ax2.text(0.5, -0.24, "(b) Estimated token savings (ranges)", transform=ax2.transAxes,
             ha="center", va="top", fontsize=13, fontweight="bold")

    fig.text(0.5, 0.015, "*Derived: 2.9492 - 2.9117 = 0.0375 nats = 37.5 mnats. Single seed on large runs; 8M extrapolates curves (App. C).",
             ha="center", va="bottom", fontsize=10.6, color="#555555", style="italic")
    fig.subplots_adjust(left=0.095, right=0.98, top=0.93, bottom=0.31, wspace=0.36)
    fig.savefig(os.path.join(OUT, "d2_chart_marin.png"), dpi=220, facecolor="white")
    plt.close(fig)


def chart_overhead():
    """d2_chart_overhead.png — 872x300pt, Table 1 (8x H200, Marin 1.2B, 4M batch, 5,760 updates)."""
    fig, axes = plt.subplots(1, 4, figsize=(872 / 72, 300 / 72))

    panels = [
        ("Total Time (h)", ["Muon", "MuonT"], [15 + 53/60, 16 + 10/60], [LGRAY, BLUE], "+1.8%\n(+17 min)", 24.5, "{:.2f}h"),
        ("Step Time (s)", ["Muon", "MuonT"], [9.734, 9.847], [LGRAY, BLUE], "+1.2%", 14.0, "{:.3f}s"),
        ("Peak HBM (GiB)", ["Muon", "MuonT"], [62.45, 69.02], [LGRAY, ORANGE], "+10.5%", 96.0, "{:.2f}"),
        ("Row Buf (GiB/GPU)", ["Naive", "Chunked"], [23.46, 1.47], [RED, TEAL], "-93.7%*", 32.0, "{:.2f}"),
    ]

    for ax, (ylab, labels, vals, cols, delta, ymax, fmt) in zip(axes, panels):
        x = np.arange(2)
        bars = ax.bar(x, vals, width=0.56, color=cols, edgecolor="#111111", linewidth=1.0, zorder=3)
        if cols[0] == RED:
            bars[0].set_hatch("///")
        ax.set_ylim(0, ymax)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=12.5, fontweight="bold")
        ax.set_ylabel(ylab, fontsize=13, fontweight="bold")
        style_axes(ax, "y")
        for xi, v in zip(x, vals):
            ax.text(xi, v + ymax * 0.025, fmt.format(v), ha="center", va="bottom", fontsize=11, fontweight="bold")
        tc = TEAL if "-" in delta else (ORANGE if "+10" in delta else NAVY)
        ax.text(0.5, 0.95, delta, transform=ax.transAxes, ha="center", va="top",
                fontsize=12, fontweight="bold", color=tc,
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#ffffff", edgecolor=tc, lw=1.2))

    fig.text(0.5, 0.02, "Marin 1.2B, 4M batch, 8x H200, 5,760 updates (24.16B tok; Table 1). Throughput: 430,899 -> 425,942 tok/s (-1.2%). *Derived from 23.46 -> 1.47.",
             ha="center", va="bottom", fontsize=10.8, color="#555555", style="italic")
    fig.subplots_adjust(left=0.065, right=0.99, top=0.92, bottom=0.19, wspace=0.42)
    fig.savefig(os.path.join(OUT, "d2_chart_overhead.png"), dpi=220, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    chart_anisotropy()
    chart_marin()
    chart_overhead()
    print("Generated Deck 2 charts in", OUT)
