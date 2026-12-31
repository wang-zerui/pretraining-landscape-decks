#!/usr/bin/env python3
"""Generate publication-grade IPADS-style matplotlib charts for Deck 1 (arXiv:2612.46356).
Every plotted value is verified from the paper text or Tables 1 & 2 (no fabricated curves).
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

# Palette (consistent with deck accent #1F4E79, problem #C00000, good #2E7D32)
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
    ax.tick_params(axis="both", labelsize=14, colors="#222222", width=1.0, length=4)


def chart_collapse():
    """d1_chart_collapse.png — 872x300pt (12.11 x 4.17 in)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(872 / 72, 300 / 72),
                                   gridspec_kw={"width_ratios": [1.45, 1.0]})

    # Panel (a): Collapse vs non-collapse Logit_max (verified point milestones)
    labels = ["Math-16 / FA-32\n(approx. ref.)", "Qiu & Yao '25\nstep ~2.3K", "RoPE FA-16\nstep 10K", "RoPE FA-16\nstep 20K"]
    vals = [1000, 15000, 46720, 346000]
    colors = [LGRAY, RED, BLUE, NAVY]
    hatches = ["", "///", "", ""]
    x = np.arange(len(labels))
    bars = ax1.bar(x, vals, width=0.58, color=colors, edgecolor="#111111", linewidth=1.0, zorder=3)
    for b, h in zip(bars, hatches):
        if h:
            b.set_hatch(h)
    ax1.set_yscale("log")
    ax1.set_ylim(200, 1.5e6)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=12.5)
    ax1.set_ylabel("Max attention logit (log)", fontsize=15, fontweight="bold")
    ax1.set_yticks([1e3, 1e4, 1e5, 1e6])
    ax1.set_yticklabels(["$10^3$", "$10^4$", "$10^5$", "$10^6$"], fontsize=14)
    style_axes(ax1, "y")

    notes = ["~$10^3$\nstable", "1.5e4\nCOLLAPSED", "4.67e4\nstable", "3.46e5\nNO collapse"]
    tcolors = ["#444444", RED, NAVY, NAVY]
    for xi, v, n, tc in zip(x, vals, notes, tcolors):
        ax1.text(xi, v * 1.28, n, ha="center", va="bottom", fontsize=12, fontweight="bold", color=tc)
    ax1.text(0.5, -0.31, "(a) Excess logit growth is decoupled from collapse", transform=ax1.transAxes,
             ha="center", va="top", fontsize=14, fontweight="bold")

    # Panel (b): 124M Vanilla FA-16 step 10K (5-seed mean +/- std, Tables 1 & 2)
    labels2 = ["RoPE\nFA-16", "NoPE\nFA-16"]
    means2 = [46720, 156672]
    stds2 = [9382, 2896]
    x2 = np.arange(2)
    ax2.bar(x2, [m / 1000.0 for m in means2], yerr=[s / 1000.0 for s in stds2],
            width=0.52, color=[BLUE, RED], edgecolor="#111111", linewidth=1.0,
            capsize=6, error_kw={"elinewidth": 1.4, "capthick": 1.4}, zorder=3)
    ax2.set_ylim(0, 198)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels2, fontsize=14)
    ax2.set_ylabel("Logit_max (thousands)", fontsize=15, fontweight="bold")
    style_axes(ax2, "y")
    ax2.text(0, (46720 + 9382) / 1000 + 6, "46.7K ± 9.4K", ha="center", va="bottom", fontsize=12.5, fontweight="bold", color=NAVY)
    ax2.text(1, (156672 + 2896) / 1000 + 6, "156.7K ± 2.9K", ha="center", va="bottom", fontsize=12.5, fontweight="bold", color=RED)
    ax2.text(0.5, -0.31, "(b) 124M FineWeb, step 10K (5 seeds)", transform=ax2.transAxes,
             ha="center", va="top", fontsize=14, fontweight="bold")

    fig.subplots_adjust(left=0.09, right=0.98, top=0.92, bottom=0.25, wspace=0.28)
    fig.savefig(os.path.join(OUT, "d1_chart_collapse.png"), dpi=220, facecolor="white")
    plt.close(fig)


def chart_colselect():
    """d1_chart_colselect.png — 524x360pt (7.28 x 5.0 in)."""
    fig, ax = plt.subplots(figsize=(524 / 72, 360 / 72))
    tokens = ['Other tokens\n(remainder)*', 'Comma  ","', 'Newline  "\\n"', 'Period  "."']
    shares = [11.0, 17.0, 32.0, 40.0]
    colors = [LGRAY, BLUE, BLUE, RED]
    hatches = ["", "", "", "///"]
    y = np.arange(len(tokens))
    bars = ax.barh(y, shares, height=0.58, color=colors, edgecolor="#111111", linewidth=1.0, zorder=3)
    for b, h in zip(bars, hatches):
        if h:
            b.set_hatch(h)
    ax.set_xlim(0, 52)
    ax.set_yticks(y)
    ax.set_yticklabels(tokens, fontsize=15, fontweight="bold")
    ax.set_xlabel("Share of total attention mass (%)", fontsize=15, fontweight="bold")
    style_axes(ax, "x")
    for yi, s, tc in zip(y, shares, ["#555555", NAVY, NAVY, RED]):
        prefix = "~" if yi != 1 and yi != 2 else ""
        if yi == 0:
            lbl = "~11% (derived)"
        elif yi == 3:
            lbl = "~40%"
        else:
            lbl = f"{int(s)}%"
        ax.text(s + 1.0, yi, lbl, va="center", ha="left", fontsize=15, fontweight="bold", color=tc)

    ax.text(0.5, 1.03, "Top 3 frequent tokens capture ~90% of head mass",
            transform=ax.transAxes, ha="center", va="bottom", fontsize=15, fontweight="bold", color=RED)
    fig.text(0.5, 0.02, "*Representative RoPE head at step 10,000 (§3.3); 100 - (40+32+17) = 11% derived.",
             ha="center", va="bottom", fontsize=11.5, color="#555555", style="italic")
    fig.subplots_adjust(left=0.28, right=0.96, top=0.88, bottom=0.20)
    fig.savefig(os.path.join(OUT, "d1_chart_colselect.png"), dpi=220, facecolor="white")
    plt.close(fig)


def chart_mitigation():
    """d1_chart_mitigation.png — 872x305pt (12.11 x 4.24 in), Pareto scatter from Tables 1 & 2."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(872 / 72, 305 / 72))

    # Data: (name, logit_mean, logit_std, loss_mean, loss_std, color, marker, dx_pts, dy_pts, ha, use_arrow)
    rope = [
        ("Vanilla FA-16", 46720, 9382, 3.3150, 0.0017, RED,   "X",  -14,  18, "right", True),
        ("O32",            1416,  158, 3.3146, 0.0042, BLUE,  "s",   28, -16, "left", True),
        ("O16",            1099,  107, 3.3145, 0.0024, BLUE,  "^",  -14,  42, "center", True),
        ("O16+P32",        1330,  153, 3.3146, 0.0016, BLUE,  "D",   24,  34, "left", True),
        ("O32+P32",         996,   40, 3.3120, 0.0003, TEAL,  "o",   16, -20, "left", True),
        ("QK-Clip",         802,    3, 3.3155, 0.0024, ORANGE,"v",  -20,   6, "right", True),
        ("QK-Norm",          62,    0, 3.3251, 0.0244, GRAY,  "P",   12,  -4, "left", False),
    ]
    nope = [
        ("Vanilla FA-16",156672, 2896, 3.3915, 0.0012, RED,   "X",  -12,  -8, "right", False),
        ("O32",            3648,  950, 3.3681, 0.0004, BLUE,  "s",    0,  40, "center", True),
        ("O16",            3776, 1267, 3.3682, 0.0006, BLUE,  "^",   26,  22, "left", True),
        ("O16+P32",        1296,   10, 3.3676, 0.0009, BLUE,  "D",  -24,  32, "right", True),
        ("O32+P32",        1284,    6, 3.3667, 0.0004, TEAL,  "o",  -16, -16, "right", True),
        ("QK-Clip",        4024,   11, 3.3683, 0.0018, ORANGE,"v",   26, -18, "left", True),
        ("QK-Norm",          64,    0, 3.3825, 0.0010, GRAY,  "P",   12,  -2, "left", False),
    ]

    for ax, data, title, ylim in [
        (ax1, rope, "(a) RoPE (124M, step 10K, 5 seeds)", (3.308, 3.332)),
        (ax2, nope, "(b) NoPE (124M, step 10K, 5 seeds)", (3.362, 3.396)),
    ]:
        for name, lx, lxs, ly, lys, c, m, dx, dy, ha, use_arr in data:
            sz = 12 if name in ("O32+P32", "Vanilla FA-16") else 9
            xerr = [[min(lxs, lx * 0.5)], [lxs]] if lxs > 0 else None
            ax.errorbar(lx, ly, xerr=xerr, yerr=lys,
                        fmt=m, color=c, markeredgecolor="#111111", markeredgewidth=0.9,
                        markersize=sz, elinewidth=1.1, capsize=2.5, zorder=4, clip_on=True)
            lbl = name
            if name == "O32+P32":
                lbl = f"O32+P32\n({lx:,}, {ly:.4f})"
            elif name == "Vanilla FA-16":
                lbl = f"FA-16\n({lx//1000}K, {ly:.4f})"
            elif name == "QK-Norm" and "RoPE" in title:
                lbl = "QK-Norm\n(std ±0.0244,\nbar clipped)"
            elif name == "QK-Clip":
                lbl = f"QK-Clip\n({lx:,})"
            kw = dict(arrowprops=dict(arrowstyle="-", color="#777777", lw=0.8)) if use_arr else {}
            ax.annotate(lbl, (lx, ly), xytext=(dx, dy), textcoords="offset points",
                        ha=ha, va="center", fontsize=10.8,
                        fontweight="bold" if name in ("O32+P32", "Vanilla FA-16") else "normal",
                        color=c if name in ("O32+P32", "Vanilla FA-16", "QK-Clip") else "#222222",
                        **kw)

        ax.set_xscale("log")
        ax.set_xlim(35, 320000)
        ax.set_ylim(*ylim)
        ax.set_xticks([1e2, 1e3, 1e4, 1e5])
        ax.set_xticklabels(["$10^2$", "$10^3$", "$10^4$", "$10^5$"], fontsize=13.5)
        ax.set_xlabel("Logit_max (log scale, lower is better)", fontsize=13.5, fontweight="bold")
        if ax is ax1:
            ax.set_ylabel("Validation loss (nats/tok)", fontsize=14, fontweight="bold")
        style_axes(ax, "both")
        # Better corner arrow
        ax.annotate("Better", xy=(52, ylim[0] + 0.002), xytext=(155, ylim[0] + 0.006),
                    fontsize=12, fontweight="bold", color=TEAL,
                    arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.6))
        ax.text(0.5, -0.30, title, transform=ax.transAxes, ha="center", va="top",
                fontsize=14, fontweight="bold")

    fig.subplots_adjust(left=0.095, right=0.98, top=0.94, bottom=0.25, wspace=0.21)
    fig.savefig(os.path.join(OUT, "d1_chart_mitigation.png"), dpi=220, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    chart_collapse()
    chart_colselect()
    chart_mitigation()
    print("Generated Deck 1 charts in", OUT)
