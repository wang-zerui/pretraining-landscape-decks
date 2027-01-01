#!/usr/bin/env python3
"""Generate slide-size IPADS-style matplotlib charts for ORBIT (arXiv:2612.36121v1).
All numbers strictly from retrieved complete HTML of arXiv:2612.36121v1.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["FreeSans", "DejaVu Sans"],
    "font.size": 18,
    "axes.titlesize": 19,
    "axes.titleweight": "bold",
    "axes.labelsize": 18,
    "xtick.labelsize": 16,
    "ytick.labelsize": 16,
    "axes.linewidth": 1.4,
    "pdf.fonttype": 42,
})

BLUE = "#1F4E79"
GREEN = "#2E7D32"
RED = "#C00000"
ORANGE = "#D79B00"
GRAY = "#9E9E9E"
LGRAY = "#DAE8FC"

# Chart 1: Fig. 1 pain + 664-comparison exactness breakdown
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.1, 4.7), gridspec_kw={"width_ratios": [1.15, 1.15]})

labels_a = ["Exact\n(8 / 21)", "Too long\n(13 / 21)"]
vals_a = [8, 13]
colors_a = [GREEN, RED]
bars_a = ax1.bar([0, 1], vals_a, width=0.52, color=colors_a, edgecolor="black", linewidth=1.2)
ax1.set_ylim(0, 17.5)
ax1.set_ylabel("Number of 128-Rank Tori")
ax1.set_xticks([0, 1])
ax1.set_xticklabels(labels_a, fontsize=16)
ax1.grid(axis="y", linestyle="--", alpha=0.5)
ax1.set_axisbelow(True)
for r, v in zip(bars_a, vals_a):
    ax1.text(r.get_x() + r.get_width()/2, v + 0.35, str(v), ha="center", va="bottom", fontsize=17, fontweight="bold")
ax1.annotate("Reported error range:\n22.5% to 82.0% too long\n(ticks: 22.5, 38.0, 56.2,\n71.4, 82.0%)",
             xy=(1, 13), xytext=(0.45, 12.2), ha="center", fontsize=13,
             bbox=dict(boxstyle="round,pad=0.35", fc="#fff5f5", ec=RED, lw=1.2),
             arrowprops=dict(arrowstyle="->", color=RED, lw=1.5), color=RED, fontweight="bold")
ax1.set_xlabel("(a) Naive 1-rank/stage on 21 tori (Fig. 1)", fontsize=16, fontweight="bold", labelpad=8)

cats_b = ["ORBIT\n(all 664)", "Naive\n(symm. 477)", "Naive\n(asymm. 187)"]
exact_b = [664, 477, 0]
wrong_b = [0, 0, 187]
x = np.arange(len(cats_b))
b_ok = ax2.bar(x, exact_b, width=0.52, color=GREEN, edgecolor="black", linewidth=1.2, label="Exact (time + events)")
b_bad = ax2.bar(x, wrong_b, bottom=exact_b, width=0.52, color=RED, edgecolor="black", linewidth=1.2, hatch="//", label="Wrong")
ax2.set_ylim(0, 790)
ax2.set_ylabel("Comparisons (32..32,768 ranks)")
ax2.set_xticks(x)
ax2.set_xticklabels(cats_b, fontsize=15)
ax2.grid(axis="y", linestyle="--", alpha=0.5)
ax2.set_axisbelow(True)
ax2.legend(frameon=False, loc="upper right", fontsize=14)
ax2.text(0, 664 + 14, "664/664", ha="center", va="bottom", fontsize=15, fontweight="bold", color=GREEN)
ax2.text(1, 477 + 14, "477/477", ha="center", va="bottom", fontsize=15, fontweight="bold", color=GREEN)
ax2.text(2, 187 + 14, "187/187 wrong\nmax 6,722%", ha="center", va="bottom", fontsize=14, fontweight="bold", color=RED)
ax2.set_xlabel("(b) 664 comparisons vs full ASTRA-sim", fontsize=16, fontweight="bold", labelpad=8)

plt.tight_layout(pad=1.6)
fig.savefig(os.path.join(OUT, "ob_chart_naive_err.png"), dpi=220, bbox_inches="tight", facecolor="white")
plt.close(fig)

# Chart 2: Table II runtime (s) and peak memory (MB)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.1, 4.7))
cases = ["8,192 -> 2\n(default,\ntemplate)", "4,096 -> 256\n(sum-of-hops,\nall-trace)", "1,024 -> 1,024\n(sum-of-hops,\nno reduction)"]
full_t = [379.55, 109.78, 15.41]
orb_t = [4.59, 32.31, 17.29]
full_m = [1286, 4078, 385]
orb_m = [137, 1007, 385]
x = np.arange(len(cases))
w = 0.35

b1 = ax1.bar(x - w/2, full_t, w, color=GRAY, edgecolor="black", linewidth=1.1, hatch="//", label="Full ASTRA-sim")
b2 = ax1.bar(x + w/2, orb_t, w, color=BLUE, edgecolor="black", linewidth=1.1, label="ORBIT")
ax1.set_yscale("log")
ax1.set_ylim(1, 1400)
ax1.set_ylabel("Wall Time (s, log scale)")
ax1.set_xticks(x)
ax1.set_xticklabels(cases, fontsize=14)
ax1.grid(axis="y", linestyle="--", alpha=0.5)
ax1.set_axisbelow(True)
ax1.legend(frameon=False, loc="upper right", fontsize=14)
for r, v in zip(b1, full_t):
    ax1.text(r.get_x() + r.get_width()/2, v * 1.15, f"{v:.1f}s" if v < 100 else f"{v:.0f}s", ha="center", va="bottom", fontsize=12)
speedups = ["83x", "3.4x", "0.89x\n+12.2%*"]
for r, v, sp in zip(b2, orb_t, speedups):
    col = GREEN if "0.89" not in sp else RED
    ax1.text(r.get_x() + r.get_width()/2 + 0.03, v * 1.16, f"{v:.1f}s\n({sp})", ha="center", va="bottom", fontsize=11.5, fontweight="bold", color=col)
ax1.set_xlabel("(a) Mean wall time, 3 runs (*derived %)", fontsize=16, fontweight="bold", labelpad=8)

bm1 = ax2.bar(x - w/2, full_m, w, color=GRAY, edgecolor="black", linewidth=1.1, hatch="//", label="Full ASTRA-sim")
bm2 = ax2.bar(x + w/2, orb_m, w, color=GREEN, edgecolor="black", linewidth=1.1, label="ORBIT")
ax2.set_yscale("log")
ax2.set_ylim(50, 14000)
ax2.set_ylabel("Peak Memory (MB, log scale)")
ax2.set_xticks(x)
ax2.set_xticklabels(cases, fontsize=14)
ax2.grid(axis="y", linestyle="--", alpha=0.5)
ax2.set_axisbelow(True)
ax2.legend(frameon=False, loc="upper right", fontsize=14)
mem_notes = ["9.39x*", "4.05x*", "1.0x"]
for r, v in zip(bm1, full_m):
    ax2.text(r.get_x() + r.get_width()/2, v * 1.13, f"{v}", ha="center", va="bottom", fontsize=12)
for r, v, mn in zip(bm2, orb_m, mem_notes):
    ax2.text(r.get_x() + r.get_width()/2 + 0.03, v * 1.13, f"{v}\n({mn})", ha="center", va="bottom", fontsize=11.5, fontweight="bold", color=GREEN if "1.0" not in mn else "#444444")
ax2.set_xlabel("(b) Peak memory, MB (*derived ratio)", fontsize=16, fontweight="bold", labelpad=8)

plt.tight_layout(pad=1.6)
fig.savefig(os.path.join(OUT, "ob_chart_table2.png"), dpi=220, bbox_inches="tight", facecolor="white")
plt.close(fig)

# Chart 3: Fig. 3 retained-rank histogram over 468 designs (4,096 ranks)
fig, ax = plt.subplots(figsize=(11.8, 4.7))
bins = ["1 - 2\nretained", "4 - 64\nretained", "256 - 1,024\nretained", "4,096\n(unreduced)"]
default_vals = [244, 188, 33, 3]
sumhop_vals = [169, 89, 66, 144]
x = np.arange(len(bins))
w = 0.36
b1 = ax.bar(x - w/2, default_vals, w, color=BLUE, edgecolor="black", linewidth=1.2, label="Default rule (465/468 reduced)")
b2 = ax.bar(x + w/2, sumhop_vals, w, color=ORANGE, edgecolor="black", linewidth=1.2, label="Sum-of-hops rule (324/468 reduced)")
ax.set_ylim(0, 315)
ax.set_ylabel("Number of Designs (total = 468)")
ax.set_xticks(x)
ax.set_xticklabels(bins, fontsize=16)
ax.grid(axis="y", linestyle="--", alpha=0.5)
ax.set_axisbelow(True)
ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, fontsize=14)
for r, v in zip(b1, default_vals):
    ax.text(r.get_x() + r.get_width()/2, v + 5, str(v), ha="center", va="bottom", fontsize=15.5, fontweight="bold", color=BLUE)
for r, v in zip(b2, sumhop_vals):
    ax.text(r.get_x() + r.get_width()/2, v + 5, str(v), ha="center", va="bottom", fontsize=15.5, fontweight="bold", color="#b37400")
ax.text(2.15, 290, "Default workflow: 92x total speedup\n256x median per-design (excl. trace)\n72.8x median RAM saved (465 designs)",
        ha="center", va="top", fontsize=13.5, fontweight="bold", color=GREEN,
        bbox=dict(boxstyle="round,pad=0.4", fc="#eef9ee", ec=GREEN, lw=1.4))
ax.set_xlabel("Retained ranks out of 4,096 (26 topologies x 9 (tp, pp) x ring/HD)", fontsize=16, fontweight="bold", labelpad=8)
plt.tight_layout(pad=1.4)
fig.savefig(os.path.join(OUT, "ob_chart_fig3.png"), dpi=220, bbox_inches="tight", facecolor="white")
plt.close(fig)

# Chart 4: 32,768-rank DSE + Congestion boundary
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9), gridspec_kw={"width_ratios": [1.1, 1.1]})
dse_lbls = ["32x32x32\n(Full / ORBIT\nwinner)", "32x32x32\n(Naive est.\n+34%*)", "64x32x16\n(Naive pick,\n+31% slower)"]
dse_vals = [76.2, 102.1, 100.1]  # 76.2 * 1.34 = 102.1 (derived)
dse_cols = [GREEN, ORANGE, RED]
bd = ax1.bar([0, 1, 2], dse_vals, width=0.52, color=dse_cols, edgecolor="black", linewidth=1.2)
ax1.set_ylim(0, 128)
ax1.set_ylabel("Predicted Step Time (ms)")
ax1.set_xticks([0, 1, 2])
ax1.set_xticklabels(dse_lbls, fontsize=14.5)
ax1.grid(axis="y", linestyle="--", alpha=0.5)
ax1.set_axisbelow(True)
texts = ["76.2 ms", "~102.1 ms*", "100.1 ms"]
for r, v, t in zip(bd, dse_vals, texts):
    ax1.text(r.get_x() + r.get_width()/2, v + 2.5, t, ha="center", va="bottom", fontsize=15, fontweight="bold")
ax1.set_xlabel("(a) 32,768-rank DSE, 56 designs (*derived)", fontsize=16, fontweight="bold", labelpad=8)

topos = ["Fully\nConnected\n(n=19)", "Switch\n(n=80)", "Ring\n(n=58)"]
exact_pct = [100.0, 65 / 80 * 100, 0.0]
wrong_pct = [0.0, 15 / 80 * 100, 100.0]
x2 = np.arange(len(topos))
ax2.bar(x2, exact_pct, width=0.52, color=GREEN, edgecolor="black", linewidth=1.2, label="Exact")
ax2.bar(x2, wrong_pct, bottom=exact_pct, width=0.52, color=RED, edgecolor="black", linewidth=1.2, hatch="//", label="Wrong (congestion)")
ax2.set_ylim(0, 128)
ax2.set_ylabel("Share of Designs (%)")
ax2.set_xticks(x2)
ax2.set_xticklabels(topos, fontsize=15)
ax2.grid(axis="y", linestyle="--", alpha=0.5)
ax2.set_axisbelow(True)
ax2.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=13.5)
notes2 = ["19/19\nexact", "15/80 wrong\nmax 12.5%", "58/58 wrong\nmax 76.1%"]
for i, n in enumerate(notes2):
    col = GREEN if i == 0 else RED
    ax2.text(i, 103, n, ha="center", va="bottom", fontsize=13.5, fontweight="bold", color=col)
ax2.set_xlabel("(b) 1D congestion-aware backend (157 designs)", fontsize=16, fontweight="bold", labelpad=8)

plt.tight_layout(pad=1.6)
fig.savefig(os.path.join(OUT, "ob_chart_dse_congestion.png"), dpi=220, bbox_inches="tight", facecolor="white")
plt.close(fig)

print("Generated 4 ORBIT matplotlib charts in", OUT)
