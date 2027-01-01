#!/usr/bin/env python3
"""Generate slide-size IPADS-style matplotlib charts for AutoP (arXiv:2612.46437v1).
All numbers strictly from retrieved HTML / GitHub README of arXiv:2612.46437v1.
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
GRAY = "#9E9E9E"
LGRAY = "#D0D0D0"

# Chart 1: Max optimal-LR / HP shift factor (SP vs AutoP) + GPT-Neo 2^10 loss
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.1, 4.7), gridspec_kw={"width_ratios": [1.55, 1.0]})
cats = ["12 HF Families\n(width 2^6->2^10)", "AdamW WD\n(batch size)", "Batch Size\n(B=1->16)", "17 Optimizers\n(width 2^6->2^10)"]
sp_vals = [4, 8, 32, 64]
ap_vals = [2, 2, 2, 2]
x = np.arange(len(cats))
w = 0.36
b1 = ax1.bar(x - w/2, sp_vals, w, color=GRAY, edgecolor="black", linewidth=1.1, hatch="//", label="SP (reported bound)")
b2 = ax1.bar(x + w/2, ap_vals, w, color=BLUE, edgecolor="black", linewidth=1.1, label="AutoP (<=2x bound)")
ax1.set_yscale("log", base=2)
ax1.set_ylim(1, 160)
ax1.set_yticks([1, 2, 4, 8, 16, 32, 64])
ax1.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax1.set_ylabel("Optimum Shift Factor (x)")
ax1.set_xticks(x)
ax1.set_xticklabels(cats, fontsize=14)
ax1.grid(axis="y", linestyle="--", alpha=0.5)
ax1.set_axisbelow(True)
ax1.legend(frameon=False, loc="upper left", fontsize=14)
lbls_sp = [">=4x", "8x", "up to 32x", "up to 64x"]
for rect, lab in zip(b1, lbls_sp):
    ax1.text(rect.get_x() + rect.get_width()/2, rect.get_height()*1.12, lab, ha="center", va="bottom", fontsize=13.5, fontweight="bold", color=RED)
for rect in b2:
    ax1.text(rect.get_x() + rect.get_width()/2, rect.get_height()*1.12, "<=2x", ha="center", va="bottom", fontsize=13.5, fontweight="bold", color=BLUE)
ax1.set_xlabel("(a) Max reported HP optimum shift across scales", fontsize=16, fontweight="bold", labelpad=8)

# Panel b: HF Flax GPT-Neo width 2^10 validation loss
methods = ["Standard muP\n(unmod. code)", "AutoP\n(extra K: D^-1)"]
losses = [2.18, 1.64]
bars = ax2.bar([0, 1], losses, width=0.52, color=[RED, GREEN], edgecolor="black", linewidth=1.2)
ax2.set_ylim(0, 2.75)
ax2.set_ylabel("Validation Loss (lower better)")
ax2.set_xticks([0, 1])
ax2.set_xticklabels(methods, fontsize=15)
ax2.grid(axis="y", linestyle="--", alpha=0.5)
ax2.set_axisbelow(True)
for rect, v in zip(bars, losses):
    ax2.text(rect.get_x() + rect.get_width()/2, v + 0.06, f"{v:.2f}", ha="center", va="bottom", fontsize=17, fontweight="bold")
ax2.annotate("-0.54 loss\n(derived)", xy=(1.0, 1.92), xytext=(0.56, 2.38),
             arrowprops=dict(arrowstyle="->", color=GREEN, lw=2), ha="center", fontsize=13.5, fontweight="bold", color=GREEN)
ax2.set_xlabel("(b) HF GPT-Neo at width 2^10 (base LR)", fontsize=16, fontweight="bold", labelpad=8)

plt.tight_layout(pad=1.6)
fig.savefig(os.path.join(OUT, "ap_chart_shifts.png"), dpi=220, bbox_inches="tight", facecolor="white")
plt.close(fig)

# Chart 2: AutoP-derived batch-size LR exponents (verified README table + Sec 4.4)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 5.0), gridspec_kw={"width_ratios": [1.35, 1.05]})
opts = ["Adagrad", "Adam / AdamW", "Muon (new)", "Lion (new)", "SGD", "NovoGrad", "Optax SGD-M*"]
exps = [0.0, 0.5, 1.0, 1.0, 1.0, 1.5, 2.0]
colors = [LGRAY, GRAY, BLUE, BLUE, GRAY, BLUE, "#D97706"]
y = np.arange(len(opts))
bars = ax1.barh(y, exps, height=0.60, color=colors, edgecolor="black", linewidth=1.1)
ax1.set_yticks(y)
ax1.set_yticklabels(opts, fontsize=14)
ax1.set_xlim(0, 2.65)
ax1.set_xlabel("LR Exponent s in eta ~ B^s  (fixed token budget)")
ax1.grid(axis="x", linestyle="--", alpha=0.5)
ax1.set_axisbelow(True)
for rect, v in zip(bars, exps):
    txt = f"B^{v:g}" if v not in (0.5, 1.5) else ("sqrt(B)" if v == 0.5 else "B^(3/2)")
    ax1.text(v + 0.06, rect.get_y() + rect.get_height()/2, txt, va="center", fontsize=14, fontweight="bold")
from matplotlib.patches import Patch
ax1.legend(handles=[
    Patch(facecolor=GRAY, edgecolor="black", label="Recovered SDE rule"),
    Patch(facecolor=BLUE, edgecolor="black", label="AutoP-derived rule"),
    Patch(facecolor="#D97706", edgecolor="black", label="No (1-beta) factor"),
], frameon=False, loc="lower right", fontsize=12.5)
ax1.set_title("(a) Batch-size LR rules (fixed data)", fontsize=16, fontweight="bold", pad=10)

axes_lbl = ["Hyperball eta (D)", "Hyperball r (D)", "Adam hidden eta (D)", "CompleteP gamma (L)", "Looped gamma (LxR)", "Linear attn kappa (S)"]
exp_b = [-0.5, 0.5, -1.0, -1.0, -1.0, -1.0]
col_b = [BLUE, BLUE, GRAY, GRAY, GREEN, GREEN]
yb = np.arange(len(axes_lbl))
ax2.barh(yb, exp_b, height=0.58, color=col_b, edgecolor="black", linewidth=1.1)
ax2.axvline(0, color="black", linewidth=1.2)
ax2.set_yticks(yb)
ax2.set_yticklabels(axes_lbl, fontsize=13)
ax2.set_xlim(-1.48, 0.98)
ax2.set_xlabel("Scaling Exponent s (x ~ axis^s)")
ax2.grid(axis="x", linestyle="--", alpha=0.5)
ax2.set_axisbelow(True)
for i, v in enumerate(exp_b):
    dx = 0.06 if v > 0 else -0.06
    ha = "left" if v > 0 else "right"
    ax2.text(v + dx, i, f"{v:+.1f}", va="center", ha=ha, fontsize=14, fontweight="bold")
ax2.set_title("(b) Key architecture & opt exponents", fontsize=16, fontweight="bold", pad=10)

plt.tight_layout(pad=1.6)
fig.savefig(os.path.join(OUT, "ap_chart_exponents.png"), dpi=220, bbox_inches="tight", facecolor="white")
plt.close(fig)

# Chart 3: Validation suite coverage & evaluated scales (horizontal bars to eliminate xtick crowding)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.8), gridspec_kw={"width_ratios": [1.22, 1.0]})
labels = ["HF families trained\n(<=2x shift)", "Optimizers tested\n(<=2x shift)", "HF Flax unique\nrules discovered", "Random AdamW\nBS=1->16 cfgs", "Validation suite\nprograms", "Hand-derived\nunit tests"]
counts = [12, 17, 35, 48, 155, 667]
cols = [GREEN, GREEN, BLUE, BLUE, GRAY, GRAY]
yc = np.arange(len(labels))
bars = ax1.barh(yc, counts, height=0.58, color=cols, edgecolor="black", linewidth=1.1)
ax1.set_xscale("log")
ax1.set_xlim(5, 2200)
ax1.set_yticks(yc)
ax1.set_yticklabels(labels, fontsize=13.5)
ax1.set_xlabel("Count (log scale)")
ax1.grid(axis="x", linestyle="--", alpha=0.5)
ax1.set_axisbelow(True)
for rect, v in zip(bars, counts):
    ax1.text(rect.get_width() * 1.15, rect.get_y() + rect.get_height()/2, str(v), va="center", fontsize=14.5, fontweight="bold")
ax1.set_title("(a) Verification & transfer coverage", fontsize=16, fontweight="bold", pad=10)

items = ["MLP / depth /\nbatch (1 core)", "Context\n(SSM + RoPE)", "HF GPT-2\n(unmodified)", "HF Marian\n(largest HF)"]
times_s = [5, 20, 40, 600]
yt = np.arange(len(items))
bt = ax2.barh(yt, times_s, height=0.52, color=[GREEN, BLUE, BLUE, "#D97706"], edgecolor="black", linewidth=1.1)
ax2.set_xscale("log")
ax2.set_xlim(1, 3200)
ax2.set_yticks(yt)
ax2.set_yticklabels(items, fontsize=13.5)
ax2.set_xlabel("CPU Solve Time (seconds, log scale)")
ax2.grid(axis="x", linestyle="--", alpha=0.5)
ax2.set_axisbelow(True)
t_lbls = ["~secs (~5s)", "~20 s", "40 s", "10 min (600 s)"]
for rect, lab in zip(bt, t_lbls):
    ax2.text(rect.get_width() * 1.15, rect.get_y() + rect.get_height()/2, lab, va="center", fontsize=13.5, fontweight="bold")
ax2.set_title("(b) Reported CPU solve time (no GPU)", fontsize=16, fontweight="bold", pad=10)

plt.tight_layout(pad=1.6)
fig.savefig(os.path.join(OUT, "ap_chart_validation.png"), dpi=220, bbox_inches="tight", facecolor="white")
plt.close(fig)

# Chart 4: Limits & tested scale boundaries — separate right panel so ZERO overlap with bars!
fig, (ax, ax_txt) = plt.subplots(1, 2, figsize=(12.4, 4.6), gridspec_kw={"width_ratios": [1.45, 0.95]})
axes_info = [
    ("Width (main, 1K steps)", 64, 1024, BLUE, "2^6 -> 2^10"),
    ("Width (App. I longer)", 64, 4096, GREEN, "up to 4,096"),
    ("Depth (blocks)", 2, 64, BLUE, "2 -> 64"),
    ("Batch (main sweeps)", 1, 16, BLUE, "B=1 -> 16"),
    ("Batch (App. I Muon)", 16, 512, GREEN, "B=16 -> 512"),
]
ratios = [hi / lo for _, lo, hi, _, _ in axes_info]
names = [n for n, _, _, _, _ in axes_info]
cols_r = [c for _, _, _, c, _ in axes_info]
notes = [t for _, _, _, _, t in axes_info]
yr = np.arange(len(names))
bars = ax.barh(yr, ratios, height=0.58, color=cols_r, edgecolor="black", linewidth=1.1)
ax.set_yticks(yr)
ax.set_yticklabels(names, fontsize=14)
ax.set_xlim(0, 96)
ax.set_xlabel("Tested Scale Span Ratio (max / min)")
ax.grid(axis="x", linestyle="--", alpha=0.5)
ax.set_axisbelow(True)
for rect, r, note in zip(bars, ratios, notes):
    ax.text(r + 1.4, rect.get_y() + rect.get_height()/2, f"{r:g}x ({note})", va="center", fontsize=13.5, fontweight="bold")
ax.set_title("(a) Tested scale spans (arXiv:2612.46437v1)", fontsize=15.5, fontweight="bold", pad=10)

ax_txt.axis("off")
ax_txt.set_title("(b) Known non-transfers & gaps", fontsize=15.5, fontweight="bold", pad=10, color=RED)
box_text = (
    "• ADOPT (B=1) & Adamax LR\n  do not transfer\n\n"
    "• Shampoo degrades at D=2^10\n  under base LR\n\n"
    "• Above critical batch size:\n  loss rises (SP & AutoP)\n\n"
    "• No Chinchilla data-horizon\n  (token-count) scaling rule\n\n"
    "• JAX-only (<0.13); no >=1B\n  trillion-token run shown"
)
ax_txt.text(0.03, 0.94, box_text, transform=ax_txt.transAxes, va="top", ha="left",
            fontsize=13, linespacing=1.32,
            bbox=dict(boxstyle="round,pad=0.6", facecolor="#fff5f5", edgecolor=RED, linewidth=1.8))

plt.tight_layout(pad=1.5)
fig.savefig(os.path.join(OUT, "ap_chart_limits.png"), dpi=220, bbox_inches="tight", facecolor="white")
plt.close(fig)

print("Generated 4 AutoP charts in", OUT)
