"""Grouped bars, two panels (a)(b), single column, shared top legend, hatches,
value labels on OURS only. Exemplars: osdi26-zhang-jing_p12_fig8, sosp25-zhang_p10_fig8.
Edit the DATA block; keep the style code."""
import matplotlib.pyplot as plt
import ipads_charts as ic

# ---------------- DATA ----------------
groups = ["1024", "2048", "4096"]                 # x categories (e.g., sequence length)
series = ["vLLM", "K8V8", "K8V4", "K4V2"]         # baseline ... ours (ours last)
panels = {                                        # panel title -> values (series x groups)
    "(a) Attention kernel": [[1.0, 1.0, 1.0], [1.6, 1.7, 1.6], [2.1, 2.2, 2.2], [3.3, 3.6, 3.8]],
    "(b) One batch end-to-end": [[1.0, 1.0, 1.0], [1.25, 1.25, 1.3], [1.35, 1.4, 1.5], [1.4, 1.5, 1.65]],
}
xlabel, ylabel = "Sequence Length", "Speedup"
OUT = "grouped_bars"
# --------------------------------------

ic.setup()
fig, axes = plt.subplots(1, len(panels), figsize=ic.figsize("single", aspect=2.4), sharey=False)
colors = ic.palette("blues", len(series))         # variants of one system -> sequential blues
for ax, (title, vals) in zip(axes, panels.items()):
    conts = ic.grouped_bars(ax, groups, series, vals, colors=colors, hatches=True)
    ic.bar_labels(ax, conts, fmt="{:.1f}", suffix="×", only=[len(series) - 1])   # ours only
    ic.headroom(ax, 0.18)
    ax.set_xlabel(xlabel)
    ic.panel_label(ax, title)
axes[0].set_ylabel(ylabel)
fig.subplots_adjust(wspace=0.28)
ic.top_legend(fig, ncol=len(series))
ic.save(fig, OUT)
