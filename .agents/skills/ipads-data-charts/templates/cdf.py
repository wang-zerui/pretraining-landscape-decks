"""Two CDF panels with log-x latency, P99 marker, legend inside lower right.
Exemplars: osdi26-zheng_p6_fig6, ZhangOSDI24_p13_fig13, osdi25-chai-xiaohu_p4_fig5."""
import matplotlib.pyplot as plt
import numpy as np
import ipads_charts as ic

# ---------------- DATA ----------------
rng = np.random.default_rng(0)
systems = ["ParLock", "SrvLock", "NetLock", "Ours"]
panels = {  # panel label -> {system: latency samples (us)}
    "(a) Uniform": {s: rng.lognormal(m, 0.5, 2000) for s, m in zip(systems, [3.6, 3.0, 3.1, 2.2])},
    "(b) Zipfian": {s: rng.lognormal(m, 0.7, 2000) for s, m in zip(systems, [4.2, 3.4, 3.3, 2.4])},
}
xlabel = "Grant Time (μs)"
OUT = "cdf"
# --------------------------------------

ic.setup()
fig, axes = plt.subplots(1, len(panels), figsize=ic.figsize("single", aspect=2.6), sharey=True)
colors = ic.palette("tab", len(systems)); colors[-1] = "#d62728"
for ax, (title, data) in zip(axes, panels.items()):
    for s, c in zip(systems, colors):
        ic.ecdf(ax, data[s], label=s, percent=True, color=c, linewidth=1.2)
    ax.set_xscale("log"); ic.log_ticks(ax, "x")
    ax.grid(axis="x", linestyle="--", linewidth=0.4, color="#cccccc")
    ic.mark_percentile(ax, 0.99, percent=True, text="P99")
    ax.set_xlabel(xlabel)
    ic.panel_label(ax, title)
axes[0].set_ylabel("CDF (%)")
axes[1].set_ylabel("")
fig.subplots_adjust(wspace=0.12)
ic.top_legend(fig, ncol=len(systems))
ic.save(fig, OUT)
