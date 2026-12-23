"""Three line panels (a)(b)(c) in a double-column figure*, one marker per series,
shared top legend. Exemplars: nsdi26-wang-zixuan_p11_fig7, eurosys26-xu_p11_fig14."""
import matplotlib.pyplot as plt
import numpy as np
import ipads_charts as ic

# ---------------- DATA ----------------
x = [1, 48, 96, 144, 192, 240, 288]                          # e.g., # CN threads
series = ["Static-MR", "RPC-MW (4K)", "OneSidedMW (4K)", "Ours"]
panels = [  # (panel label, ylabel, values series x len(x), log_y)
    ("(a) Throughput", "Throughput (Mops/s)",
     [[0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2], [0.5, 1.2, 1.4, 1.5, 1.5, 1.6, 1.6],
      [0.4, 2.0, 2.8, 3.2, 3.4, 3.5, 3.6], [0.6, 3.0, 4.5, 5.1, 5.4, 5.5, 5.6]], False),
    ("(b) P99 latency", "P99 Latency (μs)",
     [[20, 40, 60, 80, 100, 130, 160], [30, 200, 500, 900, 1400, 2000, 2800],
      [25, 60, 90, 120, 160, 200, 240], [22, 45, 60, 70, 80, 90, 100]], True),
    ("(c) Peak MN CPU", "Peak MN CPU usage",
     [[1, 1, 1, 1, 1, 1, 1], [0.2, 1.0, 1.9, 2.5, 3.0, 3.4, 3.8],
      [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1], [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]], False),
]
xlabel = "# CN Threads"
OUT = "line_panels"
# --------------------------------------

ic.setup()
fig, axes = plt.subplots(1, len(panels), figsize=ic.figsize("double", aspect=4.2))
colors = ic.palette("tab", len(series))
colors[-1] = "#d62728"                                   # ours pops (red), baselines tab colors
for ax, (title, ylab, vals, logy) in zip(axes, panels):
    ic.lines(ax, x, vals, series, colors=colors)
    if logy:
        ax.set_yscale("log"); ic.log_ticks(ax, "y")
    ax.set_xlabel(xlabel); ax.set_ylabel(ylab)
    ax.set_xticks([1, 96, 192, 288])
    ic.panel_label(ax, title)
fig.subplots_adjust(wspace=0.42)
ic.top_legend(fig, ncol=len(series))
ic.save(fig, OUT)
