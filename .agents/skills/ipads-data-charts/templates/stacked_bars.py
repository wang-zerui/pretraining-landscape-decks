"""Stacked breakdown bars + ratio line on a twin axis, single column.
Exemplars: LuEurosys24_p3_fig3, TangVLDB24_p11_fig14, osdi26-xin_p12_fig10."""
import matplotlib.pyplot as plt
import numpy as np
import ipads_charts as ic

# ---------------- DATA ----------------
groups = ["FINRA", "ML pred.", "ML train", "MapReduce"]
components = ["Func", "(De)serialization", "Messaging"]      # bottom -> top
values = [[18, 12, 55, 15], [60, 65, 25, 50], [22, 23, 20, 35]]   # % of end-to-end latency
ratio = [0.55, 0.68, 0.35, 0.52]                                 # line on right axis
ylabel, y2label = "Normalized Latency (%)", "Ratio"
OUT = "stacked_bars"
# --------------------------------------

ic.setup()
fig, ax = plt.subplots(figsize=ic.figsize("single", aspect=2.6))
conts = ic.stacked_bars(ax, groups, components, values, colors=["#d62728", "#ff7f0e", "#ffe6a8"], width=0.55)
ax.set_ylabel(ylabel); ax.set_ylim(0, 100)
ax2 = ax.twinx()
h, = ax2.plot(np.arange(len(groups)), ratio, color="#1f3a6e", marker="o", linestyle="--",
              linewidth=1.0, markersize=3.5, label="Ratio")
ax2.set_ylim(0, 1); ax2.set_ylabel(y2label, color="#1f3a6e"); ax2.tick_params(axis="y", colors="#1f3a6e")
ax2.grid(False)
handles = [h] + list(conts)
ic.top_legend(ax, handles=handles, labels=[hh.get_label() for hh in handles], ncol=len(handles))
ic.save(fig, OUT)
