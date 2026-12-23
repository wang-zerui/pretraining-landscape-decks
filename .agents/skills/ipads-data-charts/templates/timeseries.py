"""Time series with an event marker and a twin axis (latency vs throughput), single column.
Exemplars: atc25-wang-jiali_p13_fig16, 2506_p5_fig10, osdi26-chai_p3_fig2."""
import matplotlib.pyplot as plt
import numpy as np
import ipads_charts as ic

# ---------------- DATA ----------------
rng = np.random.default_rng(1)
t = np.linspace(0, 24, 600)                                   # minutes
infer_lat = np.where(t < 7, 12 + rng.normal(0, 0.6, t.size), 15 + 6 * (t - 7) + rng.normal(0, 8, t.size))
train_tput = np.where(t < 7, 150 - 6 * t + rng.normal(0, 4, t.size), 5 + rng.normal(0, 1, t.size))
event_x, event_text = 7.0, "Reaching\nadjustment limit"
OUT = "timeseries"
# --------------------------------------

ic.setup()
fig, ax = plt.subplots(figsize=ic.figsize("single", aspect=2.4))
h1, = ax.plot(t, infer_lat, color="#1f77b4", linewidth=0.9, label="Infer")
ax.set_yscale("log"); ic.log_ticks(ax, "y")
ax.set_xlabel("Timeline (minute)"); ax.set_ylabel("Latency (ms)")
ax.set_xlim(0, 24); ax.set_xticks([0, 6, 12, 18, 24])
ax2 = ax.twinx()
h2, = ax2.plot(t, train_tput, color="#ff7f0e", linewidth=0.9, label="Train")
ax2.set_ylabel("Throughput (sam/s)"); ax2.set_ylim(0, 175); ax2.grid(False)
ic.event_line(ax, event_x, event_text, y=0.97)
ax.legend([h1, h2], ["Infer", "Train"], loc="center right", frameon=True, framealpha=1.0,
          edgecolor="black", fancybox=False, borderpad=0.4)   # inside: obvious empty region
ic.save(fig, OUT)
