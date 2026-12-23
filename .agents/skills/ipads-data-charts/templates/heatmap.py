"""Annotated heatmap with colorbar, single column. Exemplars: osdi26-chai_p4_fig4, 2506_p8_fig20."""
import matplotlib.pyplot as plt
import numpy as np
import ipads_charts as ic

# ---------------- DATA ----------------
rows = [f"C{i}" for i in range(1, 7)]
cols = [f"S{i}" for i in range(1, 12)]
rng = np.random.default_rng(2)
M = np.where(rng.random((6, 11)) < 0.5, 0, rng.gamma(1.2, 2.5, (6, 11)))   # capacity %
M[1, 8] = 11.3
cbar_label = "Capacity (%)"
OUT = "heatmap"
# --------------------------------------

ic.setup()
fig, ax = plt.subplots(figsize=ic.figsize("single", aspect=2.0))
ax.grid(False)
im = ax.imshow(M, cmap="Blues", aspect="auto", vmin=0, vmax=M.max())
ax.set_xticks(range(len(cols)), cols); ax.set_yticks(range(len(rows)), rows)
ax.tick_params(length=0)
thr = 0.55 * M.max()
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=5.5,
                color="white" if M[i, j] > thr else "black")
cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
cb.set_label(cbar_label); cb.outline.set_linewidth(0.6); cb.ax.tick_params(width=0.6, length=2)
ic.save(fig, OUT)
