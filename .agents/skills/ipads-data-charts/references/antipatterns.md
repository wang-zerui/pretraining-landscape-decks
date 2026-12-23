# Anti-patterns: what model-drawn charts do that IPADS charts never do

Run this list against the script BEFORE rendering, then again on the PNG.

## Size and text

- **Designing at 6×4 inches and letting LaTeX shrink it.** The corpus is 240pt wide
  with 6–7pt text; a `figsize=(6,4)` figure with 12pt fonts becomes 5pt text after
  `width=\columnwidth`. Use `ic.figsize(...)` and 6.5–7pt fonts; never rescale.
- **Fonts ≥ 9pt** anywhere inside the plot (corpus max ≈ 8pt). Also: mixing 4+
  font sizes; bold tick labels; ALL-CAPS labels.
- **Titles inside the figure** (`ax.set_title("Throughput comparison")`). Titles are
  LaTeX captions. Panel labels are `(a) noun phrase` *below* the panel — the only
  exception is a short workload/model name above each panel of a grid
  (`Trace A`, `Llama3-8B`) at 7pt when there is no room below.
- **Rotated x tick labels (45°/90°)** for ordinary categories — abbreviate or widen.
  Rotation appears in the corpus only for very long benchmark names.
- **Missing units** (`Latency` without `(ms)`; `Throughput` without `(req/s)`), or
  units in the title instead of the axis label.

## Color and marks

- **Rainbow / pastel-random palettes**, `Set3`, `hsv`, seaborn `deep` with 8 hues,
  or a different palette per figure. One palette per paper; baseline→ours order.
- **Ours not distinguishable**: ours must be the darkest/most saturated, last in
  each group, first in the legend from the right. Don't color ours light blue.
- **Bars without edges** and without hatches when there are ≥ 3 series (grayscale
  printing collapses them). Also: hatches so dense they turn bars black
  (`'////'` at 0.5pt is the max; use `'///'`).
- **Transparency on bars** (`alpha=0.6`) — corpus bars are opaque.
- **Gradient fills, 3D bars, drop shadows, rounded bars, glow lines.** Never.
- **Markers on time series** (hundreds of markers turn the line into a blob) or
  **no markers on scalability lines** (readers cannot tell series apart in B/W).
- **Emoji / unicode symbols as markers or in labels.**

## Layout

- **Legend box covering data** or a framed legend in the middle of the plot.
  Default is a frameless single row above the axes.
- **A legend per panel** repeating the same entries — draw it once for the figure.
- **Panels of different widths/heights** in one figure; y-axis label repeated on
  every panel when units are identical.
- **`plt.tight_layout()` alone** with a top legend — it clips the legend; use
  `fig.subplots_adjust(top=...)` or `bbox_inches="tight"` (helper does this).
- **Truncated y axis on bars** (starting at 50 to exaggerate). Bars start at 0;
  use log y or a broken axis (`ic.broken_bars` pattern) when ranges differ wildly.
- **Whitespace headroom missing** so value labels collide with the top spine —
  give ~15% headroom (`ax.set_ylim(0, 1.15*max)`).
- **Grid on both axes with solid lines**, or grid drawn above the bars.

## Content

- **Conclusions written inside the plot** ("2.3× faster!", "our system wins") —
  numbers go in the caption/text; at most one `1.8×` label above ours or one
  "Our gain" band.
- **Value labels on every bar** of a 30-bar chart. Label only when the caption
  cites those exact numbers.
- **Dozens of series in one panel** (the corpus caps around 6–7). Split into panels
  or aggregate.
- **Redundant encodings**: color + hatch + marker + linestyle all varying at once.
  Bars: color + hatch. Lines: color + marker. Linestyle only for the ideal/reference.
- **Seaborn / ggplot / dark themes / `plt.xkcd()`**; `sns.despine()` is not the
  house look either (spines are kept).
- **Fake precision**: `12.3456` tick labels; use `FormatStrFormatter('%.1f')` or
  integer ticks.
- **Inconsistent naming** between legend, caption, and text (`vllm` vs `vLLM`).

## Process

- Rendering once and not looking at the PNG. Always view it; expect 2–3 rounds.
- Hard-coding style in each script instead of `ic.setup()`, so companion figures
  drift apart.
- Saving only PNG. The paper needs the PDF (vector, fonttype 42).
