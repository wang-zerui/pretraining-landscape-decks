# IPADS data-chart style guide

Distilled from 571 visually QA'd evaluation/motivation plots in 74 IPADS papers
(OSDI, SOSP, NSDI, ATC, EuroSys, FAST, ASPLOS, VLDB, MICRO, ISCA, 2023–2026).
Numbers below were measured on the PDFs (final rendered size, i.e. what the
reader sees), not on the authors' source files.

## 1. Canvas — single vs. double column (measured)

| | Single column (84% of charts) | Double column (`figure*`, 16%) |
|---|---|---|
| Rendered width | **240pt** (crops 241–257pt incl. margins) | **505pt** (crops 404–517pt) |
| Height, q25 / median / q75 | 85 / **100** / 126pt | 97 / **114** / 173pt |
| Aspect w:h, q25 / median / q75 | 1.9 / **2.4** / 2.9 | 2.7 / **4.1** / 5.3 |
| Panels in a row | 1–2, occasionally 3 tiny ones | 3–6 |
| Panel grid | 2×2 or 2×3 when panels share x (height then 130–170pt) | 2×N rows only for trace-style dashboards |

Rules of thumb: a single-column chart is ~3.33in × 1.4in; a double-column one is
~7.0in × 1.6in. Tall single-column figures (aspect < 1.5) exist only for stacked
panels sharing the x axis. Set `figsize` to these physical sizes and put
`width=\columnwidth` in LaTeX so nothing is rescaled.

## 2. Typography (measured on in-figure text)

Distribution of rendered text size inside the plots: 5–8pt covers 85% of all
glyphs; median 6pt; axis labels and legends cluster at 6.5–7.5pt, tick labels at
5–6.5pt. Practically nothing exceeds 9pt.

| Element | Size | Notes |
|---|---|---|
| Axis labels (with unit) | **7pt** | `Latency (ms)`, `Throughput (Kops/s)`, `CDF (%)`, `Speedup` |
| Tick labels | **6–6.5pt** | horizontal; abbreviate long category names |
| Legend | **6.5pt** | one row across the top, frameless |
| Panel label `(a) …` | 7pt, often bold | below the x-axis label, centered |
| In-plot annotations / bar values | 5.5–6.5pt | speedups as `1.48×`; rotate 90° only when bars are narrow |

Font family (dominant per paper): Helvetica/Arial 29 papers, DejaVu Sans
(matplotlib default) 21, Times/serif 12. → **sans-serif is the house look**;
`Helvetica, Arial, DejaVu Sans` fallback chain. Use `pdf.fonttype 42` so text stays
editable and searchable. Math in labels via mathtext (`$\times$`, `$\mu$s`).

## 3. Ink weights (measured)

- Axes spines / tick marks: **0.5–0.6pt**. All four spines kept (boxed axes) in
  the large majority of charts; top/right removed only in a handful of papers.
- Grid: y only, dashed, **0.4pt**, light gray `#cccccc`–`#dddddd`, drawn below data.
  No x grid except on CDFs/log axes where both are sometimes used, and heat/scatter.
- Data lines: **1.0–1.5pt**, markers 3–4pt (`o s ^ D v x`), one marker per
  series, marker every point for ≤ 12 points, `markevery` otherwise.
- Bar edges: black **0.5–0.7pt**; hatch line width 0.5pt.
- Reference / event lines: dashed black or gray 0.6–0.8pt; red only when the
  caption calls it out.
- Dashes are rare in data series (0.5% of strokes): use dashed lines for the
  *reference* or *ideal* series, not to distinguish ordinary series.

## 4. Palettes (fills measured across the corpus)

Pick ONE per figure and keep it identical across all figures of the paper.

| Name | Colors (left→right = baseline→ours) | When |
|---|---|---|
| `tab` (default) | `#1f77b4 #ff7f0e #2ca02c #d62728 #9467bd #8c564b` | different systems; matplotlib default, most common |
| `blues` | `#deebf7 #9ecae1 #6baed6 #3182bd #104680` | variants/ablations of ONE system, ordered by strength (ours darkest) |
| `morandi` | `#82b0d2 #fa7f6f #ffbe7a #beb8dc #8ecfc9 #e7dad2` | soft multi-system comparison, 3–6 series |
| `muted` | `#e7dad2 #dbc0af #a5c2cd #7e8cad #3d3d3d` | breakdowns / stacked bars |
| `grays` | `#ffffff #c8c8c8 #8c8c8c #3d3d3d` | grayscale-safe bars (hatches carry the identity) |
| `oursred` | baseline grays + ours `#d62728` or `#c00000` | when ONE bar/line must pop |

Accent ink for annotations (text + arrows only): red `#cc0000` for the problem
or the gain ("Our gain", "SLO violation"), blue `#0066cc` for our action, green
`#2ca02c`/`#008000` for "Better" direction arrows. Never fill with accents.

Hatch cycle (used with black edges): `'' '///' '\\\\' 'xxx' '...' '+++' 'ooo'`.
Use hatches whenever there are ≥ 3 bar series or the figure may be printed in
grayscale; the hatch belongs to the *series*, so it is identical in every panel.

## 5. Legend

- Default: **one frameless row centered above the axes** (`loc="lower center",
  bbox_to_anchor=(0.5, 1.0)`), `ncol = number of series`, handle length ~1.4,
  column spacing 1.0. Shared by all panels of the figure — draw it once on the
  figure, not per panel.
- Inside the axes (`loc="best"`/`upper left`, thin frame or none) only when the
  data leaves an obviously empty corner (CDFs: lower right; monotone lines).
- Order legend entries in the same order the bars appear left→right (or lines
  top→bottom at the right edge).
- Entry names are the system/config names exactly as in the text (`vLLM`, `K8V4`,
  `+Batch`); no "our system (proposed)".

## 6. Per-chart-type rules

**Grouped bars** (most common, 124+ charts). Groups = workloads/models on x;
series = systems. Bar width 0.8 of the group slot; gap between groups; black edges;
hatch per series; *ours* last and darkest. Y starts at 0 (never truncate). Value
labels on top (5.5–6pt) only when the caption cites them; for speedup charts put
`1.8×` above ours only. Error bars: black caps 1.5pt, `capsize=1.5`, line 0.6pt.
Log y when ranges span ≥ 2 decades; then label ticks `10^0 10^1 …` and mention
"log scale" in the caption.

**Multi-panel bars / lines** ((a)(b)(c)). Same y label once on the leftmost
panel if units match; otherwise every panel labelled. Shared legend on top.
Panel label `(a) Workload name` centered below each panel's x-label (7pt, bold
in ~40% of the corpus). Keep panel widths equal; `wspace 0.25–0.35`.

**Stacked bars (breakdown)**. ≤ 5 components, `muted` or `blues` palette,
components ordered bottom→top from largest to smallest or in pipeline order;
legend order matches stack order. Percent breakdowns → horizontal stacked bars
with in-bar percentages (6pt, white on dark).

**Bars + line on twin axis**. Bars for the primary metric, a line with markers
(often red/orange) for the ratio; right axis labelled and colored to match the
line; legend lists both.

**Line plots / scalability**. x = threads/cores/batch/size; markers on every
point; ours darkest with `o`; baselines lighter. Use log x for sizes (1K…1M).
Annotate saturation or crossover with a short dashed vertical line + 6pt text.

**Time series / traces**. Thin lines (0.8–1.0pt), no markers, time on x with unit
(`Time (s)`), events as dashed vertical lines with 6pt text right of the line
("Reaching adjustment limit", "Retrieval end"), phases shaded `alpha 0.1`.
Twin axis when overlaying latency and throughput.

**CDF**. y = `CDF` (0–1) or `CDF (%)` (0–100); x usually log latency. Curves
1.2pt, ours darkest. Mark P50/P90/P99 with dashed gray lines and a 6pt label
(`P99`) when the text discusses tails; zoom inset (`inset_axes`) for the tail
when curves overlap near 1.0. Legend lower right inside.

**Heatmap**. `Blues` or `viridis`; annotated cells (6pt, auto white/black) when
≤ ~70 cells; colorbar to the right with unit label; integer ticks; no grid.

**Scatter / Pareto / design space**. One marker shape per system, 20–40pt²
markers, labels next to points (6.5pt), "Better ↑/→" arrow in a corner, shaded
"our gain" region `alpha 0.15` when the caption argues the frontier.

**Box plots**. Thin black boxes (0.6pt), median line colored, fliers 1.5pt; ≤ 6
boxes per panel; use when the caption talks about variance/tails.

## 7. Annotations (used sparingly)

- ONE takeaway per figure may be annotated: a speedup number over ours, a red
  "Our gain" band, a "Better" arrow, or an event line. Two at most.
- Text 6–6.5pt, plain roman; red only for the problem/gain; arrows 0.6pt with small
  heads (`arrowstyle="-|>"`, `mutation_scale=6`).
- Never put a title, the system name in large type, or conclusions ("2× faster!")
  inside the plot.

## 8. QA checklist (read the PNG before delivering)

1. Rendered width equals the column (240 / 505pt); nothing will be rescaled.
2. Smallest text ≥ 6pt; largest ≤ 8pt; ≤ 3 distinct sizes.
3. Every axis has a label with unit; y starts at 0 for bars; log axes say so.
4. No tick labels overlap; none rotated > 30°; abbreviations explained in caption.
5. Legend: one row on top (or in a truly empty corner), order = bar order, no frame
   covering data, every series present, no duplicates across panels.
6. Colors/hatches identical across panels and across the paper's figures; ours is
   the darkest and rightmost in each group.
7. Bars: black edges, hatched when ≥ 3 series, no clipped bars, value labels don't
   collide with the top spine (`ylim` headroom ~15%).
8. Panels labelled `(a)(b)…` below; equal widths; shared y label not repeated
   when units match.
9. Exactly the annotations the caption needs; nothing decorative; no title.
10. PDF saved with fonttype 42, `bbox_inches="tight"`, PNG 300 dpi inspected.
