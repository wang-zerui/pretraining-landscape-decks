---
name: ipads-data-charts
description: Draw publication-quality data/evaluation plots (grouped bars, stacked bars, line panels, CDFs, time series, heatmaps, scatter, box plots) in the SJTU-IPADS / systems-paper style (OSDI, SOSP, NSDI, ATC, EuroSys, FAST, ASPLOS), distilled from 571 QA'd chart crops of 74 IPADS papers (2023–2026). Use when the user asks to plot evaluation results, draw a bar/line/CDF figure for a paper, make a chart "look like IPADS / OSDI style", restyle an existing matplotlib script for a paper, or build a multi-panel (a)(b)(c) figure with a shared legend. Produces a matplotlib script plus vector PDF (for \includegraphics) and PNG preview. For architecture/workflow/mechanism diagrams use ipads-arch-figures instead; for generic non-paper charts use dataviz.
---

> Path convention: `<skill-dir>` means the directory this SKILL.md was loaded from; sibling skills (e.g. other ipads-*/usenix-* skills) live next to it as `<skill-dir>/../<name>`. The paper corpus is the private GitHub repo `wang-zerui/ipads-figures-pdfs`, reached through `<skill-dir>/scripts/ipads_corpus.py` (see the corpus section below); skip the corpus steps when it is not reachable.

# IPADS-style data charts

Plot measurements the way IPADS evaluation sections do: column-width figures with
tiny sans-serif text that is **never rescaled by LaTeX**, a frameless legend strip
across the top, black-edged bars with hatch patterns, light dashed y-grid inside a
fully boxed axes, (a)(b)(c) panel labels under each panel, and one red/bold
annotation only where the caption needs it. Write a matplotlib script, render to
PDF + PNG, then **look at the PNG and iterate** until it passes the QA checklist.

## Reference corpus

The exemplar charts come from the 80 IPADS papers (2023–2026), kept as full PDFs in the
**private** GitHub repo `wang-zerui/ipads-figures-pdfs` (`pdf/<zoteroid>-<stem>.pdf`).
Exemplar ids below have the form `<stem>_p<page>_fig<n>` (`sosp25-zhang_p10_fig8` =
Figure 8 on page 10 of `sosp25-zhang`). `scripts/ipads_corpus.py` resolves them:

```bash
python3 <skill-dir>/scripts/ipads_corpus.py page sosp25-zhang_p10_fig8 osdi26-zheng_p6_fig6
#   -> renders each page to PNG (150 dpi); prints "<png>  (Figure n on page p)  <caption>"
python3 <skill-dir>/scripts/ipads_corpus.py grep 'CDF|breakdown'
#   -> searches all ~1,200 figure captions (architecture figures included); prints ids
```

Then **Read the printed PNG** and look at the named chart on that page. The caption
search matches caption words, not a chart-type label, so search by what the chart
shows (`CDF`, `breakdown`, `timeline`, `throughput`, `speedup`) and skip the
architecture diagrams among the hits.

Corpus location: `$IPADS_PDFS` (clone, default `~/ipads-figures-pdfs`, cloned on first
use, ~340 MB, needs GitHub access to the private repo) and `$IPADS_CORPUS` (cache, default
`~/.cache/ipads-corpus`). In a Claude cloud session, attach the repo first (`add_repo`
owner `wang-zerui`, repo `ipads-figures-pdfs`), clone it as that tool says, and
`export IPADS_PDFS=<clone dir>`. Needs `pypdf` and, for `page`, poppler's `pdftoppm` or
PyMuPDF. The first caption search extracts all 80 papers once (~2 min). If the repo cannot be reached, skip step 1 and rely on
`references/style-guide.md`.

## Toolchain

```bash
# run.sh uses ~/.claude/skills/.venv-charts if present, else python3 (+pip matplotlib numpy)
bash <skill-dir>/scripts/run.sh my_fig.py   # runs with helper lib on PYTHONPATH
```

`scripts/ipads_charts.py` is the helper library every script imports
(`import ipads_charts as ic`): column-exact `figsize`, palettes, hatch cycle,
`grouped_bars`, `bar_labels`, `top_legend`, `panel_label`, `ecdf`, `mark_percentile`,
`event_line`, `better_arrow`, `save`. `assets/ipads.mplstyle` holds the rcParams
(applied by `ic.setup()`). No venv is required: `scripts/run.sh` falls back to `python3` and installs matplotlib/numpy with pip if missing.

## Workflow

**Step 0 — Pin down the brief.** From the request (ask only if truly ambiguous): the
data (or where to load it from), what comparison the figure must make in one
sentence, the column span, and whether it is one panel or several. Default single
column (84% of corpus charts): `240pt × ~100pt` (aspect 2.4). Go double column
(`figure*`, 505pt × ~115pt) only for ≥ 3 panels in a row or long time series. Never
draw at one size and let `\includegraphics` shrink it — that is how 7pt text becomes
4pt, the most common reviewer complaint.

**Step 1 — Study 2–3 exemplars of the same chart type.** Render these with
`scripts/ipads_corpus.py page <id> ...` and Read the PNGs (or `ipads_corpus.py grep
<keyword>` for closer matches):

| Chart type | Exemplars (ids for `ipads_corpus.py page`) |
|---|---|
| Grouped bars with hatches, (a)(b) panels | `osdi26-zhang-jing_p12_fig8.png`, `sosp25-zhang_p10_fig8.png`, `ChenOSDI24_p8_fig4.png` |
| Bars with value / speedup labels on top | `nsdi26-xu_p12_fig13.png`, `asplos26-he_p11_fig16.png`, `sosp25-zhang_p12_fig13.png` |
| Grouped bars with error bars | `sosp25-zhang_p12_fig15.png`, `nsdi26-xu_p11_fig11.png` |
| Bars + line on twin axis | `osdi26-xin_p12_fig10.png`, `LuEurosys24_p3_fig3.png`, `osdi26-lyu_p14_fig9.png` |
| Stacked bars (breakdown) | `TangVLDB24_p11_fig14.png`, `asplos26-he_p7_fig9.png`, `liu-asplos23_p11_fig11.png` |
| Horizontal stacked % bars | `sosp25-zhang_p11_fig12.png`, `eurosys26-hu_p13_fig15.png` |
| Line panels sharing a top legend | `nsdi26-wang-zixuan_p11_fig7.png`, `liu-fast24_p14_fig15.png`, `eurosys26-xu_p11_fig14.png` |
| Time series with event marker | `atc25-wang-jiali_p13_fig16.png`, `2506_p5_fig10.png`, `osdi26-chai_p3_fig2.png` |
| CDF (single / grid / with P99 marker) | `osdi26-zheng_p6_fig6.png`, `ZhangOSDI24_p13_fig13.png`, `osdi25-chai-xiaohu_p4_fig5.png` |
| Heatmap with annotated cells | `osdi26-chai_p4_fig4.png`, `2506_p8_fig20.png` |
| Scatter / Pareto / design space | `osdi26-xin_p3_fig1.png`, `atc25-zheng_p4_fig1.png`, `neurips2025-zhou_p9_fig5.png` |
| Box plots | `li-sosp24_p8_fig9.png`, `osdi25-chai-xiaohu_p3_fig3.png` |

**Step 2 — Plan before coding.** Decide: span and figsize in pt; number of panels
and their layout (side-by-side panels in one row for single column, ≤ 3; a 2×N grid
only when panels share x); which series is *ours* (it gets the darkest/most
saturated color and the last position in every group); legend content and where
it goes (top strip by default); which ONE thing gets an annotation. Read
`references/style-guide.md` for the measured numbers (sizes, fonts, palettes,
line widths) and per-chart-type rules.

**Step 3 — Write the script.** Copy the closest file from `templates/` and replace
the data (`templates/previews/*.png` show what each template renders to). Keep `ic.setup()` + `ic.figsize()` — they pin the column width and the
6.5–7pt text. Put data in plain lists/arrays at the top of the script (or load a
CSV) so the user can edit numbers without touching style code. Before rendering,
run the draft against `references/antipatterns.md` (titles inside the figure,
rainbow colors, fonts ≥ 9pt, seaborn themes, rotated tick labels, unlabelled axes,
legend boxes covering data).

**Step 4 — Render and self-review (the critical loop).**

```bash
bash <skill-dir>/scripts/run.sh fig.py    # -> fig.pdf + fig.png (300 dpi)
```

**Read fig.png** and check the QA checklist at the end of
`references/style-guide.md`: text ≥ 6pt at final size, no overlapping tick labels,
legend not covering data, y-axis has unit, bars don't clip, every panel labelled,
consistent colors across panels. Fix and re-render; expect 2–3 rounds. Do not
deliver a figure whose PNG you have not inspected.

**Step 5 — Deliver.** Place `fig.py` + `fig.pdf` + `fig.png` where the user wants
(paper's `figures/` dir if evident, else cwd). Report with the LaTeX snippet:

```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=\columnwidth]{figures/fig.pdf}  % width=\textwidth in figure*
  \caption{\textbf{One-sentence takeaway.} What is plotted, setup, and the one
  number the reader should remember (e.g., ``1.8$\times$ over vLLM'').}
  \label{fig:...}
\end{figure}
```

Captions live in LaTeX, never in the figure. Mention that the `.py` is the
editable source and the numbers sit at its top.

## Hard rules

- **Column-exact size, no rescaling.** `ic.figsize("single")` = 240pt wide,
  `ic.figsize("double")` = 505pt. Set `width=\columnwidth` / `\textwidth` in LaTeX
  and nothing else. Text 6.5–7pt (ticks/legend) and 7pt (axis labels); never above 8pt.
- **Sans-serif** (Helvetica/Arial) is the house default; switch to Times only if
  the user's paper class is serif-heavy and they ask.
- **Legend on top**, frameless, one row, ordered as the bars appear left→right;
  inside the axes only when there is clear empty space. Never let a legend cover data.
- **Bars**: black 0.6pt edges, hatch cycle for ≥ 3 series or when the figure may be
  printed in grayscale, *ours* darkest and rightmost. Value labels on bars only when
  the caption cites those numbers (≤ 12 bars); speedups as `1.8×`.
- **Axes**: all four spines kept (boxed), light dashed y-grid only, y-axis label
  with unit in parentheses (`Latency (ms)`, `Throughput (Kops/s)`), x tick labels
  horizontal (abbreviate instead of rotating; ≤ 30° tilt if unavoidable).
- **Color**: one palette per figure and per paper (tab10 default; sequential blues
  for variants of the same system; grays for baselines). Red text/arrow = the one
  problem or gain the caption talks about; no other decorative color.
- **No titles inside the figure.** Panel captions are `(a) Short noun phrase` under
  each panel, bold optional; the figure title is the LaTeX caption.
- **No numbers the caption does not use**; no gridlines on x; no 3D, shadows,
  gradients, seaborn/ggplot themes, or emoji markers.
- Save PDF (vector, fonttype 42) first, PNG second; `bbox_inches="tight"`,
  `pad_inches=0.02`.
