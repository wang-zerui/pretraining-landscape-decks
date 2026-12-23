---
name: "ipads-arch-figures"
description: "Draw publication-quality architecture, overview, workflow, and mechanism diagrams in the SJTU-IPADS / systems-paper style (OSDI, SOSP, NSDI, ATC, EuroSys, FAST). Use when the user asks to draw/create/redo a paper figure, architecture diagram, system overview, workflow or mechanism illustration, comparison panels (existing vs. our approach), execution timeline, or memory-layout diagram — especially for LaTeX/Overleaf papers. Produces hand-authored SVG rendered to vector PDF (for \\includegraphics) plus PNG preview via headless Chrome. Not for pure data/eval plots (use ipads-data-charts for those)."
---

> Path convention: `<skill-dir>` means the directory this SKILL.md was loaded from; sibling skills (e.g. other ipads-*/usenix-* skills) live next to it as `<skill-dir>/../<name>`. The paper corpus is the private GitHub repo `wang-zerui/ipads-figures-pdfs`, reached through `<skill-dir>/scripts/ipads_corpus.py` (see the corpus section below). **Studying corpus exemplars is mandatory — never skip it.**

# IPADS-style paper figures

Draw diagrams the way top systems papers do: pastel component boxes, layered stacks,
dashed grouping containers, numbered workflow badges (❶❷❸), red "problem" / blue "our
mechanism" annotations, (a)(b)(c) comparison panels. Author as SVG, render to vector
PDF + PNG, then **look at the PNG and iterate** until it passes QA.

## Reference corpus (MANDATORY)

The 80 IPADS papers (2023–2026) live as full PDFs in the **private** GitHub repo
`wang-zerui/ipads-figures-pdfs` (`pdf/<zoteroid>-<stem>.pdf`). Exemplar ids below have
the form `<stem>_p<page>_fig<n>` (`kunserve-eurosys26_p4_fig3` = Figure 3 on page 4 of
the KunServe paper). `scripts/ipads_corpus.py` resolves them:

```bash
python3 <skill-dir>/scripts/ipads_corpus.py page kunserve-eurosys26_p4_fig3 starfish_p4_fig2
#   -> renders each page to PNG (150 dpi); prints "<png>  (Figure n on page p)  <caption>"
python3 <skill-dir>/scripts/ipads_corpus.py grep 'timeline|pipeline'
#   -> searches all ~1,200 figure captions; prints "<id>  <caption>" (feed ids to `page`)
```

Then **Read the printed PNG** and look at the named figure on that page.

Corpus location: `$IPADS_PDFS` (clone, default `~/ipads-figures-pdfs`, cloned on first
use, ~340 MB, needs GitHub access to the private repo) and `$IPADS_CORPUS` (cache, default
`~/.cache/ipads-corpus`). In a Claude cloud session, attach the repo first (`add_repo`
owner `wang-zerui`, repo `ipads-figures-pdfs`), clone it as that tool says, and
`export IPADS_PDFS=<clone dir>`. Needs `pypdf` and, for `page`, poppler's `pdftoppm` or
PyMuPDF (install them if missing). The first caption search extracts all 80 papers once (~2 min).

**No-skip rule.** Getting the corpus is part of the job, not an optional extra:
- Cost, time, or clone size is never a reason to skip it. Do it before drawing anything.
- If a step fails (add_repo denied, clone error, missing tool), fix it: install the
  dependency, retry the clone, check the proxy/README for network issues.
- Only if the repo is genuinely unreachable after that, **STOP before drawing** and tell
  the user exactly what failed and what they can do (grant repo access / reconnect
  GitHub, or upload the exemplar paper PDFs). Do not fall back to
  `references/style-guide.md` alone and do not deliver a figure drawn without
  exemplars, unless the user explicitly says to proceed without them.

## Workflow

**Step 0 — Pin down the brief.** From the user's request (ask only if truly ambiguous):
what the figure must show (components, flows, the one idea it argues), the column
span, and what to emphasize vs. gray out. Single column (240pt) and double column
(505pt, `figure*`) are different design regimes — different font sizes, aspect
ratios, and panel budgets (see the table at the top of `references/style-guide.md`).
Default single column (86% of corpus figures are): one mechanism/overview fits a
column, and tall-and-narrow is fine there. Go double only for ≥ 3 side-by-side
panels, timelines, or ≥ 3-phase pipelines. Never design at one span and let
\includegraphics rescale to the other.

**Step 1 — Study 2–3 exemplars of the same figure type (MANDATORY, never skip).**
Set up the corpus (see above), render the exemplars with
`scripts/ipads_corpus.py page <id> ...`, and **Read every rendered PNG** — at least
two from the table below for the matching figure type, plus at least one closer match
found with `ipads_corpus.py grep <words>` over all captions when the subject allows
(e.g. `grep 'NCCL|collective|GPU'`). Before moving on, write down for each exemplar
the concrete idioms you will borrow (layout, container style, palette usage, label
density, arrow conventions). Step 2 may not start until this list exists.

| Figure type | Exemplars |
|---|---|
| System overview + numbered workflow | `nsdi26-wang-zixuan_p6_fig3.png`, `osdi25-wu-yuanpei_p8_fig6.png` |
| Layered stack (HW→kernel→apps) | `ChenOSDI24_p6_fig3.png`, `WuSOSP23_p3_fig2.png` |
| Comparison panels (a)(b)(c), existing vs. ours | `kunserve-eurosys26_p4_fig3.png`, `starfish_p4_fig2.png`, `osdi25-zhang-dingyan_p7_fig9.png` |
| Execution timeline (lanes per device) | `atc25-chen-le_p7_fig4.png` |
| Memory / cell-grid state | `ZhouFAST25_p7_fig5.png`, `kunserve-eurosys26_p4_fig3.png` |
| Dataflow / pipeline with operators | `sosp25-chen_p6_fig6.png`, `eurosys26-zhou_p5_fig3.png` |
| Protocol / cross-module steps | `FengASPLOS24_p9_fig9.png`, `LuEurosys24_p3_fig2.png` |

**Step 2 — Plan the layout in text before writing SVG.** Decide canvas size in pt,
split the width into regions, list every box with (x, y, w, h) on a 4pt grid, route
arrows, place step badges in narrative order, and budget text (≤ ~5 words per label).
Read `references/style-guide.md` for palette, typography, stroke, and layout rules.
Tie the plan back to the exemplar idioms recorded in Step 1.

**Step 3 — Author the SVG.** Start from `templates/skeleton-column.svg` (240pt,
single column) or `templates/skeleton.svg` (505pt, `figure*`) — both carry all
markers and hatch patterns in `<defs>`; copy shapes from `references/svg-recipes.md`. Work in pt
(viewBox unit = 1pt). Keep the SVG hand-editable: comment sections
(`<!-- panel (b) -->`), group logically with `<g>`. Before rendering, run the draft
against `references/antipatterns.md` (model habits that real paper figures never
show — performance numbers, prose punctuation, badge/color inflation, tunnel
arrows); its pre-render self-check is mandatory.

**Step 4 — Render and self-review (the critical loop).**

```bash
bash <skill-dir>/scripts/render.sh fig.svg
```

This writes `fig.png` (3× preview) and `fig.pdf` (vector, exact pt-sized MediaBox).
**Read fig.png** and check against the QA checklist at the end of
`references/style-guide.md` (overlaps, arrowhead contact, alignment, legend coverage,
font-size discipline). Also compare it side by side with the Step 1 exemplar PNGs:
does it look like it belongs in the same paper? Fix and re-render. Expect 2–4 rounds;
do not deliver a figure whose PNG you have not inspected.

**Step 5 — Deliver.** Place `fig.svg` + `fig.pdf` + `fig.png` where the user wants
(paper's `figures/` dir if evident, else cwd). Report which exemplars (ids) were
studied and which idioms were borrowed from each, then give the LaTeX snippet:

```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=\columnwidth]{figures/fig.pdf}  % \textwidth in figure*
  \caption{\textbf{Bold one-sentence summary.} Explanatory sentences; reference
  step badges as \ding{182}\ding{183} or (1)(2).}
  \label{fig:...}
\end{figure}
```

The caption lives in LaTeX, never inside the SVG. The SVG stays editable in
draw.io / Illustrator / Inkscape — mention that to the user.

## Hard rules

- **Exemplars first, always.** Every figure is drawn only after reading ≥ 2 corpus
  exemplar PNGs of the same figure type (Step 1). No exemplars → no figure, unless the
  user explicitly waives it.
- Vector only: no raster effects, no gradients, no drop shadows.
- **No performance numbers or benefit claims in the figure** (no "3.2× faster",
  no "≤96% overhead") — results live in eval plots and the caption. Allowed numbers:
  identifiers (GPU0, P0ᵥ₁), mechanism counts (BS = 16), HW specs in a legend.
- **Labels are noun phrases** — no commas/semicolons/trailing periods; prefer
  "in/with/for" over commas; explanations go in the caption.
- Default color scheme: the paper's NEW components get ONE highlight fill; everything
  pre-existing is white/gray. More fills only for a real taxonomy → legend required.
- Text ≥ 6.5pt at final size; ≤ 3 distinct font sizes per figure. Arrow/flow labels
  plain roman; italic only for commentary; bold(+color) for mechanism names/titles.
- Emphasis budget: red = problem/mechanism-on-hot-path, blue = our action — a few
  words each; label color matches its arrow color.
- Numbered badges only when the caption narrates the sequence; badge OR "1. Verb"
  text, never both for the same step.
- For a pure data chart (bars/lines of measurements), do not use this skill's SVG
  path — use the ipads-data-charts skill (matplotlib, same corpus) instead; small decorative mini-plots
  inside a diagram are fine (recipe provided).