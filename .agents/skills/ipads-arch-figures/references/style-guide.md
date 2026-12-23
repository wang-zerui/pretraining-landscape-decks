# IPADS figure style guide

Distilled from 357 architecture/workflow/mechanism figures in IPADS papers
(OSDI, SOSP, NSDI, ATC, EuroSys, FAST, ASPLOS, VLDB, 2023–2026). Most were drawn
in draw.io/PowerPoint; this guide reproduces that look in hand-written SVG.

## Canvas — single vs. double column (measured on the 357-figure corpus)

Units: author the SVG with `width="Wpt" height="Hpt" viewBox="0 0 W H"` so 1 user
unit = 1pt; the PDF drops into LaTeX at exactly that size. White background, no
outer border. The two column spans are DIFFERENT design regimes, not a rescale:

| | Single column (86% of corpus) | Double column (`figure*`, 13%) |
|---|---|---|
| Width | **240pt** (≈ `\columnwidth`) | **505pt** (≈ `\textwidth`) |
| Aspect ratio (w:h) | typically **1.5–2.5**; tall figures down to **0.9–1.2** are normal (stacked panels, protocol chains) | typically **2.6–5**, up to 5.5; almost never taller than 2.2 |
| Height range | 100–260pt | 90–190pt |
| Label / arrow text | **6.5–7.5pt** (corpus dips to 6) | **7–8pt** |
| Container/panel titles | **7.5–9pt bold** | **9–10pt bold** |
| Side-by-side panels | ≤ 2 (prefer stacking panels vertically) | 3–5 panels in a row |
| Legend | top strip above the figure or folded into free corners | top strip, side column, or a boxed legend at one end |

Choosing the span: comparisons with ≥ 3 panels, execution timelines, and
pipelines with ≥ 3 phase containers want double column; a single mechanism,
stack, or overview almost always fits (and belongs in) one column — tall-and-
narrow is fine there. Match the venue: some single-column-layout venues
(PACMMOD/VLDB camera-ready) have ~360–500pt text width — ask or check the class
file, then treat it as the "double" regime with its width.

Density note: single-column figures compensate for width with smaller text and
tighter packing (padding 4–6pt); double-column figures keep the same ink weights
(1pt boxes) but give text more air (padding 6–10pt). Never design at one span
and rescale to the other — \includegraphics scaling that shrinks 8pt text to
~4pt is the most common reviewer complaint about figures.

## Palette (draw.io pastels + ink)

Fills are soft pastels; borders either the matching muted tone or plain black
(both appear in the corpus — pick ONE convention per figure; black borders read
crisper and are the safer default).

| Role (typical) | fill | matching border |
|---|---|---|
| Primary component / "system" blue | `#dae8fc` | `#6c8ebf` |
| Ours / valid / safe green | `#d5e8d4` | `#82b366` |
| Data / cache / buffer cream | `#fff2cc` | `#d6b656` |
| Active / highlight orange | `#ffe6cc` | `#d79b00` |
| Problem / legacy / hot red-pink | `#f8cecc` | `#b85450` |
| Metadata / index lavender | `#e1d5e7` | `#9673a6` |
| Unmodified / external gray | `#f5f5f5` | `#666666` |
| Neutral | `#ffffff` | `#000000` |

Accent ink (text + arrows, never fills):
- **Red `#cc0000`** — problems, overheads, "SLO violation!", checkpoint/downtime markers.
- **Blue `#0066cc`** — our actions/mechanisms ("Swap out", "Adjust parameters").
- **Green `#008000`** — success/final results ("Finalized", "Return"). Use sparingly.
- Gray `#888888` — de-emphasized flows (e.g., background loading traffic).

Rules: the DEFAULT scheme is one highlight fill for the paper's new components and
white/gray for everything pre-existing (WeBridge: green = ours, rest white; gCROP:
one yellow hero box). Use 3–4 fills only when the caption needs a taxonomy ("colors
imply isolation classes") — then a legend is mandatory. Same fill = same category
everywhere, including across panels. Gray/white for context, color for what the
figure argues about. Big containers stay white / pale-tint / dashed+pale-tint;
saturated pastels go on small boxes only.

## Typography

- Family: `Helvetica, Arial, sans-serif` on everything. Code/API/field names:
  `Menlo, 'Courier New', monospace`, ~0.5–1pt smaller than neighbors.
- Sizes (at final size) follow the column-span table above: single column —
  labels 6.5–7.5pt, titles 7.5–9pt bold; double column — labels 7–8pt, titles
  9–10pt bold. Arrow labels/legend sit at the label size or 0.5pt below it.
  Absolute minimum 6pt (only in dense single-column mechanism figures); ≤ 3
  sizes per figure at either span.
- Bold = names of components, containers, panel sublabels. **Arrow/flow/artifact
  labels are plain roman** ("Recorded Paths", "call sp(…)"). Italic = side
  commentary, roles, "(e.g., …)" notes. Bold-italic for the system's own name.
  Colored bold = named mechanisms; the label color matches its arrow's color.
- Width estimates when sizing boxes: Helvetica ≈ 0.50 × font-size per character
  (bold ≈ 0.55), Menlo ≈ 0.60. Two-line labels beat shrinking the font.
- Multi-line labels: separate `<text>` lines (or `<tspan x=.. dy="9">`), line
  step ≈ 1.15× font size, centered with `text-anchor="middle"`.
- Vertical centering: for a box center at cy, put the text baseline at `cy + 0.35×size`
  (single line) or start line 1 at `cy − 0.575×size×(n−1) + 0.35×size` for n lines.
- Text over lines/busy areas: white halo — `paint-order="stroke" stroke="#fff"
  stroke-width="2.5"`.
- No figure title inside the SVG; the LaTeX caption does that job.

## Strokes & boxes

- Component box: `stroke-width="1"`, `rx="3"`–`"5"` (rounded). Square corners for
  hardware, memory cells, tables.
- Outer container / machine boundary: `stroke-width="1.2"`–`"1.5"`, `rx="5"`, fill
  white or a *very* light tint of its category; title 9pt bold at top-left
  (x+6, y+12) or top-center.
- Dashed = logical/virtual grouping, trust boundary, optional part:
  `stroke-dasharray="4,2.5"` (strong) or `"2,2"` (weak/ghost). Ghost/empty slots:
  gray dashed border, white fill.
- Thin separator lines between panels/layers: `stroke="#999" stroke-width="0.75"`.

## Arrows

All arrowheads are small filled triangles (see recipes for markers). One head color
per line color.

| Style | Meaning |
|---|---|
| Solid black, 1pt | control/data flow, calls |
| Dashed black/gray, 1pt | async, implicit, metadata, "logical" link |
| Solid colored (red/blue/green), 1.25–1.5pt | a *specific* flow the figure narrates (problem path red, our path blue/green) |
| Double-headed (`marker-start` + `marker-end`) | bidirectional channel |
| Fat hollow "block arrow" (white fill, black border) | state transition between before/after snapshots, or a major stage hand-off |
| Curved (`Q`/`C` paths) | fine for cross-figure hops; keep flat-ish |

Arrowheads must *touch* the target's border, never pierce inside; leave a ~2pt gap
at the source.

## Step badges (the ❶❷❸ workflow markers)

Draw, don't rely on glyphs: black circle `r="6"` + white bold 8pt number, centered
(`dy` baseline trick in recipes). Place on the arrow midpoint or right next to the
action. Secondary sequence (if two flows coexist): white circle, black border, black
number (①-style), or a colored circle matching that flow's color.
Badge order = narrative order; the caption references them.

## Canonical layouts

1. **System overview + workflow** — outer containers per machine/side (e.g., client
   left, server right), colored component boxes inside, numbered arrows telling one
   story ❶→❺, legend top-left or right edge. Multi-phase pipelines: dashed phase
   containers ("Phase N: Name (§N)") left→right joined by fat hollow arrows; data
   artifacts drawn as typed chips (doc/cylinder/grid icons, one fill per artifact
   family) that REPEAT in every phase they flow through — two-family palette:
   component color + artifact color, externals gray with a tiny icon.
2. **Layered stack** — hardware at bottom, kernel/runtime above, apps on top; full-width
   thin layers; our components colored, unmodified ones gray/white; vertical arrows
   for calls crossing layers; privilege boundaries as dashed horizontal lines with
   edge labels (EL0/EL1, user/kernel).
3. **Comparison panels** — (a)(b)(c)… left→right, existing approaches first, ours last
   (optionally bold "(d) This work (Name)"); thin gray vertical dividers; identical
   inner layout per panel so differences pop; shared legend strip on the left or top;
   bold 8–9pt sublabel centered under each panel.
4. **Before/after snapshot** — two copies of the same structure stacked or side by
   side, fat hollow block arrow between, red/blue callouts marking what changed.
5. **Execution timeline** — one lane per actor (label left, bold, two-line if
   needed), work = small rects on the lane, PLUS a lane for the state variable the
   mechanism manipulates (queue occupancy as a step curve with small numbers) and an
   explicit time axis (tick lane or "timeline" arrow). Identity-tracking colors are
   saturated (one color per frame/request, repeated producer→consumer); the
   troublemaker item is dyed red; failure slots carry in-situ labels ("Jank") per
   occurrence; stages are named between dashed vertical dividers; events = vertical
   red lines with labels; overhead = hatched rects; ≤ 1-sentence colored event
   callouts with leader arrows are allowed. Panel labels may sit top-left.
6. **Memory / cell grid** — rows of 8–10pt squares; fill encodes state (legend!);
   `…` text ellipsis between groups; region labels rotated 90° on the left
   (`transform="rotate(-90 x y)"`).

## Ornaments seen throughout the corpus

- Hatched fill (diagonal stripes, usually red or gray) = copied/dirty/overhead region.
- Small geometric icons only where they earn their space: chip (CPU), stacked docs,
  DB cylinder, lock; an emoji glyph (🔥 overload, 📷 checkpoint, ✂ etc.) appears in
  some corpus figures — allowed, ≤ 2 per figure, 9–11pt.
- Section cross-refs "(§4.2)" in bold accent color next to the mechanism they name
  (great for overview figures of the design section).
- Red ✗ / green ✓ marks for rejected/accepted paths.
- `⋯` ellipsis text for elided repetition; a stack effect = 2–3 offset copies of the
  same rect (offset 2.5pt up-right, back copies plain white).

## Composition rules

- 4pt alignment grid; padding inside containers 6–10pt; sibling gap 6–10pt;
  panel gap 12–16pt.
- Align box edges and centers ruthlessly — misalignment is the #1 amateur tell.
- Horizontal flow left→right (or bottom→top for stacks). Time flows right.
- Density: IPADS figures are information-dense but never cramped; if labels shrink
  below 7pt, cut words or enlarge the canvas, don't shrink text.
- Everything that the caption will discuss must be findable: badge numbers, colors,
  hatches all resolvable via legend + labels alone.

## QA checklist (run against the rendered PNG every iteration)

1. No text overlapping strokes/other text; every label inside its box with ≥ 2pt
   slack; parallel arrows each have a label in its own whitespace (no corridor pileup).
2. Arrowheads touch target borders; **trace every arrow end-to-end — it must not
   pass through any box it doesn't relate to** (reroute or move endpoints).
3. Edges aligned (scan for 1–2pt jitter between neighboring boxes); consistent gaps.
4. If badges exist: caption-narrated sequence, in order, near their arrows, no
   badge+word double-encoding. If the figure is static structure: no badges at all.
5. ≤ 3 font sizes; fills follow the one-highlight-color default (or legend-backed
   taxonomy); every color/hatch either obvious or in the legend.
6. Content scan of every `<text>`: no performance numbers/benefit claims; no
   commas/semicolons/clauses; flow labels roman, not italic (see
   `references/antipatterns.md` for the full list).
7. Contrast: text on pastel ≥ readable; nothing pale-on-pale.
8. Squint test at final size (also render 1× or zoom out): the main structure —
   containers, flow direction, the highlighted path — must survive squinting.
9. Nothing clipped at canvas edges; ≥ 2pt margin all around (SVG has no bleed).
10. Generic-template smell: is there a concrete instance label (P0ᵥ₁, Q1–Q3, IV = 3)
    where cells/examples appear? Could this exact figure illustrate any paper? If
    yes, it's too generic — bind it to this system's mechanism.
