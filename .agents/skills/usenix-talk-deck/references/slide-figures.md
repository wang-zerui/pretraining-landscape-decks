# Slide figures with ipads-arch-figures (slide scale + build states)

Every figure that explains a mechanism, a principle, a root cause, or a workflow is drawn with the
`ipads-arch-figures` skill (`<skill-dir>/../ipads-arch-figures/`). Read its `SKILL.md`,
`references/style-guide.md` (palette, roles, QA checklist), `references/svg-recipes.md` (shapes), and
`references/antipatterns.md` (pre-render self-check) before the first figure. Measured charts go to
`ipads-data-charts` instead. This chapter lists only what changes when the figure lives on a slide.

## A. What changes from paper scale

| | Paper (ipads-arch-figures default) | Slide (this skill) |
|---|---|---|
| Canvas | 240pt / 505pt wide | **{full}: 872 × 360pt** (872 × 280-300 with a callout or caption) · **{right 55%}: 480 × 360** · **{right 60%}: 524 × 360** |
| Template | `templates/skeleton*.svg` there | `templates/slide-fig-full.svg` here (same `<defs>`, slide-scale markers/hatches) |
| Label text | 6.5-8pt | **16-18pt**; minimum 14pt; ≤ 3 sizes |
| Titles / container names | 7.5-10pt bold | **20pt bold** |
| Strokes | 1-1.3pt | boxes 1.5pt, arrows 2pt, emphasis 3pt |
| Badges ❶ | r 6pt | r 12pt, 16pt digit |
| Boxes per figure | 10-25 | **5-12**; split into build states or two slides beyond that |
| Words per label | ≤ 5 | ≤ 4 |
| Panels side by side | up to 5 | ≤ 2 (before / after) |

The canvas is sized in pt so that `build_deck.py` places it at 1:1 — what you see in the PNG at 1× is
what the back row sees. Never design at paper scale and stretch.

Everything else carries over unchanged: pastel fills with black ink; ONE highlight fill for the paper's
new components, white/gray for the rest; red `#cc0000` for the problem/hot path, blue `#0066cc` for our
action, label color = arrow color; noun-phrase labels with no punctuation; **no performance numbers in
the figure** (the slide headline or callout carries them); vector only. Keep the deck's `problem:` color
at `#C00000` (close to the figure red) so slide text and figure ink agree.

## B. Which figure for which beat

| Beat (`story-to-slides.md` §B) | Figure type (ipads-arch-figures exemplar family) |
|---|---|
| Background primer | layered stack or dataflow pipeline of the *baseline* system, toy objects named |
| Suitor fails | the suitor's mechanism on the toy, failing step in red with a ✗ or hatched cost |
| Villain unmasked | execution timeline with idle bubbles / memory layout showing the mismatch |
| Dark moment | two-horned comparison panel (a) option 1 breaks X (b) option 2 breaks Y |
| Insight | before/after panels on the same toy: "Existing" vs "Ours" |
| Overview | system overview with numbered workflow badges = the tags |
| Quest slides | mechanism figure with 2-4 build states (§C) |
| Putting together | lane timeline per device with all mechanisms active |

## C. Build states: draw once, split with `svg_builds.py`

Draw the final state of a mechanism as one SVG, then tag elements:

```xml
<g data-build="2">…our action, blue arrow + badge…</g>            <!-- appears at step 2 -->
<rect … data-until="2"/>                                          <!-- "before" element, gone at step 3 -->
<g data-build="2" data-dim-after="2">…</g>                        <!-- shown at 2, dimmed to 30% after -->
<rect … data-hot="3"/>                                            <!-- thicker stroke only at step 3 -->
```

```bash
python3 <skill-dir>/scripts/svg_builds.py figures/q1_mech.svg --place "right 55%"
#   → q1_mech_s1..sN.svg/.png  + the slide-markdown snippet (one image per build step)
```

Rendering uses `ipads-arch-figures/scripts/render.sh` (Chrome or rsvg-convert, 3× PNG); without either,
run it under `uv run --with cairosvg`. Paste the printed snippet into the slide: later images replace
earlier ones at the same geometry (`build_deck.py` `collapse_steps`).

Build discipline (from `visuals.md` §D): each state adds one whole idea; 2-4 states; finished steps dim,
the live one is emphasized; text bullets are not built.

## D. Reusing geometry across slides

Keep one master SVG per running example (`figures/toy_base.svg`) with the fixed positions of every
object. Quest figures are copies of it with additions, so the boxes never jump between slides. The overview
figure shares the component names (and colors) of the mechanism figures; a mechanism box that is
blue-highlighted in the overview is the same blue in its quest.

## E. QA before the deck build

Run ipads-arch-figures' QA checklist on every PNG (overlaps, arrowhead contact, alignment, legend), then
additionally:

- [ ] Smallest text ≥ 14pt at canvas size; labels mostly 16-18pt.
- [ ] Canvas matches the placement preset (no letterboxing on the slide).
- [ ] The toy object names match the background slide.
- [ ] No result numbers in the figure.
- [ ] Each build state differs from the previous by one idea, and the final state stands alone (it is
      what the uploaded PDF reader sees if builds are collapsed).
- [ ] The PNG exists for the PPTX (SVG only renders in the HTML preview).
