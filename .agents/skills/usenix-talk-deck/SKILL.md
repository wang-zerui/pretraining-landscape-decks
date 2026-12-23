---
name: usenix-talk-deck
description: Plan, write, build, and review conference talk slide decks in the style of USENIX OSDI/NSDI paper presentations, distilled from 120 official slide decks (OSDI 2025, NSDI 2026), with the storyline unfolded from the paper's IPADS story (ipads-storytelling nine beats, a quest per mechanism) and every mechanism or principle explained by slide-scale figures drawn with ipads-arch-figures. Use when the user asks to make/draft/outline/storyboard slides or a talk for a systems paper (OSDI, SOSP, NSDI, ATC, EuroSys, FAST, ASPLOS, MLSys), asks how many slides or what goes on the title/insight/eval/summary slide, wants a deck "like a USENIX talk", asks to review or "roast" an existing slide PDF, or wants slide antipatterns checked. Produces slide-markdown → 16:9 PPTX (editable) + Chrome-rendered PDF preview, plus a pre-talk audit. For paper prose use ipads-writing-style.
---

# USENIX talk slides (OSDI/NSDI house style, IPADS storyline)

The corpus talk is a light-background 16:9 deck: a hook and a measured pain within two slides, one insight
slide, a numbered challenge → mechanism walkthrough driven by one running example, result slides whose
headlines carry the number, and a summary that repeats the numbers with the repo URL. Headlines are message
sentences (median 4 words, p90 7), body text 36 words per slide at the median and never below 18pt, one
figure per slide redrawn for the screen, red for the problem and one accent for "ours".

**This skill does not stop at the corpus skeleton.** One slide per section gives a deck that is short and
abstract. Instead, the paper's IPADS story (master plot, nine beats, coined tags — `ipads-storytelling`) is
unfolded beat by beat into the slides needed to *explain* it: suitors that fail on the running example, a
villain and a dark moment before the insight, and for every mechanism a **quest** of 3-5 slides (re-invoke
the challenge on the toy → strawman fails → mechanism shown step by step with a built figure → verdict).
Every slide that explains a mechanism, principle, root cause, or workflow carries a figure drawn with
`ipads-arch-figures` at slide scale. A 15-minute talk is therefore ~32-36 logical slides (≈ 45-55 PDF pages
with builds). Length comes from figures, build states, and speaker notes, never from more words per slide.

Sibling skills (next to this one, `<skill-dir>/../<name>`): `ipads-storytelling` (the story),
`ipads-arch-figures` (diagrams), `ipads-data-charts` (measured charts).

## The full guide

All paths below are relative to this skill's directory (`<skill-dir>`, wherever this SKILL.md was loaded from). Read the
relevant `references/` chapter before non-trivial work; the corpus chapters are numbered rules with corpus
evidence and `deck_id p.N` exemplars you can open:

| Chapter | Read it when |
|---|---|
| `references/story-to-slides.md` | **always, before the storyboard**: story card, beat → slides → figure table, the per-mechanism quest, ❶❷❸ threading, concreteness checklist |
| `references/slide-figures.md` | **before the first figure**: ipads-arch-figures at slide scale (canvas presets, type sizes), which figure per beat, build states with `svg_builds.py` |
| `references/architecture.md` | the corpus baseline: section order, slide budget per section, pacing with builds, endings |
| `references/opening-motivation-design.md` | writing slides 1-12: title slide, hook, pain number, insight, challenges, design walkthrough |
| `references/slide-design.md` | writing any slide: headline grammar, words per slide, fonts/sizes, color roles, defaults table |
| `references/visuals.md` | figures, charts, running examples, before/after panels, what to animate |
| `references/eval-closing.md` | the eval block, result-slide grammar, summary and thanks slides |
| `references/antipatterns.md` | before every build and every review: A what strong decks never do (17), B corpus tics, D lint thresholds |
| `references/corpus-stats.md` | the deterministic numbers (deck length, fonts, words/slide, pattern flags) every rule cites |

Where `story-to-slides.md` and the corpus chapters disagree on deck length, the storyline wins: the corpus
median (25 logical slides) is the floor for a 12-minute talk, not the target.

Status (2026-09-02): the corpus chapters were written from `corpus-stats.md` plus direct inspection of rendered pages;
the per-deck reader profiles (102/120 done, in `corpus/analysis/profiles/`) have
NOT yet been folded in, the adversarial verify/revise pass did not run, and `references/exemplars.md` does not
exist yet. Treat `deck_id p.N` citations as spot-checked, not fully verified.

### Looking at the corpus (120 decks, fetched on demand)

The 120 corpus PDFs (~340 MB) are not bundled. Looking at the actual page a rule cites is what turns a rule
into something you can imitate, so do look — it is cheap:

- `exemplars/pages.pdf` bundles 567 of the 633 pages the chapters cite, one slide image per PDF page.
  `exemplars/INDEX.tsv` maps `deck_id` + original `page` to `pdf_page`; Read `pages.pdf` with the `pages`
  parameter set to those numbers, or let the fetcher below pull pages out.
- `corpus/analysis/profiles.jsonl` holds a per-deck reader profile (structure, words, figures) for 102
  decks; grep it before pulling a whole PDF when you only need the deck's shape.
- For any page, run the fetcher (bundled pages → local cache → private GitHub repo
  `wang-zerui/personal-agent-skills` → official USENIX URL, SHA-256 verified):

```bash
python3 <skill-dir>/scripts/get_deck.py nsdi26_slides-gu --pages 2-9   # prints page image paths
python3 <skill-dir>/scripts/get_deck.py --list serving                # find deck_ids by title
```

Good decks to study for the expanded, figure-driven walkthrough: `osdi25_slides_shen_weihang` (IPADS,
slides 1-12 scripted in `opening-motivation-design.md`), `nsdi26_slides-bhardwaj` (challenge/solution
pairs), `osdi25_slides_shen_weihai` (scene escalated by builds), `nsdi26_slides-seyhani p.29-47` (a
tradeoff diagram grown over builds). If the fetch fails, say which pages you could not inspect and continue
from the references.

## Mode A — building a deck

**Step 0 — Pin the brief.** From the paper (abstract, intro, §2 motivation, design, eval) and the user, fix
the slot length (default **15 minutes** speaking + Q&A; ask if unknown), the repo URL, and the paper's
figures and measured numbers you are allowed to use. Ask only for what the paper cannot tell you.

**Step 1 — Story card (ipads-storytelling).** Read `story-to-slides.md` §A and
`<skill-dir>/../ipads-storytelling/references/IPADS-STORYTELLING.md` Parts 1-3. Write the story card as an
HTML comment at the top of `deck.md`: plot, McGuffin noun, structural villain, the bar, the pain number,
suitors each with the number they die by, the dark moment, the turn **with its measured fact**, ≤ 4 tags
❶❷❸ (one per mechanism), the release in the pain's unit. An empty line means the story is not ready — go back
to the paper; never fill it with an invented number.

**Step 2 — Storyboard: beat → slides → figure.** Expand the card with the table in `story-to-slides.md` §B
(15 min ≈ 32-36 logical slides; 12 min ≈ 27-30; 20 min ≈ 40-44). For every slide write: beat, headline (a
full message sentence with a verb, `slide-design.md` §A), and the figure it needs (type from
`slide-figures.md` §B) or "none". Each tag gets a quest of 3-5 slides (`story-to-slides.md` §C). Fix one
running example (named objects: R1-R4, GPU0/1, P1-P4…) and use it from the background slide to "putting it
together". Run the concreteness checklist (§E) on the storyboard before drawing anything. No outline slide,
no bare dividers, no related-work slide (antipatterns A14, A16).

**Step 3 — Figures (ipads-arch-figures at slide scale).** Read `slide-figures.md` and the
ipads-arch-figures `SKILL.md` + `references/style-guide.md` + `references/antipatterns.md`. Then:
1. Draw a master SVG of the running example from `templates/slide-fig-full.svg` (canvas 872 × 360pt for
   `{full}`, 480 × 360 for `{right 55%}`; labels 16-18pt, titles 20pt, ≥ 14pt everywhere).
2. Derive the background, suitor, villain, dark-moment, insight (before/after), overview, quest, and
   putting-together figures from it, keeping positions, names and colors fixed.
3. Mark build states with `data-build` / `data-until` / `data-dim-after` / `data-hot` and split with
   `python3 scripts/svg_builds.py figures/x.svg --place "full"`; it renders PNGs via ipads-arch-figures'
   `render.sh` and prints the slide-markdown snippet. ≥ 1 multi-state figure per tag, 2-4 states each.
4. Look at every PNG and run the ipads-arch-figures QA checklist plus `slide-figures.md` §E.
Measured charts (pain curve, observation, results) go through `ipads-data-charts` with slide-size fonts
(≥ 18pt), our series highlighted, baselines gray. Never paste a paper figure with its 8pt labels.

**Step 4 — Write the slide-markdown.** Start from `templates/deck_template.md` (format documented at the
top of `scripts/build_deck.py`). Every slide gets `%% beat: <beat>` (drives the story lint). ≤ 36 words on a
slide (60 is the ceiling), ≤ 3 bullets as fragments, one figure per slide, a boxed takeaway (`> ...`) where
the message could be missed, numbers in headlines for result slides, `%% big:` for the pain number. Speaker
notes (`<!-- notes: -->`) for every slide from the background to "putting it together", 60-120 words,
narrating the figure in reading order on the named toy objects — this is where the explanation lives.

**Step 5 — Build and look (the critical loop).**

```bash
bash scripts/preview.sh deck.md            # → deck.pptx, deck.html, deck.pdf, pages/sheet_NN.png
uv run --with python-pptx --with pillow python3 scripts/build_deck.py deck.md --no-pptx --story-map   # beat map only
```
Fix every `WARN` (layout) and `STORY` line (missing figure on an explaining beat, thin notes, challenges
before the insight, a tag that never reaches a mechanism or result slide, a tag without a built figure).
Read `pages/sheet_01.png` and every page PNG: headline ≤ 2 lines, nothing overflowing, figure legible at
slide size, builds add one idea each, the toy looks the same across slides. Fix in the markdown or the SVG,
never by shrinking fonts. Expect 2-3 rounds. Do not deliver slides you have not looked at.

**Step 6 — Audit.**

```bash
uv run --with pymupdf python3 scripts/audit_deck.py deck.pdf --minutes 15
```
Then the `antipatterns.md` §D checklist and `story-to-slides.md` §E/§F by eye. Fix FAIL and WARN lines.

**Step 7 — Deliver.** `deck.pptx` (editable; fonts default to Calibri), `deck.pdf`, `deck.md`, and
`figures/` (SVG sources stay editable in draw.io/Inkscape). Report the beat map in one table: which slides
carry the pain number, the turn's measured fact, the insight, each quest, and each headline result; list
any `TODO` numbers or placeholder figures still open.

## Mode B — reviewing an existing deck (PDF)

1. Render: `render_pdf_pages.py deck.pdf --out /tmp/review` and Read every contact sheet.
2. Run `audit_deck.py deck.pdf --minutes N` for the countable findings.
3. Reconstruct the beat map (`story-to-slides.md` §B) from the sheets: which IPADS beats are missing
   (usually villain, dark moment, measured turn) and which mechanisms are told without a figure or a
   running example. Walk `antipatterns.md` §A/§B and `story-to-slides.md` §F.
4. Report by tier (fail / warn / style) with page numbers and a concrete fix for each finding: a rewritten
   headline, the missing beat's slide, or the figure to draw (type + what it shows on which toy object),
   citing the corpus exemplar that does it right.

## Hard rules (violate only with a reason)

- 16:9, light background, one accent color for "ours", red only for the problem or the hot path.
- Headline = a claim with a verb, ≤ 9 words; the result slide's headline carries the number.
- ≤ 36 words per slide as the target, 60 is the ceiling; body text ≥ 18pt, captions ≥ 14pt.
- The story follows the IPADS beats: bar + pain number by slide 3; villain and dark moment before the turn;
  the turn carries a measured fact; challenges come **after** the insight, tagged ❶❷❸ and paired 1:1 with
  mechanisms; the release uses the pain number's unit.
- Each mechanism is a quest of 3-5 slides on one running example, with ≥ 1 built figure (2-4 states).
- Every slide in the background, suitor, villain, dark, insight, overview, quest, and together beats has a
  figure; diagrams are drawn with ipads-arch-figures at slide scale (≥ 14pt text, no result numbers inside),
  charts with ipads-data-charts. Never a paper figure with its caption.
- Speaker notes narrate every explaining slide (60-120 words); the slide stays sparse.
- No outline slide, no bare dividers, no "(cont.)" headlines, no related-work slide.
- Summary restates the pain, the insight, the tags with their numbers, and carries the URL/QR; a bare
  "Thank you" page is not a slide.
- Length: ~2.2 logical slides per minute (15 min ≈ 32-36); ≤ 4 build states per slide, each adding a whole idea.
- Never invent numbers: if a result is not yet known, write `TODO N×` in the markdown, not a plausible value.

## Defaults the scripts implement

| Element | Default | Corpus basis |
|---|---|---|
| Slide size | 13.333 × 7.5 in (16:9) | 115/120 decks |
| Headline | 36pt bold, accent color, left, top 0.42 in | median 36pt (p25 32, p75 44) |
| Body | 24pt, auto-fit down to 18pt, then WARN | smallest text median 18pt |
| Callout | 22pt bold in a tinted rounded box with accent border | takeaway-strip idiom |
| Big number | 96pt problem-red, caption 26pt, source line 14pt italic | pain-number slides |
| Figure box | {full} 872 × 367pt body (≈ 280-300 with callout/caption); {right 55%} 480 × 367pt | build_deck.py geometry |
| Footer | page number 12pt gray, right; no running title | page numbers 58% of decks, running text 13% |
| Fonts | Calibri (body), Menlo (code); Helvetica fallback in the Chrome preview | Calibri/Aptos/Arial/Helvetica dominate |
| Words per slide | target 36, WARN > 60 | pooled median 36, p75 56, p90 79 |
| Story lint | `%% beat:` per slide → STORY lines; `--story-map` prints the beat map | story-to-slides.md |
