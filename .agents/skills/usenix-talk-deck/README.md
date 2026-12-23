# usenix-talk-deck

A [Claude Code](https://claude.com/claude-code) skill for planning, writing, building, and reviewing
conference-talk slide decks in the style of USENIX OSDI/NSDI paper presentations. It is distilled from
the 120 official slide decks linked from the OSDI 2025 and NSDI 2026 paper pages (89 NSDI + 31 OSDI).

What you get:

- `SKILL.md` — the workflow (storyboard → slide-markdown → figures → build → preview → audit) and the hard rules.
- `references/` — six chapters of numbered, evidence-backed rules with `deck_id p.N` exemplars:
  deck architecture, opening/motivation/design, slide-level design, visuals, evaluation/closing, and
  antipatterns (what strong decks never do, corpus tics not to imitate, lint thresholds), plus the
  deterministic corpus statistics every rule cites.
- `scripts/` — `build_deck.py` (slide-markdown → editable 16:9 PPTX + HTML twin), `preview.sh`
  (headless-Chrome PDF + page thumbnails), `audit_deck.py` (antipattern lint with corpus thresholds),
  `render_pdf_pages.py` (render any slide PDF to PNG contact sheets).
- `templates/deck_template.md` — the slide-markdown format by example, tagged with IPADS story beats (`%% beat:`).
- `templates/slide-fig-full.svg` — slide-scale ipads-arch-figures skeleton; `scripts/svg_builds.py` splits one figure into build states.
- `references/story-to-slides.md`, `references/slide-figures.md` — the expanded storyline (ipads-storytelling beats, a quest per mechanism) and slide-scale figure rules.
- `examples/mapreduce_talk/` — a 12-minute talk on the MapReduce paper (OSDI 2004) built with the skill.
- `corpus/` — manifests of the 120 decks (title, official URL, SHA-256), the analysis intermediates
  (per-deck statistics and reader profiles), and `fetch_corpus.sh` to download the PDFs themselves.

## Install

```bash
git clone https://github.com/<you>/usenix-talk-deck ~/.claude/skills/usenix-talk-deck
cd ~/.claude/skills/usenix-talk-deck
bash corpus/fetch_corpus.sh        # optional: downloads the 120 official PDFs (~340 MB) from usenix.org
```

Requirements: Python 3 with [`uv`](https://docs.astral.sh/uv/) (the scripts pull `python-pptx`,
`pymupdf`, `pillow`, `qrcode`, `matplotlib` on demand) and Google Chrome for the PDF preview.

## Use

In Claude Code: "make a 12-minute OSDI-style talk for this paper", "review this slide PDF against the
USENIX antipatterns", "how many slides should the eval get". The skill triggers on those requests.

By hand:

```bash
cp templates/deck_template.md mytalk/deck.md      # edit
bash scripts/preview.sh mytalk/deck.md            # → deck.pptx, deck.pdf, pages/sheet_01.png
uv run --with pymupdf python3 scripts/audit_deck.py mytalk/deck.pdf --minutes 12
```

## Corpus and provenance

Only decks explicitly linked from official USENIX paper pages were used; `corpus/README.md` records the
check date and the papers without a linked deck. The PDFs are copyrighted by their authors and are not
redistributed here; `corpus/fetch_corpus.sh` downloads them from the official URLs listed in the manifests.

## Status

The reference chapters were written from the deterministic statistics plus direct inspection of rendered
pages. Per-deck reader profiles (102/120, in `corpus/analysis/profiles/`) are not yet folded into the
chapters, the adversarial verification pass has not run, `references/exemplars.md` does not exist yet,
and antipatterns Part C (imitation failure modes) is empty. See `SKILL.md` for details.
